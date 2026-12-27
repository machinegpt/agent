# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Shared, cross-session knowledge store for JINX.

Why this layer exists
---------------------
``JINX.yaml`` is the model's working memory for one task: ``facts``, ``debt`` and
``open`` are rewritten by the model every round and reset when a new task starts.
``lessons.yaml`` is a credit-assigned playbook for behaviour. Neither is a place
where two sessions can build one durable, typed picture of the project.

This module adds that third layer without replacing either:

* records are structured (subject/relation/object plus an optional body) and
  carry provenance, confidence, tags, context and lifecycle state,
* relations form a small graph (confirms, contradicts, derived_from,
  depends_on, used_in, supersedes, refines, related_to, plus project-specific
  predicates),
* revision and retraction never delete history: they supersede/retract a record
  and mark its dependants stale so the next reader knows what needs review,
* search ranking lives in a separate pure retrieval module and uses field-weighted
  BM25, corpus-derived term rarity, cautious word-form matching, context/type/status
  filters, recency, confidence and relation expansion.
  It does not discard words through language-specific stopword lists,
* the store is one project-level YAML file guarded by an OS file lock and an
  atomic replace, so every session sees the same knowledge.

The model writes through ``jinx knowledge apply --file ...``
(or directly through :func:`apply_ops` from the runtime). The CLI resolves the
nearest installed project from the current directory. A malformed operation is
rejected without losing the store.
"""

from __future__ import annotations

from . import errors, prompts
import contextlib
import io
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from .yamlutil import load_yaml_document

from .locking import process_lock
from .timeutil import utc_now_iso
from .state import AGENT_DIR, atomic_write_yaml
from .fileops import read_bytes
from .pathutil import is_link_or_reparse_point
from .knowledge_text import _age_days, _norm, _slug
from .knowledge_search import Hit, search_records, render_hits
from .config import (
    MAX_BATCH_OPS, MAX_OPERATIONS_BYTES, MAX_YAML_DOCUMENT_BYTES,
    KNOWLEDGE_STORE_PATH as STORE_PATH, KNOWLEDGE_ENABLED as ENABLED,
    KNOWLEDGE_MAX_RECORDS as MAX_RECORDS, KNOWLEDGE_MAX_HISTORY as MAX_HISTORY,
    KNOWLEDGE_MAX_RELATIONS as MAX_RELATIONS, KNOWLEDGE_MAX_TAGS as MAX_TAGS,
    KNOWLEDGE_INJECT_LIMIT as INJECT_LIMIT, KNOWLEDGE_BUDGET_CHARS as BUDGET_CHARS,
    KNOWLEDGE_SEARCH_LIMIT as SEARCH_LIMIT,
    DEFAULT_FILE_LOCK_TIMEOUT_S, KNOWLEDGE_PROJECT,
)

SHARED_KNOWLEDGE_HEADER = prompts.SHARED_KNOWLEDGE_HEADER
logger = logging.getLogger("jinx.knowledge")

# The store deliberately lives outside ``.agent/ipc/sessions/<sid>/``: it is the
# one memory a project shares across sessions, not a per-run file. Engine settings
# are code-owned in ``config.py``, aliases above preserve this module's public API.

from .knowledge_models import (
    DEFAULT_STATUSES, STALE_PREDICATES, SYMMETRIC_PREDICATES, VALID_STATUSES,
    KnowledgeBusy, KnowledgeError, KnowledgeRecord, KnowledgeState, Provenance,
    Relation, StoreData, _clean_id, _clip, _iso_or_now, _make_id,
)

def default_project() -> str:
    """Name records for the active project, never for the global CLI environment."""
    if KNOWLEDGE_PROJECT:
        return KNOWLEDGE_PROJECT
    project_agent = _project_agent_dir()
    return project_agent.parent.name if project_agent else "project"

def _fold_context(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Normalise context the same way create and identity-probe must.

    Flat ``project`` / ``component`` / ``scope`` on the op payload are folded
    into ``context`` before the default project is applied. Both ``_new_record``
    and the upsert identity probe call this so a fact hashed at lookup time is
    the same fact hashed at insert time, otherwise a second upsert without an
    explicit id creates a twin instead of merging.
    """
    value = dict(payload)
    context = value.get("context")
    if not isinstance(context, dict):
        context = {}
    else:
        context = dict(context)
    for key in ("project", "component", "scope"):
        if key in value and not context.get(key):
            context[key] = value.pop(key)
        elif key in value and context.get(key):
            value.pop(key, None)
    if not context.get("project"):
        context["project"] = default_project()
    value["context"] = context
    return value

# ---------------------------------------------------------------------------
# Loading and saving
# ---------------------------------------------------------------------------

def _unwritable_empty_store() -> StoreData:
    """Return an empty read fallback that cannot later be saved over corrupt data."""
    data = StoreData()
    setattr(data, "_load_skipped", 1)
    return data

def _load(path: Path, *, strict: bool = False) -> StoreData:
    """Read the store. Malformed or unsupported data is never silently rewritten."""
    try:
        if is_link_or_reparse_point(path):
            raise ValueError(errors.ERROR_MESSAGES['knowledge.knowledge_store_must_be_a_regular_non_symlink_file'])
        if not path.exists():
            return StoreData()
        if not path.is_file():
            raise ValueError(errors.ERROR_MESSAGES['knowledge.knowledge_store_must_be_a_regular_non_symlink_file'])
        raw = load_yaml_document(read_bytes(path, MAX_YAML_DOCUMENT_BYTES),
                                 max_bytes=MAX_YAML_DOCUMENT_BYTES)
    except FileNotFoundError:
        return StoreData()
    except (OSError, yaml.YAMLError, ValueError) as e:
        if strict:
            raise KnowledgeError(prompts.KNOWLEDGE_STORE_READ_FAILED.format(path=path, error=e)) from e
        logger.error(prompts.KNOWLEDGE_LOG_READ_FAILED, path, e)
        return _unwritable_empty_store()
    if raw is None:
        return StoreData()
    if not isinstance(raw, dict):
        message = prompts.KNOWLEDGE_STORE_NOT_MAPPING.format(path=path)
        if strict:
            raise KnowledgeError(message)
        logger.error(message)
        return _unwritable_empty_store()

    # Only schema 1 is understood by this runtime. In particular, do not load a
    # future schema as if it were current and then overwrite fields we do not know.
    schema_raw = raw.get("schema_version", raw.get("schema", 1))
    try:
        if isinstance(schema_raw, bool):
            raise ValueError(errors.ERROR_MESSAGES['knowledge.boolean_schema_version'])
        schema_version = int(schema_raw)
        if isinstance(schema_raw, float) and not schema_raw.is_integer():
            raise ValueError(errors.ERROR_MESSAGES['knowledge.fractional_schema_version'])
        if "schema" in raw and "schema_version" in raw:
            alias_raw = raw.get("schema")
            if isinstance(alias_raw, bool):
                raise ValueError(errors.ERROR_MESSAGES['knowledge.boolean_legacy_schema_version'])
            alias_version = int(alias_raw)
            if isinstance(alias_raw, float) and not alias_raw.is_integer():
                raise ValueError(errors.ERROR_MESSAGES['knowledge.fractional_legacy_schema_version'])
            if alias_version != schema_version:
                raise ValueError(errors.ERROR_MESSAGES['knowledge.conflicting_schema_and_schema_version_values'])
        if schema_version != 1:
            raise ValueError(errors.ERROR_MESSAGES['knowledge.unsupported_schema_version_value'] % schema_raw)
    except (TypeError, ValueError, OverflowError) as e:
        message = prompts.KNOWLEDGE_STORE_READ_FAILED.format(path=path, error=e)
        if strict:
            raise KnowledgeError(message) from e
        logger.error(message)
        return _unwritable_empty_store()

    records_raw = raw.get("records", [])
    if records_raw is None:
        records_raw = []
    if not isinstance(records_raw, list):
        message = prompts.KNOWLEDGE_STORE_INVALID_RECORDS.format(path=path, count=1)
        if strict:
            raise KnowledgeError(errors.ERROR_MESSAGES["knowledge.records_must_be_list"].format(message=message))
        logger.error(message)
        return _unwritable_empty_store()

    records: List[KnowledgeRecord] = []
    by_id: Dict[str, KnowledgeRecord] = {}
    # Schema 1 has a closed top-level and record shape. Pydantic intentionally
    # ignores extra fields in several models for normal input compatibility,
    # the durable store must nevertheless refuse a later rewrite that would
    # erase fields this runtime does not understand.
    root_fields = {"schema", "schema_version", "records", "history", "updated_at"}
    skipped = len(set(raw) - root_fields)
    record_fields = set(KnowledgeRecord.model_fields) | {
        "status", "confidence", "confirmations", "created_by", "session",
        "source", "evidence", "created_at", "updated_at", "project",
        "component", "scope",
    }
    state_fields = set(KnowledgeState.model_fields)
    provenance_fields = set(Provenance.model_fields)
    relation_fields = set(Relation.model_fields)
    for item in records_raw:
        if isinstance(item, dict):
            extra = set(item) - record_fields
            nested_state = item.get("state")
            nested_provenance = item.get("provenance")
            nested_context = item.get("context")
            if isinstance(nested_state, dict):
                extra.update("state." + str(key) for key in set(nested_state) - state_fields)
            elif "state" in item and nested_state is not None and not isinstance(nested_state, str):
                extra.add("state")
            if "context" in item and nested_context is not None and not isinstance(nested_context, dict):
                extra.add("context")
            if isinstance(nested_provenance, dict):
                extra.update("provenance." + str(key) for key in set(nested_provenance) - provenance_fields)
            elif "provenance" in item and nested_provenance is not None:
                extra.add("provenance")
            nested_relations = item.get("relations")
            if isinstance(nested_relations, dict):
                nested_relations = [nested_relations]
            if isinstance(nested_relations, list):
                for edge in nested_relations:
                    if isinstance(edge, dict):
                        extra.update("relations." + str(key) for key in set(edge) - relation_fields)
            if extra:
                skipped += 1
                logger.warning(
                    errors.LOG_MESSAGES['knowledge.unsupported_record_fields'],
                    path, ', '.join(sorted(str(key) for key in extra)),
                )
        try:
            record = KnowledgeRecord.model_validate(item)
        except Exception as e:
            skipped += 1
            logger.warning(prompts.KNOWLEDGE_LOG_INVALID_RECORD, path, e)
            continue
        if record.id in by_id:
            # A duplicate key is unsafe for a write: the mapping would discard a
            # durable fact before the next atomic save.
            skipped += 1
            logger.warning(prompts.KNOWLEDGE_LOG_DUPLICATE_ID, record.id, path)
            continue
        by_id[record.id] = record
    records = list(by_id.values())

    history_raw = raw.get("history", [])
    history_skipped = 0
    if history_raw is None:
        history_raw = []
    if not isinstance(history_raw, list):
        history_skipped = 1
        history: List[Dict[str, Any]] = []
    else:
        history = []
        for entry in history_raw:
            if isinstance(entry, dict):
                history.append(entry)
            else:
                history_skipped += 1

    skipped += history_skipped
    # A partially parsed store is read-only. This includes malformed history: it
    # is part of the provenance/audit trail and must not disappear on a later write.
    if skipped and strict:
        raise KnowledgeError(
            prompts.KNOWLEDGE_STORE_INVALID_RECORDS.format(path=path, count=skipped)
        )
    if skipped:
        logger.error(prompts.KNOWLEDGE_LOG_INVALID_SKIPPED, path, skipped)

    data = StoreData(
        schema_version=schema_version,
        records=records,
        history=history[-MAX_HISTORY:],
        updated_at=_iso_or_now(raw.get("updated_at")),
    )
    setattr(data, "_load_skipped", skipped)
    return data

def _save(path: Path, data: StoreData) -> None:
    if not isinstance(data, StoreData):
        raise KnowledgeError(errors.ERROR_MESSAGES['knowledge.refusing_to_write_an_unvalidated_knowledge_store'])
    if getattr(data, "_load_skipped", 0):
        raise KnowledgeError(prompts.KNOWLEDGE_WRITE_INVALID_RECORDS)
    try:
        # Pydantic models are mutable. Revalidate at the persistence boundary so
        # post-construction mutations cannot serialize invalid values.
        data = StoreData.model_validate(data.model_dump(mode="python"))
    except Exception as exc:
        raise KnowledgeError(errors.ERROR_MESSAGES['knowledge.refusing_to_write_invalid_knowledge_data'].format(error=exc)) from exc
    if type(data.schema_version) is not int or data.schema_version != 1:
        raise KnowledgeError(errors.ERROR_MESSAGES['knowledge.refusing_to_write_an_unsupported_knowledge_store_schema'])
    record_ids = [record.id for record in data.records]
    if len(record_ids) != len(set(record_ids)):
        raise KnowledgeError(errors.ERROR_MESSAGES['knowledge.refusing_to_write_duplicate_knowledge_record_ids'])
    if any(record.schema_version != 1 for record in data.records):
        raise KnowledgeError(errors.ERROR_MESSAGES['knowledge.refusing_to_write_an_unsupported_knowledge_record_schema'])
    if len(data.records) > MAX_RECORDS:
        # Keep the records a reader is most likely to need: live knowledge first,
        # then the most recently touched. Archived/retracted history is valuable
        # but must not push out the active picture.
        live = [r for r in data.records if r.state.status in DEFAULT_STATUSES]
        rest = [r for r in data.records if r.state.status not in DEFAULT_STATUSES]
        live.sort(key=lambda r: _age_days(r.provenance.updated_at))
        rest.sort(key=lambda r: _age_days(r.provenance.updated_at))
        data.records = (live + rest)[:MAX_RECORDS]
    data.history = data.history[-MAX_HISTORY:]
    data.updated_at = utc_now_iso("microseconds")
    document = data.model_dump(mode="python")
    # Match state.atomic_write_yaml's serializer exactly, then enforce the same
    # byte ceiling that _load applies before replacing the existing valid store.
    stream = io.StringIO()
    yaml.safe_dump(
        document, stream, allow_unicode=True, default_flow_style=False,
        sort_keys=False, width=sys.maxsize,
    )
    serialized = stream.getvalue()
    if serialized and not serialized.endswith("\n"):
        serialized += "\n"
    if len(serialized.encode("utf-8")) > MAX_YAML_DOCUMENT_BYTES:
        raise KnowledgeError(errors.ERROR_MESSAGES['knowledge.serialized_store_exceeds_document_limit'].format(
            size=len(serialized.encode("utf-8")), limit=MAX_YAML_DOCUMENT_BYTES,
        ))
    atomic_write_yaml(path, document)

# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def search(
    self: "KnowledgeStore",
    query: str = "",
    *,
    project: str = "",
    component: str = "",
    types: Optional[Sequence[str]] = None,
    statuses: Optional[Sequence[str]] = None,
    tags: Optional[Sequence[str]] = None,
    limit: int = SEARCH_LIMIT,
    expand: bool = True,
    prefer_project: str = "",
) -> List[Hit]:
    """Load the store and delegate retrieval to the independent ranking layer."""
    data = _load(self.path)
    return search_records(
        data.records, query, project=project, component=component, types=types,
        statuses=statuses, tags=tags, limit=limit, expand=expand,
        prefer_project=prefer_project,
    )

def render(self: "KnowledgeStore", hits: Sequence[Hit], *, budget: int = BUDGET_CHARS) -> Dict[str, Any]:
    """Render search results through the independent bounded-output layer."""
    return render_hits(hits, budget=budget)

def render_for_task(
    store: "KnowledgeStore",
    task: str,
    *,
    project: str = "",
    component: str = "",
    limit: int = INJECT_LIMIT,
    budget: int = BUDGET_CHARS,
) -> Dict[str, Any]:
    """Select and render the knowledge a round's task actually needs."""
    if not ENABLED:
        return {"text": "", "applied": [], "omitted": 0, "enabled": False}
    hits = search(
        store, task,
        project=project, component=component,
        prefer_project=project or default_project(),
        limit=limit,
    )
    rendered = render(store, hits, budget=budget)
    rendered["enabled"] = True
    rendered["slugs"] = [hit.record.id for hit in hits]
    return rendered

# ---------------------------------------------------------------------------
# Mutations
# ---------------------------------------------------------------------------

def _find(data: StoreData, record_id: str) -> Optional[KnowledgeRecord]:
    clean = _clean_id(record_id)
    for record in data.records:
        if record.id == clean:
            return record
    return None

def _add_relation(record: KnowledgeRecord, predicate: str, target: str, note: str = "") -> None:
    edge = Relation(predicate=predicate, target=target, note=note)
    for existing in record.relations:
        if existing.predicate == edge.predicate and existing.target == edge.target:
            return
    if len(record.relations) >= MAX_RELATIONS:
        record.relations = record.relations[-(MAX_RELATIONS - 1):]
    record.relations.append(edge)

def _refresh_dependency_staleness(data: StoreData, record: KnowledgeRecord) -> None:
    """Keep a record stale when a newly attached/copied dependency is stale.

    ``_mark_stale`` handles the reverse direction (an upstream fact changes
    after dependants already exist).  This check handles the other half of the
    lifecycle: a new record, revision, upsert or link can point at an upstream
    fact that was *already* superseded/retracted before the dependent existed.
    Without it, a text-only revision of a stale record would incorrectly become
    fresh while retaining the exact dependency that made its predecessor
    stale.
    """
    for edge in record.relations:
        if edge.predicate not in STALE_PREDICATES:
            continue
        dependency = _find(data, edge.target)
        if dependency is None:
            continue
        if not dependency.state.stale and dependency.state.status not in ("superseded", "retracted"):
            continue
        reason = dependency.state.stale_reason or (
            "dependency %s is %s" % (dependency.id, dependency.state.status)
        )
        record.state.stale = True
        record.state.stale_reason = _clip(reason, 300)
        return

def _same_context(a: KnowledgeRecord, b: KnowledgeRecord) -> bool:
    for key in ("project", "component"):
        av = _norm(a.context.get(key))
        bv = _norm(b.context.get(key))
        if av and bv and av != bv:
            return False
    return True

def _conflicts(data: StoreData, record: KnowledgeRecord) -> List[KnowledgeRecord]:
    """Possible contradictions: same type/subject/relation, different object, same context."""
    if not (record.subject and record.relation and record.object):
        return []
    found: List[KnowledgeRecord] = []
    for other in data.records:
        if other.id == record.id:
            continue
        if other.state.status not in DEFAULT_STATUSES:
            continue
        if other.type != record.type:
            continue
        if not (other.subject and other.relation and other.object):
            continue
        if _norm(other.subject) != _norm(record.subject):
            continue
        if _norm(other.relation) != _norm(record.relation):
            continue
        if _norm(other.object) == _norm(record.object):
            continue
        if not _same_context(other, record):
            continue
        found.append(other)
    return found

def _mark_stale(data: StoreData, root_id: str, reason: str) -> List[str]:
    """Mark records that depend on ``root_id`` stale, transitively (bounded depth)."""
    reverse: Dict[str, List[Tuple[KnowledgeRecord, str]]] = {}
    for record in data.records:
        for edge in record.relations:
            reverse.setdefault(_clean_id(edge.target), []).append((record, edge.predicate))
    stale: List[str] = []
    seen = {root_id}
    queue: List[Tuple[str, int]] = [(root_id, 0)]
    while queue:
        current, depth = queue.pop(0)
        if depth >= 3:
            continue
        for dependent, predicate in reverse.get(current, []):
            if dependent.id in seen:
                continue
            if predicate not in STALE_PREDICATES:
                continue
            seen.add(dependent.id)
            if not dependent.state.stale:
                dependent.state.stale = True
                dependent.state.stale_reason = _clip(reason, 300)
                dependent.provenance.updated_at = utc_now_iso("microseconds")
                stale.append(dependent.id)
            queue.append((dependent.id, depth + 1))
    return stale

def _history(data: StoreData, op: str, record_id: str, actor: str, session: str, **extra: Any) -> None:
    entry: Dict[str, Any] = {
        "at": utc_now_iso("microseconds"), "op": op, "id": record_id, "by": actor, "session": session,
    }
    entry.update({k: v for k, v in extra.items() if v not in (None, "", [], {})})
    data.history.append(entry)

class KnowledgeStore:
    """A handle to one project-level knowledge file."""

    def __init__(self, path: Optional[Path] = None, *, session: str = "", actor: str = ""):
        self.path = Path(path) if path else STORE_PATH
        self.session = session or os.environ.get("JINX_SESSION", "") or ""
        self.actor = actor or self.session or os.environ.get("JINX_AGENT", "") or "jinx"

    @contextlib.contextmanager
    def locked(self, timeout: float = DEFAULT_FILE_LOCK_TIMEOUT_S):
        """One load-modify-save cycle under an OS file lock shared by sessions."""
        lock_path = self.path.with_name(self.path.name + ".lock")
        if is_link_or_reparse_point(lock_path):
            raise KnowledgeError(errors.ERROR_MESSAGES['knowledge.knowledge_lock_path_must_not_be_a_symlink_or_reparse_point'])
        with process_lock(lock_path, timeout) as held:
            if not held:
                raise KnowledgeBusy(
                    errors.ERROR_MESSAGES['knowledge.lock_timeout'].format(timeout=timeout)
                )
            yield

    def load(self, *, strict: bool = False) -> StoreData:
        return _load(self.path, strict=strict)

    def save(self, data: StoreData) -> None:
        _save(self.path, data)

    # -- operations ---------------------------------------------------------

    def _new_record(self, data: StoreData, payload: Dict[str, Any]) -> KnowledgeRecord:
        value = _fold_context(payload)
        provenance = value.get("provenance")
        if not isinstance(provenance, dict):
            provenance = {}
        else:
            provenance = dict(provenance)
        provenance.setdefault("created_by", self.actor)
        if self.session:
            provenance.setdefault("session", self.session)
        provenance.setdefault("created_at", utc_now_iso("microseconds"))
        provenance.setdefault("updated_at", utc_now_iso("microseconds"))
        value["provenance"] = provenance
        record = KnowledgeRecord.model_validate(value)
        if record.revision_of:
            # A revision may change only the body, which is not part of the
            # identity hash: give every revision an id of its own so the
            # superseded original and the revision coexist in the store.
            record.id = "%s_r%s" % (record.id[:100], os.urandom(3).hex())
        data.records.append(record)
        _refresh_dependency_staleness(data, record)
        return record

    def _op_upsert(self, data: StoreData, raw: Dict[str, Any]) -> Dict[str, Any]:
        payload = raw.get("record") if isinstance(raw.get("record"), dict) else {
            key: value for key, value in raw.items() if key != "op"
        }
        payload = dict(payload)
        raw_id = payload.get("id")
        existing = _find(data, str(raw_id)) if raw_id else None
        if existing is None:
            # A record written twice without an id is the same fact, not a new
            # one: the id is a content hash, so a probe finds the first copy.
            # Probe through _fold_context so lookup and create share one ID space.
            try:
                probe = KnowledgeRecord.model_validate(_fold_context(payload))
            except Exception:
                probe = None
            if probe is not None:
                existing = _find(data, probe.id)
        if existing is not None:
            # Merge the partial payload over the stored record before validating:
            # an upsert that only raises confidence must not need to repeat the
            # whole subject/body it is confirming.
            base = existing.model_dump(mode="python")
            for key, value in payload.items():
                if key == "id" or value in (None, "", [], {}):
                    continue
                if key in ("state", "provenance", "context") and isinstance(value, dict):
                    merged = dict(base.get(key) or {})
                    merged.update(value)
                    base[key] = merged
                elif key == "relations":
                    # Upsert is a merge, not a graph replacement. Keep the
                    # existing edges and append only new (predicate, target)
                    # pairs, explicit relation edits belong to revise/link.
                    state = list(base.get("relations") or [])
                    incoming_edges = list(value) if isinstance(value, (list, tuple, set)) else [value]
                    seen = set()
                    merged_relations = []
                    for edge_data in state + incoming_edges:
                        edge = Relation.model_validate(edge_data)
                        key_pair = (edge.predicate, edge.target)
                        if key_pair in seen:
                            continue
                        seen.add(key_pair)
                        merged_relations.append(edge.model_dump(mode="python"))
                    base[key] = merged_relations[-MAX_RELATIONS:]
                elif key in ("status", "confidence", "confirmations"):
                    # Flat state fields are supported by KnowledgeRecord's
                    # input validator.  Here they must override the stored
                    # value, not be hidden by the existing nested state dict's
                    # setdefault semantics.
                    state = base.get("state")
                    if isinstance(state, str):
                        state = {"status": state}
                    else:
                        state = dict(state or {})
                    state[key] = value
                    base["state"] = state
                else:
                    base[key] = value
            # Relations are cumulative knowledge: an upsert that omits them must
            # not wipe edges (depends_on, confirms, ...) already on the record.
            if "relations" not in payload or payload.get("relations") in (None, "", [], {}):
                base["relations"] = existing.model_dump(mode="python").get("relations") or []
            incoming = KnowledgeRecord.model_validate(base)
            for field_name in ("type", "subject", "relation", "object", "body", "context", "tags", "relations"):
                setattr(existing, field_name, getattr(incoming, field_name))
            existing.state.status = incoming.state.status
            existing.state.stale = incoming.state.stale
            existing.state.stale_reason = incoming.state.stale_reason
            existing.state.confidence = min(
                1.0, max(existing.state.confidence, incoming.state.confidence) + 0.02
            )
            existing.state.confirmations += 1
            prov_in = payload.get("provenance")
            if isinstance(prov_in, dict):
                for key in ("source", "evidence"):
                    if prov_in.get(key):
                        setattr(existing.provenance, key, _clip(prov_in[key], 600 if key == "evidence" else 160))
            existing.provenance.updated_at = utc_now_iso("microseconds")
            _refresh_dependency_staleness(data, existing)
            conflicts = _conflicts(data, existing)
            for other in conflicts:
                _add_relation(existing, "contradicts", other.id, "possible: differing object")
                _add_relation(other, "contradicts", existing.id, "possible: differing object")
            _history(data, "upsert", existing.id, self.actor, self.session, merged=True)
            return {
                "id": existing.id, "action": "merged",
                "conflicts": [r.id for r in conflicts],
            }

        record = self._new_record(data, payload)
        conflicts = _conflicts(data, record)
        for other in conflicts:
            _add_relation(record, "contradicts", other.id, "possible: differing object")
            _add_relation(other, "contradicts", record.id, "possible: differing object")
        _history(data, "upsert", record.id, self.actor, self.session, created=True)
        return {
            "id": record.id, "action": "created",
            "conflicts": [r.id for r in conflicts],
        }

    def _op_confirm(self, data: StoreData, raw: Dict[str, Any]) -> Dict[str, Any]:
        record = _find(data, str(raw.get("id") or ""))
        if record is None:
            raise ValueError(prompts.KNOWLEDGE_CONFIRM_UNKNOWN.format(id=raw.get("id")))
        delta_raw = raw.get("confidence_delta", raw.get("delta", 0.05))
        if isinstance(delta_raw, bool):
            raise ValueError(errors.ERROR_MESSAGES['knowledge.confidence_delta_must_be_a_finite_number'])
        try:
            delta = float(delta_raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(errors.ERROR_MESSAGES['knowledge.confidence_delta_must_be_a_finite_number']) from exc
        if not math.isfinite(delta):
            raise ValueError(errors.ERROR_MESSAGES['knowledge.confidence_delta_must_be_a_finite_number'])
        record.state.confidence = max(0.0, min(1.0, record.state.confidence + delta))
        record.state.confirmations += 1
        validator = _clip(raw.get("by") or self.actor or self.session, 160)
        if validator:
            record.state.validators = list(dict.fromkeys(record.state.validators + [validator]))[:32]
        for key in ("source", "evidence"):
            if raw.get(key):
                setattr(record.provenance, key, _clip(raw[key], 600 if key == "evidence" else 160))
        record.provenance.updated_at = utc_now_iso("microseconds")
        _history(data, "confirm", record.id, self.actor, self.session, delta=delta)
        return {"id": record.id, "action": "confirmed"}

    def _op_link(self, data: StoreData, raw: Dict[str, Any]) -> Dict[str, Any]:
        source_id = raw.get("from") or raw.get("source") or raw.get("id")
        target_id = raw.get("to") or raw.get("target")
        record = _find(data, str(source_id or ""))
        if record is None:
            raise ValueError(prompts.KNOWLEDGE_LINK_SOURCE_UNKNOWN.format(id=source_id))
        target = str(target_id or "").strip()
        if not target:
            raise ValueError(prompts.KNOWLEDGE_LINK_TARGET_REQUIRED)
        predicate = _slug(raw.get("predicate") or raw.get("relation") or "related_to", 32) or "related_to"
        _add_relation(record, predicate, target, _clip(raw.get("note"), 240))
        _refresh_dependency_staleness(data, record)
        if predicate in SYMMETRIC_PREDICATES:
            other = _find(data, target)
            if other is not None:
                _add_relation(other, predicate, record.id, _clip(raw.get("note"), 240))
                other.provenance.updated_at = utc_now_iso("microseconds")
        record.provenance.updated_at = utc_now_iso("microseconds")
        _history(data, "link", record.id, self.actor, self.session, predicate=predicate, target=target)
        return {"id": record.id, "action": "linked", "target": target, "predicate": predicate}

    def _op_supersede(self, data: StoreData, raw: Dict[str, Any]) -> Dict[str, Any]:
        old = _find(data, str(raw.get("id") or raw.get("old") or raw.get("old_id") or ""))
        if old is None:
            raise ValueError(prompts.KNOWLEDGE_SUPERSEDE_UNKNOWN.format(id=(raw.get("id") or raw.get("old"))))
        new_id = raw.get("by") or raw.get("new") or raw.get("new_id")
        new: Optional[KnowledgeRecord] = _find(data, str(new_id or "")) if new_id else None
        if new is None and isinstance(raw.get("record"), dict):
            payload = dict(raw["record"])
            payload.setdefault("revision_of", old.id)
            new = self._new_record(data, payload)
        if new is None:
            raise ValueError(prompts.KNOWLEDGE_SUPERSEDE_TARGET_REQUIRED)
        if new.id == old.id:
            raise ValueError(prompts.KNOWLEDGE_SUPERSEDE_SELF.format(id=old.id))
        old.state.status = "superseded"
        old.superseded_by = new.id
        old.provenance.updated_at = utc_now_iso("microseconds")
        _add_relation(new, "supersedes", old.id, _clip(raw.get("reason"), 240))
        new.provenance.updated_at = utc_now_iso("microseconds")
        stale = _mark_stale(data, old.id, "superseded by %s" % new.id)
        _history(data, "supersede", old.id, self.actor, self.session, new_id=new.id, stale=stale)
        return {"id": old.id, "new_id": new.id, "action": "superseded", "stale": stale}

    def _op_revise(self, data: StoreData, raw: Dict[str, Any]) -> Dict[str, Any]:
        old = _find(data, str(raw.get("id") or ""))
        if old is None:
            raise ValueError(prompts.KNOWLEDGE_REVISE_UNKNOWN.format(id=raw.get("id")))
        changes = raw.get("changes") if isinstance(raw.get("changes"), dict) else {}
        payload: Dict[str, Any] = {
            "type": old.type, "subject": old.subject, "relation": old.relation,
            "object": old.object, "body": old.body, "context": dict(old.context),
            "tags": list(old.tags), "revision_of": old.id,
            # Text-only revises must keep the dependency graph: depends_on /
            # derived_from edges still point at the same upstream facts.
            "relations": [edge.model_dump(mode="python") for edge in old.relations],
            "state": {"status": "active", "confidence": old.state.confidence},
            "provenance": {
                "created_by": self.actor, "session": self.session,
                "source": old.provenance.source, "evidence": _clip(raw.get("reason"), 600),
            },
        }
        payload.update({k: v for k, v in changes.items() if k not in ("id", "state", "provenance")})
        if isinstance(changes.get("state"), dict):
            payload["state"].update(changes["state"])
        new = self._new_record(data, payload)
        old.state.status = "superseded"
        old.superseded_by = new.id
        old.provenance.updated_at = utc_now_iso("microseconds")
        _add_relation(new, "supersedes", old.id, _clip(raw.get("reason"), 240))
        stale = _mark_stale(data, old.id, "revised as %s" % new.id)
        _history(data, "revise", old.id, self.actor, self.session, new_id=new.id, stale=stale)
        return {"id": old.id, "new_id": new.id, "action": "revised", "stale": stale}

    def _op_retract(self, data: StoreData, raw: Dict[str, Any]) -> Dict[str, Any]:
        record = _find(data, str(raw.get("id") or ""))
        if record is None:
            raise ValueError(prompts.KNOWLEDGE_RETRACT_UNKNOWN.format(id=raw.get("id")))
        reason = _clip(raw.get("reason"), 600) or "retracted"
        record.state.status = "retracted"
        record.provenance.evidence = _clip(
            (record.provenance.evidence + " | " if record.provenance.evidence else "") + reason, 600
        )
        record.provenance.updated_at = utc_now_iso("microseconds")
        stale = _mark_stale(data, record.id, "dependency retracted: %s" % reason)
        _history(data, "retract", record.id, self.actor, self.session, reason=reason, stale=stale)
        return {"id": record.id, "action": "retracted", "stale": stale}

    def _op_resolve(self, data: StoreData, raw: Dict[str, Any]) -> Dict[str, Any]:
        a = _find(data, str(raw.get("a") or raw.get("id_a") or ""))
        b = _find(data, str(raw.get("b") or raw.get("id_b") or ""))
        if a is None or b is None:
            raise ValueError(prompts.KNOWLEDGE_RESOLVE_IDS_REQUIRED)
        if a.id == b.id:
            raise ValueError(prompts.KNOWLEDGE_RESOLVE_DISTINCT_REQUIRED)
        keep = _find(data, str(raw.get("keep") or ""))
        if keep not in (a, b):
            raise ValueError(prompts.KNOWLEDGE_RESOLVE_KEEP_INVALID)
        loser = b if keep is a else a
        reason = _clip(raw.get("reason"), 600) or "resolved in favour of %s" % keep.id
        loser.state.status = "retracted"
        loser.provenance.evidence = _clip(
            (loser.provenance.evidence + " | " if loser.provenance.evidence else "") + reason, 600
        )
        loser.provenance.updated_at = utc_now_iso("microseconds")
        keep.state.confidence = min(1.0, max(keep.state.confidence, 0.7) + 0.05)
        keep.state.confirmations += 1
        keep.provenance.updated_at = utc_now_iso("microseconds")
        _add_relation(keep, "contradicts", loser.id, reason)
        _add_relation(loser, "contradicts", keep.id, reason)
        stale = _mark_stale(data, loser.id, "conflict resolved against %s" % loser.id)
        _history(data, "resolve", keep.id, self.actor, self.session, loser=loser.id, reason=reason, stale=stale)
        return {"id": keep.id, "action": "resolved", "loser": loser.id, "stale": stale}

    def _op_archive(self, data: StoreData, raw: Dict[str, Any]) -> Dict[str, Any]:
        record = _find(data, str(raw.get("id") or ""))
        if record is None:
            raise ValueError(prompts.KNOWLEDGE_ARCHIVE_UNKNOWN.format(id=raw.get("id")))
        record.state.status = "archived"
        record.provenance.updated_at = utc_now_iso("microseconds")
        _history(data, "archive", record.id, self.actor, self.session)
        return {"id": record.id, "action": "archived"}

    def _apply_one(self, data: StoreData, raw: Any) -> Dict[str, Any]:
        if not isinstance(raw, dict):
            raise ValueError(prompts.KNOWLEDGE_OPERATION_MAPPING_REQUIRED)
        op = str(raw.get("op") or raw.get("action") or "").strip().lower()
        if not op:
            op = "upsert" if (raw.get("subject") or raw.get("body")) else ""
        handlers = {
            "upsert": self._op_upsert, "add": self._op_upsert, "record": self._op_upsert,
            "confirm": self._op_confirm,
            "link": self._op_link, "relate": self._op_link,
            "supersede": self._op_supersede,
            "revise": self._op_revise, "revision": self._op_revise,
            "retract": self._op_retract,
            "resolve": self._op_resolve, "resolve_conflict": self._op_resolve,
            "archive": self._op_archive,
        }
        handler = handlers.get(op)
        if handler is None:
            raise ValueError(prompts.KNOWLEDGE_OPERATION_UNKNOWN.format(op=op))
        result = handler(data, raw)
        result["op"] = op
        return result

    def apply_ops(self, ops: Any, *, diagnostics: Optional[List[str]] = None) -> Dict[str, Any]:
        """Validate and apply a list of operations under one lock.

        Invalid operations are reported per index and skipped, valid ones in the
        same batch still apply. A corrupt store is never overwritten: the batch
        fails with an error instead, so a bad file cannot be "fixed" by erasing
        the knowledge it still contains.
        """
        summary: Dict[str, Any] = {
            "enabled": ENABLED, "applied": [], "errors": [], "conflicts": [],
            "stale": [], "details": [],
        }
        if not ENABLED:
            return summary
        if ops is None:
            return summary
        if isinstance(ops, dict):
            ops = [ops]
        if not isinstance(ops, list):
            summary["errors"].append({"index": 0, "op": "", "error": prompts.KNOWLEDGE_EXPECTED_OPERATIONS})
            return summary
        if len(ops) > MAX_BATCH_OPS:
            summary["errors"].append({
                "index": MAX_BATCH_OPS, "op": "batch",
                "error": errors.ERROR_MESSAGES["knowledge.operation_batch_limit"].format(limit=MAX_BATCH_OPS),
            })
            return summary
        if not ops:
            return summary
        try:
            with self.locked():
                data = _load(self.path, strict=True)
                if getattr(data, "_load_skipped", 0):
                    raise KnowledgeError(
                        prompts.KNOWLEDGE_WRITE_INVALID_RECORDS
                    )
                pending: List[Dict[str, Any]] = []
                for index, raw in enumerate(ops):
                    op_name = str((raw or {}).get("op") if isinstance(raw, dict) else "") or "?"
                    # Apply each operation to an isolated snapshot. Some handlers
                    # touch several records before discovering an invalid target,
                    # mutating the shared batch object would otherwise leak those
                    # partial changes when that operation is rejected.
                    candidate = data.model_copy(deep=True)
                    try:
                        result = self._apply_one(candidate, raw)
                    except Exception as e:
                        message = "%s: %s" % (type(e).__name__, e)
                        summary["errors"].append({"index": index, "op": op_name, "error": message})
                        if diagnostics is not None:
                            diagnostics.append(errors.RUNTIME_NOTICES["knowledge.operation_rejected"].format(
                                index=index, operation=op_name, error=message))
                        continue
                    data = candidate
                    pending.append(result)
                # Durability first: same honesty the lessons ledger keeps: an
                # op is "applied" only when the file on disk reflects it. A
                # failed atomic replace must not report success for in-memory
                # mutations the next session will never see.
                if pending:
                    try:
                        _save(self.path, data)
                    except Exception as e:
                        summary["errors"].append({
                            "index": 0, "op": "save",
                            "error": errors.RUNTIME_NOTICES["knowledge.persist_failed"].format(
                                count=len(pending), type=type(e).__name__, error=e),
                        })
                        return summary
                    for result in pending:
                        summary["applied"].append(result["id"])
                        summary["conflicts"].extend(result.get("conflicts") or [])
                        summary["stale"].extend(result.get("stale") or [])
                        summary["details"].append(result)
                summary["applied"] = list(dict.fromkeys(summary["applied"]))
                summary["conflicts"] = list(dict.fromkeys(summary["conflicts"]))
                summary["stale"] = list(dict.fromkeys(summary["stale"]))
        except KnowledgeBusy as e:
            summary["errors"].append({"index": 0, "op": "", "error": str(e)})
        except KnowledgeError as e:
            summary["errors"].append({"index": 0, "op": "", "error": str(e)})
        except (OSError, yaml.YAMLError) as e:
            summary["errors"].append({"index": 0, "op": "", "error": "%s: %s" % (type(e).__name__, e)})
        return summary

    # -- read helpers -------------------------------------------------------

    def get(self, record_id: str) -> Optional[KnowledgeRecord]:
        return _find(self.load(), record_id)

    def stats(self) -> Dict[str, Any]:
        data = self.load()
        by_type: Dict[str, int] = {}
        by_status: Dict[str, int] = {}
        for record in data.records:
            by_type[record.type] = by_type.get(record.type, 0) + 1
            by_status[record.state.status] = by_status.get(record.state.status, 0) + 1
        return {
            "path": str(self.path),
            "exists": self.path.exists(),
            "records": len(data.records),
            "by_type": dict(sorted(by_type.items())),
            "by_status": dict(sorted(by_status.items())),
            "history": len(data.history),
            "updated_at": data.updated_at,
            "enabled": ENABLED,
        }

# ---------------------------------------------------------------------------
# Module-level convenience (the runtime uses these)
# ---------------------------------------------------------------------------

_DEFAULT: Optional[KnowledgeStore] = None

def _project_agent_dir() -> Optional[Path]:
    """Find the nearest installed project's `.agent` directory from the current working directory."""
    configured_root = os.environ.get("JINX_PROJECT_ROOT", "").strip()
    start = Path(configured_root).expanduser() if configured_root else Path.cwd()
    try:
        start = start.resolve()
    except OSError:
        return None

    # An explicit project root is authoritative: never walk into a parent project
    # or silently fall back to the package that happens to contain this CLI.
    roots = (start,) if configured_root else (start, *start.parents)
    for root in roots:
        agent = root / ".agent"
        if (agent / "jinx.py").is_file() or (agent / ".installed.yaml").is_file():
            return agent
    if configured_root:
        return None

    # When knowledge is used by the project's copied runtime, its package path is
    # already the authoritative `.agent` directory. A globally installed CLI must
    # never fall back to its own uv tool environment as a project store.
    if (AGENT_DIR / "jinx.py").is_file():
        return AGENT_DIR
    return None

def _default_store_path() -> Path:
    """Resolve the store inside the active project, not inside the global uv tool environment."""
    project_agent = _project_agent_dir()
    override = os.environ.get("JINX_KNOWLEDGE_PATH", "").strip()
    if override:
        path = Path(override).expanduser()
        if path.is_absolute():
            return path
        if project_agent is None:
            raise KnowledgeError(errors.ERROR_MESSAGES['knowledge.jinx_knowledge_path_is_relative_but_no_installed_project_w'])
        return project_agent / path
    if project_agent is None:
        raise KnowledgeError(errors.ERROR_MESSAGES['knowledge.no_installed_jinx_project_was_found_from_the_current_direc'])
    return project_agent / "knowledge" / "store.yaml"

def default_store(session: Optional[str] = None) -> KnowledgeStore:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = KnowledgeStore(path=_default_store_path())
    if session:
        _DEFAULT.session = session
        if _DEFAULT.actor == "jinx":
            _DEFAULT.actor = session
    return _DEFAULT

def apply_ops(ops: Any, *, diagnostics: Optional[List[str]] = None) -> Dict[str, Any]:
    return default_store().apply_ops(ops, diagnostics=diagnostics)

def render_for_run(task: str, **kwargs: Any) -> Dict[str, Any]:
    return render_for_task(default_store(), task, **kwargs)

def stats() -> Dict[str, Any]:
    return default_store().stats()

# ---------------------------------------------------------------------------
# CLI: jinx knowledge ...
# ---------------------------------------------------------------------------

def _read_ops(path: str) -> Any:
    if path in ("-", ""):
        raw = sys.stdin.read(MAX_OPERATIONS_BYTES + 1) if sys.stdin is not None else ""
    else:
        try:
            raw = read_bytes(Path(path), MAX_OPERATIONS_BYTES)
        except ValueError as exc:
            raise KnowledgeError(errors.ERROR_MESSAGES["knowledge.operations_file_byte_limit"].format(limit=MAX_OPERATIONS_BYTES)) from exc
    if isinstance(raw, str):
        try:
            too_large = len(raw.encode("utf-8", "strict")) > MAX_OPERATIONS_BYTES
        except UnicodeEncodeError as exc:
            raise KnowledgeError(errors.ERROR_MESSAGES["knowledge.operations_input_utf8_invalid"]) from exc
    else:
        too_large = len(raw) > MAX_OPERATIONS_BYTES
    if too_large:
        raise KnowledgeError(errors.ERROR_MESSAGES["knowledge.operations_input_byte_limit"].format(limit=MAX_OPERATIONS_BYTES))
    data = load_yaml_document(raw)
    if isinstance(data, dict):
        for key in ("knowledge", "ops", "operations", "records"):
            if isinstance(data.get(key), list):
                return data[key]
        if data.get("op"):
            return [data]
        raise KnowledgeError(prompts.KNOWLEDGE_FILE_OPERATIONS_REQUIRED)
    if isinstance(data, list):
        return data
    raise KnowledgeError(prompts.KNOWLEDGE_FILE_YAML_REQUIRED)

def _print_yaml(value: Any) -> None:
    print(yaml.safe_dump(value, allow_unicode=True, sort_keys=True, default_flow_style=False), end="")

def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for the ``jinx knowledge`` command."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass

    from .cli import parse_knowledge_args
    args = parse_knowledge_args(argv)

    try:
        # `path` is a recovery/diagnostic command: it must still work when the
        # store itself is missing or malformed, so do not load the YAML file.
        if args.command == "path":
            print(_default_store_path())
            return 0

        store = default_store()
        if args.command == "apply":
            # Match the lessons toggle: a disabled layer is a hard
            # refusal, not a silent no-op that reports success.
            if not ENABLED:
                msg = prompts.KNOWLEDGE_CLI_DISABLED
                if args.yaml:
                    _print_yaml({
                        "enabled": False, "applied": [], "errors": [
                            {"index": 0, "op": "apply", "error": msg}
                        ],
                    })
                else:
                    print(msg, file=sys.stderr)
                return 1
            ops = _read_ops(args.file)
            result = store.apply_ops(ops)
            if args.yaml:
                _print_yaml(result)
            else:
                print(prompts.KNOWLEDGE_CLI_APPLIED.format(items=", ".join(result["applied"]) or "none"))
                if result["conflicts"]:
                    print(prompts.KNOWLEDGE_CLI_CONTRADICTIONS.format(items=", ".join(result["conflicts"])))
                if result["stale"]:
                    print(prompts.KNOWLEDGE_CLI_STALE.format(items=", ".join(result["stale"])))
                for error in result["errors"]:
                    print(prompts.KNOWLEDGE_CLI_REJECTED.format(index=error["index"], operation=error["op"], error=error["error"]), file=sys.stderr)
            return 0 if result["applied"] or not result["errors"] else 1
        if args.command == "search":
            hits = search(
                store, " ".join(args.query),
                project=args.project, component=args.component,
                types=args.types or None, statuses=args.statuses or None,
                tags=args.tags or None, limit=args.limit,
            )
            if args.yaml:
                _print_yaml([
                    {
                        "id": hit.record.id, "score": round(hit.score, 3),
                        "statement": hit.record.statement, "status": hit.record.state.status,
                        "type": hit.record.type, "reasons": hit.reasons,
                    }
                    for hit in hits
                ])
            else:
                for hit in hits:
                    print(prompts.KNOWLEDGE_CLI_SEARCH_ROW.format(
                        score=hit.score, id=hit.record.id, type=hit.record.type,
                        status=hit.record.state.status, statement=hit.record.statement,
                        reasons=", ".join(hit.reasons[:4]),
                    ))
            return 0
        if args.command == "get":
            record = store.get(args.id)
            if record is None:
                print(prompts.KNOWLEDGE_CLI_NO_RECORD.format(id=args.id), file=sys.stderr)
                return 1
            print(yaml.safe_dump(record.model_dump(mode="python"), allow_unicode=True, sort_keys=False), end="")
            return 0
        if args.command == "render":
            rendered = render_for_task(store, " ".join(args.query), limit=args.limit, budget=args.budget)
            print(rendered.get("text") or prompts.KNOWLEDGE_CLI_NO_RELEVANT, end="")
            if rendered.get("text"):
                print()
            print(prompts.KNOWLEDGE_CLI_RENDER_APPLIED.format(
                applied=", ".join(rendered.get("applied") or []) or "none",
                omitted=rendered.get("omitted", 0),
            ))
            return 0
        if args.command == "stats":
            _print_yaml(store.stats())
            return 0
    except (KnowledgeError, OSError, yaml.YAMLError) as e:
        print(prompts.KNOWLEDGE_CLI_ERROR.format(error=e), file=sys.stderr)
        return 1
    return 1

if __name__ == "__main__":
    sys.exit(main())
