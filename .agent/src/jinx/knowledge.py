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


from .config import (
    MAX_BATCH_OPS, MAX_OPERATIONS_BYTES, MAX_YAML_DOCUMENT_BYTES,
    KNOWLEDGE_STORE_PATH as STORE_PATH, KNOWLEDGE_ENABLED as ENABLED,
    KNOWLEDGE_MAX_RECORDS as MAX_RECORDS, KNOWLEDGE_MAX_HISTORY as MAX_HISTORY,
    KNOWLEDGE_MAX_RELATIONS as MAX_RELATIONS, KNOWLEDGE_MAX_TAGS as MAX_TAGS,
    KNOWLEDGE_INJECT_LIMIT as INJECT_LIMIT, KNOWLEDGE_BUDGET_CHARS as BUDGET_CHARS,
    KNOWLEDGE_SEARCH_LIMIT as SEARCH_LIMIT,
    DEFAULT_FILE_LOCK_TIMEOUT_S, KNOWLEDGE_PROJECT,
)
# --------------------------------------------------------------------------- knowledge_text (inlined)
# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.









import re
import unicodedata
from datetime import datetime, timezone
from typing import Any, List

from .config import KNOWLEDGE_SLUG_MAX_CHARS


def _norm(value: Any) -> str:
    """Case/punctuation/whitespace-insensitive text for matching and duplicate checks."""
    lowered = str(value or "").casefold()
    stripped = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in lowered)
    return " ".join(stripped.split())


def _slug(value: Any, limit: int = KNOWLEDGE_SLUG_MAX_CHARS) -> str:
    text = _norm(value).replace(" ", "_")
    text = re.sub(r"[^0-9a-zа-яё_]+", "_", text, flags=re.IGNORECASE).strip("_")
    return text[:limit] or ""


_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _tokens(text: Any) -> List[str]:
    """Unicode-normalized words. No language-dependent words are discarded."""
    normalized = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return _TOKEN_RE.findall(normalized)


def _content_tokens(text: Any) -> List[str]:
    """Compatibility name retained for callers. Returns every token."""
    return _tokens(text)


def _age_days(value: Any) -> float:
    try:
        text = str(value or "").replace("Z", "+00:00")
        parsed = datetime.fromisoformat(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return max(0.0, (datetime.now(timezone.utc) - parsed.astimezone(timezone.utc)).total_seconds() / 86400.0)
    except (TypeError, ValueError):
        return 3650.0

# --------------------------------------------------------------------------- knowledge_models (inlined)
# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.










import hashlib
import math
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

from pydantic import BaseModel, Field, field_validator, model_validator

from . import errors, prompts
from .config import KNOWLEDGE_MAX_RELATIONS as MAX_RELATIONS, KNOWLEDGE_MAX_TAGS as MAX_TAGS

from .timeutil import format_utc_iso, utc_now_iso

VALID_STATUSES: Tuple[str, ...] = (
    "active", "disputed", "superseded", "retracted", "archived",
)
DEFAULT_STATUSES: Tuple[str, ...] = ("active", "disputed")
SYMMETRIC_PREDICATES = frozenset(("contradicts", "related_to", "confirms"))
STALE_PREDICATES = frozenset(("depends_on", "derived_from", "refines", "used_in"))
# Search deliberately has no language-specific stopword list. Every query token
# is retained, corpus statistics decide how informative it is.

def _clip(value: Any, limit: int) -> str:
    text = " ".join(("" if value is None else str(value)).split())
    if limit > 0 and len(text) > limit:
        return text[: limit - 1].rstrip() + "…"
    return text

def _iso_or_now(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return utc_now_iso("microseconds")
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return format_utc_iso(parsed, timespec="microseconds")
    except (TypeError, ValueError):
        return utc_now_iso("microseconds")

class KnowledgeError(RuntimeError):
    """A store problem the caller should report rather than silently accept."""

class KnowledgeBusy(KnowledgeError):
    """Another session held the store lock for the whole timeout."""

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

class Relation(BaseModel):
    """One directed edge from a record to another id (or an external entity)."""

    predicate: str = "related_to"
    target: str
    note: str = ""

    @field_validator("predicate", mode="before")
    @classmethod
    def _valid_predicate(cls, value: Any) -> str:
        slug = _slug(value, 32) or "related_to"
        return slug

    @field_validator("target", mode="before")
    @classmethod
    def _valid_target(cls, value: Any) -> str:
        text = _clip(value, 120)
        if not text:
            raise ValueError(prompts.KNOWLEDGE_RELATION_TARGET_EMPTY)
        return text

    @field_validator("note", mode="before")
    @classmethod
    def _valid_note(cls, value: Any) -> str:
        return _clip(value, 240)

class Provenance(BaseModel):
    """Where a record came from and who last touched it."""

    created_by: str = "jinx"
    session: str = ""
    source: str = ""
    evidence: str = ""
    created_at: str = Field(default_factory=lambda: utc_now_iso("microseconds"))
    updated_at: str = Field(default_factory=lambda: utc_now_iso("microseconds"))

    @field_validator("created_by", "session", "source", mode="before")
    @classmethod
    def _short_text(cls, value: Any) -> str:
        return _clip(value, 160)

    @field_validator("evidence", mode="before")
    @classmethod
    def _evidence(cls, value: Any) -> str:
        return _clip(value, 600)

    @field_validator("created_at", "updated_at", mode="before")
    @classmethod
    def _timestamp(cls, value: Any) -> str:
        return _iso_or_now(value)

class KnowledgeState(BaseModel):
    """Lifecycle and trust of a record. A record is never silently overwritten."""

    status: str = "active"
    confidence: float = 0.6
    confirmations: int = 0
    validators: List[str] = Field(default_factory=list)
    stale: bool = False
    stale_reason: str = ""

    @field_validator("status", mode="before")
    @classmethod
    def _status(cls, value: Any) -> str:
        name = str(value or "active").strip().lower()
        if name not in VALID_STATUSES:
            raise ValueError(prompts.KNOWLEDGE_STATUS_INVALID.format(statuses=", ".join(VALID_STATUSES)))
        return name

    @field_validator("stale", mode="before")
    @classmethod
    def _stale(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError(errors.ERROR_MESSAGES['knowledge.stale_must_be_a_boolean'])
        return value

    @field_validator("confidence", mode="before")
    @classmethod
    def _confidence(cls, value: Any) -> float:
        if value is None or value == "":
            return 0.6
        if isinstance(value, bool):
            raise ValueError(errors.ERROR_MESSAGES['knowledge.confidence_must_be_a_finite_number'])
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(errors.ERROR_MESSAGES['knowledge.confidence_must_be_a_finite_number']) from exc
        if not math.isfinite(number):
            raise ValueError(errors.ERROR_MESSAGES['knowledge.confidence_must_be_a_finite_number'])
        return max(0.0, min(1.0, number))

    @field_validator("confirmations", mode="before")
    @classmethod
    def _confirmations(cls, value: Any) -> int:
        if value is None or value == "":
            return 0
        if isinstance(value, bool):
            raise ValueError(errors.ERROR_MESSAGES['knowledge.confirmations_must_be_a_non_negative_integer'])
        try:
            if isinstance(value, float) and not value.is_integer():
                raise ValueError(errors.ERROR_MESSAGES['knowledge.fractional_confirmations'])
            result = int(value)
            if result < 0:
                raise ValueError(errors.ERROR_MESSAGES['knowledge.negative_confirmations'])
            return result
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(errors.ERROR_MESSAGES['knowledge.confirmations_must_be_a_non_negative_integer']) from exc

    @field_validator("validators", mode="before")
    @classmethod
    def _validators(cls, value: Any) -> List[str]:
        if value is None or value == "":
            return []
        items = sorted(value, key=lambda item: str(item)) if isinstance(value, set) else (
            value if isinstance(value, (list, tuple)) else [value]
        )
        return list(dict.fromkeys(_clip(x, 160) for x in items if _clip(x, 160)))[:32]

    @field_validator("stale_reason", mode="before")
    @classmethod
    def _stale_reason(cls, value: Any) -> str:
        return _clip(value, 300)

class KnowledgeRecord(BaseModel):
    """One durable piece of project knowledge.

    ``subject relation object`` is the compact triple (``database uses
    PostgreSQL``), ``body`` carries longer prose when a triple is not enough.
    ``context`` distinguishes otherwise identical statements in different
    projects/components. ``provenance`` and ``state`` make trust explicit.
    """

    id: str = ""
    type: str = "note"
    subject: str = ""
    relation: str = ""
    object: str = ""
    body: str = ""
    context: Dict[str, str] = Field(default_factory=dict)
    tags: List[str] = Field(default_factory=list)
    provenance: Provenance = Field(default_factory=Provenance)
    state: KnowledgeState = Field(default_factory=KnowledgeState)
    relations: List[Relation] = Field(default_factory=list)
    superseded_by: str = ""
    revision_of: str = ""
    schema_version: int = 1

    @field_validator("schema_version", mode="before")
    @classmethod
    def _record_schema_version(cls, value: Any) -> int:
        if isinstance(value, bool):
            raise ValueError(errors.ERROR_MESSAGES['knowledge.unsupported_knowledge_record_schema_version'])
        try:
            version = int(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(errors.ERROR_MESSAGES['knowledge.unsupported_knowledge_record_schema_version']) from exc
        if isinstance(value, float) and not value.is_integer():
            raise ValueError(errors.ERROR_MESSAGES['knowledge.unsupported_knowledge_record_schema_version'])
        if version != 1:
            raise ValueError(errors.ERROR_MESSAGES['knowledge.unsupported_knowledge_record_schema_version_value'] % value)
        return version

    @model_validator(mode="before")
    @classmethod
    def _accept_flat_fields(cls, data: Any) -> Any:
        """Accept the documented nested shape and a forgiving flat variant.

        The model may write ``state: {status, confidence}`` (the documented
        example) or put ``status``/``confidence`` at the top. It may nest
        provenance or write ``source``/``evidence`` beside the record. Both are
        the same operation. Rejecting one for shape alone would teach the model
        the wrong lesson.
        """
        if not isinstance(data, dict):
            return data
        value = dict(data)

        state = value.get("state")
        flat_status = value.pop("status", None)
        flat_confidence = value.pop("confidence", None)
        flat_confirmations = value.pop("confirmations", None)
        if isinstance(state, str):
            state = {"status": state}
        if not isinstance(state, dict):
            state = {}
        else:
            state = dict(state)
        if flat_status is not None:
            state.setdefault("status", flat_status)
        if flat_confidence is not None:
            state.setdefault("confidence", flat_confidence)
        if flat_confirmations is not None:
            state.setdefault("confirmations", flat_confirmations)
        if state:
            value["state"] = state

        provenance = value.get("provenance")
        if not isinstance(provenance, dict):
            provenance = {}
        else:
            provenance = dict(provenance)
        for key in ("created_by", "session", "source", "evidence", "created_at", "updated_at"):
            if key in value:
                provenance.setdefault(key, value.pop(key))
        if provenance:
            value["provenance"] = provenance

        context = value.get("context")
        if not isinstance(context, dict):
            context = {}
        else:
            context = dict(context)
        for key in ("project", "component", "scope"):
            if key in value and key not in context:
                context[key] = value.pop(key)
        if context:
            value["context"] = context

        tags = value.get("tags")
        if isinstance(tags, str):
            value["tags"] = [tags]
        relations = value.get("relations")
        if isinstance(relations, dict):
            value["relations"] = [relations]
        return value

    @field_validator("type", mode="before")
    @classmethod
    def _type(cls, value: Any) -> str:
        return _slug(value, 32) or "note"

    @field_validator("subject", "object", mode="before")
    @classmethod
    def _subject_object(cls, value: Any) -> str:
        return _clip(value, 200)

    @field_validator("relation", mode="before")
    @classmethod
    def _relation(cls, value: Any) -> str:
        return _slug(value, 40)

    @field_validator("body", mode="before")
    @classmethod
    def _body(cls, value: Any) -> str:
        return _clip(value, 2400)

    @field_validator("context", mode="before")
    @classmethod
    def _context(cls, value: Any) -> Dict[str, str]:
        if not isinstance(value, dict):
            return {}
        cleaned: Dict[str, str] = {}
        for key, item in value.items():
            name = _slug(key, 40)
            if name and item not in (None, ""):
                cleaned[name] = _clip(item, 160)
        return cleaned

    @field_validator("tags", mode="before")
    @classmethod
    def _tags(cls, value: Any) -> List[str]:
        if value is None or value == "":
            return []
        items = sorted(value, key=lambda item: str(item)) if isinstance(value, set) else (
            value if isinstance(value, (list, tuple)) else [value]
        )
        cleaned = [(_clip(x, 48)) for x in items if _clip(x, 48)]
        return list(dict.fromkeys(cleaned))[:MAX_TAGS]

    @field_validator("relations", mode="before")
    @classmethod
    def _relations(cls, value: Any) -> List[Any]:
        if value is None or value == "":
            return []
        items = sorted(value, key=lambda item: repr(item)) if isinstance(value, set) else (
            value if isinstance(value, (list, tuple)) else [value]
        )
        return list(items)[:MAX_RELATIONS]

    @field_validator("superseded_by", "revision_of", mode="before")
    @classmethod
    def _reference(cls, value: Any) -> str:
        return _clip(value, 120)

    @model_validator(mode="after")
    def _finish(self) -> "KnowledgeRecord":
        if not self.id:
            self.id = _make_id(self)
        else:
            self.id = _clean_id(self.id)
            if not self.id:
                self.id = _make_id(self)
        if not (self.subject or self.body):
            raise ValueError(prompts.KNOWLEDGE_RECORD_CONTENT_REQUIRED)
        if self.subject and self.relation and not self.object:
            raise ValueError(prompts.KNOWLEDGE_RELATION_OBJECT_REQUIRED)
        # Deduplicate edges by (predicate, target). Keep the first note.
        seen: set = set()
        edges: List[Relation] = []
        for edge in self.relations:
            key = (edge.predicate, edge.target)
            if key in seen:
                continue
            seen.add(key)
            edges.append(edge)
        self.relations = edges[:MAX_RELATIONS]
        return self

    @property
    def statement(self) -> str:
        parts = [part for part in (self.subject, self.relation, self.object) if part]
        return " ".join(parts) if parts else (self.body or self.id)

class StoreData(BaseModel):
    schema_version: int = 1
    records: List[KnowledgeRecord] = Field(default_factory=list)
    history: List[Dict[str, Any]] = Field(default_factory=list)
    updated_at: str = Field(default_factory=lambda: utc_now_iso("microseconds"))

    @field_validator("schema_version", mode="before")
    @classmethod
    def _store_schema_version(cls, value: Any) -> int:
        if isinstance(value, bool):
            raise ValueError(errors.ERROR_MESSAGES['knowledge.unsupported_knowledge_store_schema_version'])
        try:
            version = int(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(errors.ERROR_MESSAGES['knowledge.unsupported_knowledge_store_schema_version']) from exc
        if isinstance(value, float) and not value.is_integer():
            raise ValueError(errors.ERROR_MESSAGES['knowledge.unsupported_knowledge_store_schema_version'])
        if version != 1:
            raise ValueError(errors.ERROR_MESSAGES['knowledge.unsupported_knowledge_store_schema_version_value'] % value)
        return version

def _clean_id(value: Any) -> str:
    text = re.sub(r"[^A-Za-z0-9_.:-]+", "_", str(value or "").strip()).strip("_")
    return text[:120] or ""

def _make_id(record: KnowledgeRecord) -> str:
    material = "|".join((
        record.type, record.subject, record.relation, record.object,
        record.context.get("project", ""), record.context.get("component", ""),
    ))
    # A triple identifies the fact: a later upsert that only refines the body has
    # to merge into it, not create a twin. A body-only note has no triple, so its
    # body is the identity.
    if not (record.subject or record.relation or record.object):
        material += "|" + record.body
    return "k_" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:12]

# --------------------------------------------------------------------------- knowledge_search (inlined)
# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.










import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import prompts
from .config import (
    KNOWLEDGE_CHAR_NGRAM_SIZE, KNOWLEDGE_TOKEN_MATCH_LIMIT,
    KNOWLEDGE_BM25_K1 as _BM25_K1, KNOWLEDGE_BM25_B as _BM25_B,
    KNOWLEDGE_PREDICATE_WEIGHTS as PREDICATE_WEIGHT,
    KNOWLEDGE_STATUS_BOOSTS as STATUS_BOOST,
    KNOWLEDGE_FIELD_WEIGHTS as _FIELD_WEIGHTS,
    KNOWLEDGE_GRAPH_DEPTH as GRAPH_DEPTH,
    KNOWLEDGE_SEARCH_LIMIT as SEARCH_LIMIT,
    KNOWLEDGE_BUDGET_CHARS as BUDGET_CHARS,
    KNOWLEDGE_RECORD_LINE_CHARS as RECORD_LINE_CHARS,
)


SHARED_KNOWLEDGE_HEADER = prompts.SHARED_KNOWLEDGE_HEADER
DEFAULT_STATUSES = ("active", "disputed")


@dataclass
class Hit:
    """A ranked record plus the evidence for its rank (which fields matched)."""

    record: KnowledgeRecord
    score: float = 0.0
    reasons: List[str] = field(default_factory=list)


@dataclass
class _SearchIndex:
    """Small in-memory index built once for a search request."""

    tokens: Dict[str, Dict[str, List[str]]]
    counts: Dict[str, Dict[str, Counter]]
    lengths: Dict[str, Dict[str, int]]
    field_df: Dict[str, Counter]
    global_df: Counter
    average_lengths: Dict[str, float]
    vocabulary: set
    gram_index: Dict[str, set]
    document_count: int


def _field_text(record: KnowledgeRecord) -> Dict[str, str]:
    return {
        "id": record.id,
        "subject": record.subject,
        "object": record.object,
        "relation": record.relation,
        "tags": " ".join(record.tags),
        "type": record.type,
        "body": record.body,
        "context": " ".join(f"{k} {v}" for k, v in record.context.items()),
        "evidence": record.provenance.evidence,
        "source": record.provenance.source,
    }


def _char_ngrams(token: str, size: int = KNOWLEDGE_CHAR_NGRAM_SIZE) -> set:
    if len(token) < size:
        return {token} if token else set()
    return {token[i:i + size] for i in range(len(token) - size + 1)}


def _build_search_index(records: Sequence[KnowledgeRecord]) -> _SearchIndex:
    fields = [name for name, _ in _FIELD_WEIGHTS]
    token_docs: Dict[str, Dict[str, List[str]]] = {}
    count_docs: Dict[str, Dict[str, Counter]] = {}
    length_docs: Dict[str, Dict[str, int]] = {}
    field_df: Dict[str, Counter] = {name: Counter() for name in fields}
    global_df: Counter = Counter()
    vocabulary: set = set()
    gram_index: Dict[str, set] = {}
    total_lengths: Counter = Counter()

    for record in records:
        record_tokens: Dict[str, List[str]] = {}
        record_counts: Dict[str, Counter] = {}
        record_lengths: Dict[str, int] = {}
        all_record_terms: set = set()
        for name, value in _field_text(record).items():
            terms = _tokens(value)
            counts = Counter(terms)
            record_tokens[name] = terms
            record_counts[name] = counts
            record_lengths[name] = len(terms)
            total_lengths[name] += len(terms)
            if counts:
                field_df[name].update(counts.keys())
                all_record_terms.update(counts.keys())
                vocabulary.update(counts.keys())
        token_docs[record.id] = record_tokens
        count_docs[record.id] = record_counts
        length_docs[record.id] = record_lengths
        global_df.update(all_record_terms)

    for token in vocabulary:
        for gram in _char_ngrams(token):
            gram_index.setdefault(gram, set()).add(token)

    count = len(records)
    averages = {
        name: (total_lengths[name] / float(count)) if count else 1.0
        for name in fields
    }
    return _SearchIndex(
        tokens=token_docs,
        counts=count_docs,
        lengths=length_docs,
        field_df=field_df,
        global_df=global_df,
        average_lengths=averages,
        vocabulary=vocabulary,
        gram_index=gram_index,
        document_count=count,
    )


def _idf(document_frequency: int, document_count: int) -> float:
    """Positive BM25 inverse-document-frequency, common words fade naturally."""
    if document_count <= 0:
        return 0.0
    df = max(0, min(document_count, int(document_frequency)))
    return math.log(1.0 + (document_count - df + 0.5) / (df + 0.5))


def _token_similarity(left: str, right: str) -> float:
    """Conservative word-form matching without language-specific stop/suffix lists."""
    if left == right:
        return 1.0
    if min(len(left), len(right)) < 4:
        return 0.0

    # Inflections and many English plurals retain a stable word beginning.
    shorter = left if len(left) <= len(right) else right
    longer = right if shorter is left else left
    if longer.startswith(shorter):
        return 0.86

    left_grams = _char_ngrams(left)
    right_grams = _char_ngrams(right)
    overlap = len(left_grams & right_grams)
    dice = (2.0 * overlap) / float(len(left_grams) + len(right_grams))

    prefix = 0
    for a, b in zip(left, right):
        if a != b:
            break
        prefix += 1
    # Require both a meaningful shared beginning and substantial character
    # overlap. This catches endings such as память/памяти but avoids loose matches.
    if prefix >= 3 and dice >= 0.55:
        return min(0.84, max(0.60, dice))
    if len(left) >= 6 and len(right) >= 6 and dice >= 0.72:
        return min(0.78, dice)
    return 0.0


def _best_token_matches(
    query_token: str,
    index: _SearchIndex,
    limit: int = KNOWLEDGE_TOKEN_MATCH_LIMIT,
) -> List[Tuple[str, float]]:
    """Return exact and nearby word forms, with exact matches ranked first."""
    if len(query_token) < 4 or not index.vocabulary:
        return [(query_token, 1.0)] if query_token in index.vocabulary else []

    candidates: set = set()
    for gram in _char_ngrams(query_token):
        candidates.update(index.gram_index.get(gram, ()))
    if query_token in index.vocabulary:
        candidates.add(query_token)
    if not candidates:
        return []

    matches: List[Tuple[str, float, float]] = []
    for candidate in candidates:
        quality = _token_similarity(query_token, candidate)
        if quality < 0.55:
            continue
        information = _idf(index.global_df.get(candidate, 0), index.document_count)
        matches.append((candidate, quality, information))

    # Keep several close forms: an exact form in one record must not prevent
    # matching inflected forms used by other records.
    matches.sort(key=lambda item: (-item[1], -item[2], item[0]))
    return [(token, quality) for token, quality, _ in matches[:max(1, limit)]]


def _resolve_query_tokens(
    query_tokens: Sequence[str], index: _SearchIndex,
) -> Dict[str, List[Tuple[str, float]]]:
    return {token: _best_token_matches(token, index) for token in dict.fromkeys(query_tokens)}


def _lexical_score(
    record: KnowledgeRecord,
    query_tokens: Sequence[str],
    query_norm: str,
    *,
    index: _SearchIndex,
    resolved_tokens: Dict[str, List[Tuple[str, float]]],
    project: str = "",
    component: str = "",
    prefer_project: str = "",
) -> Tuple[float, List[str], bool]:
    """Field-weighted BM25 with corpus IDF and cautious word-form matching.

    No words are removed. A term repeated in nearly every record contributes
    little through IDF, while distinctive terms have a stronger influence.
    """
    score = 0.0
    reasons: List[str] = []
    matched_importance = 0.0
    total_importance = 0.0
    lexical_match = False
    field_counts = index.counts.get(record.id, {})
    field_lengths = index.lengths.get(record.id, {})
    field_tokens = index.tokens.get(record.id, {})

    for token in dict.fromkeys(query_tokens):
        variants = resolved_tokens.get(token, [])
        variant_importance = max(
            (_idf(index.global_df.get(term, 0), index.document_count) * quality
             for term, quality in variants),
            default=0.0,
        )
        if variants:
            total_importance += max(variant_importance, 0.05)

        token_was_found = False
        for field_name, field_weight in _FIELD_WEIGHTS:
            best_contribution = 0.0
            best_variant = ""
            best_quality = 0.0
            for matched_token, quality in variants:
                tf = field_counts.get(field_name, Counter()).get(matched_token, 0)
                if not tf:
                    continue
                df = index.field_df[field_name].get(matched_token, 0)
                term_idf = _idf(df, index.document_count)
                doc_len = field_lengths.get(field_name, 0)
                avg_len = max(index.average_lengths.get(field_name, 1.0), 1.0)
                denominator = tf + _BM25_K1 * (1.0 - _BM25_B + _BM25_B * doc_len / avg_len)
                bm25 = (tf * (_BM25_K1 + 1.0)) / max(denominator, 1e-9)
                contribution = field_weight * term_idf * bm25 * quality
                if contribution > best_contribution:
                    best_contribution = contribution
                    best_variant = matched_token
                    best_quality = quality
            if best_variant:
                score += best_contribution
                reasons.append(("%s:%s" if best_quality == 1.0 else "%s~%s") % (field_name, token))
                token_was_found = True
                lexical_match = True

        if token_was_found:
            matched_importance += max(variant_importance, 0.05)

    if total_importance:
        score += 1.5 * (matched_importance / total_importance)

    # Adjacent query terms preserve short relationships such as "not enabled"
    # / "не использует". Negation is kept as ordinary searchable text, not a
    # manually maintained special case.
    phrase_fields = {"subject", "object", "relation", "tags", "body", "context"}
    for left_query, right_query in zip(query_tokens, query_tokens[1:]):
        left_variants = {term for term, _ in resolved_tokens.get(left_query, [])}
        right_variants = {term for term, _ in resolved_tokens.get(right_query, [])}
        if not left_variants or not right_variants:
            continue
        pair_found = False
        for name, tokens in field_tokens.items():
            if name not in phrase_fields:
                continue
            if any(tokens[i] in left_variants and tokens[i + 1] in right_variants
                   for i in range(len(tokens) - 1)):
                pair_found = True
                break
        if pair_found:
            left_idf = max(
                (_idf(index.global_df.get(term, 0), index.document_count) * quality
                 for term, quality in resolved_tokens.get(left_query, [])),
                default=0.05,
            )
            right_idf = max(
                (_idf(index.global_df.get(term, 0), index.document_count) * quality
                 for term, quality in resolved_tokens.get(right_query, [])),
                default=0.05,
            )
            score += min(1.2, 0.45 * math.sqrt(max(left_idf, 0.05) * max(right_idf, 0.05)))
            reasons.append("adjacent:%s %s" % (left_query, right_query))
            lexical_match = True

    if query_norm:
        normalized_record_text = _norm(record.statement + " " + record.body)
        if query_norm in normalized_record_text:
            score += 2.0
            reasons.append("phrase")
            lexical_match = True

    score += 2.0 * record.state.confidence
    score += STATUS_BOOST.get(record.state.status, 0.0)
    if record.state.stale:
        score -= 3.0
    score += max(0.0, 1.5 - _age_days(record.provenance.updated_at) / 120.0)

    rec_project = _norm(record.context.get("project"))
    rec_component = _norm(record.context.get("component"))
    if project:
        if rec_project == _norm(project):
            score += 4.0
            reasons.append("project")
        elif rec_project:
            score -= 1.0
    if component:
        if rec_component == _norm(component):
            score += 3.0
            reasons.append("component")
        elif rec_component:
            score -= 0.5
    if prefer_project and rec_project == _norm(prefer_project):
        score += 3.0
        reasons.append("home-project")
    return score, reasons, lexical_match


def _passes_filters(
    record: KnowledgeRecord, *, project: str, component: str,
    types: Optional[Sequence[str]], statuses: Sequence[str], tags: Sequence[str],
) -> bool:
    if record.state.status not in statuses:
        return False
    if types and record.type not in {_slug(t, 32) for t in types}:
        return False
    if project and _norm(record.context.get("project")) not in ("", _norm(project)):
        return False
    if component and _norm(record.context.get("component")) not in ("", _norm(component)):
        return False
    if tags:
        have = {_norm(t) for t in record.tags}
        if not any(_norm(t) in have for t in tags):
            return False
    return True


def search_records(
    all_records: Sequence[Any],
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
    """Search with field-weighted BM25. No stopword lists or language tables.

    Corpus IDF automatically downweights ubiquitous terms. Similar surface forms
    can match through conservative character overlap, while exact field matches
    remain strongest. Relation expansion is kept as a separate second stage.
    """
    records_list = list(all_records)
    wanted_statuses = tuple(statuses) if statuses else DEFAULT_STATUSES
    records = {r.id: r for r in records_list}
    candidates = [
        r for r in records_list
        if _passes_filters(
            r, project=project, component=component,
            types=types, statuses=wanted_statuses, tags=tags or (),
        )
    ]
    query_tokens = _content_tokens(query)
    query_norm = " ".join(_tokens(query))
    search_index = _build_search_index(candidates)
    resolved_tokens = _resolve_query_tokens(query_tokens, search_index)

    # One reverse index per search keeps incoming graph expansion linear in edges.
    incoming: Dict[str, List[Tuple[str, KnowledgeRecord]]] = {}
    for other in records_list:
        for edge in other.relations:
            if edge.target in records:
                incoming.setdefault(edge.target, []).append((edge.predicate, other))

    def neighbors(record: KnowledgeRecord):
        for edge in record.relations:
            other_record = records.get(edge.target)
            if other_record is not None:
                yield edge.predicate, "out", other_record
        for predicate, other_record in incoming.get(record.id, []):
            yield predicate, "in", other_record

    hits: Dict[str, Hit] = {}
    for record in candidates:
        if query_tokens or query_norm:
            score, reasons, lexical_match = _lexical_score(
                record,
                query_tokens,
                query_norm,
                index=search_index,
                resolved_tokens=resolved_tokens,
                project=project,
                component=component,
                prefer_project=prefer_project,
            )
            # Context bonuses alone must not make an unrelated record a text hit.
            if query_tokens and not lexical_match:
                continue
        else:
            score = 2.0 * record.state.confidence + STATUS_BOOST.get(record.state.status, 0.0)
            score += max(0.0, 1.5 - _age_days(record.provenance.updated_at) / 120.0)
            reasons = ["recent"]
            if _norm(record.context.get("project")) == _norm(prefer_project) and prefer_project:
                score += 3.0
                reasons.append("home-project")
        hits[record.id] = Hit(record=record, score=score, reasons=list(dict.fromkeys(reasons)))

    if expand and hits and GRAPH_DEPTH:
        seeds = sorted(hits.values(), key=lambda h: (-h.score, h.record.id))[: max(limit * 2, 12)]
        for seed in seeds:
            best: Dict[str, float] = {seed.record.id: seed.score}
            frontier: List[Tuple[KnowledgeRecord, int]] = [(seed.record, 1)]
            while frontier:
                current, depth = frontier.pop(0)
                if depth > GRAPH_DEPTH:
                    continue
                for predicate, direction, other in neighbors(current):
                    if not _passes_filters(
                        other, project=project, component=component,
                        types=types, statuses=wanted_statuses, tags=tags or (),
                    ):
                        continue
                    decay = 0.35 if depth == 1 else 0.15
                    weight = PREDICATE_WEIGHT.get(predicate, 0.5)
                    proposed = seed.score * decay * weight
                    if proposed <= best.get(other.id, 0.0) + 1e-9:
                        continue
                    best[other.id] = proposed
                    existing = hits.get(other.id)
                    reason = "via %s %s %s" % (direction, predicate, seed.record.id)
                    if existing is None:
                        hits[other.id] = Hit(record=other, score=proposed, reasons=[reason])
                    else:
                        existing.score += proposed * 0.5
                        existing.reasons.append(reason)
                    frontier.append((other, depth + 1))

    ranked = sorted(
        hits.values(),
        key=lambda h: (-h.score, _age_days(h.record.provenance.updated_at), h.record.id),
    )[: max(1, limit)]
    for hit in ranked:
        hit.reasons = list(dict.fromkeys(hit.reasons))
    return ranked


def render_hits( hits: Sequence[Hit], *, budget: int = BUDGET_CHARS) -> Dict[str, Any]:
    """Render ranked hits into one bounded prompt block.

    Returns the text, the ids actually shown (for credit/telemetry) and how many
    were omitted by the budget. The caller can inject the result without
    re-deriving any cost bound.
    """
    header = SHARED_KNOWLEDGE_HEADER
    budget = max(len(header) + 2, int(budget))
    lines: List[str] = []
    applied: List[str] = []
    used = len(header)
    for hit in hits:
        record = hit.record
        # `!` = disputed OR stale: matches SHARED_KNOWLEDGE_HEADER so the model
        # does not treat a stale dependency as a quiet dash.
        marker = "!" if (record.state.status == "disputed" or record.state.stale) else "-"
        meta = "[%s] conf=%.2f %s" % (record.type, record.state.confidence, record.state.status)
        if record.state.stale:
            meta += " STALE"
        line = "%s %s | %s" % (marker, record.statement, meta)
        where = " ".join(
            "%s=%s" % (key, value) for key, value in sorted(record.context.items()) if value
        )
        if where:
            line += " | " + where
        if record.provenance.source:
            line += " | src=" + record.provenance.source
        line += " | id=" + record.id
        via = next((reason[4:] for reason in hit.reasons if reason.startswith("via ")), "")
        if via:
            line += " | via=" + via
        # Never truncate id=: confirm/link/revise/retract need the full handle.
        # Trim the statement/meta head instead, the way tool-result caps keep a
        # usable tail under JINX_HISTORY_RESULT_CHARS.
        if len(line) > RECORD_LINE_CHARS:
            id_suffix = " | id=" + record.id
            via_suffix = (" | via=" + via) if via else ""
            tail = id_suffix + via_suffix
            head_budget = max(48, RECORD_LINE_CHARS - len(tail) - 1)
            head = line[: max(0, len(line) - len(tail))]
            if len(head) > head_budget:
                head = head[:head_budget].rstrip() + "…"
            line = head + tail
        projected = used + 1 + len(line)
        if projected > budget:
            continue
        lines.append(line)
        applied.append(record.id)
        used = projected
    if not lines:
        return {"text": "", "applied": [], "omitted": len(hits)}
    return {
        "text": header + "\n" + "\n".join(lines),
        "applied": applied,
        "omitted": max(0, len(hits) - len(applied)),
    }


SHARED_KNOWLEDGE_HEADER = prompts.SHARED_KNOWLEDGE_HEADER
logger = logging.getLogger("jinx.knowledge")

# The store deliberately lives outside ``.agent/ipc/sessions/<sid>/``: it is the
# one memory a project shares across sessions, not a per-run file. Engine settings
# are code-owned in ``config.py``, aliases above preserve this module's public API.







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
