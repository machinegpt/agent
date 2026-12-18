# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX End User License Agreement (EULA): the LICENSE.md file
# at the root of the JINX repository (https://github.com/machinegpt/agent), and in the `.agent` folder of
# a project where JINX is installed. It is free for personal, educational and non-commercial use,
# including non-commercial research; commercial use needs a commercial license (section 2 of the EULA).
# ================================================================================
import hashlib
import logging
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml

from .yamlutil import load_yaml_document
from .fileops import read_bytes
from .pathutil import is_link_or_reparse_point

from jinx.state import atomic_write_yaml
from jinx import learning, prompts
from jinx.locking import process_lock
from .config import (
    MAX_YAML_DOCUMENT_BYTES,
    SCOPED_LESSONS_DIR as ROOT, SCOPED_SESSION_CAP as SESSION_CAP,
    SCOPED_PROJECT_CAP as PROJECT_CAP, SCOPED_CORE_CAP as CORE_CAP,
    SCOPED_INDEX_SHARDS as INDEX_SHARDS, SCOPED_INDEX_ENTRY_CAP as INDEX_ENTRY_CAP,
    SCOPED_PROJECT_AFTER as PROJECT_AFTER, SCOPED_CORE_AFTER as CORE_AFTER,
    SCOPED_INJECT_LIMIT as INJECT_LIMIT, SCOPED_BUDGET_CHARS as BUDGET_CHARS,
    SCOPED_LESSON_PRIORITY as SCOPE_PRIORITY,
)

logger = logging.getLogger("jinx.scoped_learning")



class ScopedLearningError(RuntimeError):
    """Existing scoped-learning data could not be read safely; writes must not replace it."""


def _session_name(sid: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(sid))[:80]
    if not safe or safe != str(sid):
        safe = "%s-%s" % (safe or "sid", hashlib.sha256(str(sid).encode("utf-8")).hexdigest()[:8])
    return safe


def _session_path(sid: str) -> Path:
    return ROOT / "sessions" / (_session_name(sid) + ".yaml")


def _project_path() -> Path:
    return ROOT / "project.yaml"


def _core_path() -> Path:
    return ROOT / "core.yaml"


def _index_path(key: str) -> Path:
    bucket = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % INDEX_SHARDS
    return ROOT / "index" / ("%03x.yaml" % bucket)


@contextmanager
def _lock(path: Path) -> Any:
    """Acquire the store lock only when neither its directory nor lock is redirected."""
    if is_link_or_reparse_point(path.parent):
        yield False
        return
    lock_path = path.with_name(path.name + ".lock")
    if is_link_or_reparse_point(lock_path):
        yield False
        return
    with process_lock(lock_path, 5.0) as held:
        yield held


def _read(path: Path) -> List[Dict[str, Any]]:
    try:
        if is_link_or_reparse_point(path):
            raise ValueError(prompts.ERROR_MESSAGES['scoped_learning.scoped_lesson_path_is_a_symlink_or_reparse_point'])
        if path.exists() and not path.is_file():
            raise ValueError(prompts.ERROR_MESSAGES['scoped_learning.scoped_lesson_path_is_not_a_regular_file'])
        # Existing lesson files may contain flow collections from older versions;
        # reads remain compatible while retaining strict duplicate-key and size checks.
        raw_bytes = read_bytes(path, MAX_YAML_DOCUMENT_BYTES)
        data = load_yaml_document(raw_bytes, allow_flow=True, max_bytes=MAX_YAML_DOCUMENT_BYTES)
    except FileNotFoundError:
        return []
    except (OSError, yaml.YAMLError, ValueError, UnicodeError) as exc:
        raise ScopedLearningError(prompts.SCOPED_LESSON_READ_FAILED.format(path=path, error=exc)) from exc
    raw = data.get("lessons") if isinstance(data, dict) else data if isinstance(data, list) else None
    if not isinstance(raw, list) or any(not isinstance(item, dict) for item in raw):
        raise ScopedLearningError(prompts.SCOPED_LESSON_SCHEMA_INVALID.format(path=path))
    return raw


def _read_index(path: Path) -> Dict[str, Any]:
    try:
        if is_link_or_reparse_point(path):
            raise ValueError(prompts.ERROR_MESSAGES['scoped_learning.scoped_lesson_index_is_a_symlink_or_reparse_point'])
        if path.exists() and not path.is_file():
            raise ValueError(prompts.ERROR_MESSAGES['scoped_learning.scoped_lesson_index_is_not_a_regular_file'])
        raw = read_bytes(path, MAX_YAML_DOCUMENT_BYTES)
        data = load_yaml_document(raw, allow_flow=True, max_bytes=MAX_YAML_DOCUMENT_BYTES)
    except FileNotFoundError:
        return {}
    except (OSError, yaml.YAMLError, ValueError, UnicodeError) as exc:
        raise ScopedLearningError(prompts.SCOPED_LESSON_INDEX_READ_FAILED.format(path=path, error=exc)) from exc
    entries = data.get("entries") if isinstance(data, dict) else None
    if not isinstance(entries, dict):
        raise ScopedLearningError(prompts.SCOPED_LESSON_INDEX_SCHEMA_INVALID.format(path=path))
    if len(entries) > INDEX_ENTRY_CAP:
        raise ScopedLearningError(prompts.SCOPED_LESSON_INDEX_SCHEMA_INVALID.format(path=path))
    normalized: Dict[str, Any] = {}
    for key, item in entries.items():
        if not isinstance(key, str) or not key or len(key) > 256 or not isinstance(item, dict):
            raise ScopedLearningError(prompts.SCOPED_LESSON_INDEX_SCHEMA_INVALID.format(path=path))
        sessions = item.get("sessions", [])
        if (not isinstance(sessions, list) or len(sessions) > 64
                or any(not isinstance(sid, str) or not sid or len(sid) > 80 for sid in sessions)):
            raise ScopedLearningError(prompts.SCOPED_LESSON_INDEX_SCHEMA_INVALID.format(path=path))
        normalized[key] = dict(item, sessions=list(dict.fromkeys(sessions)))
    return normalized


def _write(path: Path, rows: List[Dict[str, Any]]) -> None:
    atomic_write_yaml(path, {"schema": 1, "lessons": rows})


def _write_index(path: Path, entries: Dict[str, Any]) -> None:
    ranked = sorted(entries.items(), key=lambda kv: (-len(kv[1].get("sessions", [])), kv[0]))[:INDEX_ENTRY_CAP]
    atomic_write_yaml(path, {"schema": 1, "entries": dict(ranked)})


def _kind(raw: Any) -> str:
    value = str(raw.get("kind") or "rule").strip().lower() if isinstance(raw, dict) else "rule"
    if value in learning.VALID_KINDS:
        return value
    if any(token in value for token in ("anti", "avoid", "never", "don't")):
        return "antipattern"
    if any(token in value for token in ("skill", "how", "technique")):
        return "skill"
    return "rule"


def _entry(raw: Any, scope: str) -> Optional[Dict[str, Any]]:
    value = raw.get("text") if isinstance(raw, dict) else raw
    text = learning.normalize_lesson_text(value)
    if not text:
        return None
    entry: Dict[str, Any] = {
        "kind": _kind(raw), "text": text, "scope": scope,
        "seen": 1, "uses": 0, "confirmed": 0, "failed": 0,
    }
    if isinstance(raw, dict):
        evidence = learning.normalize_lesson_text(raw.get("evidence") or raw.get("why") or raw.get("detail"))
        if evidence:
            entry["evidence"] = evidence
        for field in ("seen", "uses", "confirmed", "failed"):
            try:
                entry[field] = learning.counter_value(raw.get(field, entry[field]), entry[field])
            except (TypeError, ValueError, OverflowError):
                pass
    return entry


def _merge(existing: Iterable[Dict[str, Any]], incoming: Iterable[Dict[str, Any]], cap: int) -> List[Dict[str, Any]]:
    index: Dict[str, Dict[str, Any]] = {}
    out: List[Dict[str, Any]] = []
    for raw in list(existing) + list(incoming):
        if not isinstance(raw, dict):
            continue
        key = learning.lesson_key(str(raw.get("text") or ""))
        if not key:
            continue
        current = index.get(key)
        if current is None:
            current = dict(raw)
            current["text"] = learning.normalize_lesson_text(raw.get("text")) or str(raw.get("text"))
            current["scope"] = str(raw.get("scope") or "session")
            for field in ("seen", "uses", "confirmed", "failed"):
                current[field] = learning.counter_value(current.get(field), 1 if field == "seen" else 0)
            index[key] = current
            out.append(current)
            continue
        current["seen"] = learning.counter_value(current.get("seen", 1), 1) + 1
        for field in ("uses", "confirmed", "failed"):
            try:
                current[field] = max(
                    learning.counter_value(current.get(field, 0)),
                    learning.counter_value(raw.get(field, 0)),
                )
            except (TypeError, ValueError, OverflowError):
                pass
        if SCOPE_PRIORITY.get(str(raw.get("scope") or ""), 0) > SCOPE_PRIORITY.get(str(current.get("scope") or ""), 0):
            current["scope"] = raw["scope"]
        if not current.get("evidence") and raw.get("evidence"):
            current["evidence"] = raw["evidence"]
    if cap and len(out) > cap:
        ranked = sorted(range(len(out)), key=lambda i: (-learning.lesson_score(out[i]), i))
        keep = set(ranked[:cap])
        out = [entry for i, entry in enumerate(out) if i in keep]
    return out


def _tokens(text: str) -> set:
    return set(re.findall(r"[a-z0-9]{3,}", str(text).lower()))


def _relevance(entry: Dict[str, Any], task_tokens: set) -> float:
    overlap = len(_tokens(str(entry.get("text") or "")) & task_tokens)
    return learning.lesson_score(entry) + SCOPE_PRIORITY.get(str(entry.get("scope") or "core"), 0.0) + min(overlap, 4) * 1.25


def render(legacy_lessons: Optional[List[Dict[str, Any]]], sid: Optional[str], task: str = "") -> Dict[str, Any]:
    combined: List[Dict[str, Any]] = []
    sources = ((legacy_lessons or [], "core"),)
    for path, scope in ((_core_path(), "core"), (_project_path(), "project")):
        try:
            sources += ((_read(path), scope),)
        except ScopedLearningError as exc:
            logger.error(prompts.LOG_MESSAGES['scoped_learning.omitting_unavailable_scoped_learning'], exc)
    if sid:
        try:
            sources += ((_read(_session_path(sid)), "session"),)
        except ScopedLearningError as exc:
            logger.error(prompts.LOG_MESSAGES['scoped_learning.omitting_unavailable_session_lessons'], exc)
    for source, scope in sources:
        for raw in source:
            entry = _entry(raw, scope)
            if entry:
                combined.append(entry)
    deduped: Dict[str, Dict[str, Any]] = {}
    for entry in combined:
        key = learning.lesson_key(entry["text"])
        current = deduped.get(key)
        if current is None:
            deduped[key] = entry
        elif SCOPE_PRIORITY.get(entry["scope"], 0) > SCOPE_PRIORITY.get(current["scope"], 0):
            deduped[key] = entry
    task_tokens = _tokens(task)
    ranked = sorted(deduped.values(), key=lambda entry: _relevance(entry, task_tokens), reverse=True)
    lines: List[str] = []
    applied: List[str] = []
    body_len = 0
    for entry in ranked:
        if learning.lesson_score(entry) < 0 or len(lines) >= INJECT_LIMIT:
            continue
        marker = {"rule": "-", "skill": "*", "antipattern": "!"}.get(str(entry.get("kind") or "rule"), "-")
        line = "%s %s" % (marker, entry["text"])
        projected = len(learning.LEARNED_RULES_HEADER) + 1 + body_len + len(line) + len(lines)
        if projected > BUDGET_CHARS:
            continue
        lines.append(line)
        applied.append(learning.lesson_key(entry["text"]))
        body_len += len(line)
    if not lines:
        return {"text": "", "applied": [], "omitted": len(deduped)}
    return {
        "text": "%s\n%s" % (learning.LEARNED_RULES_HEADER, "\n".join(lines)),
        "applied": applied,
        "omitted": max(0, len(deduped) - len(lines)),
    }


def _promote(entries: Dict[str, Any]) -> bool:
    changed = False
    for record in list(entries.values()):
        sessions = record.get("sessions") if isinstance(record.get("sessions"), list) else []
        distinct = len(set(str(s) for s in sessions))
        candidate = {
            "kind": str(record.get("kind") or "rule"),
            "text": str(record.get("text") or ""),
            "evidence": str(record.get("evidence") or ""),
            "scope": "project",
            "seen": distinct, "uses": 0, "confirmed": distinct, "failed": 0,
        }
        if distinct >= PROJECT_AFTER and not record.get("projected"):
            project = _project_path()
            with _lock(project) as held:
                if held:
                    _write(project, _merge(_read(project), [candidate], PROJECT_CAP))
                    # A promotion is durable only after its target has been written.
                    # Do not persist a false-positive index flag when the lock is busy.
                    record["projected"] = True
                    changed = True
        if distinct >= CORE_AFTER and not record.get("cored"):
            core = dict(candidate)
            core["scope"] = "core"
            core_path = _core_path()
            with _lock(core_path) as held:
                if held:
                    _write(core_path, _merge(_read(core_path), [core], CORE_CAP))
                    record["cored"] = True
                    changed = True
    return changed


def add_lessons(incoming: Optional[List[Any]], sid: Optional[str]) -> bool:
    if not incoming or not sid:
        return False
    entries = [entry for entry in (_entry(raw, "session") for raw in incoming) if entry]
    if not entries:
        return True
    try:
        session_path = _session_path(sid)
        with _lock(session_path) as held:
            if held:
                _write(session_path, _merge(_read(session_path), entries, SESSION_CAP))
        for entry in entries:
            key = learning.lesson_key(entry["text"])
            path = _index_path(key)
            with _lock(path) as held:
                if not held:
                    continue
                entries_doc = _read_index(path)
                record = entries_doc.get(key)
                if not isinstance(record, dict):
                    record = {
                        "text": entry["text"], "kind": entry["kind"],
                        "evidence": entry.get("evidence", ""), "sessions": [],
                    }
                    entries_doc[key] = record
                sessions = record.get("sessions") if isinstance(record.get("sessions"), list) else []
                if sid not in sessions:
                    sessions.append(sid)
                record["sessions"] = sessions[-64:]
                _promote(entries_doc)
                _write_index(path, entries_doc)
        return True
    except (ScopedLearningError, OSError) as exc:
        logger.error(prompts.LOG_MESSAGES['scoped_learning.scoped_learning_update_skipped'], exc)
        return False


def record_outcome(applied: Optional[List[str]], passed: bool, sid: Optional[str]) -> bool:
    keys = set(str(key) for key in (applied or []))
    if not keys or not sid:
        return False
    try:
        for path in (_session_path(sid), _project_path(), _core_path()):
            with _lock(path) as held:
                if not held:
                    continue
                rows = _read(path)
                changed = False
                for entry in rows:
                    if learning.lesson_key(str(entry.get("text") or "")) not in keys:
                        continue
                    entry["uses"] = learning.counter_value(entry.get("uses", 0)) + 1
                    if passed:
                        entry["confirmed"] = learning.counter_value(entry.get("confirmed", 0)) + 1
                    else:
                        entry["failed"] = learning.counter_value(entry.get("failed", 0)) + 1
                    changed = True
                if changed:
                    _write(path, rows)
    except (ScopedLearningError, OSError) as exc:
        logger.error(prompts.LOG_MESSAGES['scoped_learning.scoped_learning_outcome_update'], exc)
        return False
    learning.update_ledger(lambda lessons: learning.record_outcome(lessons, list(keys), bool(passed)))
    return True
