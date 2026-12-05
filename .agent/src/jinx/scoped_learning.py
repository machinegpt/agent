import hashlib
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml

from .yamlutil import load_yaml_document

from jinx.state import AGENT_DIR, atomic_write_yaml
from jinx import learning, prompts, selfpatch

logger = logging.getLogger("jinx.scoped_learning")

ROOT: Path = Path(os.environ.get("JINX_SCOPED_LESSONS_DIR", str(AGENT_DIR / "lessons")))
SESSION_CAP: int = int(os.environ.get("JINX_SCOPED_SESSION_CAP", "60"))
PROJECT_CAP: int = int(os.environ.get("JINX_SCOPED_PROJECT_CAP", "80"))
CORE_CAP: int = int(os.environ.get("JINX_SCOPED_CORE_CAP", "80"))
INDEX_SHARDS: int = max(1, int(os.environ.get("JINX_SCOPED_INDEX_SHARDS", "256")))
INDEX_ENTRY_CAP: int = max(1, int(os.environ.get("JINX_SCOPED_INDEX_ENTRY_CAP", "128")))
PROJECT_AFTER: int = max(1, int(os.environ.get("JINX_SCOPED_PROJECT_AFTER", "3")))
CORE_AFTER: int = max(PROJECT_AFTER, int(os.environ.get("JINX_SCOPED_CORE_AFTER", "10")))
INJECT_LIMIT: int = max(1, int(os.environ.get("JINX_SCOPED_INJECT_LIMIT", str(learning.LESSONS_INJECT_LIMIT))))
BUDGET_CHARS: int = max(1, int(os.environ.get("JINX_SCOPED_BUDGET_CHARS", str(learning.LESSONS_BUDGET_CHARS))))
SCOPE_PRIORITY: Dict[str, float] = {"core": 1.0, "project": 2.0, "session": 3.0}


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


def _lock(path: Path) -> Any:
    return selfpatch.file_lock(path.with_name(path.name + ".lock"), 5.0)


def _read(path: Path) -> List[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            # Existing lesson files may contain flow collections from older versions;
            # reads remain compatible while all new writes use block-style YAML.
            data = load_yaml_document(f, allow_flow=True)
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
        with open(path, "r", encoding="utf-8") as f:
            data = load_yaml_document(f, allow_flow=True)
    except FileNotFoundError:
        return {}
    except (OSError, yaml.YAMLError, ValueError, UnicodeError) as exc:
        raise ScopedLearningError(prompts.SCOPED_LESSON_INDEX_READ_FAILED.format(path=path, error=exc)) from exc
    entries = data.get("entries") if isinstance(data, dict) else None
    if not isinstance(entries, dict):
        raise ScopedLearningError(prompts.SCOPED_LESSON_INDEX_SCHEMA_INVALID.format(path=path))
    return entries


def _write(path: Path, rows: List[Dict[str, Any]]) -> None:
    atomic_write_yaml(path, {"schema": 1, "lessons": rows})


def _write_index(path: Path, entries: Dict[str, Any]) -> None:
    ranked = sorted(entries.items(), key=lambda kv: (-len(kv[1].get("sessions", [])), kv[0]))[:INDEX_ENTRY_CAP]
    atomic_write_yaml(path, {"schema": 1, "entries": dict(ranked)})


def _key(text: str) -> str:
    lowered = str(text).lower()
    stripped = "".join(ch for ch in lowered if ch.isalnum() or ch.isspace())
    return " ".join(stripped.split())


def _kind(raw: Any) -> str:
    value = str(raw.get("kind") or "rule").strip().lower() if isinstance(raw, dict) else "rule"
    if value in learning.VALID_KINDS:
        return value
    if any(token in value for token in ("anti", "avoid", "never", "don't")):
        return "antipattern"
    if any(token in value for token in ("skill", "how", "technique")):
        return "skill"
    return "rule"


def _score(entry: Dict[str, Any]) -> float:
    try:
        confirmed = int(entry.get("confirmed", 0) or 0)
        failed = int(entry.get("failed", 0) or 0)
        uses = int(entry.get("uses", 0) or 0)
    except (TypeError, ValueError):
        return 0.0
    return confirmed - failed + min(uses, 3) * 0.25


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
                entry[field] = int(raw.get(field, entry[field]) or 0)
            except (TypeError, ValueError):
                pass
    return entry


def _merge(existing: Iterable[Dict[str, Any]], incoming: Iterable[Dict[str, Any]], cap: int) -> List[Dict[str, Any]]:
    index: Dict[str, Dict[str, Any]] = {}
    out: List[Dict[str, Any]] = []
    for raw in list(existing) + list(incoming):
        if not isinstance(raw, dict):
            continue
        key = _key(str(raw.get("text") or ""))
        if not key:
            continue
        current = index.get(key)
        if current is None:
            current = dict(raw)
            current["text"] = learning.normalize_lesson_text(raw.get("text")) or str(raw.get("text"))
            current["scope"] = str(raw.get("scope") or "session")
            index[key] = current
            out.append(current)
            continue
        current["seen"] = int(current.get("seen", 1) or 1) + 1
        for field in ("uses", "confirmed", "failed"):
            try:
                current[field] = max(int(current.get(field, 0) or 0), int(raw.get(field, 0) or 0))
            except (TypeError, ValueError):
                pass
        if SCOPE_PRIORITY.get(str(raw.get("scope") or ""), 0) > SCOPE_PRIORITY.get(str(current.get("scope") or ""), 0):
            current["scope"] = raw["scope"]
        if not current.get("evidence") and raw.get("evidence"):
            current["evidence"] = raw["evidence"]
    if cap and len(out) > cap:
        ranked = sorted(range(len(out)), key=lambda i: (-_score(out[i]), i))
        keep = set(ranked[:cap])
        out = [entry for i, entry in enumerate(out) if i in keep]
    return out


def _tokens(text: str) -> set:
    return set(re.findall(r"[a-z0-9]{3,}", str(text).lower()))


def _relevance(entry: Dict[str, Any], task_tokens: set) -> float:
    overlap = len(_tokens(str(entry.get("text") or "")) & task_tokens)
    return _score(entry) + SCOPE_PRIORITY.get(str(entry.get("scope") or "core"), 0.0) + min(overlap, 4) * 1.25


def migrate_legacy(legacy_path: Optional[Path] = None) -> Dict[str, int]:
    path = legacy_path or learning.LESSONS_PATH
    rows = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = load_yaml_document(f, allow_flow=True)
        raw = data.get("lessons") if isinstance(data, dict) else data if isinstance(data, list) else []
        rows = [x for x in raw if isinstance(x, dict)] if isinstance(raw, list) else []
    except FileNotFoundError:
        rows = []
    except (OSError, UnicodeError, yaml.YAMLError, ValueError) as exc:
        logger.error("Scoped-learning migration skipped; legacy lessons could not be read safely: %s", exc)
        return {"migrated": 0, "project": 0, "core": 0, "skipped": 1}
    migrated = 0
    project_rows: List[Dict[str, Any]] = []
    core_rows: List[Dict[str, Any]] = []
    for raw in rows:
        entry = _entry(raw, "project")
        if not entry:
            continue
        migrated += 1
        target = core_rows if str(raw.get("state") or "").lower() == "core" else project_rows
        target.append(entry)
    try:
        if project_rows:
            with _lock(_project_path()) as held:
                if held:
                    _write(_project_path(), _merge(_read(_project_path()), project_rows, PROJECT_CAP))
        if core_rows:
            with _lock(_core_path()) as held:
                if held:
                    _write(_core_path(), _merge(_read(_core_path()), core_rows, CORE_CAP))
    except (ScopedLearningError, OSError) as exc:
        # A pre-existing unreadable destination is not an empty store. Skip the
        # migration rather than replacing that file or aborting the current run.
        logger.error("Scoped-learning migration skipped to preserve existing data: %s", exc)
        return {"migrated": 0, "project": 0, "core": 0, "skipped": 1}
    return {"migrated": migrated, "project": len(project_rows), "core": len(core_rows), "skipped": 0}


def render(legacy_lessons: Optional[List[Dict[str, Any]]], sid: Optional[str], task: str = "") -> Dict[str, Any]:
    combined: List[Dict[str, Any]] = []
    sources = ((legacy_lessons or [], "core"),)
    for path, scope in ((_core_path(), "core"), (_project_path(), "project")):
        try:
            sources += ((_read(path), scope),)
        except ScopedLearningError as exc:
            logger.error("Omitting unavailable scoped-learning source: %s", exc)
    if sid:
        try:
            sources += ((_read(_session_path(sid)), "session"),)
        except ScopedLearningError as exc:
            logger.error("Omitting unavailable session lessons: %s", exc)
    for source, scope in sources:
        for raw in source:
            entry = _entry(raw, scope)
            if entry:
                combined.append(entry)
    deduped: Dict[str, Dict[str, Any]] = {}
    for entry in combined:
        key = _key(entry["text"])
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
        if _score(entry) < 0 or len(lines) >= INJECT_LIMIT:
            continue
        marker = {"rule": "-", "skill": "*", "antipattern": "!"}.get(str(entry.get("kind") or "rule"), "-")
        line = "%s %s" % (marker, entry["text"])
        projected = len(learning.LEARNED_RULES_HEADER) + 1 + body_len + len(line) + len(lines)
        if projected > BUDGET_CHARS:
            continue
        lines.append(line)
        applied.append(_key(entry["text"]))
        body_len += len(line)
    if not lines:
        return {"text": "", "applied": [], "omitted": len(deduped)}
    return {
        "text": "%s\n%s" % (learning.LEARNED_RULES_HEADER, "\n".join(lines)),
        "applied": applied,
        "omitted": max(0, len(deduped) - len(lines)),
    }


def _promote(path: Path, entries: Dict[str, Any]) -> bool:
    changed = False
    for key, record in list(entries.items()):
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
            try:
                with _lock(project) as held:
                    if held:
                        _write(project, _merge(_read(project), [candidate], PROJECT_CAP))
                        record["projected"] = True
                        changed = True
            except Exception as exc:
                logger.warning("Could not promote lesson %s to project scope: %s", key, exc)
        if distinct >= CORE_AFTER and not record.get("cored"):
            core = dict(candidate)
            core["scope"] = "core"
            core_path = _core_path()
            try:
                with _lock(core_path) as held:
                    if held:
                        _write(core_path, _merge(_read(core_path), [core], CORE_CAP))
                        record["cored"] = True
                        changed = True
            except Exception as exc:
                logger.warning("Could not promote lesson %s to core scope: %s", key, exc)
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
            key = _key(entry["text"])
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
                _promote(path, entries_doc)
                _write_index(path, entries_doc)
        return True
    except (ScopedLearningError, OSError) as exc:
        logger.error("Scoped-learning update skipped to preserve existing data: %s", exc)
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
                    if _key(str(entry.get("text") or "")) not in keys:
                        continue
                    entry["uses"] = int(entry.get("uses", 0) or 0) + 1
                    if passed:
                        entry["confirmed"] = int(entry.get("confirmed", 0) or 0) + 1
                    else:
                        entry["failed"] = int(entry.get("failed", 0) or 0) + 1
                    changed = True
                if changed:
                    _write(path, rows)
    except (ScopedLearningError, OSError) as exc:
        logger.error("Scoped-learning outcome update skipped to preserve existing data: %s", exc)
        return False
    learning.update_ledger(lambda lessons: learning.record_outcome(lessons, list(keys), bool(passed)))
    return True
