# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX End User License Agreement (EULA): the LICENSE.md file
# at the root of the JINX repository (https://github.com/machinegpt/agent), and in the `.agent` folder of
# a project where JINX is installed. It is free for personal, educational and non-commercial use,
# including non-commercial research; commercial use needs a commercial license (section 2 of the EULA).
# ==============================================================================
"""Living-memory rebuild for the cross-run lesson ledger.

Scoped mode (JINX_SCOPED_LESSONS=1, default): delegates to scoped_learning so agents
get bounded relevant lessons (core+project+session) without scanning global lessons.yaml.
Injected text omits timestamps/metadata; only actionable rule/skill/antipattern lines.
"""

import copy
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from . import learning, prompts
try:
    from . import scoped_learning as _scoped
except Exception:
    _scoped = None

SCOPED_ENABLED = os.environ.get("JINX_SCOPED_LESSONS", "1").strip().lower() not in ("0", "false", "no", "off")

VALID_STATES = ("core", "signal", "candidate", "archived")
SIGNAL_TTL_S = int(os.environ.get("JINX_SIGNAL_TTL_S", str(7 * 24 * 3600)))
PROMOTION_SOURCES = int(os.environ.get("JINX_CORE_PROMOTION_SOURCES", "2"))
ARCHIVE_AFTER_S = int(os.environ.get("JINX_LESSON_ARCHIVE_S", str(30 * 24 * 3600)))


def _normalize(text: Any) -> str:
    lowered = str(text).lower()
    stripped = "".join(ch for ch in lowered if ch.isalnum() or ch.isspace())
    return " ".join(stripped.split())


def _timestamp(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return datetime.fromisoformat(str(value).strip().replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return None


def _iso(ts: Optional[float]) -> Optional[str]:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, timezone.utc).isoformat().replace("+00:00", "Z")


def _as_list(value: Any) -> List[str]:
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(x) for x in value if str(x)]
    return [str(value)]


def _state(value: Any) -> str:
    name = str(value or "candidate").strip().lower()
    return name if name in VALID_STATES else "candidate"


def _score(entry: Dict[str, Any]) -> float:
    try:
        confirmed = int(entry.get("confirmed", 0) or 0)
        failed = int(entry.get("failed", 0) or 0)
        uses = int(entry.get("uses", 0) or 0)
    except (TypeError, ValueError):
        return 0.0
    return confirmed - failed + min(uses, 3) * 0.25


def _with_lifecycle(raw: Dict[str, Any], now: float) -> Dict[str, Any]:
    entry = dict(raw)
    sources = _as_list(entry.get("sources")) + _as_list(entry.get("source"))
    confirmed = _as_list(entry.get("confirmed_by"))
    state = _state(entry.get("state") or ("signal" if entry.get("scope") == "peer" else "candidate"))
    last_seen = _timestamp(entry.get("last_seen")) or now
    expires = _timestamp(entry.get("expires_at"))
    if expires is None and state == "signal":
        expires = last_seen + SIGNAL_TTL_S
    entry["state"] = state
    entry["scope"] = str(entry.get("scope") or "project")
    entry["topic"] = str(entry.get("topic") or "")
    entry["sources"] = list(dict.fromkeys(sources))
    entry["confirmed_by"] = list(dict.fromkeys(confirmed))
    entry["last_seen"] = _iso(last_seen)
    if expires is not None:
        entry["expires_at"] = _iso(expires)
    else:
        entry.pop("expires_at", None)
    entry.pop("source", None)
    return entry


def _merge(target: Dict[str, Any], source: Dict[str, Any]) -> None:
    for field in ("sources", "confirmed_by"):
        target[field] = list(dict.fromkeys(_as_list(target.get(field)) + _as_list(source.get(field))))
    target["seen"] = int(target.get("seen", 1) or 1) + 1
    incoming = _timestamp(source.get("last_seen")) or 0
    current = _timestamp(target.get("last_seen")) or 0
    target["last_seen"] = source.get("last_seen") if incoming > current else _iso(time.time())
    if _state(source.get("state")) == "core" or _state(target.get("state")) == "core":
        target["state"] = "core"


def _compact_full(
    lessons: Optional[List[Dict[str, Any]]], now: Optional[float] = None
) -> Tuple[List[Dict[str, Any]], List[str]]:
    stamp = time.time() if now is None else now
    entries = [_with_lifecycle(x, stamp) for x in (lessons or []) if isinstance(x, dict) and x.get("text")]
    index: Dict[str, Dict[str, Any]] = {}
    unique: List[Dict[str, Any]] = []
    for entry in entries:
        key = _normalize(entry["text"])
        if key in index:
            _merge(index[key], entry)
            continue
        index[key] = entry
        unique.append(entry)

    delta: List[str] = []
    for entry in unique:
        state = _state(entry.get("state"))
        label = str(entry.get("topic") or entry["text"])[:48]
        if state == "signal" and (_timestamp(entry.get("expires_at")) or 0) <= stamp:
            entry["state"] = "archived"
            delta.append(prompts.RUNTIME_NOTICES["memory.expired"].format(label=label))
            continue
        if state == "candidate" and (
            len(set(_as_list(entry.get("sources")))) >= PROMOTION_SOURCES
            or len(set(_as_list(entry.get("confirmed_by")))) >= PROMOTION_SOURCES
        ):
            entry["state"] = "core"
            delta.append(prompts.RUNTIME_NOTICES["memory.promoted"].format(label=label))
            continue
        if state == "candidate" and not _as_list(entry.get("sources")) and not _as_list(entry.get("confirmed_by")):
            try:
                uses = int(entry.get("uses", 0) or 0)
            except (TypeError, ValueError):
                uses = 0
            if uses >= 5 and _score(entry) >= 3:
                entry["state"] = "core"
                delta.append(prompts.RUNTIME_NOTICES["memory.seeded"].format(label=label))
                continue
        if state in ("core", "candidate") and int(entry.get("failed", 0) or 0) > int(entry.get("confirmed", 0) or 0):
            last = _timestamp(entry.get("last_seen")) or stamp
            if stamp - last >= ARCHIVE_AFTER_S:
                entry["state"] = "archived"
                delta.append(prompts.RUNTIME_NOTICES["memory.demoted"].format(label=label))
        if state != "archived" and entry.get("supersedes"):
            for old in _as_list(entry.get("supersedes")):
                target = index.get(_normalize(old))
                if target and target is not entry and _state(target.get("state")) != "archived":
                    target["state"] = "archived"
                    delta.append(prompts.RUNTIME_NOTICES["memory.superseded"].format(label=str(old)[:48]))

    live = [x for x in unique if _state(x.get("state")) != "archived"]
    archived = [x for x in unique if _state(x.get("state")) == "archived"]
    ranked = sorted(live, key=lambda x: (_state(x.get("state")) == "core", _score(x)), reverse=True)
    cap = learning.LESSONS_CAP
    if cap and len(ranked) > cap:
        dropped = ranked[cap:]
        for entry in dropped:
            entry["state"] = "archived"
        ranked = ranked[:cap]
        delta.append(prompts.RUNTIME_NOTICES["memory.archived"].format(count=len(dropped)))
    full = ranked + archived
    for entry in full:
        text = learning.normalize_lesson_text(entry.get("evidence"))
        if text:
            entry["evidence"] = text
        else:
            entry.pop("evidence", None)
    return full, delta


def _active(full: List[Dict[str, Any]], now: Optional[float] = None) -> List[Dict[str, Any]]:
    stamp = time.time() if now is None else now
    out = []
    for entry in full:
        if _state(entry.get("state")) == "archived":
            continue
        if _state(entry.get("state")) == "signal" and (_timestamp(entry.get("expires_at")) or 0) <= stamp:
            continue
        out.append(entry)
    return out


def compact(
    lessons: Optional[List[Dict[str, Any]]], now: Optional[float] = None
) -> Tuple[List[Dict[str, Any]], List[str]]:
    full, delta = _compact_full(lessons, now)
    return _active(full, now), delta


_REBUILD_CACHE: Dict[str, Any] = {"ts": 0.0, "active": [], "delta": [], "mtime": None, "archive_mtime": None}


def _ledger_mtimes() -> Tuple[Optional[float], Optional[float]]:
    def mt(p):
        try: return p.stat().st_mtime if p.exists() else None
        except OSError: return None
    return mt(learning.LESSONS_PATH), mt(getattr(learning, 'LESSONS_ARCHIVE_PATH', learning.LESSONS_PATH.with_name('lessons.archive.yaml')))


def rebuild_ledger(now: Optional[float] = None, force: bool = False) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Rebuild/compact ledger, but skip heavy work when unchanged and within interval."""
    stamp = time.time() if now is None else now
    mtime, amtime = _ledger_mtimes()
    interval = max(0, int(getattr(learning, 'LESSONS_REBUILD_INTERVAL_S', 30)))
    cache = _REBUILD_CACHE
    if not force and cache.get("mtime") == mtime and cache.get("archive_mtime") == amtime and (stamp - float(cache.get("ts") or 0)) < interval:
        return list(cache.get("active") or []), list(cache.get("delta") or [])

    with learning.ledger_lock() as held:
        if not held:
            return list(cache.get("active") or []), []
        mtime, amtime = _ledger_mtimes()
        if not force and cache.get("mtime") == mtime and cache.get("archive_mtime") == amtime and (stamp - float(cache.get("ts") or 0)) < interval:
            return list(cache.get("active") or []), list(cache.get("delta") or [])
        ledger = learning.load_ledger()
        before = copy.deepcopy(ledger)
        full, delta = _compact_full(ledger.get("lessons"), stamp)
        ledger["lessons"] = full
        ledger["schema"] = 2
        if delta:
            ledger["last_delta"] = delta
            ledger["last_rebuild"] = _iso(stamp)
        if before != ledger:
            learning.save_ledger(ledger)
        active = _active(full, stamp)
        mt2, amt2 = _ledger_mtimes()
        _REBUILD_CACHE.update({"ts": stamp, "active": active, "delta": delta, "mtime": mt2, "archive_mtime": amt2})
        return active, delta


def append_delta(text: str, delta: Optional[List[str]]) -> str:
    if not text or not delta:
        return text
    changes = [str(x) for x in delta[:5]]
    if not changes:
        return text
    return text + "\n~ memory: " + "; ".join(changes)[:180]


# --------------------------------------------------------------------------- scoped integration
def _sid() -> Optional[str]:
    sid = os.environ.get("JINX_SESSION")
    if sid:
        return sid
    try:
        from . import runner
        ctx = getattr(runner, "SESSION", None)
        return getattr(ctx, "sid", None) if ctx is not None else None
    except Exception:
        return None


def render_for_run(run_state: Dict[str, Any], task: str = "") -> Dict[str, Any]:
    """Scoped, bounded, task-relevant render. Falls back to legacy memory path."""
    if SCOPED_ENABLED and _scoped is not None:
        try:
            sid = _sid()
            legacy = []
            try:
                legacy = (learning.load_ledger() or {}).get("lessons") or []
            except Exception:
                legacy = []
            res = _scoped.render(legacy, sid=sid, task=task or "")
            # ensure compact injected text: no timestamps/metadata/delta noise
            return {"text": str(res.get("text") or ""), "applied": list(res.get("applied") or []), "omitted": int(res.get("omitted") or 0)}
        except Exception:
            pass
    lessons, delta = rebuild_ledger(force=bool(run_state.get("force_lesson_rebuild")))
    rendered = learning.render_lessons(lessons)
    text = append_delta(rendered.get("text", ""), delta)
    return {"text": text, "applied": rendered.get("applied", []), "omitted": rendered.get("omitted", 0)}


def add_lessons_for_run(incoming: Optional[List[Any]]) -> bool:
    if SCOPED_ENABLED and _scoped is not None:
        try:
            sid = _sid()
            if sid:
                return bool(_scoped.add_lessons(incoming, sid=sid))
        except Exception:
            pass
    try:
        learning.update_ledger(lambda lessons: learning.add_lessons(lessons, incoming))
        return True
    except Exception:
        return False


def record_outcome_for_run(applied: Optional[List[str]], passed: bool) -> bool:
    if SCOPED_ENABLED and _scoped is not None:
        try:
            sid = _sid()
            if sid:
                return bool(_scoped.record_outcome(applied, bool(passed), sid=sid))
        except Exception:
            pass
    try:
        learning.update_ledger(lambda lessons: learning.record_outcome(lessons, applied, bool(passed)))
        return True
    except Exception:
        return False
