# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.
#
# Use of this software is governed by the JINX End User License Agreement (EULA): the LICENSE.md file
# at the root of the JINX repository (https://github.com/machinegpt/agent), and in the `.agent` folder of
# a project where JINX is installed. It is free for personal, educational and non-commercial use,
# including non-commercial research, commercial use needs a commercial license (section 2 of the EULA).
# ==============================================================================
"""Living-memory rebuild for the cross-run lesson ledger.

Scoped mode (JINX_SCOPED_LESSONS=1, default): delegates to scoped_learning so agents
get bounded relevant lessons (core+project+session) without scanning global lessons.yaml.
Injected text omits timestamps/metadata. Only actionable rule/skill/antipattern lines.
"""
import copyimport logging
import math
import osimport timefrom datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from . import errors, learning, prompts
from .config import (
    SCOPED_LESSONS_ENABLED as SCOPED_ENABLED, SIGNAL_TTL_S,
    CORE_PROMOTION_SOURCES as PROMOTION_SOURCES, LESSON_ARCHIVE_AFTER_S as ARCHIVE_AFTER_S,
    LESSONS_REBUILD_INTERVAL_S,
)
from .timeutil import utc_timestamp_iso

logger = logging.getLogger("jinx.memory")

try:
    from . import scoped_learning as _scoped
except Exception:
    _scoped = None

VALID_STATES = ("core", "signal", "candidate", "archived")

def _timestamp(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    try:
        if isinstance(value, (int, float)):
            stamp = float(value)
        else:
            parsed = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            stamp = parsed.astimezone(timezone.utc).timestamp()
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(stamp):
        return None
    try:
        datetime.fromtimestamp(stamp, timezone.utc)
    except (OSError, OverflowError, ValueError):
        return None
    return stamp


def _iso(ts: Optional[float]) -> Optional[str]:
    if ts is None:
        return None
    return utc_timestamp_iso(ts)


def _as_list(value: Any) -> List[str]:
    if value is None or value == "":
        return []
    if isinstance(value, set):
        return [str(x) for x in sorted(value, key=lambda item: str(item)) if str(x)]
    if isinstance(value, (list, tuple)):
        return [str(x) for x in value if str(x)]
    return [str(value)]


def _state(value: Any) -> str:
    name = str(value or "candidate").strip().lower()
    return name if name in VALID_STATES else "candidate"


def _with_lifecycle(raw: Dict[str, Any], now: float) -> Dict[str, Any]:
    entry = dict(raw)
    sources = _as_list(entry.get("sources")) + _as_list(entry.get("source"))
    confirmed = _as_list(entry.get("confirmed_by"))
    state = _state(entry.get("state") or ("signal" if entry.get("scope") == "peer" else "candidate"))
    last_seen_value = _timestamp(entry.get("last_seen"))
    last_seen = now if last_seen_value is None else last_seen_value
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
    for field in ("seen", "uses", "confirmed", "failed"):
        left = learning.counter_value(target.get(field), 1 if field == "seen" else 0)
        right = learning.counter_value(source.get(field), 1 if field == "seen" else 0)
        # Active/archive files can overlap after a crash between their atomic
        # publishes. These snapshots are cumulative, so summing would double-count.
        target[field] = max(left, right)
    incoming = _timestamp(source.get("last_seen"))
    current = _timestamp(target.get("last_seen"))
    if incoming is not None and (current is None or incoming > current):
        target["last_seen"] = _iso(incoming)
    for field in ("evidence", "topic"):
        candidate = learning.normalize_lesson_text(source.get(field))
        if candidate and not target.get(field):
            target[field] = candidate
    if _state(source.get("state")) == "core" or _state(target.get("state")) == "core":
        target["state"] = "core"


def _compact_full(
    lessons: Optional[List[Dict[str, Any]]], now: Optional[float] = None
) -> Tuple[List[Dict[str, Any]], List[str]]:
    stamp = time.time() if now is None else now
    if isinstance(stamp, bool) or not isinstance(stamp, (int, float)) or not math.isfinite(float(stamp)):
        raise ValueError(errors.ERROR_MESSAGES['memory.memory_rebuild_time_must_be_a_finite_timestamp'])
    stamp = float(stamp)
    entries = [_with_lifecycle(x, stamp) for x in (lessons or []) if isinstance(x, dict) and x.get("text")]
    index: Dict[str, Dict[str, Any]] = {}
    unique: List[Dict[str, Any]] = []
    for entry in entries:
        key = learning.lesson_key(entry["text"])
        if key in index:
            _merge(index[key], entry)
            continue
        index[key] = entry
        unique.append(entry)

    delta: List[str] = []
    for entry in unique:
        for field in ("seen", "uses", "confirmed", "failed"):
            if field in entry:
                entry[field] = learning.counter_value(entry[field], 1 if field == "seen" else 0)
        state = _state(entry.get("state"))
        label = str(entry.get("topic") or entry["text"])[:48]
        if state == "signal" and (_timestamp(entry.get("expires_at")) or 0) <= stamp:
            entry["state"] = "archived"
            delta.append(errors.RUNTIME_NOTICES["memory.expired"].format(label=label))
            continue
        if state == "candidate" and (
            len(set(_as_list(entry.get("sources")))) >= PROMOTION_SOURCES
            or len(set(_as_list(entry.get("confirmed_by")))) >= PROMOTION_SOURCES
        ):
            entry["state"] = "core"
            delta.append(errors.RUNTIME_NOTICES["memory.promoted"].format(label=label))
            continue
        if state == "candidate" and not _as_list(entry.get("sources")) and not _as_list(entry.get("confirmed_by")):
            try:
                uses = learning.counter_value(entry.get("uses", 0))
            except (TypeError, ValueError):
                uses = 0
            if uses >= 5 and learning.lesson_score(entry) >= 3:
                entry["state"] = "core"
                delta.append(errors.RUNTIME_NOTICES["memory.seeded"].format(label=label))
                continue
        if state in ("core", "candidate") and learning.counter_value(entry.get("failed", 0)) > learning.counter_value(entry.get("confirmed", 0)):
            last = _timestamp(entry.get("last_seen")) or stamp
            if stamp - last >= ARCHIVE_AFTER_S:
                entry["state"] = "archived"
                delta.append(errors.RUNTIME_NOTICES["memory.demoted"].format(label=label))

    # Resolve supersession only after every entry has been indexed. Applying it
    # during the first pass made results depend on whether the superseded lesson
    # happened to appear earlier or later in the YAML list.
    for entry in unique:
        if _state(entry.get("state")) == "archived":
            continue
        for old in _as_list(entry.get("supersedes")):
            target = index.get(learning.lesson_key(old))
            if target and target is not entry and _state(target.get("state")) != "archived":
                target["state"] = "archived"
                delta.append(errors.RUNTIME_NOTICES["memory.superseded"].format(label=str(old)[:48]))

    live = [x for x in unique if _state(x.get("state")) != "archived"]
    archived = [x for x in unique if _state(x.get("state")) == "archived"]
    ranked = sorted(live, key=lambda x: (_state(x.get("state")) == "core", learning.lesson_score(x)), reverse=True)
    cap = learning.LESSONS_CAP
    if cap and len(ranked) > cap:
        dropped = ranked[cap:]
        for entry in dropped:
            entry["state"] = "archived"
        ranked = ranked[:cap]
        delta.append(errors.RUNTIME_NOTICES["memory.archived"].format(count=len(dropped)))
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


_REBUILD_CACHE: Dict[str, Any] = {"ts": 0.0, "active": [], "delta": [], "mtime": None, "archive_mtime": None}


def _ledger_mtimes() -> Tuple[Any, Any]:
    def mt(p):
        try:
            info = p.stat()
            return (info.st_mtime_ns, info.st_size, getattr(info, "st_ino", 0))
        except OSError: return None
    return mt(learning.LESSONS_PATH), mt(getattr(learning, 'LESSONS_ARCHIVE_PATH', learning.LESSONS_PATH.with_name('lessons.archive.yaml')))


def rebuild_ledger(now: Optional[float] = None, force: bool = False) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Rebuild/compact ledger, but skip heavy work when unchanged and within interval."""
    stamp = time.time() if now is None else now
    if isinstance(stamp, bool) or not isinstance(stamp, (int, float)) or not math.isfinite(float(stamp)):
        stamp = time.time()
    stamp = float(stamp)
    mtime, amtime = _ledger_mtimes()
    interval = LESSONS_REBUILD_INTERVAL_S
    cache = _REBUILD_CACHE
    if not force and cache.get("mtime") == mtime and cache.get("archive_mtime") == amtime and (stamp - float(cache.get("ts") or 0)) < interval:
        return copy.deepcopy(cache.get("active") or []), list(cache.get("delta") or [])

    with learning.ledger_lock() as held:
        if not held:
            return copy.deepcopy(cache.get("active") or []), []
        mtime, amtime = _ledger_mtimes()
        if not force and cache.get("mtime") == mtime and cache.get("archive_mtime") == amtime and (stamp - float(cache.get("ts") or 0)) < interval:
            return copy.deepcopy(cache.get("active") or []), list(cache.get("delta") or [])
        try:
            # A failed/over-limit read must never be mistaken for an empty ledger:
            # that could compact away a valid archive on the next save.
            ledger = learning.load_ledger(strict_archive=True)
        except Exception as exc:
            logger.warning(errors.LOG_MESSAGES['memory.ledger_rebuild_read_failed'], exc)
            return copy.deepcopy(cache.get("active") or []), []
        before = copy.deepcopy(ledger)
        full, delta = _compact_full(ledger.get("lessons"), stamp)
        ledger["lessons"] = full
        ledger["schema"] = 2
        if delta:
            ledger["last_delta"] = delta
            ledger["last_rebuild"] = _iso(stamp)
        if before != ledger and not learning.save_ledger(ledger):
            logger.warning(errors.LOG_MESSAGES['memory.lesson_rebuild_not_persisted'])
            return _active(full, stamp), delta
        active = _active(full, stamp)
        mt2, amt2 = _ledger_mtimes()
        _REBUILD_CACHE.update({"ts": stamp, "active": copy.deepcopy(active), "delta": list(delta), "mtime": mt2, "archive_mtime": amt2})
        return copy.deepcopy(active), list(delta)


def append_delta(text: str, delta: Optional[List[str]]) -> str:
    if not text or not delta:
        return text
    changes = [str(x) for x in delta[:5]]
    if not changes:
        return text
    return text + "\n~ memory: " + ", ".join(changes)[:180]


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
            return {"text": str(res.get("text") or ""), "applied": list(res.get("applied") or []), "omitted": learning.counter_value(res.get("omitted") or 0)}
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
