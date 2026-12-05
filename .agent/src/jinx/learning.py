# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX End User License Agreement (EULA): the LICENSE.md file
# at the root of the JINX repository (https://github.com/machinegpt/agent), and in the `.agent` folder of
# a project where JINX is installed. It is free for personal, educational and non-commercial use,
# including non-commercial research; commercial use needs a commercial license (section 2 of the EULA).
# ==============================================================================
"""Durable, cross-run lesson ledger — JINX's first-class learning memory.

Why this exists
---------------
JINX already "learns", but only inside a single run: ``prior_failure``,
``approach_graph``, ``facts``/``debt``/``open``. All of that is per-run working
memory, and it is deliberately truncated to keep per-round cost flat — facts at
``JINX_FACTS_CAP`` (60) and ``prior_failure`` to the last 5 rounds. The net
effect is that the most expensive thing JINX learns is thrown away between
runs, so every new task starts from zero.

The ledger is a separate file (``.agent/lessons.yaml``) precisely because
``_init_new_session`` resets ``facts``/``scores``/``debt``/``open`` in
``JINX.yaml``. Starting a new task must not erase what was learned, otherwise
this store would decay at exactly the same rate as the state it replaces.

Why it is credit-assigned, not append-only
------------------------------------------
An append-only list of rules would be an unbounded structure and would
eventually reproduce the quadratic-growth defect this file sits next to. Two
things keep it flat:

1. **Dedup + cap** on insert, and a character *budget* (not just a count) on
   injection, because characters are what actually cost tokens.
2. **Outcomes.** Every round credits the lessons it was shown with the round's
   result. A rule that keeps being applied on failing rounds sinks; one that
   works rises. Rules with a negative record are not deleted, but they stop
   being injected, so the store self-prunes instead of growing.
"""

import contextlib
import logging
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml

from .yamlutil import load_yaml_document
from . import prompts

from .state import AGENT_DIR, atomic_write_yaml
from . import selfpatch

# LEARNED_RULES_HEADER lives in prompts.py with every other model-facing phrase.
# Re-exported here because its length is charged against LESSONS_BUDGET_CHARS, so
# the budget boundary has to be computable where the budget is enforced.
from .prompts import LEARNED_RULES_HEADER

logger = logging.getLogger("jinx.learning")

# The ledger deliberately lives outside JINX.yaml: that file is reset when a new
# task starts, and the whole point here is to survive that.
LESSONS_PATH: Path = Path(
    os.environ.get("JINX_LESSONS_PATH", str(AGENT_DIR / "lessons.yaml"))
)
LESSONS_ARCHIVE_PATH: Path = Path(
    os.environ.get("JINX_LESSONS_ARCHIVE_PATH", str(LESSONS_PATH.with_name(LESSONS_PATH.stem + ".archive.yaml")))
)

# Ceiling on stored lessons. Oldest are evicted first, but only after the
# credit ranking below has had a chance to drop them.
LESSONS_CAP: int = int(os.environ.get("JINX_LESSONS_CAP", "40"))

# How many lessons are injected into a round prompt at most.
LESSONS_INJECT_LIMIT: int = int(os.environ.get("JINX_LESSONS_INJECT_LIMIT", "12"))

# Character budget for the injected block. A count limit alone is not a real
# bound: five 500-character rules cost more than forty 40-character ones.
LESSONS_BUDGET_CHARS: int = int(os.environ.get("JINX_LESSONS_BUDGET_CHARS", "1200"))

# Scalability: rebuild/inject lessons at most every N seconds unless dirty.
LESSONS_REBUILD_INTERVAL_S: int = int(os.environ.get("JINX_LESSONS_REBUILD_INTERVAL_S", "30"))
# Relevance filter: inject core + lessons overlapping task tokens/topics.
LESSONS_RELEVANT_LIMIT: int = int(os.environ.get("JINX_LESSONS_RELEVANT_LIMIT", "20"))

VALID_KINDS = ("rule", "skill", "antipattern")

# Header of the injected block comes from prompts.py (see the import above).


def _normalize(text: str) -> str:
    """Case/punctuation/whitespace-insensitive key for near-duplicate detection.

    Reuses the same shape as ``state._normalize_fact`` so "Don't re-send scores."
    and "dont resend scores" collapse to a single lesson.
    """
    lowered = str(text).lower()
    stripped = "".join(ch for ch in lowered if ch.isalnum() or ch.isspace())
    return " ".join(stripped.split())


def normalize_lesson_text(value: Any) -> Optional[str]:
    """Coerce a model-supplied lesson into a bounded single-paragraph string.

    Returns None when there is no usable text, so callers can drop the entry
    rather than storing an empty rule that would be rendered as noise.
    """
    if value is None:
        return None
    if isinstance(value, dict):
        # Tolerate a mapping so the model can attach evidence inline.
        value = value.get("text") or value.get("lesson") or ""
    if not isinstance(value, str):
        value = str(value)
    text = " ".join(value.split())
    if not text:
        return None
    return text[:300]


def _coerce_kind(value: Any) -> str:
    """The kind of a lesson as one of ``VALID_KINDS``: a known name as it is, a near miss by its wording
    ('avoid', 'never' make an antipattern; 'skill', 'how' a skill), anything else a rule."""
    kind = str(value or "rule").strip().lower()
    if kind in VALID_KINDS:
        return kind
    if "anti" in kind or "avoid" in kind or "never" in kind or "don't" in kind:
        return "antipattern"
    if "skill" in kind or "how" in kind or "technique" in kind:
        return "skill"
    return "rule"


def _score(lesson: Dict[str, Any]) -> float:
    """Rank a lesson by observed usefulness.

    ``confirmed - failed`` is the signal; the small ``uses`` term breaks ties in
    favour of rules that have actually been exercised, and a mild prior keeps a
    brand-new rule ahead of one with a bad record.
    """
    try:
        confirmed = int(lesson.get("confirmed", 0) or 0)
        failed = int(lesson.get("failed", 0) or 0)
        uses = int(lesson.get("uses", 0) or 0)
    except (TypeError, ValueError):
        return 0.0
    return confirmed - failed + min(uses, 3) * 0.25


def add_lessons(
    existing: Optional[List[Dict[str, Any]]],
    incoming: Optional[List[Any]],
    cap: int = LESSONS_CAP,
) -> List[Dict[str, Any]]:
    """Merges model-proposed lessons into the ledger.

    Near-duplicates increment the existing entry's ``seen`` counter instead of
    appending a copy, which is what stops a model that re-states its rules every
    round from growing the file without bound. New entries start with zero
    credit, so an unproven rule never outranks a proven one.
    """
    out: List[Dict[str, Any]] = []
    index: Dict[str, Dict[str, Any]] = {}
    for raw in existing or []:
        if not isinstance(raw, dict):
            continue
        text = normalize_lesson_text(raw.get("text"))
        if not text:
            continue
        entry = dict(raw)
        entry["text"] = text
        key = _normalize(text)
        if key in index:
            index[key]["seen"] = int(index[key].get("seen", 1) or 1) + 1
            continue
        index[key] = entry
        out.append(entry)

    for raw in incoming or []:
        if isinstance(raw, dict) and raw.get("kind"):
            kind = _coerce_kind(raw.get("kind"))
            payload = raw
        else:
            kind = "rule"
            payload = {"text": raw}
        text = normalize_lesson_text(payload.get("text"))
        if not text:
            continue
        key = _normalize(text)
        if key in index:
            target = index[key]
            target["seen"] = int(target.get("seen", 1) or 1) + 1
            continue
        entry: Dict[str, Any] = {
            "kind": kind,
            "text": text,
            "seen": 1,
            "uses": 0,
            "confirmed": 0,
            "failed": 0,
        }
        # A mapping without a "kind" is wrapped above to be read as a rule, but its evidence is still its own:
        # look for it in the mapping, not in the wrapper, which only ever holds the text.
        carrier = raw if isinstance(raw, dict) else payload
        evidence = normalize_lesson_text(
            carrier.get("evidence") or carrier.get("why") or carrier.get("detail")
        )
        if evidence:
            entry["evidence"] = evidence
        index[key] = entry
        out.append(entry)

    if cap and len(out) > cap:
        # Keep the best rules, not the most recent ones. Slicing the tail would
        # silently discard proven rules the moment a run proposes several new
        # ones. Ranking is by score with the original order as the tiebreak, so
        # equally-rated entries keep the order the ledger recorded them in.
        ranked = sorted(range(len(out)), key=lambda i: (-_score(out[i]), i))
        keep = set(ranked[:cap])
        logger.debug(prompts.LOG_MESSAGES['learning.lesson_cap_d_dropped'], cap, len(out) - cap)
        out = [entry for i, entry in enumerate(out) if i in keep]
    return out


def record_outcome(
    lessons: Optional[List[Dict[str, Any]]],
    applied_keys: Optional[List[str]] = None,
    passed: bool = False,
) -> List[Dict[str, Any]]:
    """Credits or blames the lessons that were injected into a finished round.

    ``applied_keys`` holds the normalized keys returned by :func:`render_lessons`
    (see ``applied``), so a round is blamed only on rules it was actually shown.
    Without this the ledger would be a write-only log.
    """
    keys = set(applied_keys or [])
    if not keys:
        return lessons or []
    for lesson in lessons or []:
        if not isinstance(lesson, dict):
            continue
        if _normalize(lesson.get("text", "")) not in keys:
            continue
        lesson["uses"] = int(lesson.get("uses", 0) or 0) + 1
        if passed:
            lesson["confirmed"] = int(lesson.get("confirmed", 0) or 0) + 1
        else:
            lesson["failed"] = int(lesson.get("failed", 0) or 0) + 1
    return lessons or []


def render_lessons(
    lessons: Optional[List[Dict[str, Any]]],
    limit: int = LESSONS_INJECT_LIMIT,
    budget: int = LESSONS_BUDGET_CHARS,
) -> Dict[str, Any]:
    """Renders a bounded LEARNED RULES block for the round prompt.

    Returns a dict with ``text`` (empty when there is nothing worth saying) and
    ``applied`` — the normalized keys of the lessons actually included, which
    :func:`record_outcome` later needs. Both bounds are enforced: at most
    ``limit`` entries, and the block is truncated to fit ``budget`` characters.

    A rule that has been blamed more often than it has been confirmed scores
    below zero and is withheld entirely. Re-showing it just invites the model to
    re-apply the advice that already failed; the ledger keeps it, so it can
    recover once it is confirmed again.
    """
    candidates = [l for l in (lessons or []) if isinstance(l, dict) and l.get("text")]
    candidates = [l for l in candidates if _score(l) >= 0]
    if not candidates:
        return {"text": "", "applied": []}

    ranked = sorted(candidates, key=_score, reverse=True)
    lines: List[str] = []
    applied: List[str] = []
    # The header is text the model reads, so it is charged against the same
    # budget as the rules. Counting only the rules and trimming the finished
    # string afterwards meant the last line could be cut off while its key stayed
    # in `applied` — crediting the model for a rule it never saw.
    body_len = 0
    for lesson in ranked:
        if len(lines) >= limit:
            break
        marker = {"rule": "-", "skill": "*", "antipattern": "!"}.get(
            _coerce_kind(lesson.get("kind")), "-"
        )
        entry = "%s %s" % (marker, lesson["text"])
        # The finished block is header + "\n" + "\n".join(lines): one newline
        # after the header, one between each pair of rules, and none at the end.
        projected = (
            len(LEARNED_RULES_HEADER) + 1 + body_len + len(entry) + len(lines)
        )
        if projected > budget:
            continue
        lines.append(entry)
        applied.append(_normalize(lesson["text"]))
        body_len += len(entry)

    if not lines:
        # A budget too small for even one rule is not an error; it just means
        # nothing can honestly be shown.
        return {"text": "", "applied": []}

    return {"text": "%s\n%s" % (LEARNED_RULES_HEADER, "\n".join(lines)), "applied": applied}


def ledger_lock(timeout: float = 5.0) -> "contextlib.AbstractContextManager[bool]":
    """Lock for one load-modify-save cycle of the ledger.

    The ledger is shared by every JINX session in the project, and each of them rewrites the
    whole file, so two cycles that overlap would silently drop one of the two updates. Yields
    False if another session kept the lock for the whole timeout: losing a lesson's credit is
    cheaper than stalling a round, so that cycle is skipped (see :func:`update_ledger`). A lock
    that cannot be used at all on this file system is not "held by another session": the cycle
    goes ahead without it (see :func:`selfpatch.file_lock`).
    """
    return selfpatch.file_lock(LESSONS_PATH.with_name(LESSONS_PATH.name + ".lock"), timeout)


def update_ledger(change: Callable[[Any], List[Dict[str, Any]]]) -> bool:
    """One locked load-modify-save cycle: ``ledger["lessons"] = change(ledger["lessons"])``.

    Returns False, and leaves the file untouched, when the lock could not be taken in time.
    A cycle that ran without the lock would read a ledger another session is about to
    overwrite, and its own save would then throw that session's update away; skipping one
    update costs a lesson's credit, never anybody else's data.
    """
    with ledger_lock() as held:
        if not held:
            logger.warning(prompts.LOG_MESSAGES['learning.lesson_ledger_locked_another'])
            return False
        ledger = load_ledger(strict_archive=True)
        ledger["lessons"] = change(ledger.get("lessons"))
        save_ledger(ledger)
        return True


def _load_yaml_list(path: Path, *, missing_ok: bool = True, raise_on_error: bool = False) -> List[Dict[str, Any]]:
    """Load a YAML list of lesson dicts, distinguishing absence from unreadable data."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = load_yaml_document(f)
    except FileNotFoundError:
        if missing_ok:
            return []
        raise
    except (yaml.YAMLError, OSError, ValueError) as e:
        logger.error(prompts.LOG_MESSAGES['learning.read_lessons_yaml_at'], path, e)
        if raise_on_error:
            raise
        return []
    if isinstance(data, dict):
        raw = data.get("lessons")
    elif isinstance(data, list):
        raw = data
    else:
        if raise_on_error:
            raise ValueError(prompts.LESSONS_EXPECTED_LIST_OR_MAPPING.format(path=path))
        return []
    if not isinstance(raw, list):
        if raise_on_error:
            raise ValueError(prompts.LESSONS_EXPECTED_LIST.format(path=path))
        return []
    if raise_on_error and any(not isinstance(item, dict) for item in raw):
        raise ValueError(prompts.LESSONS_EXPECTED_MAPPINGS.format(path=path))
    return [item for item in raw if isinstance(item, dict)]


def load_ledger(*, strict_archive: bool = False) -> Dict[str, Any]:
    """Loads the cross-run lesson ledger, tolerating absence and corruption.

    Supports lossless hot/cold split: active lessons in LESSONS_PATH and archived
    lessons in LESSONS_ARCHIVE_PATH. Both are merged by normalized text.
    """
    active = _load_yaml_list(LESSONS_PATH, raise_on_error=strict_archive)
    archive = _load_yaml_list(LESSONS_ARCHIVE_PATH, missing_ok=True, raise_on_error=strict_archive)
    merged: Dict[str, Dict[str, Any]] = {}
    for item in active:
        _merge_lesson(merged, item, force_state=None)
    for item in archive:
        # Anything that came from the archive file is archived, even if the
        # field was stripped by an earlier compact write.
        _merge_lesson(merged, item, force_state="archived")
    lessons = list(merged.values())
    meta: Dict[str, Any] = {"lessons": lessons}
    try:
        if LESSONS_PATH.exists():
            with open(LESSONS_PATH, "r", encoding="utf-8") as f:
                data = load_yaml_document(f)
            if isinstance(data, dict):
                for k in ("schema", "last_delta", "last_rebuild"):
                    if k in data:
                        meta[k] = data[k]
    except Exception:
        pass
    return meta


def _merge_lesson(merged: Dict[str, Dict[str, Any]], item: Dict[str, Any], force_state: Optional[str]) -> None:
    text = normalize_lesson_text(item.get("text"))
    if not text:
        return
    key = _normalize(text)
    cur = merged.get(key)
    if cur is None:
        cur = dict(item)
        cur["text"] = text
        if force_state:
            cur["state"] = force_state
        merged[key] = cur
        return
    for k, v in item.items():
        if k == "text":
            continue
        if k not in cur or cur.get(k) in (None, "", [], {}):
            cur[k] = v
        elif isinstance(cur.get(k), list) and isinstance(v, list):
            cur[k] = list(dict.fromkeys([*cur[k], *v]))


def _compact_lesson_for_save(item: Dict[str, Any], archive: bool = False) -> Dict[str, Any]:
    """Lossless compaction: omit empty/default fields, keep meaning."""
    defaults = {
        "seen": 1, "uses": 0, "confirmed": 0, "failed": 0,
        "scope": "project", "topic": "", "sources": [], "confirmed_by": [],
        "state": "archived" if archive else "candidate",
    }
    out: Dict[str, Any] = {}
    for k in ("kind", "text", "seen", "uses", "confirmed", "failed", "evidence", "state", "scope", "topic", "sources", "confirmed_by", "last_seen", "expires_at", "supersedes"):
        v = item.get(k)
        if v in (None, "", [], {}):
            continue
        if k in defaults and v == defaults[k]:
            continue
        out[k] = v
    return out


def save_ledger(data: Dict[str, Any]) -> None:
    """Persists the ledger atomically. Splits archived lessons to archive file.

    A write failure is logged, never raised: losing the learning store must not
    be able to abort a run that is otherwise making progress.
    """
    try:
        raw = data.get("lessons")
        lessons = [x for x in raw if isinstance(x, dict)] if isinstance(raw, list) else []
        active: List[Dict[str, Any]] = []
        archived: List[Dict[str, Any]] = []
        for item in lessons:
            state = str(item.get("state") or "candidate").strip().lower()
            target = archived if state == "archived" else active
            target.append(_compact_lesson_for_save(item, archive=(state == "archived")))
        active_doc: Dict[str, Any] = {k: v for k, v in data.items() if k != "lessons"}
        active_doc["lessons"] = active
        atomic_write_yaml(LESSONS_PATH, active_doc)
        if archived:
            atomic_write_yaml(LESSONS_ARCHIVE_PATH, {"schema": active_doc.get("schema", 2), "lessons": archived})
        elif LESSONS_ARCHIVE_PATH.exists():
            try:
                LESSONS_ARCHIVE_PATH.unlink()
            except OSError:
                pass
    except OSError as e:
        logger.error(prompts.LOG_MESSAGES['learning.persist_lessons_ledger_s'], e)
