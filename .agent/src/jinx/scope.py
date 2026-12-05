# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX End User License Agreement (EULA): the LICENSE.md file
# at the root of the JINX repository (https://github.com/machinegpt/agent), and in the `.agent` folder of
# a project where JINX is installed. It is free for personal, educational and non-commercial use,
# including non-commercial research; commercial use needs a commercial license (section 2 of the EULA).
# ==============================================================================
"""The lifecycle of a session as a *scope*, and what follows from it for runs that are started inside other runs.

A JINX run is a state machine whose every transition is a process of its own: ``jinx.py`` is called, does one step and
exits, and between two calls the editor works. A model that is asked to use JINX for a part of its job can therefore
start another JINX run from a shell command of its own (``bash_exec``), and that run can do the same again. Nothing
in the runtime used to say whether such a run was *inside* another one, whether it was still open, or whether the run
around it could end first. This module gives every session an explicit scope with an exact beginning and end, decided
by code and not by anything the model is told:

``open`` -> ``closed``
    A session is *open* from the moment it is created until ``sessions.end`` closes it, and it is closed exactly once.
    How it ended is on its card (``ended``: ``complete``, ``deadlock``, ``hard_cap``, ``aborted``, ``cancelled``,
    ``orphaned`` or ``lost``) with who closed it (``closed_by``: ``self``, ``parent:<id>``, ``user`` or ``sweep``).
    A session that is not closed and has not been heard from for its lease is *lost*: nobody drives it any more.

lineage
    A session that is started from a tool call of another one is its *child*: its card names ``parent``, ``root`` and
    ``depth``. The link is made only from evidence, never guessed (see :func:`resolve_parent`): the caller said so
    (``--parent``, ``JINX_PARENT``), or exactly one live session is waiting for a tool batch that contains this very launch.
    A launch that cannot be linked is an ordinary, unrelated session, as it always was.

rules (all enforced here, in code)
    * recursive repetition of an ancestor task is refused; there is no runtime ceiling on child count,
      nesting depth or project-wide session count;
    * two calls never advance one session at the same moment (:func:`step_lock`), and launches that start together publish
      their session cards one at a time (:func:`admission`);
    * a run that is ready to end waits (a bounded number of rounds) for the children that are still open, and when it
      ends, the children that are left are closed with it (:func:`close_tree`): no scope outlives the one it was
      started in. A child that a call was advancing at that moment, or that was admitted a moment before, finds out
      at its next call and ends there (:func:`orphan_close`);
    * a child that nobody has driven for a long time, whose parent is gone too, is closed as ``lost`` instead of
      staying "unfinished" for a week (:func:`reap`).

This module decides when a model-facing notice is needed, but the wording of every such notice is defined in
``prompts.py``. The model sees it only when a rule actually acts: as the output of a refused command, or as one
line of the round in which an exit is held back.

The module needs nothing but ``mail.py``, so ``jinx.py --close`` runs without the runner, as ``--peek`` does.
"""
from __future__ import annotations

import argparse
import contextlib
import errno
import logging
import math
import os
import re
import stat
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, NamedTuple, Optional, Sequence, Tuple

import yaml

from .yamlutil import load_yaml_document

from . import mail, prompts

logger = logging.getLogger("jinx.scope")

# Runtime session counts and nesting depth deliberately have no hard-coded,
# environment, or protocol-declared ceiling. These compatibility fields remain
# readable for old cards but cannot reject a child launch.
DEFAULT_MAX_DEPTH = 0
DEFAULT_MAX_CHILDREN = 0
DEFAULT_MAX_SESSIONS = 0
CEILING = {"children": math.inf, "depth": math.inf}
EXIT_HOLDS = 1
REAP_AFTER_S = 3600.0
TASK_KEY_MIN = 12
TASK_KEY_LEN = 60
REQUEST_READ_CAP = 2_000_000
LOCK_NAME = ".step.lock"
ADMIT_LOCK = ".admit.lock"

OPEN, LOST, CLOSED, GONE = "open", "lost", "closed", "gone"
COMPLETE, DEADLOCK, HARD_CAP, ABORTED, CANCELLED, ORPHANED = (
    "complete", "deadlock", "hard_cap", "aborted", "cancelled", "orphaned")

_BATCH_FILES = ("jinx_request.yaml", "jinx_response.yaml", "jinx_run_state.yaml")


class Refused(Exception):
    """A launch that the scope rules do not allow. The message is read by the model that ran the command."""


class Closed(Exception):
    """The session that was asked for is closed. The message says how it ended."""


class Busy(Exception):
    """Another call is advancing the session that was asked for right now (see :func:`step_lock`)."""

    def __init__(self, sid: str):
        super().__init__(sid)
        self.sid = sid


# --------------------------------------------------------------------------- how much room a run needs
# These compatibility helpers intentionally report unlimited capacity. Older
# cards and protocol.scope declarations are tolerated but cannot reintroduce a
# finite runtime limit.
def sized(protocol: Any) -> Dict[str, int]:
    """Legacy protocol.scope fields are ignored: JINX imposes no numeric swarm ceilings."""
    return {}


def asked(card: Dict[str, Any], key: str) -> Optional[int]:
    """Old card limits are informational only and never restrict a new session."""
    return None


def children_allowed(card: Dict[str, Any]) -> float:
    return math.inf


def depth_allowed(cards: Dict[str, Dict[str, Any]], ancestors: Sequence[str]) -> Tuple[float, Optional[str]]:
    return math.inf, None


def sessions_allowed(parent: Optional[Dict[str, Any]]) -> float:
    return math.inf

# --------------------------------------------------------------------------- reading the state
def cards_of(office: mail.Office) -> Dict[str, Dict[str, Any]]:
    """Every readable card, by session id."""
    out: Dict[str, Dict[str, Any]] = {}
    for sid in office.session_ids():
        card = office.card(sid)
        if card:
            out[sid] = card
    return out


def ancestry_cards(office: mail.Office, sid: str) -> Dict[str, Dict[str, Any]]:
    """Read only ``sid`` and its ancestors; missing cards and malformed cycles stop the walk."""
    out: Dict[str, Dict[str, Any]] = {}
    seen: set[str] = set()
    while sid and mail._SID_RE.fullmatch(sid) and sid not in seen:
        seen.add(sid)
        card = office.card(sid)
        if not card:
            break
        out[sid] = card
        sid = str(card.get("parent") or "")
    return out


def _num(value: Any, default: float = 0.0) -> float:
    """``value`` as a number; ``default`` for what a card should never hold (a hand-edited or damaged card)."""
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _alive(office: mail.Office, sid: str, card: Dict[str, Any], now: Optional[float] = None) -> bool:
    """Whether the session was heard from within its lease; a card that cannot tell it says no."""
    try:
        return office.alive(sid, card, now)
    except (TypeError, ValueError, OverflowError):
        return False


def state_of(office: mail.Office, sid: str, card: Optional[Dict[str, Any]] = None, now: Optional[float] = None) -> str:
    """``open``, ``lost`` (not closed, but silent for longer than its lease), ``closed`` or ``gone`` (no such session)."""
    c = office.card(sid) if card is None else card
    if not c:
        return GONE
    if c.get("state") == "done":
        return CLOSED
    return OPEN if _alive(office, sid, c, now) else LOST


def depth_of(card: Dict[str, Any]) -> int:
    try:
        return max(0, int(card.get("depth") or 0))
    except (TypeError, ValueError, OverflowError):
        return 0


def how_ended(card: Dict[str, Any]) -> str:
    """``cancelled by user``, ``orphaned by parent s1``, ``complete``: how a closed session ended, in words."""
    ended = str(card.get("ended") or "finished").replace("_", " ")
    by = str(card.get("closed_by") or "")
    if by in ("", "self"):
        return ended
    return f"{ended} by {by.replace(':', ' ')}"


def chain(cards: Dict[str, Dict[str, Any]], sid: str) -> List[str]:
    """``sid`` and every session it was started in, nearest first (the last one is the root)."""
    out: List[str] = []
    seen: set[str] = set()
    while sid and sid in cards and sid not in seen:
        seen.add(sid)
        out.append(sid)
        sid = str(cards[sid].get("parent") or "")
    return out


def children(office: mail.Office, cards: Dict[str, Dict[str, Any]], sid: str, now: Optional[float] = None,
             states: Sequence[str] = (OPEN,)) -> List[str]:
    """The sessions started in ``sid`` that are in one of ``states`` (by default: open)."""
    return sorted(s for s, c in cards.items()
                  if c.get("parent") == sid and state_of(office, s, c, now) in states)


def unfinished_descendants(cards: Dict[str, Dict[str, Any]], sid: str) -> List[str]:
    """Every session below ``sid`` that is not closed, the deepest first: the order in which a scope is closed."""
    out: List[str] = []
    children_by_parent: Dict[str, List[str]] = {}
    for child_sid, card in cards.items():
        parent_sid = str(card.get("parent") or "")
        if parent_sid:
            children_by_parent.setdefault(parent_sid, []).append(child_sid)
    for children in children_by_parent.values():
        children.sort()

    # Build the adjacency index once: repeatedly scanning every card for each
    # parent made a deep tree quadratic and became a hidden scale ceiling.
    seen = {sid}
    stack: List[Tuple[str, bool]] = [(sid, False)]
    while stack:
        parent, expanded = stack.pop()
        if expanded:
            if parent != sid and cards[parent].get("state") != "done":
                out.append(parent)
            continue
        stack.append((parent, True))
        for kid in reversed(children_by_parent.get(parent, [])):
            if kid not in seen:
                seen.add(kid)
                stack.append((kid, False))
    return out


# --------------------------------------------------------------------------- is this launch inside another run?
class Link(NamedTuple):
    parent: str
    via: str            # flag | env | batch: how the link was established


_NOT_ALNUM = re.compile(r"[\W_]+")
# What starts JINX from a shell: the entry point, the console script, the module.
_LAUNCH = re.compile(r"jinx\.py\b|\bjinx-cli\b|\bjinx\.cli\b", re.I)
_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def task_key(text: Any) -> str:
    """A task as letters and digits only, case-folded: what two spellings of one task (quoted, escaped, wrapped) share."""
    return _NOT_ALNUM.sub("", str(text or "").casefold())


def _card_task(task: Any) -> str:
    """The task as a card keeps it (see ``mail.Office.new_session``)."""
    return " ".join(str(task or "").split())[:200]


def _load_capped(path: Path) -> Any:
    """A YAML file as data; None when it is missing, unreadable, malformed or larger than ``REQUEST_READ_CAP``."""
    try:
        if path.stat().st_size > REQUEST_READ_CAP:
            return None
        return load_yaml_document(path.read_text("utf-8", errors="replace"), Loader=_LOADER)
    except (OSError, ValueError, RecursionError, yaml.YAMLError):
        return None


def _launch_scripts(calls: Iterable[Tuple[Any, Any]]) -> List[str]:
    """The shell scripts among ``(tool name, parameters)`` pairs that start JINX."""
    out: List[str] = []
    for name, params in calls:
        script = params.get("script") if isinstance(params, dict) else None
        if name == "bash_exec" and isinstance(script, str) and _LAUNCH.search(script):
            out.append(script)
    return out


def _unanswered_calls(history: Any) -> List[Tuple[Any, Any]]:
    """``(tool name, input)`` of the newest assistant message that asks for tools none of whose results is there yet.

    The run state keeps the batch in the history of the run, with the full inputs, until its results come back
    (``runner._extract_last_tool_calls`` reads it the same way).
    """
    answered = set()
    for msg in reversed(history if isinstance(history, list) else []):
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        calls: List[Tuple[Any, Any]] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_result":
                answered.add(block.get("tool_use_id"))
            elif block.get("type") == "tool_use" and block.get("id") not in answered:
                calls.append((block.get("name"), block.get("input")))
        if calls:
            return calls
    return []


def pending_launches(office: mail.Office, sid: str) -> List[str]:
    """The shell scripts of the tool batch that ``sid`` is waiting for which start JINX; none when it waits for nothing.

    The batch is the request the runner wrote for the editor: the one place where it is certain what the editor was
    asked to run on behalf of that session. A host that deletes the request before it runs the batch (the loop in the
    README does) leaves the same batch in the run state, and that is read instead.
    """
    base = office.sessions_dir / sid
    data = _load_capped(base / "jinx_request.yaml")
    if isinstance(data, dict) and data.get("type") == "tool_calls":
        calls = data.get("calls")
        return _launch_scripts((c.get("name"), c.get("params")) for c in (calls if isinstance(calls, list) else [])
                               if isinstance(c, dict))
    state = _load_capped(base / "jinx_run_state.yaml")
    if isinstance(state, dict) and state.get("waiting_for") == "tool_calls":
        return _launch_scripts(_unanswered_calls(state.get("history")))
    return []


def find_parent_by_batch(office: mail.Office, cards: Dict[str, Dict[str, Any]], task: str,
                         now: Optional[float] = None) -> Optional[str]:
    """The one session whose pending tool batch starts JINX with this task, or None.

    Only a session that is alive and waits for a tool batch (``waiting: tool_calls`` on its card) can have started a
    run (one that has not been heard from for its lease has lost its editor: a launch is not made its child), and
    only one whose shell script contains a JINX launch *and the words of this task* is taken for the parent. A task
    too short to be told from other text, or two sessions that both qualify, give no answer: an unrelated launch is
    never made a child by a coincidence.
    """
    key = task_key(_card_task(task))[:TASK_KEY_LEN]
    if len(key) < TASK_KEY_MIN:
        return None
    found = [sid for sid, c in cards.items()
             if c.get("state") != "done" and c.get("waiting") == "tool_calls" and _alive(office, sid, c, now)
             and any(key in task_key(script) for script in pending_launches(office, sid))]
    return found[0] if len(found) == 1 else None


def resolve_parent(office: mail.Office, cards: Dict[str, Dict[str, Any]], *, flag: Optional[str],
                   env: Optional[str], task: str, now: Optional[float] = None) -> Optional[Link]:
    """The session this launch runs inside, or None for an independent one.

    ``flag`` (``--parent``) is a statement of the caller: it must name a session that is not closed, or the launch is
    refused. ``env`` (``JINX_PARENT``) can be left over in a shell, so it counts only while that session is alive and
    waits for a tool batch, and is ignored otherwise. Without either, the pending batches are looked at
    (find_parent_by_batch).
    """
    if flag:
        card = cards.get(flag)
        if not card:
            raise Refused(prompts.SCOPE_PARENT_MISSING.format(parent=flag))
        if card.get("state") == "done":
            raise Refused(prompts.SCOPE_PARENT_CLOSED.format(parent=flag, ended=how_ended(card)))
        return Link(flag, "flag")
    if env:
        card = cards.get(env)
        if card and card.get("state") != "done" and card.get("waiting") == "tool_calls" and _alive(office, env, card, now):
            return Link(env, "env")
    parent = find_parent_by_batch(office, cards, task, now)
    return Link(parent, "batch") if parent else None


def admit(office: mail.Office, cards: Dict[str, Dict[str, Any]], task: str, link: Optional[Link],
          now: Optional[float] = None) -> Dict[str, Any]:
    """Record lineage without applying numerical swarm ceilings.

    The one retained refusal is exact recursive repetition of an ancestor task,
    which prevents a task from spawning itself forever without limiting unrelated
    workers, sibling count, project session count or nesting depth.
    """
    now = time.time() if now is None else now
    fields: Dict[str, Any] = {}
    if link is not None:
        parent = cards[link.parent]
        ancestors = chain(cards, link.parent)
        key = task_key(_card_task(task))
        if key:
            for anc in ancestors:
                if task_key(cards[anc].get("task")) == key:
                    raise Refused(prompts.SCOPE_RECURSIVE_TASK.format(parent=anc))
        depth = depth_of(parent) + 1
        fields = {"parent": link.parent, "root": ancestors[-1], "depth": depth, "via": link.via}
    return fields


# --------------------------------------------------------------------------- one step of a session at a time
@contextlib.contextmanager
def step_lock(path: Path, timeout: Optional[float] = 0.0) -> Iterator[bool]:
    """An exclusive lock on the right to advance one session, held for the whole call and freed by the system.

    ``jinx.py`` does one transition per call, and nothing used to stop two calls from doing it at the same moment
    on one session: a double resume, or a command that runs inside a tool batch of the very session it resumes.
    Both would read the same run state and each write its own successor. The lock is an operating-system file lock
    (``flock``, ``msvcrt.locking`` on Windows), so a call that is killed frees it and there is no stale lock to break.

    Yields True when the caller holds the lock, and False when another call kept it for the whole ``timeout``. A lock
    that cannot exist here at all (the file cannot be opened, the platform has no file locks) is not held by anybody
    else: that is warned about and the caller goes ahead, as a single process would. It never raises.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(path, "a+b")
    except OSError as e:
        logger.warning("%s: cannot open the step lock (%s); going on without it", path, e)
        yield True
        return
    held = False
    usable = True
    try:
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                held = True
                break
            except OSError as e:
                if e.errno not in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK):
                    usable = False
                    logger.warning("%s: file locks are not usable here (%s); going on without the step lock", path, e)
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    break
                time.sleep(0.02)
            except ImportError:
                usable = False
                logger.warning("%s: this platform has no file locks; going on without the step lock", path)
                break
        yield held or not usable
    finally:
        if held:
            try:
                if os.name == "nt":
                    import msvcrt
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except (OSError, ImportError):
                pass
        handle.close()


@contextlib.contextmanager
def admission(office: mail.Office) -> Iterator[None]:
    """Serialize concurrent launches until each new session card is durable.

    A fan-out may start any number of child processes at once. Every launcher waits for the same OS lock, checks the
    current session state, and publishes its own card before the next launcher checks. The lock is released by the OS
    when its process exits, so waiting has no stale timeout and cannot let a crowded launch batch skip coordination.
    If the platform cannot provide file locks at all, :func:`step_lock` records that limitation and retains its
    documented single-process fallback.
    """
    with step_lock(office.sessions_dir / ADMIT_LOCK, None):
        yield


# --------------------------------------------------------------------------- closing a scope
def _remove(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as e:
        logger.warning("Could not remove %s: %s", path, e)


def discard_files(office: mail.Office, sid: str) -> None:
    """Removes the request, response and run state of a session: a closed one has no run to resume.

    Its editor is told by ``sessions.open_session`` that it is closed instead of finding half a run.
    """
    for name in _BATCH_FILES:
        _remove(office.sessions_dir / sid / name)


def _close_locked(office: mail.Office, sid: str, ended: str, by: str) -> bool:
    """Closes a session whose step lock the caller holds: its files go, its leases are released, its card says how it ended.

    What it changed in the working tree stays, and so do its round files.
    """
    discard_files(office, sid)
    try:
        office.session(sid).close(ended=ended, closed_by=by, closed_at=mail.utc_iso())
    except (OSError, mail.MailError) as e:
        logger.warning("Could not close session %s: %s", sid, e)
        return False
    return True


def _close_one(office: mail.Office, sid: str, ended: str, by: str, wait: float,
               still: Optional[Callable[[Dict[str, Any]], bool]] = None) -> Optional[bool]:
    """Closes one session from outside: True when it was closed, False when its step is running, None when there is nothing to close.

    Nothing to close: it is closed already, or ``still`` (asked about its card as it is under its step lock) says that
    what made the caller pick it is no longer so. The caller looked at a snapshot of the cards, and the session may have
    been driven since: closing it on the strength of the snapshot would take away the request it has just written.
    """
    with step_lock(office.sessions_dir / sid / LOCK_NAME, wait) as held:
        if not held:
            return False
        card = office.card(sid)
        if not card or card.get("state") == "done":
            return None
        if still is not None and not still(card):
            return None
        return _close_locked(office, sid, ended, by)


def closed_above(office: mail.Office, card: Dict[str, Any]) -> Optional[Tuple[str, Dict[str, Any]]]:
    """The nearest run above the session of ``card`` that is closed, with its card; None when none is (or it is gone).

    Read from the files as they are now: the question is asked when a session is resumed, and a close can have been
    made a moment ago.
    """
    seen: set[str] = set()
    above = str(card.get("parent") or "")
    while above and above not in seen:
        seen.add(above)
        up = office.card(above)
        if not up:
            return None                    # archived: nothing says that it was closed
        if up.get("state") == "done":
            return above, up
        above = str(up.get("parent") or "")
    return None


def orphan_close(office: mail.Office, sid: str, card: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """For the call that holds the step lock of ``sid``: closes it when a run above it is closed. Says how it ended.

    ``close_tree`` leaves open what a call was advancing at that moment, and a launch can be admitted a moment before the
    run it names is closed. Neither goes on: no scope outlives the one it was started in. The session ends here, with the
    runs inside it, as ``close_tree`` would have ended it: ``orphaned`` when the run above completed, ``cancelled`` when it
    was cut short. ``{"ended": ..., "closed_by": ...}``, or None when no run above it is closed.
    """
    above = closed_above(office, card)
    if above is None:
        return None
    parent, up = above
    ended = ORPHANED if str(up.get("ended") or "") in (COMPLETE, DEADLOCK, HARD_CAP) else CANCELLED
    by = f"parent:{parent}"
    close_tree(office, sid, ended=ended, by=by, include_self=False)
    _close_locked(office, sid, ended, by)
    return {"ended": ended, "closed_by": by}


def close_tree(office: mail.Office, sid: str, *, ended: str, by: str, kids_ended: Optional[str] = None,
               include_self: bool = True, wait: float = 1.0) -> Tuple[List[str], List[str]]:
    """Closes the sessions that are open below ``sid`` (deepest first) and, unless ``include_self`` is False, ``sid``.

    Returns ``(closed, busy)``: the ids that were closed now, and those that could not be because a call was
    advancing them for the whole ``wait``. Those stay open, and so does anything started after the snapshot of the
    cards that this works from; each finds that a run above it is closed at its next call, and ends there
    (:func:`orphan_close`). A session that is closed already is not named in either list.
    """
    cards = cards_of(office)
    closed: List[str] = []
    busy: List[str] = []
    targets = [(kid, kids_ended or ended, f"parent:{sid}") for kid in unfinished_descendants(cards, sid)]
    if include_self:
        targets.append((sid, ended, by))
    for target, how, who in targets:
        result = _close_one(office, target, how, who, wait)
        if result:
            closed.append(target)
        elif result is False:
            busy.append(target)
    return closed, busy


def _abandoned(office: mail.Office, card: Dict[str, Any], now: float,
               cards: Optional[Dict[str, Dict[str, Any]]] = None) -> bool:
    """Whether a child is one that nobody drives any more: silent for long, and the run it was started in is not alive.

    With ``cards`` the parent is looked up there (a snapshot), without it in the files as they are.
    """
    parent = str(card.get("parent") or "")
    if not parent or card.get("state") == "done":
        return False
    if now - _num(card.get("hb")) < max(REAP_AFTER_S, 4 * (_num(card.get("lease_s")) or mail.DEFAULT_LEASE_S)):
        return False
    return state_of(office, parent, None if cards is None else cards.get(parent), now) != OPEN


def reap(office: mail.Office, now: Optional[float] = None) -> List[str]:
    """Closes, as ``lost``, the children that nobody drives any more. Safe to run from any process at any time.

    A child whose editor gave up used to stay "unfinished" for up to a week (until archived), and kept a bare call
    from being matched to its session. It is closed only when it has been silent for a long time (at least
    ``REAP_AFTER_S`` and four leases) *and* the run it was started in is not alive either (closed, silent or
    gone): while the parent is alive somebody still may come back for the child. The snapshot of the cards only
    names the candidates. Each is asked again under its own step lock, with its parent read afresh: a child that has
    been driven since (or whose parent has) must not be closed on what the snapshot said.
    """
    now = time.time() if now is None else now
    cards = cards_of(office)
    out: List[str] = []
    for sid, card in cards.items():
        if _abandoned(office, card, now, cards) and _close_one(
                office, sid, "lost", "sweep", 0.0, still=lambda fresh: _abandoned(office, fresh, now)):
            out.append(sid)
    return out


# --------------------------------------------------------------------------- a run that wants to end with open children
def hold_note(office: mail.Office, kids: Sequence[str]) -> str:
    """The one line the model reads in the round whose exit is held back (model-facing text)."""
    shown = "; ".join(f'{k} ("{mail._short(office.card(k).get("task"), 30)}")' for k in kids[:3])
    if len(kids) > 3:
        shown += f"; +{len(kids) - 3} more"
    return prompts.SCOPE_HOLD_NOTE % {"shown": shown, "cmd": office.cmd}


# --------------------------------------------------------------------------- JINX_SESSIONS=0: one shared set of files
_SHARED_WAITING_STATES = frozenset(("llm_generate", "tool_calls", "team"))
_SHARED_LOCK_NAME = ".shared-run.step.lock"


def _read_shared_run_state(path: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Read a complete shared-run lease snapshot, distinguishing absence from damaged or racing state.

    Shared-run files are the only durable copy of the active LLM/tool exchange when sessions are disabled. Treating
    malformed YAML, a scalar document, a missing lease, or a concurrent replacement as an empty run would make a
    later start/close delete the only copy of work. Older state files may contain flow-style YAML, so this safety
    read deliberately remains backward-compatible while all newly written protocol files stay block-style YAML.
    """
    try:
        # Open once and bound the read itself, not just a preceding stat(): a file can
        # be replaced or grow between stat() and read_text(), otherwise turning the
        # safety limit into a TOCTOU check that still permits an unbounded allocation.
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
        descriptor = os.open(path, flags)
        with os.fdopen(descriptor, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                return None, "state is not a regular file"
            if before.st_size > REQUEST_READ_CAP:
                return None, f"state exceeds the {REQUEST_READ_CAP}-byte safety limit"
            raw_bytes = stream.read(REQUEST_READ_CAP + 1)
            after_fd = os.fstat(stream.fileno())
            after_path = path.stat()
        if len(raw_bytes) > REQUEST_READ_CAP:
            return None, f"state exceeds the {REQUEST_READ_CAP}-byte safety limit"

        def identity(st):
            return (
                st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns,
                getattr(st, "st_ctime_ns", 0),
            )

        if (identity(before) != identity(after_fd)
                or identity(after_fd) != identity(after_path)
                or len(raw_bytes) != after_fd.st_size):
            return None, "state changed while it was being read"
        raw = raw_bytes.decode("utf-8")
        data = load_yaml_document(raw, allow_flow=True)
    except FileNotFoundError:
        return None, "state file is absent"
    except (OSError, UnicodeError, ValueError, RecursionError, yaml.YAMLError) as exc:
        return None, str(exc)[:240]

    if not isinstance(data, dict):
        return None, "state document is not a YAML mapping"
    waiting_for = data.get("waiting_for")
    if waiting_for not in _SHARED_WAITING_STATES:
        return None, "state has no recognized waiting_for value"
    updated_at = data.get("updated_at")
    if isinstance(updated_at, bool):
        return None, "state updated_at is not a timestamp"
    try:
        timestamp = float(updated_at)
    except (TypeError, ValueError, OverflowError):
        return None, "state updated_at is not a timestamp"
    if not math.isfinite(timestamp) or timestamp <= 0:
        return None, "state updated_at is not a finite positive timestamp"
    return {"waiting_for": waiting_for, "updated_at": timestamp}, None


def _shared_run_artifacts(run_state: Path) -> Tuple[Path, Path, Path]:
    """The request, response and state that share one run-state directory."""
    parent = run_state.parent
    return (parent / "jinx_request.yaml", parent / "jinx_response.yaml", run_state)


def shared_refusal(run_state: Path, task: str, lease_s: float, force: bool, cmd: str) -> Optional[str]:
    """Why a new task must not start in the shared files right now, or None.

    A shared run is pending while the host owes an LLM response, a tool batch result, or a team hand-off. A new
    task would overwrite the request/response/history for any of those states, not only tool batches. Invalid or
    incomplete state fails closed: the caller must inspect it or explicitly use --force before replacing it.
    """
    if not task or force:
        return None
    request, response, _state = _shared_run_artifacts(run_state)
    if not any(path.exists() for path in (request, response, run_state)):
        return None
    state, error = _read_shared_run_state(run_state)
    if error or state is None:
        return prompts.SCOPE_SHARED_RUN_UNREADABLE.format(path=run_state, command=cmd)
    age = max(0.0, time.time() - state["updated_at"])
    if age >= max(0.0, float(lease_s)):
        return None
    return prompts.SCOPE_SHARED_RUN_REFUSAL % {
        "age": int(age), "cmd": cmd, "waiting_for": state["waiting_for"],
    }


# --------------------------------------------------------------------------- jinx.py --close
def _sessions_off() -> bool:
    """The same rule as ``sessions.enabled()`` (this module cannot import it: it runs before the runner does)."""
    return os.environ.get("JINX_SESSIONS", "1").strip().lower() in ("0", "false", "no", "off")


def close_main(argv: Sequence[str], agent_dir: Path) -> int:
    """``jinx.py --close [id ...] [--force]``: close sessions, with the runs inside them. Prints and returns an exit code.

    A session that is alive (heard from within its lease), or has an open run inside it that is, is closed only
    with ``--force``: closing takes the run away from the editor that drives it. A session that is lost or already
    closed needs no force. With ``JINX_SESSIONS=0`` and no id, the one shared run is closed.
    """
    ap = argparse.ArgumentParser(prog="jinx.py", add_help=False)
    ap.add_argument("--close", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    args, _ = ap.parse_known_args(list(argv))
    ids = [s.strip() for s in (args.close or []) if s.strip()]
    agent_dir = Path(agent_dir)
    root = Path(os.environ.get("JINX_PROJECT_ROOT") or agent_dir.parent).resolve()
    ipc = Path(os.environ.get("JINX_IPC_DIR") or (agent_dir / "ipc"))
    try:
        rel_agent = Path(os.path.relpath(agent_dir, root)).as_posix()
    except ValueError:
        rel_agent = str(agent_dir)
    cmd = mail.jinx_command(rel_agent)

    if _sessions_off():
        return _close_shared(agent_dir, ids, args.force, cmd)
    if not ids:
        print(prompts.SCOPE_CLOSE_USAGE.format(command=cmd))
        return 1
    if not (ipc / "sessions").is_dir():
        print(prompts.NO_SESSIONS_YET)
        return 1
    try:
        office = mail.Office(ipc, label=Path(os.path.relpath(ipc, root)).as_posix(), cmd=cmd)
    except (OSError, ValueError, mail.MailError) as e:
        print(prompts.SCOPE_CANNOT_READ_IPC.format(ipc=ipc, error=e))
        return 1
    code = 0
    for sid in ids:
        cards = cards_of(office)
        card = cards.get(sid)
        if not card:
            print(prompts.SCOPE_NO_SUCH_SESSION.format(session=sid))
            code = 1
            continue
        if card.get("state") == "done":
            print(prompts.SESSION_ALREADY_CLOSED.format(session=sid, ended=how_ended(card)))
            continue
        now = time.time()
        alive = [s for s in [sid] + unfinished_descendants(cards, sid) if state_of(office, s, cards[s], now) == OPEN]
        if alive and not args.force:
            print(prompts.SCOPE_CLOSE_ACTIVE_REFUSAL.format(
                sessions=', '.join(alive), plural='s' if len(alive) == 1 else '',
                lease=int(_num(card.get('lease_s')) or mail.DEFAULT_LEASE_S),
                command=cmd, session=sid,
            ))
            code = 1
            continue
        closed, busy = close_tree(office, sid, ended=CANCELLED, by="user")
        inside = [s for s in closed if s != sid]
        line = prompts.SCOPE_CLOSED_LINE.format(session=sid, ended=CANCELLED)
        if inside:
            line += prompts.SCOPE_CLOSED_WITH.format(sessions=",".join(inside))
        if busy:
            line += prompts.SCOPE_CLOSED_BUSY.format(sessions=",".join(busy))
            code = 1
        print(line)
    return code


def _close_shared(agent_dir: Path, ids: Sequence[str], force: bool, cmd: str) -> int:
    """``--close`` with ``JINX_SESSIONS=0``: end the one shared run without racing a resume."""
    if ids:
        print(prompts.SCOPE_CLOSE_SHARED_IDS)
        return 1
    agent_dir = Path(agent_dir)
    with step_lock(agent_dir / _SHARED_LOCK_NAME, timeout=0.0) as acquired:
        if not acquired:
            print(prompts.SCOPE_SHARED_RUN_BUSY)
            return 1
        files = [agent_dir / name for name in _BATCH_FILES]
        if not any(f.exists() for f in files):
            print(prompts.NO_SHARED_RUN_OPEN)
            return 0
        state_path = agent_dir / "jinx_run_state.yaml"
        state, error = _read_shared_run_state(state_path)
        if (error or state is None) and not force:
            print(prompts.SCOPE_SHARED_RUN_UNREADABLE.format(path=state_path, command=cmd))
            return 1
        try:
            lease = max(30, int(os.environ.get("JINX_LEASE_S", str(mail.DEFAULT_LEASE_S))))
        except (TypeError, ValueError, OverflowError):
            lease = mail.DEFAULT_LEASE_S
        if state is not None:
            age = max(0.0, time.time() - state["updated_at"])
            if state["waiting_for"] in _SHARED_WAITING_STATES and age < lease and not force:
                print(prompts.SCOPE_CLOSE_SHARED_PENDING.format(
                    age=int(age), command=cmd, waiting_for=state["waiting_for"],
                ))
                return 1
        # All three files are removed under the same OS lock used by shared CLI transitions. A forced close is
        # explicit data loss; a malformed state is never interpreted as an old/empty run by default.
        for f in files:
            _remove(f)
        print(prompts.SCOPE_CLOSED_LINE.format(session="-", ended=CANCELLED))
        return 0
