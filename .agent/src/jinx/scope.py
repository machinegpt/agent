# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Session lifecycle, caller lineage, and admission for root-owned split workers.

A JINX run advances through short-lived CLI invocations. Historically, a model could start another JINX run from a
shell command, creating an independent delegation path outside the root coordinator's durable task DAG. New linked
sessions are now admitted only as ``--split-worker`` assignments from a verified root session. Worker prompts alone
are not a security boundary: the host must also enforce per-worker tool denial and block shell-launched CLI/JINX
re-entry. This module records lifecycle and lineage so refused or legacy launches can be handled safely:

``open`` -> ``closed``
    A session is *open* from the moment it is created until ``sessions.end`` closes it, and it is closed exactly once.
    How it ended is on its card (``ended``: ``complete``, ``deadlock``, ``hard_cap``, ``aborted``, ``cancelled``,
    ``orphaned`` or ``lost``) with who closed it (``closed_by``: ``self``, ``parent:<id>``, ``user`` or ``sweep``).
    A session that is not closed and has not been heard from for its lease is *lost*: nobody drives it any more.

lineage
    Legacy lineage fields remain readable for cleanup. A new linked session is admitted only when ``--split-worker``
    is explicitly set and the linked parent card is a root coordinator. ``--parent`` and ``JINX_PARENT`` are evidence
    about the caller, not authorization to create a child; unlinked shell-launched CLI re-entry must be blocked by the
    host adapter in every worker context.

rules (all enforced here, in code)
    * new linked child sessions are admitted only as direct ``--split-worker`` assignments from a root coordinator;
      arbitrary nested JINX launches are refused, and the split queue separately verifies that only such direct
      root workers may claim assignments (manual room peers are not workers),
    * two calls never advance one session at the same moment (:func:`step_lock`), and launches that start together publish
      their session cards one at a time (:func:`admission`),
    * a run that is ready to end waits (a bounded number of rounds) for the children that are still open, and when it
      ends, the children that are left are closed with it (:func:`close_tree`): no scope outlives the one it was
      started in. A child that a call was advancing at that moment, or that was admitted a moment before, finds out
      at its next call and ends there (:func:`orphan_close`),
    * a child that nobody has driven for a long time, whose parent is gone too, is closed as ``lost`` instead of
      staying "unfinished" for a week (:func:`reap`).

This module decides when a model-facing notice is needed, but the wording of every such notice is defined in the
built-in prompt catalog in ``prompts.py``. The model sees it only when a rule actually acts: as the output of a refused command, or as one
line of the round in which an exit is held back.

The module needs nothing but ``mail.py``, so ``jinx.py --close`` runs without the runner, as ``--peek`` does.
"""
from __future__ import annotations

import contextlib
import logging
import math
import os
import re
import shlex
import ntpath
import stat
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, NamedTuple, Optional, Sequence, Tuple

import yaml

from .yamlutil import load_yaml_document

from . import errors, mail, prompts
from .config import (
    LEASE_S,
    SESSIONS_ENABLED,
    SCOPE_REAP_AFTER_S as REAP_AFTER_S,
    SCOPE_REQUEST_READ_CAP as REQUEST_READ_CAP,
    TASK_KEY_MIN,
    TASK_KEY_LEN,
)
from .locking import process_lock
from .pathutil import is_link_or_reparse_point, relative_posix
from .fileops import read_bytes

logger = logging.getLogger("jinx.scope")

# Legacy protocol.scope and card limit fields are ignored, admission enforces only
# parent and ancestor-task rules. The normalized task-key bounds are configurable
# in config.py so all operational limits have one source of truth.
LOCK_NAME = mail.SESSION_STEP_LOCK_NAME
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
    """Read only ``sid`` and its ancestors, missing cards and malformed cycles stop the walk."""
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
    """``value`` as a number, ``default`` for what a card should never hold (a hand-edited or damaged card)."""
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def _alive(office: mail.Office, sid: str, card: Dict[str, Any], now: Optional[float] = None) -> bool:
    """Whether the session was heard from within its lease. A card that cannot tell it says no."""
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
    value = card.get("depth")
    if isinstance(value, bool):
        return 0
    try:
        if isinstance(value, float) and not value.is_integer():
            return 0
        return max(0, int(value or 0))
    except (TypeError, ValueError, OverflowError):
        return 0


def how_ended(card: Dict[str, Any]) -> str:
    """``cancelled by user``, ``orphaned by parent s1``, ``complete``: how a closed session ended, in words."""
    ended = str(card.get("ended") or "finished").replace("_", " ")
    by = str(card.get("closed_by") or "")
    if by in ("", "self"):
        return ended
    return prompts.SCOPE_ENDED_BY.format(state=ended, actor=by.replace(":", " "))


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
_JINX_EXECUTABLES = frozenset(("jinx", "jinx.exe", "jinx-cli", "jinx-cli.exe"))
_PYTHON_EXECUTABLE = re.compile(r"^(?:python(?:[0-9]+(?:\.[0-9]+)*)?|py)(?:\.exe)?$", re.I)
_SHELL_WRAPPERS = frozenset(("bash", "sh", "zsh", "cmd", "cmd.exe", "powershell", "pwsh"))
_COMMAND_PREFIXES = frozenset(("&", "command", "exec", "nohup", "time", "sudo", "nice"))


def _basename(token: str) -> str:
    """Portable executable basename for POSIX and Windows command strings."""
    return ntpath.basename(token.replace("/", "\\")).casefold()


def _shell_commands(script: str) -> List[List[str]]:
    """Tokenize top-level shell commands without treating argument text as an executable."""
    try:
        lexer = shlex.shlex(script, posix=True, punctuation_chars=";&|")
        lexer.whitespace_split = True
        lexer.commenters = "#"
        commands: List[List[str]] = []
        current: List[str] = []
        for token in lexer:
            if token and all(char in ";&|" for char in token):
                if current:
                    commands.append(current)
                    current = []
            else:
                current.append(token)
        if current:
            commands.append(current)
        return commands
    except (ValueError, TypeError):
        return []


def _command_starts_jinx(argv: Sequence[str], *, depth: int = 0) -> bool:
    """Recognize a real JINX executable/module invocation, not a mention in arguments."""
    if not argv or depth > 3:
        return False
    args = list(argv)
    while args:
        name = _basename(args[0])
        if name in _COMMAND_PREFIXES:
            args.pop(0)
            continue
        if name == "env":
            args.pop(0)
            while args and (args[0].startswith("-") or ("=" in args[0] and not args[0].startswith("="))):
                args.pop(0)
            continue
        if name in ("uv", "poetry", "pipenv", "pdm", "rye", "pipx"):
            args.pop(0)
            if args and args[0].casefold() in ("run", "exec"):
                args.pop(0)
            continue
        if name in _SHELL_WRAPPERS:
            for index, token in enumerate(args[1:], 1):
                if token in ("-c", "-lc", "/c", "-command", "-Command") and index + 1 < len(args):
                    nested = args[index + 1]
                    return any(_command_starts_jinx(command, depth=depth + 1)
                               for command in _shell_commands(nested))
            return False
        if name in _JINX_EXECUTABLES or name == "jinx.py":
            return True
        if _PYTHON_EXECUTABLE.fullmatch(name):
            for index, token in enumerate(args[1:], 1):
                if token == "-m" and index + 1 < len(args):
                    return args[index + 1].casefold() in ("jinx", "jinx.cli")
                if _basename(token) == "jinx.py":
                    return True
            return False
        # A Python launcher can be invoked through the Windows `py -3.x` form;
        # other executables mentioning jinx in flags or filenames are not launches.
        return False
    return False


def task_key(text: Any) -> str:
    """A task as letters and digits only, case-folded: what two spellings of one task (quoted, escaped, wrapped) share."""
    return _NOT_ALNUM.sub("", str(text or "").casefold())


def _card_task(task: Any) -> str:
    """The task as a card keeps it (see ``mail.Office.new_session``)."""
    return " ".join(str(task or "").split())


def _load_capped(path: Path) -> Any:
    """A YAML file as data. None when it is missing, unreadable, malformed or larger than ``REQUEST_READ_CAP``."""
    try:
        if is_link_or_reparse_point(path):
            return None
        raw = read_bytes(path, REQUEST_READ_CAP)
        return load_yaml_document(raw, max_bytes=REQUEST_READ_CAP)
    except (OSError, ValueError, RecursionError, yaml.YAMLError):
        return None


def _launch_scripts(calls: Iterable[Tuple[Any, Any]]) -> List[str]:
    """Return only shell scripts containing an actual JINX command invocation."""
    out: List[str] = []
    for name, params in calls:
        script = params.get("script") if isinstance(params, dict) else None
        if name == "bash_exec" and isinstance(script, str):
            if any(_command_starts_jinx(command) for command in _shell_commands(script)):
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
    """The shell scripts of the tool batch that ``sid`` is waiting for which start JINX, none when it waits for nothing.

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
    """Identify the calling session for admission checks, or return None for an independent launch.

    ``flag`` (``--parent``) and ``env`` (``JINX_PARENT``) are caller evidence only; they do not grant permission to
    create a child. A linked worker must separately pass ``sessions._validate_split_parent`` with ``--split-worker``
    and a root-coordinator parent. Without an explicit hint, pending batches are inspected by
    :func:`find_parent_by_batch` so an unapproved nested launch can be refused rather than admitted.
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


def admit(cards: Dict[str, Dict[str, Any]], task: str, link: Optional[Link]) -> Dict[str, Any]:
    """Record lineage for a root-assigned split worker.

    Authorization is checked by ``sessions._validate_split_parent`` before this
    helper is called. This function only records ancestry and blocks exact task
    recursion as a secondary consistency guard.
    """
    fields: Dict[str, Any] = {}
    if link is not None:
        parent = cards[link.parent]
        ancestors = chain(cards, link.parent)
        key = task_key(_card_task(task))
        legacy_key = task_key(" ".join(str(task or "").split())[:200])
        if key:
            for anc in ancestors:
                anc_key = task_key(cards[anc].get("task"))
                if anc_key == key or (legacy_key and anc_key == legacy_key):
                    raise Refused(prompts.SCOPE_RECURSIVE_TASK.format(parent=anc))
        depth = depth_of(parent) + 1
        fields = {"parent": link.parent, "root": ancestors[-1], "depth": depth, "via": link.via}
    return fields


# --------------------------------------------------------------------------- one step of a session at a time
@contextlib.contextmanager
def step_lock(path: Path, timeout: Optional[float] = 0.0) -> Iterator[bool]:
    """Exclusively own one session transition, failing closed if locking is unavailable."""
    is_session_lock = path.name == LOCK_NAME and bool(mail._SID_RE.fullmatch(path.parent.name))
    if not is_session_lock:
        with process_lock(path, timeout) as held:
            if not held:
                logger.warning(errors.LOG_MESSAGES['scope.s_session_step_lock'], path)
            yield held
        return

    session_dir = path.parent
    sessions_dir = session_dir.parent
    office_root = sessions_dir.parent
    sid = session_dir.name
    card_path = session_dir / "card.yaml"
    stable_lock_path = mail.session_step_lock_path(sessions_dir, sid)

    def layout_is_safe() -> bool:
        try:
            if any(is_link_or_reparse_point(candidate) for candidate in (
                office_root, sessions_dir, session_dir, path, card_path, stable_lock_path,
            )):
                return False
            if not office_root.is_dir() or not sessions_dir.is_dir():
                return False
            if not session_dir.is_dir() or not card_path.is_file():
                return False
            session_dir.resolve(strict=True).relative_to(sessions_dir.resolve(strict=True))
            return True
        except (OSError, RuntimeError, ValueError):
            return False

    # Use a sibling lock file: Windows does not permit renaming a directory while
    # an open file handle inside that directory is held by FileLock. The archiver
    # uses this exact same path, serialising transitions without locking the folder
    # that it needs to move.
    if not layout_is_safe():
        logger.warning(errors.LOG_MESSAGES['scope.s_session_step_lock'], path)
        yield False
        return

    with process_lock(stable_lock_path, timeout, create_parent=False) as held:
        if held and not layout_is_safe():
            held = False
        if not held:
            logger.warning(errors.LOG_MESSAGES['scope.s_session_step_lock'], path)
        yield held


@contextlib.contextmanager
def admission(office: mail.Office) -> Iterator[None]:
    """Serialize concurrent launches until each new session card is durable.

    A fan-out may start any number of child processes at once. Every launcher waits for the same OS lock, checks the
    current session state, and publishes its own card before the next launcher checks. The lock is released by the OS
    when its process exits, so waiting has no stale timeout and cannot let a crowded launch batch skip coordination.
    If the lock cannot be acquired, admission is refused rather than publishing an uncoordinated session card.
    """
    with step_lock(office.sessions_dir / ADMIT_LOCK, None) as held:
        if not held:
            raise Refused(errors.ERROR_MESSAGES['scope.admission_lock'])
        yield


# --------------------------------------------------------------------------- closing a scope
def _remove(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as e:
        logger.warning(errors.LOG_MESSAGES['scope.not_remove_s_s'], path, e)


def discard_files(office: mail.Office, sid: str) -> None:
    """Removes the request, response and run state of a session: a closed one has no run to resume.

    Its editor is told by ``sessions.open_session`` that it is closed instead of finding half a run.
    """
    for name in _BATCH_FILES:
        _remove(office.sessions_dir / sid / name)


def _close_locked(office: mail.Office, sid: str, ended: str, by: str) -> bool:
    """Closes a session whose step lock the caller holds: its IPC files go, its coordination claims are released, and its card records how it ended.

    What it changed in the working tree stays, and so do its round files.
    """
    discard_files(office, sid)
    try:
        office.session(sid).close(ended=ended, closed_by=by, closed_at=mail.utc_iso())
    except (OSError, mail.MailError) as e:
        logger.warning(errors.LOG_MESSAGES['scope.not_close_session_s'], sid, e)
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
    """The nearest run above the session of ``card`` that is closed, with its card. None when none is (or it is gone).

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
    cards that this works from. Each finds that a run above it is closed at its next call, and ends there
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
    shown = ", ".join(f'{k} ("{mail._short(office.card(k).get("task"), 30)}")' for k in kids[:3])
    if len(kids) > 3:
        shown += f", +{len(kids) - 3} more"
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
        if is_link_or_reparse_point(path):
            return None, prompts.SCOPE_STATE_NOT_REGULAR_FILE
        # Open once and bound the read itself, not just a preceding stat(): a file can
        # be replaced or grow between stat() and read_text(), otherwise turning the
        # safety limit into a TOCTOU check that still permits an unbounded allocation.
        flags = (os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
                 | getattr(os, "O_NOFOLLOW", 0))
        descriptor = os.open(path, flags)
        with os.fdopen(descriptor, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                return None, prompts.SCOPE_STATE_NOT_REGULAR_FILE
            if before.st_size > REQUEST_READ_CAP:
                return None, prompts.SCOPE_STATE_TOO_LARGE.format(limit=REQUEST_READ_CAP)
            raw_bytes = stream.read(REQUEST_READ_CAP + 1)
            after_fd = os.fstat(stream.fileno())
            after_path = path.stat()
            if is_link_or_reparse_point(path):
                return None, prompts.SCOPE_STATE_CHANGED_DURING_READ
        if len(raw_bytes) > REQUEST_READ_CAP:
            return None, prompts.SCOPE_STATE_TOO_LARGE.format(limit=REQUEST_READ_CAP)

        def identity(st):
            return (
                st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns,
                getattr(st, "st_ctime_ns", 0),
            )

        if (identity(before) != identity(after_fd)
                or identity(after_fd) != identity(after_path)
                or len(raw_bytes) != after_fd.st_size):
            return None, prompts.SCOPE_STATE_CHANGED_DURING_READ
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
    return not SESSIONS_ENABLED


def close_main(argv: Sequence[str], agent_dir: Path) -> int:
    """``jinx.py --close [id ...] [--force]``: close sessions, with the runs inside them. Prints and returns an exit code.

    A session that is alive (heard from within its lease), or has an open run inside it that is, is closed only
    with ``--force``: closing takes the run away from the editor that drives it. A session that is lost or already
    closed needs no force. With ``JINX_SESSIONS=0`` and no id, the one shared run is closed.
    """
    from .cli import parse_close_args
    args = parse_close_args(argv)
    ids = [s.strip() for s in (args.close or []) if s.strip()]
    agent_dir = Path(agent_dir)
    root = Path(os.environ.get("JINX_PROJECT_ROOT") or agent_dir.parent).resolve()
    ipc = Path(os.environ.get("JINX_IPC_DIR") or (agent_dir / "ipc"))
    try:
        rel_agent = relative_posix(agent_dir, root)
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
        office = mail.Office(ipc, label=relative_posix(ipc, root), cmd=cmd)
    except (OSError, ValueError, mail.MailError) as e:
        print(errors.ERROR_MESSAGES["ipc.cannot_read"].format(ipc=ipc, error=e))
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
        lease = LEASE_S
        if state is not None:
            age = max(0.0, time.time() - state["updated_at"])
            if state["waiting_for"] in _SHARED_WAITING_STATES and age < lease and not force:
                print(prompts.SCOPE_CLOSE_SHARED_PENDING.format(
                    age=int(age), command=cmd, waiting_for=state["waiting_for"],
                ))
                return 1
        # All three files are removed under the same OS lock used by shared CLI transitions. A forced close is
        # explicit data loss. A malformed state is never interpreted as an old/empty run by default.
        for f in files:
            _remove(f)
        print(prompts.SCOPE_CLOSED_LINE.format(session="-", ended=CANCELLED))
        return 0
