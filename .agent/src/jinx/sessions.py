# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX End User License Agreement (EULA): the LICENSE.md file
# at the root of the JINX repository (https://github.com/machinegpt/agent), and in the `.agent` folder of
# a project where JINX is installed. It is free for personal, educational and non-commercial use,
# including non-commercial research; commercial use needs a commercial license (section 2 of the EULA).
# ==============================================================================
"""Several JINX sessions in one project at the same time.

Without this module every process shares one set of files in ``.agent/`` (the request,
the response, the run state, the state manifest), so two editors that start JINX at once
wipe each other's work. Here each session gets a directory of its own,

    .agent/ipc/sessions/<sid>/   jinx_request.yaml, jinx_response.yaml, jinx_run_state.yaml,
                                 JINX.yaml, mailbox, outbox, a .mbox and a .yaml per round

and the sessions talk to each other through ``mail.py``: they see who else is running, take
exclusive write leases on files, and exchange short YAML messages.

The runner is the only caller. Most functions return model-facing diagnostics or do bookkeeping.
Critical file and session transitions fail closed: if the runtime cannot verify a path lease or
session lock, the operation is refused instead of being dispatched without coordination. Non-critical
observability failures are logged and may omit a digest or diagnostic, but never grant write access.
"""

import contextlib
import logging
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from .yamlutil import load_yaml_document

from . import export, identity, mail, prompts, scope, selfpatch, split, team
from .pathutil import relative_posix
from .state import AGENT_DIR
from .config import (
    LEASE_S, SESSIONS_ENABLED, MAIL_NUDGE_TTL_S, MAIL_NUDGE_MAX, SHELL_STALE_S,
    SHELL_UNATTRIBUTED_CAP, SHELL_ADOPT_CAP, SHELL_APPEND_CAP,
    SHELL_WATCH_BUDGET_S, SHELL_SCRIPT_KEEP_CHARS, RECENT_READS, MAX_TOUCHED,
    TEAM_SWARM_MEMBER_LIMIT,
)

logger = logging.getLogger("jinx.sessions")

# Names of the files the editor reads and writes: unchanged, only their directory differs.
REQUEST_NAME = "jinx_request.yaml"
RESPONSE_NAME = "jinx_response.yaml"
RUN_STATE_NAME = "jinx_run_state.yaml"
MANIFEST_NAME = "JINX.yaml"

# Pseudo-path claimed by whoever edits JINX's own source. The self-patch gate compares the whole
# source tree with one baseline, so two sessions editing it at once would revert each other.
FRAMEWORK_CLAIM = ".agent/src/jinx"

# Shell commands change files without telling anybody which. Around a batch that runs one, the tree is
# compared before and after (git status), and what changed is attributed to the round. The other sessions
# learn from the card whether such a batch is out (``shell``: when it began) and when the last one ended
# (``shell_ended``), which is how they tell whether they overlapped it.


# What `git` commands throw away other sessions' uncommitted work. Best effort: it is a pattern, not a sandbox.
_DESTRUCTIVE_GIT = re.compile(
    r"\bgit\b(?:\s+-C\s+\S+)?\s+(?:"
    r"reset\b[^;&|\n]*--hard"
    r"|clean\b[^;&|\n]*(?:\s-[a-zA-Z]*f|\s--force)"
    r"|stash\b(?!\s+(?:list|show)\b)"
    r"|checkout\b[^;&|\n]*(?:\s-f\b|\s--force\b|\s(?:--\s+)?\.(?=\s|$|[;&|]))"
    r"|restore\b[^;&|\n]*\s\.(?=\s|$|[;&|])"
    r")"
)
_SAFE_SPLIT_SHELL = re.compile(
    r"^(?:git\s+(?:status|diff|log|show)\b|rg\b|codegraph\s+explore\b|"
    r"Get-Content\b|cat\b|type\b)[^;&|<>\x60$\r\n]*$", re.IGNORECASE
)

class SessionError(Exception):
    """A problem with the way the session was asked for; the message is for the person at the CLI."""


def enabled() -> bool:
    """Multi-session mode is the default; JINX_SESSIONS=0 restores the single shared set of files."""
    return SESSIONS_ENABLED


def ipc_dir() -> Path:
    """The folder of the sessions' files: ``JINX_IPC_DIR``, else ``.agent/ipc``."""
    return Path(os.environ.get("JINX_IPC_DIR") or (AGENT_DIR / "ipc"))


def project_root() -> Path:
    """The project folder: ``JINX_PROJECT_ROOT``, else the parent of ``.agent``."""
    return Path(os.environ.get("JINX_PROJECT_ROOT") or AGENT_DIR.parent).resolve()


def export_dir() -> Path:
    """Where the rounds of a finished run are collected (export.py)."""
    return AGENT_DIR / export.EXPORT_DIR


class Context:
    """The session this process serves: its mail session, its round, and where its files are."""

    def __init__(self, office: mail.Office, session: mail.Session):
        """``office``: the post office of the project. ``session``: the mail session that this process serves."""
        self.office = office
        self.session = session
        self.sid = session.sid
        self.dir = session.dir
        self.root = project_root()
        self.request = self.dir / REQUEST_NAME
        self.response = self.dir / RESPONSE_NAME
        self.run_state = self.dir / RUN_STATE_NAME
        self.manifest = self.dir / MANIFEST_NAME
        self.pending_digest: Optional[mail.Digest] = None
        self.pending_notes: List[str] = []           # outbox problems, reported once next to the digest
        self.briefing: Optional[Dict[str, Any]] = None   # what a session that joined another is told once (team.briefing)
        self.briefing_pending = False                # ... it is in a request that has not been written out yet
        self.resume_cmd = ""                         # what the editor runs to call this session again
        self.others = 0                              # live sessions besides this one when this call began
        self.parent = ""                             # the session this run was started inside (scope.py), or ""
        self.depth = 0                               # how many runs deep it is nested
        self.split_team = ""
        self.split_task = ""
        self.split_files: List[str] = []
        self.split_assignment: Dict[str, Any] = {}
        self._round: Optional[mail.Round] = None

    @property
    def round(self) -> mail.Round:
        """The mail round of this session (made on first use)."""
        if self._round is None:
            tmp = self.dir / "tmp"
            tmp.mkdir(exist_ok=True)
            self._round = mail.Round(self.session, self.root, tmp)
        return self._round

    def rel(self, path: Path) -> str:
        """``path`` as the editor should write it: relative to the project when it lies inside it."""
        return relative_posix(path, self.root)

    @property
    def outbox_rel(self) -> str:
        """The outbox of this session, written as ``rel`` writes a path."""
        return self.rel(self.session.outbox)


def _office() -> mail.Office:
    """The post office of this project: its folder, its label for the model, and the command that calls JINX again."""
    root = ipc_dir()
    try:
        label = relative_posix(root, project_root())
        agent = relative_posix(AGENT_DIR, project_root())
    except ValueError:
        label, agent = str(root), str(AGENT_DIR)
    # `cmd` is how the model is told to call JINX again: `/jinx` when the editor's own command started it (--via), else
    # the long command (mail.jinx_command). It is what resumes a session, looks at another one (--peek) or joins it.
    return mail.Office(root, label=label, cmd=mail.jinx_command(agent))


def _lease() -> int:
    """The seconds a heartbeat of a session holds: ``JINX_LEASE_S`` (at least 30), else the default."""
    return LEASE_S


def _active(office: mail.Office) -> List[str]:
    """Sessions that have an unfinished run: their run state is the flag, as in single-session mode."""
    out = []
    for sid in office.session_ids():
        if (office.sessions_dir / sid / RUN_STATE_NAME).exists():
            out.append(sid)
    return out


def _seed(ctx: Context, office: mail.Office) -> None:
    """A manifest a person configured seeds every new session; old finished sessions are tidied away."""
    base = AGENT_DIR / MANIFEST_NAME
    if base.is_file():
        try:
            shutil.copyfile(base, ctx.manifest)
        except OSError as e:
            logger.warning(prompts.LOG_MESSAGES['sessions.not_seed_s_s'], ctx.manifest, base, e)
    try:
        for sid in scope.reap(office):             # runs started inside others that nobody drives any more
            logger.info(prompts.LOG_MESSAGES['sessions.session_s_closed_as'], sid)
    except (OSError, ValueError, TypeError, mail.MailError) as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.not_look_abandoned_runs'], e)
    office.sweep()


def _unfinished(office: mail.Office) -> str:
    """The unfinished sessions as one line of text for an error: id, round and what each was asked."""
    return ", ".join(f"{s} (r{office.card(s).get('round') or 0}: {(office.card(s).get('task') or '')[:40]})"
                     for s in _active(office))


def _idle_help_target(office: mail.Office, exclude: Optional[str] = None) -> Optional[str]:
    """Pick another active session this idle agent can help, or None.

    Used when an agent is started with no task: instead of failing, it joins an
    unfinished peer so idle agents contribute to active work. Deterministic:
    prefer lower round, then session id.
    """
    candidates = []
    for sid in _active(office):
        if sid == exclude:
            continue
        card = office.card(sid)
        if not office.alive(sid, card):
            # `_active` only says a run-state file exists; a session nobody has driven for its lease is not a
            # peer to join. Joining it would brief a helper about work that is not being advanced.
            continue
        candidates.append((int(card.get("round") or 0), sid))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][1]


def _resolve_bare(office: mail.Office, who: List[str]) -> mail.Session:
    """The session of a call that names none: the only unfinished one, or the one this editor has been using.

    The editor is recognised by the fingerprint its earlier calls left on the session (see identity.py). If
    any unfinished session has none, or the caller matches no session or several, nothing is guessed: giving
    one editor another's session would hand it that session's task and files.
    """
    active = _active(office)
    if not active:
        raise SessionError(prompts.SESSION_TASK_REQUIRED)
    if len(active) == 1:
        return office.session(active[0])
    marks = {s: [str(t) for t in (office.card(s).get("who") or [])] for s in active}
    if all(marks.values()):
        sid, _ = identity.identify(who, marks)
        if sid:
            return office.session(sid)
    raise SessionError(prompts.SEVERAL_SESSIONS % (_unfinished(office), office.cmd))


def _auto_join_idle(office: mail.Office, who: List[str], explicit_session: Optional[str] = None) -> Optional[Context]:
    """If this agent has no task, join an active peer so idle agents help by default.

    Returns a Context for a new helper session, or None when there is no peer to
    help or identity is ambiguous for an explicit non-existent resume attempt.
    """
    target = _idle_help_target(office, exclude=explicit_session)
    if not target:
        return None
    return _join(office, target, None, None, who)


def _join(office: mail.Office, host: str, task: Optional[str], session_id: Optional[str], who: List[str]) -> Context:
    """A new session that joins ``host`` to help: same team, its own files, a briefing about the host."""
    hcard = office.card(host) if mail._SID_RE.match(host) else {}
    if not hcard:
        raise SessionError(prompts.SESSION_JOIN_MISSING.format(session=host, unfinished=_unfinished(office) or "none"))
    if hcard.get("state") == "done":
        raise SessionError(prompts.SESSION_JOIN_CLOSED.format(session=host, command=office.cmd))
    if session_id and (office.sessions_dir / session_id).exists():
        raise SessionError(prompts.SESSION_ALREADY_EXISTS.format(session=session_id))
    text = " ".join((task or "").split()) or prompts.SESSION_HELP_TASK.format(session=host, task=hcard.get("task") or "").strip()
    with scope.admission(office):
        scope.admit(office, {}, text, None)  # a joined helper has no lineage; session ceilings are disabled
        sess = office.new_session(text, sid=session_id or None, editor=os.environ.get("JINX_EDITOR", ""),
                                  lease_s=_lease(), room=hcard.get("room") or host, who=who)
    ctx = Context(office, sess)
    _seed(ctx, office)
    try:
        ctx.briefing = team.briefing(office, project_root(), host, office.cmd)
    except (OSError, ValueError, mail.MailError) as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.not_prepare_briefing_about'], host, e)
    try:
        sess.send(host, "tell", prompts.TEAM_JOINED_SUMMARY.format(session=sess.sid, task=mail._short(text, 100)))
    except (OSError, mail.MailError) as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.not_tell_s_s'], host, sess.sid, e)
    return ctx


def _lineage_room(office: mail.Office, lineage: Dict[str, Any]) -> Optional[str]:
    """Return the parent's shared room for a nested run; independent runs keep their own room.

    ``root`` describes ancestry, while ``room`` describes the actual collaboration group. They
    are not always the same: a helper can join an existing room without becoming its root. The
    direct parent's room is therefore the source of truth for every nested launch.
    """
    parent = str(lineage.get("parent") or "")
    if not parent:
        return None
    card = office.card(parent)
    return str(card.get("room") or lineage.get("root") or parent)


def _lineage(office: mail.Office, task: str, parent: Optional[str]) -> Dict[str, Any]:
    """The lineage fields for the card of a new session (``parent``, ``root``, ``depth``, ``via``); {} for an independent one.

    Raises ``scope.Refused`` only when the launch repeats an ancestor task and would recurse indefinitely. Child count,
    nesting depth and project-wide session count have no numeric ceiling. ``parent`` is ``--parent``; ``JINX_PARENT`` is
    read here too (see scope.resolve_parent).
    """
    env_parent = (os.environ.get("JINX_PARENT") or "").strip() or None
    if env_parent and not mail._SID_RE.fullmatch(env_parent):
        env_parent = None
    if parent:
        # Split workers and explicit child launches already know their parent. Reading every
        # project card for each worker made a large fan-out quadratic in the session count.
        cards = scope.ancestry_cards(office, parent)
    elif env_parent:
        # Dynamic launch scripts often identify their caller only through JINX_PARENT.
        # When that exact caller is live and waiting, its ancestry is enough; otherwise keep
        # the full project scan so unambiguous pending-batch discovery remains available.
        hinted = office.card(env_parent)
        try:
            hinted_is_parent = bool(
                hinted
                and hinted.get("state") != "done"
                and hinted.get("waiting") == "tool_calls"
                and office.alive(env_parent, hinted)
            )
        except (OSError, TypeError, ValueError, OverflowError):
            hinted_is_parent = False
        if hinted_is_parent:
            cards = scope.ancestry_cards(office, env_parent)
        else:
            cards = scope.cards_of(office)
            env_parent = None
    else:
        # Without a trustworthy hint, implicit batch discovery must inspect the project:
        # exactly one live waiting caller is required before JINX may infer lineage.
        cards = scope.cards_of(office)
    link = scope.resolve_parent(office, cards, flag=parent, env=env_parent, task=task)
    return scope.admit(office, cards, task, link)


def _hold(ctx: Context, hold: Optional[contextlib.ExitStack]) -> None:
    """Takes the step lock of the session before anything is written to its card, and keeps it until ``hold`` closes.

    One call advances a session at a time (scope.step_lock), and a call that finds the lock taken must change nothing,
    not even the heartbeat. Raises ``scope.Busy`` when another call holds it.
    """
    if hold is not None and not hold.enter_context(scope.step_lock(ctx.dir / scope.LOCK_NAME)):
        raise scope.Busy(ctx.sid)


def open_session(task: Optional[str], session_id: Optional[str], join: Optional[str] = None,
                 parent: Optional[str] = None, ambient: bool = False,
                 hold: Optional[contextlib.ExitStack] = None, split_worker: bool = False) -> Context:
    """Finds or creates the session for this invocation.

    The launch command is the same for every agent. A task starts a new session (``join`` makes it a helper
    in the team of another one; ``parent`` says it runs inside that session, see scope.py). Without a task the
    session is the one named with ``--session`` (or JINX_SESSION); with neither, the session the runtime
    recognises as this editor's, which is the only unfinished one when there is just one.

    ``ambient`` says that ``session_id`` came from the JINX_SESSION environment variable and not from ``--session``.
    An environment is inherited by everything that runs below it, so a task that is started there is not a request to
    resume (or to name) the session the variable names: when that session exists, the task starts a new one.

    ``hold`` is the ExitStack of the process: the step lock of the session is taken on it (see :func:`_hold`).

    Raises ``scope.Refused`` for a launch the scope rules do not allow, ``scope.Closed`` for the resume of a
    session that is closed and ``scope.Busy`` for one that another call is advancing.
    """
    if split_worker and (not task or not parent or join):
        raise SessionError(prompts.SESSION_SPLIT_PARENT_REQUIRED)
    try:
        office = _office()
    except (OSError, mail.MailError) as e:
        raise SessionError(prompts.SESSION_IPC_OPEN_FAILED.format(ipc_dir=ipc_dir(), error=e)) from e
    who = identity.fingerprint()
    fresh = True
    try:
        if join:
            ctx = _join(office, join, task, session_id, who)
            _hold(ctx, hold)
        elif task:
            if session_id and (office.sessions_dir / session_id).exists():
                if not ambient:
                    raise SessionError(prompts.SESSION_ALREADY_EXISTS.format(session=session_id))
                logger.info(prompts.LOG_MESSAGES['sessions.jinx_session_s_names'], session_id)
                session_id = None
            with scope.admission(office):        # serialize card publication; admission no longer applies a count ceiling
                extra = _lineage(office, task, parent)
                # A child keeps its private session directory but joins the parent's room. This
                # makes nested workers visible to the same board and reachable via to: room.
                room = _lineage_room(office, extra)
                sess = office.new_session(task, sid=session_id or None, editor=os.environ.get("JINX_EDITOR", ""),
                                          lease_s=_lease(), room=room, who=who, extra=extra)
            ctx = Context(office, sess)
            _hold(ctx, hold)
            _seed(ctx, office)
            if split_worker:
                parent_sid = str(ctx.session.card().get("parent") or "")
                if not parent_sid:
                    ctx.session.close(ended=scope.ABORTED, closed_by="self", closed_at=mail.utc_iso())
                    raise SessionError(prompts.SESSION_SPLIT_PARENT_INVALID)
                try:
                    assignment = split.claim_next(office, parent_sid, ctx.session)
                except split.SplitError as e:
                    ctx.session.close(ended=scope.ABORTED, closed_by="self", closed_at=mail.utc_iso())
                    raise SessionError(prompts.SESSION_SPLIT_CLAIM_FAILED.format(error=e)) from e
                if assignment is None:
                    ctx.session.close(ended=scope.ABORTED, closed_by="self", closed_at=mail.utc_iso())
                    raise SessionError(prompts.SESSION_SPLIT_NO_READY_TASK)
                ctx.split_team = parent_sid
                ctx.split_task = str(assignment["id"])
                ctx.split_files = list(assignment["files"])
                ctx.split_assignment = assignment
        else:
            fresh = False
            if session_id:
                try:
                    sess = office.session(session_id)
                except mail.MailError as e:
                    # Do not silently turn an explicit resume into a different helper session.
                    raise SessionError(prompts.SESSION_RESUME_FAILED.format(error=e, unfinished=_unfinished(office) or "none")) from e
                ctx = Context(office, sess)
                _hold(ctx, hold)
                try:
                    _require_open(ctx)
                except scope.Closed:
                    # An explicit resume of a closed session must not silently become a new helper
                    # in another room: pending responses would be lost and awaited asks would target a dead id.
                    raise
            else:
                # Idle agent with no task: help an active peer by joining, not by resuming its session.
                ctx = _auto_join_idle(office, who)
                if ctx is not None:
                    _hold(ctx, hold)
                    return _finish(ctx, who, True)
                sess = _resolve_bare(office, who)
                ctx = Context(office, sess)
                _hold(ctx, hold)
                _require_open(ctx)
    except mail.MailError as e:
        raise SessionError(str(e)) from e
    return _finish(ctx, who, fresh)


def _require_open(ctx: Context) -> None:
    """A session that is closed (finished, cancelled with its parent, closed by hand) cannot be resumed.

    Closed is closed, whatever files are left: a run state that outlived the close (the process was killed between
    marking the card and removing its files) must not bring the session back, so it is removed here instead of
    being resumed. The same goes for a session whose parent run is closed: it is closed now, with the runs inside it
    (``scope.orphan_close``), which is how a child that a call was advancing when its parent ended finds out.
    """
    card = ctx.session.card()
    ended = {k: card.get(k) for k in ("ended", "closed_by")}
    pending_response = ctx.response.read_bytes() if ctx.response.exists() else None
    if card.get("state") != "done":
        orphaned = scope.orphan_close(ctx.office, ctx.sid, card)
        if orphaned is None:
            return
        ended = orphaned
    else:
        scope.discard_files(ctx.office, ctx.sid)
    if pending_response is not None:
        # Do not lose an editor response just because the session was closed/orphaned before `commit_digest`.
        ctx.response.parent.mkdir(parents=True, exist_ok=True)
        ctx.response.write_bytes(pending_response)
    raise scope.Closed(prompts.SESSION_CLOSED.format(
        session=ctx.sid, ended=scope.how_ended(ended), command=ctx.office.cmd,
    ))


def _finish(ctx: Context, who: List[str], fresh: bool) -> Context:
    """Remember which editor this session belongs to, and work out what the editor should call next time."""
    explicit = f"{ctx.office.cmd} --session {ctx.sid}"
    ctx.resume_cmd = explicit
    try:
        card = ctx.session.card()
        ctx.parent, ctx.depth = str(card.get("parent") or ""), scope.depth_of(card)
        ctx.split_team = str(card.get("split_team") or "")
        ctx.split_task = str(card.get("split_task") or "")
        ctx.split_files = list(card.get("split_files") or [])
        assignment = card.get("split_assignment")
        ctx.split_assignment = dict(assignment) if isinstance(assignment, dict) else {}
        if not fresh:
            old, n = [str(t) for t in (card.get("who") or [])], int(card.get("who_n") or 0)
            tokens, seen = identity.refine(old, who, n)
            if tokens != old or seen != n:
                ctx.session.beat(who=tokens, who_n=seen)
        ctx.resume_cmd = _resume_command(ctx)
        ctx.others = len(ctx.office.peers(exclude=ctx.sid))
    except (OSError, ValueError, mail.MailError) as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.not_note_which_editor'], ctx.sid, e)
    return ctx


def _resume_command(ctx: Context) -> str:
    """The command the editor is told to run next: bare when the runtime will know it again, else with the id.

    Bare only when this session's marks have survived two calls (so the marks of the shell that ran one
    command are gone), every unfinished session has marks, and they single this session out. Anything less
    and the editor is given the id, which always works.
    """
    explicit = f"{ctx.office.cmd} --session {ctx.sid}"
    card = ctx.session.card()
    mine = [str(t) for t in (card.get("who") or [])]
    if int(card.get("who_n") or 0) < 2 or not mine:
        return explicit
    marks = {s: [str(t) for t in (ctx.office.card(s).get("who") or [])] for s in _active(ctx.office)}
    marks[ctx.sid] = mine
    if not all(marks.values()):
        return explicit
    sid, _ = identity.identify(mine, marks)
    return ctx.office.cmd if sid == ctx.sid else explicit


def describe(ctx: Context) -> str:
    """The one line every invocation prints, so the editor always has the exact paths, and how many others run."""
    resume = ctx.resume_cmd or f"{ctx.office.cmd} --session {ctx.sid}"
    line = prompts.SESSION_LINE.format(
        session=ctx.sid, request=ctx.rel(ctx.request), response=ctx.rel(ctx.response), resume=resume
    )
    line += f" others={ctx.others}" if ctx.others else ""
    # A run that was started inside another one says which, so that the editor knows whose tool call it is serving.
    return line + (f" parent={ctx.parent} depth={ctx.depth}" if ctx.parent else "")


def describe_shared() -> str:
    """The same line with ``JINX_SESSIONS=0``: one shared set of files, so no session id (``id=-``).

    Every call that starts or resumes a run prints it, whichever mode, so an editor never has to guess the
    mode from a missing line: a call without the line has failed, and the reason is on stderr.
    """
    try:
        agent = relative_posix(AGENT_DIR, project_root())
    except ValueError:
        agent = str(AGENT_DIR)
    return prompts.SESSION_LINE_SHARED.format(
        agent=agent, request=REQUEST_NAME, response=RESPONSE_NAME, resume=mail.jinx_command(agent)
    )


def heartbeat(ctx: Context, rnd: Optional[int] = None) -> None:
    """Tells the other sessions that this one is working and binds the inspection gate to ``rnd``."""
    if rnd is not None:
        try:
            ctx.round.set_round(rnd)
        except (AttributeError, TypeError, ValueError):
            logger.warning(prompts.LOG_MESSAGES['sessions.not_bind_session_inspection'], rnd)
    try:
        fields: Dict[str, Any] = {"state": "working"}
        if rnd is not None:
            fields["round"] = rnd
        ctx.session.beat(**fields)
    except (OSError, mail.MailError) as e:
        # A malformed or legacy card must not be overwritten by a heartbeat, but
        # it must not crash the active run either. The next coordinator can
        # surface the preserved card as an unreadable peer record.
        logger.warning(prompts.LOG_MESSAGES['sessions.not_refresh_session_heartbeat'], e)


def mark_waiting(ctx: Context, kind: str) -> None:
    """Records on the card what the session waits for: ``tool_calls`` (a batch that the editor runs) or ``llm_generate``.

    A run can only be started inside another one while that one waits for its tool batch, so this is the open/closed
    state of the batch that scope.py checks a launch against. A failure to write it is only logged.
    """
    try:
        ctx.session.beat(waiting=kind)
    except (OSError, mail.MailError) as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.not_record_what_session'], ctx.sid, e)


def declare_scope(ctx: Context, protocol: Any) -> None:
    """Puts what the model asked for in ``protocol.scope`` on the card, where the launches of the runs inside this one read it.

    The model sizes its rounds in its state block; legacy numeric scope limits are ignored. A run that never asks has no
    ``scope`` in its manifest and costs nothing here; a failure to write
    is only logged, and the defaults go on applying.
    """
    try:
        if not isinstance(protocol, dict) or "scope" not in protocol:
            return
        # Retain compatibility with older state blocks, but never store a
        # numeric scope that could be mistaken for an enforced worker ceiling.
        if (ctx.session.card().get("limits") or {}) != {}:
            ctx.session.beat(limits={})
    except (OSError, ValueError, TypeError, mail.MailError) as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.not_record_room_session'], ctx.sid, e)


def _pending_peer_mail(ctx: Context) -> Tuple[List[str], List[str]]:
    unread: List[str] = []
    debt: List[str] = []
    try:
        unread = [m.env.id for m in ctx.session.receive()[:5]]
    except (OSError, ValueError, mail.MailError):
        pass
    try:
        debt = [str(v.get("id")) for v in ctx.session._reply_debt().values() if v.get("id")][:5]
    except (OSError, ValueError, mail.MailError):
        pass
    return unread, debt


def _swarm_peers_not_ready(ctx: Context) -> List[str]:
    """Active teammates that are still working, have pending IPC, have unread mail, or are not ready to finish.

    Do not create a mutual readiness deadlock between a parent and its helper:
    the child should not require its parent's `exit_ready`, and a parent should
    not require a helper that is itself waiting for the parent. Pending IPC and
    unread peer mail still hold; protected scope/mail rules are unchanged.
    """
    out: List[str] = []
    try:
        own_card = ctx.session.card()
        room = str(own_card.get("room") or ctx.sid)
        # A joined helper shares its host's room. Only the room owner coordinates
        # team readiness; helpers must not wait for that owner to finish first.
        if room != ctx.sid:
            return out
        mates = ctx.office.teammates(ctx.sid)
    except (OSError, ValueError, TypeError, mail.MailError):
        return out
    for peer in mates:
        sid = str(peer.get("id") or "")
        if not sid or peer.get("state") == "done":
            continue
        sid_dir = ctx.office.sessions_dir / sid
        pending_ipc = (sid_dir / "jinx_request.yaml").exists() and not (sid_dir / "jinx_response.yaml").exists()
        unread = False
        try:
            new_dir = sid_dir / "inbox" / "new"
            unread = new_dir.is_dir() and any(p.name.endswith(".yaml") for p in new_dir.iterdir())
        except OSError:
            unread = False
        ready = False
        try:
            data = mail.load_yaml((sid_dir / "JINX.yaml").read_text(encoding="utf-8", errors="replace"))
            state = data.get("state") if isinstance(data, dict) else {}
            ready = bool(isinstance(state, dict) and state.get("exit_ready"))
        except (OSError, ValueError, TypeError):
            ready = False
        parent = str(own_card.get("parent") or "")
        if pending_ipc or unread or (not ready and sid != parent):
            out.append(sid)
    return out


def _split_work_exit_hold(ctx: Context) -> Optional[str]:
    """Keep a coordinator alive until its durable split queue is terminal.

    This is deliberately checked at the existing session exit barrier, rather
    than in the runner loop. A plan is first persisted by ``round_closed``;
    without this barrier the coordinator could set ``exit_ready`` in that same
    round and terminate before the editor host ever receives the first worker
    handoff. Split workers are owned by another coordinator and must not wait on
    their own queue.
    """
    if getattr(ctx, "split_task", ""):
        return None
    try:
        state = split.read_plan(ctx.office, ctx.sid)
    except (OSError, ValueError, TypeError, mail.MailError, split.SplitError) as exc:
        logger.warning(prompts.LOG_MESSAGES['sessions.not_read_split_status'], ctx.sid, exc)
        # An unreadable durable queue cannot be assumed complete. Fail closed so
        # the coordinator can repair/report the state instead of claiming exit.
        return prompts.SESSION_SPLIT_STATUS_UNAVAILABLE % exc

    # A model-declared split plan is not executable until it has been durably
    # published. This catches disabled multi-session mode and plan-validation or
    # persistence failures; otherwise the coordinator could finish after merely
    # receiving a warning, silently dropping the requested work.
    manifest_path = getattr(ctx, "manifest", None)
    if manifest_path is not None:
        try:
            manifest = load_yaml_document(Path(manifest_path).read_text(encoding="utf-8")) or {}
            protocol = manifest.get("protocol") if isinstance(manifest, dict) else None
            if isinstance(protocol, dict):
                pending_cancellations = protocol.get("split_cancel")
                if pending_cancellations not in (None, []):
                    return prompts.SESSION_SPLIT_CANCEL_PENDING_EXIT_HOLD
            declared_plan = protocol.get("split") if isinstance(protocol, dict) else None
        except (OSError, UnicodeError, ValueError, TypeError, yaml.YAMLError) as exc:
            logger.warning(prompts.LOG_MESSAGES['sessions.not_read_split_status'], ctx.sid, exc)
            return prompts.SESSION_SPLIT_STATUS_UNAVAILABLE % exc
        if declared_plan is not None:
            try:
                split.validate_plan(declared_plan)
            except split.SplitError as exc:
                return prompts.SPLIT_PLAN_NOT_PERSISTED_EXIT_HOLD % exc
            if not state:
                return prompts.SPLIT_PLAN_NOT_PERSISTED_EXIT_HOLD % "no durable queue exists"
            if not split.plans_equivalent(state.get("plan"), declared_plan):
                return prompts.SPLIT_PLAN_NOT_PERSISTED_EXIT_HOLD % "the durable queue does not match protocol.split"

    if not state or state.get("status") != "active":
        return None
    tasks = state.get("tasks") if isinstance(state, dict) else {}
    pending = [
        "%s=%s" % (task_id, item.get("status", "unknown"))
        for task_id, item in (tasks or {}).items()
        if isinstance(task_id, str) and isinstance(item, dict)
        and item.get("status") not in ("completed", "failed", "blocked", "cancelled")
    ]
    detail = ", ".join(pending[:8]) or "queue status is active"
    return prompts.SPLIT_QUEUE_ACTIVE_EXIT_HOLD % detail


def hold_exit(ctx: Context) -> Optional[str]:
    """The note that holds back the end while peer mail, swarm work, or runs it started are open.

    Unread mail and unanswered asks are held first; swarm mode does not release peer-mail holds after N rounds.
    Open child runs are awaited by inspecting their live state; no per-round release counter is used.
    The session's own outbox is flushed first, and answered asks are reconciled, so a model does not need
    to ask the user to relay agent-to-agent mail. Swarm work is checked before any bounded mail release:
    no final message while an active teammate is working or not ready.
    """
    flush_outbox(ctx)
    try:
        ctx.session._reconcile_awaiting()
    except (OSError, ValueError, TypeError, mail.MailError) as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.not_reconcile_awaited_peer'], ctx.sid, e)
    try:
        split_pending = _split_work_exit_hold(ctx)
        if split_pending:
            return split_pending
        swarm_pending = _swarm_peers_not_ready(ctx)
        if swarm_pending:
            return prompts.SWARM_HOLD % ", ".join(swarm_pending)
        unread, debt = _pending_peer_mail(ctx)
        held_mail = int(ctx.session.card().get("mail_exit_held") or 0)
        if unread or debt:
            # Swarm mode: do not release peer-mail holds after N rounds while agents are still working.
            ctx.session.beat(mail_exit_held=held_mail + 1)
            return prompts.PEER_MAIL_HOLD % (", ".join(unread) or "none", ", ".join(debt) or "none")
        if held_mail:
            ctx.session.beat(mail_exit_held=0)
        held = int(ctx.session.card().get("exit_held") or 0)
        kids = scope.children(ctx.office, scope.cards_of(ctx.office), ctx.sid)
        if not kids:
            return None
        # No bounded release for open children in swarm mode; wait for collective completion.
        ctx.session.beat(exit_held=held + 1)
        return scope.hold_note(ctx.office, kids)
    except (OSError, ValueError, TypeError, mail.MailError) as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.not_check_exit_hold'], ctx.sid, e)
        return None


def shared_refusal(run_state: Path, task: str, force: bool) -> Optional[str]:
    """With ``JINX_SESSIONS=0``: why this task must not replace the run in the shared files, or None (scope.py)."""
    try:
        agent = relative_posix(AGENT_DIR, project_root())
    except ValueError:
        agent = str(AGENT_DIR)
    return scope.shared_refusal(run_state, task, _lease(), force, mail.jinx_command(agent))


def alone(ctx: Context) -> bool:
    """Whether no other session is running; unknown state is never treated as alone."""
    try:
        return ctx.session.alone()
    except OSError:
        return False


def self_patch_allowed(ctx: Context) -> bool:
    """The self-patch gate may act when nobody else is running, or when this session holds the source."""
    try:
        return ctx.session.alone() or ctx.session.holds_claim(FRAMEWORK_CLAIM)
    except OSError:
        return False


# ------------------------------------------------------------------------------ mail in the request
# RECENT_READS is configured centrally in config.yaml.


def working_set(ctx: Context) -> List[str]:
    """The files this session is busy with: held now, changed lately, and read most recently.

    The board tells the model about other sessions that touch these, and stays quiet about the rest.
    """
    card = ctx.session.card()
    rnd = ctx.round
    files = list((card.get("holds") or {}).keys()) + list(rnd.base) + list(mail.touched_of(card))
    files += list(rnd.seen)[-RECENT_READS:]
    return list(dict.fromkeys(files))


def digest_message(ctx: Context, round_start: bool = True) -> Optional[Dict[str, Any]]:
    """The message that tells the model who else is running, what they do and what mail it has, or None.

    None is the common case for a session that runs alone: no tokens are spent on this feature.
    The digest is remembered in ``ctx.pending_digest`` and committed by :func:`commit_digest`
    once the request that carries it has been written. ``round_start`` is False for the requests
    inside a round: they carry mail and news about the files the session works with, and leave the
    whole list of the other sessions for the start of a round. A session that joined another one is
    given the briefing about it once, in front of everything else.
    """
    try:
        for item in ctx.session.flush_outbox():
            _note_outbox(ctx, *item)
        d = ctx.session.digest(round_start=round_start, working=lambda: working_set(ctx))
    except (OSError, ValueError, mail.MailError) as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.not_build_mail_digest'], e)
        d = None
    extra = ctx.pending_notes
    swarm = None
    if round_start:
        try:
            swarm = team.swarm_context(ctx.office, ctx.sid)
        except (OSError, ValueError, TypeError, mail.MailError) as e:
            logger.warning(prompts.LOG_MESSAGES['sessions.not_build_shared_swarm'], e)
    if d is None and not extra and not ctx.briefing and not swarm:
        return None
    ctx.pending_digest = d
    parts: List[str] = []
    if swarm:
        parts.append(mail.dump_yaml({"swarm": swarm}))
    if ctx.briefing:
        parts.append(mail.dump_yaml({"join": ctx.briefing}))
        ctx.briefing_pending = True
    if d is not None:
        parts.append(d.text)
    if extra:
        parts.append(mail.dump_yaml({"outbox": list(extra)}))
        ctx.pending_notes = []
    return {"role": "user", "content": "".join(parts)}


def commit_digest(ctx: Context) -> None:
    """Marks the mail that the last request showed as shown, and drops the briefing that request carried."""
    d, ctx.pending_digest = ctx.pending_digest, None
    if ctx.briefing_pending:
        ctx.briefing, ctx.briefing_pending = None, False          # told once: it is in a request that was written
    if d is None:
        flush_outbox(ctx)
        return
    try:
        ctx.session.commit_digest(d)
    except (OSError, mail.MailError) as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.not_mark_mail_as'], e)
    flush_outbox(ctx)


def _note_outbox(ctx: Context, name: str, ok: bool, why: str) -> None:
    """A draft that was refused is reported to the model once, with the reason, next to the digest."""
    if not ok:
        ctx.pending_notes.append(prompts.SESSION_OUTBOX_NOT_SENT % (name, why))


def _auto_nudge_awaiting(ctx: Context) -> None:
    """Send at most one compact reminder for stale unanswered asks; never block main work."""
    try:
        st = ctx.session._mail_state()
        awaiting = st.get("awaiting") if isinstance(st.get("awaiting"), dict) else {}
        if not awaiting:
            return
        now = time.time()
        ttl = MAIL_NUDGE_TTL_S
        max_nudges = MAIL_NUDGE_MAX
        changed = False
        for mid, info in list(awaiting.items()):
            if not isinstance(info, dict):
                awaiting.pop(mid, None); changed = True; continue
            reminders = int(info.get("reminders") or 0)
            if reminders >= max_nudges:
                continue
            sent = info.get("sent")
            try:
                ts = mail.parse_iso(sent) if isinstance(sent, str) else None
                age = now - ts if ts is not None else ttl + 1
            except Exception:
                age = ttl + 1
            if age < ttl:
                continue
            targets = info.get("to") or []
            if not isinstance(targets, list) or not targets:
                continue
            live = [t for t in targets if isinstance(t, str) and ctx.office.alive(t)]
            if not live:
                continue
            summary = prompts.MAIL_REMINDER_SUMMARY.format(mid=mid)
            body = {
                "STATUS": "waiting",
                "DONE": prompts.MAIL_REMINDER_DONE.format(message_id=mid, summary=str(info.get("summary", ""))[:120]),
                "NOW": prompts.MAIL_REMINDER_NOW,
                "BLOCKED": prompts.MAIL_REMINDER_BLOCKED,
                "NEXT": prompts.MAIL_REMINDER_NEXT.format(mid=mid),
                "FILES": "none",
                "EVIDENCE": prompts.MAIL_REMINDER_EVIDENCE.format(sent=sent, reminders=reminders),
            }
            try:
                receipt = ctx.session.send(live, "tell", summary, body=body, re=mid)
            except Exception:
                continue
            if not receipt.delivered:
                # A full inbox is not a reminder anybody read. Counting it would use up the one nudge
                # a recipient gets (JINX_MAIL_NUDGE_MAX) before they ever saw it.
                continue
            info["reminders"] = reminders + 1
            info["last_nudge"] = mail.utc_iso()
            awaiting[mid] = info
            changed = True
        if changed:
            if awaiting:
                st["awaiting"] = awaiting
            else:
                st.pop("awaiting", None)
            mail.atomic_write(ctx.session.dir / "mail.yaml", mail.dump_yaml(st))
    except Exception as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.auto_nudge_s'], e)


def flush_outbox(ctx: Context) -> None:
    """Delivers the drafts in the outbox of this session; the ones that are refused are reported with the next
    request."""
    try:
        for item in ctx.session.flush_outbox():
            _note_outbox(ctx, *item)
    except (OSError, mail.MailError) as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.not_deliver_outbox_s'], e)
    _auto_nudge_awaiting(ctx)


# ------------------------------------------------------------------------------ files: claims
def project_rel(ctx: Context, raw: str) -> Optional[str]:
    """``raw`` relative to the project root, or None when it lies outside the project."""
    try:
        p = Path(raw)
        if not p.is_absolute():
            p = ctx.root / p
        return Path(os.path.realpath(p)).relative_to(ctx.root).as_posix()
    except (ValueError, OSError):
        return None


def _in_ipc(ctx: Context, rel: str) -> bool:
    """Compare resolved paths so symlinked project/IPC roots cannot bypass exclusion."""
    try:
        candidate = Path(rel)
        if not candidate.is_absolute():
            candidate = ctx.root / candidate
        resolved = candidate.resolve()
        ipc_path = Path(ipc_dir())
        if not ipc_path.is_absolute():
            ipc_path = ctx.root / ipc_path
        ipc_resolved = ipc_path.resolve()
        return resolved == ipc_resolved or ipc_resolved in resolved.parents
    except (OSError, RuntimeError, ValueError):
        # If a path cannot be resolved, treat it as protected IPC rather than allowing a
        # write through an unknown alias.
        return True


def screen_call(ctx: Context, name: str, params: Dict[str, Any]) -> Optional[str]:
    """Checks one file_read / file_write before it is dispatched. Returns a refusal for the model, or None.

    A read is only noted: it is the version the model is about to see. A write needs the exclusive
    lease on its path, and is refused when the file changed after the model read it, because
    file_write replaces the whole file and would silently discard that change.
    """
    raw = params.get("path")
    if name not in ("file_read", "file_write") or not isinstance(raw, str) or not raw.strip():
        return None
    rel = project_rel(ctx, raw)
    if name == "file_write" and not ctx.round.preflight_read:
        return prompts.PREWRITE_INSPECTION_REQUIRED
    if name == "file_write" and ctx.split_task:
        if rel is not None:
            outbox = ctx.outbox_rel
            if (rel == outbox or rel.startswith(outbox + "/")) and rel.endswith(".yaml"):
                return None
        try:
            plan = split.read_plan(ctx.office, ctx.split_team)
            item = (plan.get("tasks") or {}).get(ctx.split_task)
            if not isinstance(item, dict) or item.get("status") != "running" or item.get("worker") != ctx.sid:
                return prompts.SESSION_SPLIT_NO_LONGER_OWNER % ctx.split_task
        except (OSError, mail.MailError, split.SplitError):
            return prompts.SESSION_SPLIT_OWNER_UNKNOWN % ctx.split_task
        if rel is None or rel not in set(ctx.split_files):
            return prompts.SESSION_SPLIT_WRITE_SCOPE % (ctx.split_task, ", ".join(ctx.split_files) or "(none)")
    if rel is None:
        return None                                   # outside the project: nobody else is coordinated there
    try:
        if _in_ipc(ctx, rel):
            if name == "file_read":
                return None
            outbox = ctx.outbox_rel
            if Path(rel).parent.as_posix() == outbox and rel.endswith(".yaml"):
                return None                           # a mail draft: the one thing the model may write here
            return prompts.SESSION_REFUSE_IPC_WRITE % (rel, outbox)
        if name == "file_read":
            ctx.round.note_read(rel)
            return None
        if selfpatch.within_src_tree(raw):
            if rel.casefold() == ".agent/src/jinx/config.yaml":
                busy = _config_framework_refusal(ctx)
            else:
                busy = _framework_refusal(ctx)
            if busy:
                return busy
        res = ctx.round.claim_for_write(rel)
        return None if res.ok else _refusal(ctx, res)
    except (OSError, ValueError, mail.MailError) as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.coordination_s_s_refusing'], name, raw, e)
        return prompts.SESSION_COORDINATION_REFUSED.format(path=raw, error=e)


def _refusal(ctx: Context, res: mail.ClaimResult) -> str:
    """Why a write was refused, and for a file somebody else holds, how to reach the holder and see its work."""
    text = res.explain()
    if res.holder and res.reason != "stale":
        text += prompts.SESSION_WRITE_LEASE_MESSAGE % (ctx.outbox_rel, res.holder, ctx.office.cmd, res.holder)
    return text


def _config_framework_refusal(ctx: Context) -> Optional[str]:
    """Allow a config-only worker without granting concurrent access to runtime code.

    config.yaml is independently guarded by validate_agent_update and the normal
    exact-path write lease. It may be changed while unrelated swarm workers run,
    but never while another session holds the whole-framework edit claim: a
    failed code self-patch would otherwise roll the config change back with it.
    """
    peers = ctx.office.peers(exclude=ctx.sid)
    framework_owners = [
        str(peer.get("id") or "unknown")
        for peer in peers
        if FRAMEWORK_CLAIM in (peer.get("holds") or {})
    ]
    if framework_owners:
        return prompts.SESSION_FRAMEWORK_BUSY % ", ".join(framework_owners)
    return None if _ensure_baseline() else prompts.SELF_PATCH_BASELINE_UNAVAILABLE


def _framework_refusal(ctx: Context) -> Optional[str]:
    """Editing JINX's own source requires exclusive ownership and a usable baseline."""
    if not ctx.session.holds_claim(FRAMEWORK_CLAIM):
        others = [p["id"] for p in ctx.office.peers(exclude=ctx.sid)]
        if others:
            return prompts.SESSION_FRAMEWORK_BUSY % ", ".join(others)
        res = ctx.session.claim(FRAMEWORK_CLAIM)
        if not res.ok:
            return res.explain()
    return None if _ensure_baseline() else prompts.SELF_PATCH_BASELINE_UNAVAILABLE


def _ensure_baseline() -> bool:
    """Ensure the self-patch baseline is complete before dispatching an edit.

    A session that starts while other sessions are running may not have captured a
    baseline yet. A non-empty directory is not sufficient: if even one tracked file
    is absent, later protection checks cannot verify edits to that file. Rebuild the
    snapshot under the self-patch gate and verify its complete file set afterwards.
    """
    if not selfpatch.SELF_PATCH_ENABLED:
        return True

    def baseline_is_complete() -> bool:
        try:
            expected = set(selfpatch._tracked_files())
            actual = set(selfpatch._baseline_files())
            return bool(expected) and actual == expected
        except OSError:
            return False

    try:
        if baseline_is_complete():
            return True
        with selfpatch.gate_lock() as held:
            if not held:
                return False
            if baseline_is_complete():
                return True
            if not selfpatch.capture_baseline():
                return False
            return baseline_is_complete()
    except OSError as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.not_capture_self_patch'], e)
        return False


def screen_shell(ctx: Context, script: Any) -> Optional[str]:
    """Refuses shell work before inspection, except exact skill-claim/cache-read commands."""
    from . import filecache
    cache_target = filecache.cache_read_command_target(
        script if isinstance(script, str) else "", root=ctx.root,
    )
    if not ctx.round.preflight_read:
        from . import skill_registry
        claim = skill_registry.is_skill_claim_command(
            script if isinstance(script, str) else "", ctx.sid, root=ctx.root,
        )
        if cache_target:
            # Preserve the same blob/lease baseline a normal file_read would establish.
            try:
                ctx.round.note_read(cache_target)
            except (OSError, ValueError, mail.MailError) as exc:
                return prompts.SESSION_COORDINATION_REFUSED.format(path=cache_target, error=exc)
        elif not claim:
            return prompts.PREWRITE_INSPECTION_REQUIRED
    if ctx.split_task:
        if not isinstance(script, str):
            return prompts.SESSION_SPLIT_READ_ONLY_SHELL % ctx.split_task
        stripped = script.strip()
        if cache_target is None and not _SAFE_SPLIT_SHELL.fullmatch(stripped):
            return prompts.SESSION_SPLIT_READ_ONLY_SHELL % ctx.split_task
        if re.search(r"(?i)(?:^|\s)(?:--output(?:=|\s|$)|-o(?:=|\s|\S|$))", stripped):
            return prompts.SESSION_SPLIT_READ_ONLY_SHELL % ctx.split_task
    if not isinstance(script, str) or not _DESTRUCTIVE_GIT.search(script):
        return None
    try:
        others = [p["id"] for p in ctx.office.peers(exclude=ctx.sid)]
    except OSError:
        return None
    return prompts.SESSION_SHELL_DESTRUCTIVE % ", ".join(others) if others else None


def _own_prefixes(ctx: Context) -> List[str]:
    """Paths of JINX's own bookkeeping: never part of anybody's round."""
    agent = ctx.rel(AGENT_DIR)
    return [f"{agent}/ipc/", f"{agent}/{export.EXPORT_DIR}/", f"{agent}/notices/", f"{agent}/.selfpatch",
            f"{agent}/lessons.yaml", f"{agent}/JINX.yaml", f"{agent}/jinx_"]


def before_batch(ctx: Context, calls: List[Dict[str, Any]]) -> None:
    """A batch with a shell command is about to go to the editor: remember what the tree looks like now.

    Files are changed by shell commands (sed, a Python script, a formatter) as often as by file_write, and
    only file_write says which file. So the tree is compared before and after the batch (see
    :func:`after_batch`) and the difference is attributed to this round. Skipped when the project is not
    a git working tree, or when looking at it is slow (a huge tree is not worth a delay on every batch).
    """
    scripts = [str((c.get("params") or {}).get("script") or "") for c in calls if c.get("name") == "bash_exec"]
    if not scripts:
        return
    from . import filecache
    if len(scripts) == len([c for c in calls if c.get("name") == "bash_exec"]) and all(
        filecache.cache_read_command_target(script, root=ctx.root) for script in scripts
    ) and not any(c.get("name") != "bash_exec" for c in calls):
        return
    started = time.time()
    try:
        if alone(ctx):
            _ensure_baseline()                # a framework edit by a shell command must be verifiable too
        rnd = ctx.round
        rnd.begin()                           # the commit this round starts from: the command may commit
        if not rnd.git or not rnd.watch or rnd.shell:
            return                            # (a record that exists is the earliest state: this is a retry)
        t0 = time.monotonic()
        pre = mail.dirty_files(ctx.root, _own_prefixes(ctx))
        if time.monotonic() - t0 > SHELL_WATCH_BUDGET_S:
            rnd.watch = False
            logger.warning(prompts.LOG_MESSAGES['sessions.inspecting_working_tree_took'],
                           time.monotonic() - t0)
        rnd.shell = {
            "started": started,
            "dirty": {p: (list(e) if e else None) for p, e in pre.items()},
            "script": "\n".join(scripts)[:SHELL_SCRIPT_KEEP_CHARS],
        }
        rnd._save()
        ctx.session.beat(shell=started)       # the others see that a batch with a shell command is out
    except (OSError, ValueError, mail.MailError) as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.not_record_pre_shell'], e)


def _mentions(script: str, rel: str) -> bool:
    """Whether a shell script names this path, whole or just its file name, as a word of its own.

    ("a.txt" is not named by "data.txt" or "a.txt.bak"; "bash/a.txt" is named by "./bash/a.txt".)
    """
    for name in {rel, Path(rel).name}:
        if name and re.search(r"(?<![\w.\-])" + re.escape(name) + r"(?![\w\-]|\.\w)", script):
            return True
    return False


def _only_appended(ctx: Context, rel: str, before: mail.Entry) -> bool:
    """Whether the file is now what it was before the command plus text added at its end.

    Lines appended to a file somebody else holds merge by themselves, so they are no conflict: nobody is
    interrupted. What protects the holder is the stale-read guard, which refuses its next whole-file write
    until it has read the file again.
    """
    if before is None:
        return False
    try:
        full = ctx.root / rel
        if not full.is_file() or full.is_symlink() or full.stat().st_size > SHELL_APPEND_CAP:
            return False
        old = mail.blob_bytes(ctx.root, before[1], SHELL_APPEND_CAP)
        if old is None:
            return False
        cur = full.read_bytes()
    except (OSError, mail.MailError):
        return False
    old_norm = old.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    cur_norm = cur.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return len(cur_norm) > len(old_norm) and cur_norm.startswith(old_norm)


def _shell_overlap(ctx: Context, started: float) -> bool:
    """Whether another session may have been running shell commands while this session's batch was out.

    A command that changes files without naming them (`sed -i ... *.py`, a formatter, a generator) leaves
    the tree different, and the before/after comparison cannot tell whose command did it when two were
    running at once. Cautious: anything that cannot be read counts as an overlap.
    """
    now = time.time()
    for sid in ctx.office.session_ids():
        if sid == ctx.sid:
            continue
        card = ctx.office.card(sid)
        if not card:
            return True
        try:
            out = float(card.get("shell") or 0.0)
            ended = float(card.get("shell_ended") or 0.0)
        except (TypeError, ValueError):
            return True
        if out and now - out < SHELL_STALE_S and ctx.office.alive(sid, card):
            return True                       # its batch is out with its editor right now
        if ended >= started:
            return True                       # it finished a batch after ours began
    return False


def after_batch(ctx: Context) -> List[str]:
    """The batch is done: give the files a shell command changed to this round. Returns notes for the model.

    A file that changed and that nobody else holds is leased to this session now and enters the round's
    patch with its state from before the batch as the baseline. A file another session holds is not ours to
    take: if the command names it, both sessions are told. Normal cases say nothing, so cost no tokens.

    The comparison sees every change in the tree, whoever made it. While another session was running shell
    commands too, a change is taken only when this session's own command names the file; the rest is
    listed in the round's record as not attributable instead of being credited to whichever session looks first.
    """
    if not ctx.session.card().get("shell"):
        return []                             # before_batch started no watch: nothing to attribute (and no git to spawn)
    rnd = ctx.round
    if not rnd.shell:
        # The record is gone (round.yaml was lost): do not leave the others waiting for a batch that is over.
        ctx.session.beat(shell=None, shell_ended=time.time())
        return []
    notes: List[str] = []
    try:
        data = rnd.shell
        pre: Dict[str, mail.Entry] = {p: (tuple(e) if e else None) for p, e in (data.get("dirty") or {}).items()}
        script = str(data.get("script") or "")
        try:
            started = float(data.get("started") or 0.0)
        except (TypeError, ValueError):
            started = 0.0
        rnd.shell = None                      # consumed, whatever happens below
        rnd._save()
        # One write: the batch stops counting as running at the moment its end is stamped, so there is no gap for the others.
        ctx.session.beat(shell=None, shell_ended=time.time())
        post = mail.dirty_files(ctx.root, _own_prefixes(ctx), store=False)
        changed: List[Tuple[str, mail.Entry]] = []
        for p in sorted(set(pre) | set(post)):
            before = pre[p] if p in pre else mail.head_entry(ctx.root, p)      # not dirty before: as committed
            after = post[p] if p in post else mail.head_entry(ctx.root, p)     # not dirty now: as committed
            if before != after:
                changed.append((p, before))
        if not changed:
            return []
        # The runner's exit-confirmation ledger must know about shell writes as
        # well as explicit file_write calls. Increment a monotonic generation
        # only when the before/after tree comparison observes real changes;
        # guessing from shell syntax would misclassify read-only checks.
        rnd.shell_write_generation += 1
        rnd._save()
        if len(changed) > SHELL_ADOPT_CAP:
            rnd.notes["shell_unrecorded"] = len(changed)       # said in the round's record: it is incomplete
            rnd._save()
            return []
        peers = [x["id"] for x in ctx.office.peers(exclude=ctx.sid)]
        overlap = bool(peers) and _shell_overlap(ctx, started)
        unattributed: List[str] = []
        for p, before in changed:
            if p in rnd.base:
                continue
            named = _mentions(script, p)
            info = ctx.session.claim_info(p) or {}
            holder = str(info.get("owner") or "") if info.get("state") == "held" else ""
            foreign = bool(holder) and holder != ctx.sid and ctx.office.alive(holder)
            if not foreign and overlap and not named:
                unattributed.append(p)        # it may as well be the other session's command
                continue
            ours = False
            if not foreign:
                # While another session's command was running, the file may already hold its unrecorded change:
                # start from the committed state then, so that change lands in some patch instead of in none.
                got = rnd.adopt(p, before, mail.head_entry(ctx.root, p)) if overlap else rnd.adopt(p, before)
                ours = got == "adopted"
                if got == "busy":             # somebody took the lease between the look and the claim
                    holder = str((ctx.session.claim_info(p) or {}).get("owner") or "")
                    foreign = bool(holder) and holder != ctx.sid
            if not ours and foreign and named and not _only_appended(ctx, p, before):
                notes.append(prompts.SHELL_CONFLICT % (p, holder))
                try:
                    ctx.session.send(holder, "conflict", prompts.SHELL_CONFLICT_MAIL.format(path=p),
                                     body={"path": p}, needs="reply")
                except (mail.MailError, OSError):
                    pass
            if (ours or named) and peers and selfpatch.within_src_tree(str(ctx.root / p)):
                notes.append(prompts.SHELL_FRAMEWORK % (p, ", ".join(peers)))
        if unattributed:
            kept = sorted(set(rnd.notes.get("shell_unattributed") or []) | set(unattributed))
            rnd.notes["shell_unattributed"] = kept[:SHELL_UNATTRIBUTED_CAP]
            rnd._save()
    except (OSError, ValueError, mail.MailError) as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.not_attribute_shell_changes'], e)
    return notes


def note_preflight_read(
    ctx: Context, calls: List[Dict[str, Any]], results: List[Dict[str, Any]], round_number: Optional[int] = None,
) -> bool:
    """Open this round's inspection gate after an editor read or verified cache hit.

    Calls are the host-confirmed executed calls; results are the corresponding raw host
    responses. IPC/mail reads, cache misses and out-of-project paths do not count.
    """
    try:
        result_by_id = {
            item.get("tool_use_id"): item for item in results
            if isinstance(item, dict) and isinstance(item.get("tool_use_id"), str)
        }
        for call in calls:
            params = call.get("params") if isinstance(call.get("params"), dict) else {}
            result = result_by_id.get(call.get("id"))
            if not isinstance(result, dict):
                continue
            status = str(result.get("status") or "").strip().casefold()
            failed_status = any(word in status for word in ("error", "fail", "blocked", "refused", "denied"))
            if (result.get("error") not in (None, "", False)
                    or result.get("executed") is False or result.get("blocked") is True
                    or result.get("synthetic") is True or failed_status):
                continue
            if call.get("name") == "file_read":
                raw = params.get("path")
                if not isinstance(raw, str) or not raw.strip():
                    continue
                rel = project_rel(ctx, raw)
                if rel is None or _in_ipc(ctx, rel):
                    continue
                ctx.round.note_preflight_read(round_number)
                return True
            if call.get("name") == "bash_exec":
                from . import filecache
                script = str(params.get("script") or "")
                target = filecache.cache_read_command_target(script, root=ctx.root)
                if target and filecache.result_is_cache_hit(result.get("content")):
                    ctx.round.note_read(target)
                    ctx.round.note_preflight_read(round_number)
                    return True
    except (OSError, ValueError, mail.MailError) as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.not_record_project_inspection'], e)
    return False


def check_writes(ctx: Context, calls: List[Dict[str, Any]]) -> List[str]:
    """After a tool batch: which writes landed after the session had lost its lease on the path.

    The check before the write and this one bracket it. Generations only ever grow, so if the lease
    is still this session's now, nobody else can have held the path while the write happened.
    """
    notes: List[str] = []
    try:
        for c in calls:
            params = c.get("params") if isinstance(c.get("params"), dict) else {}
            raw = params.get("path")
            if c.get("name") != "file_write" or not isinstance(raw, str):
                continue
            rel = project_rel(ctx, raw)
            if rel is None or _in_ipc(ctx, rel) or rel not in ctx.round.base:
                continue
            if ctx.session.holds_claim(rel):
                ctx.round.note_written(rel)           # the model knows what it has just written
                continue
            info = ctx.session.claim_info(rel) or {}
            holder = str(info.get("owner") or "another session")
            notes.append(prompts.SESSION_LOST_WRITE % (rel, holder))
            if holder.startswith("s"):
                try:
                    ctx.session.send(holder, "conflict", prompts.SESSION_CONFLICT_MAIL_SUMMARY.format(path=rel),
                                     body={"path": rel}, needs="reply")
                except (mail.MailError, OSError):
                    pass
    except (OSError, ValueError, mail.MailError) as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.post_write_check_s'], e)
    return notes


# ------------------------------------------------------------------------------ rounds and the end
def _waiting_split_ancestor_count(ctx: Context) -> int:
    """Count live ancestors that must remain in this room while a nested coordinator runs.

    A nested coordinator and its parent share one room. The parent is therefore
    a mandatory occupied member, not a worker slot. Count only live ancestors
    waiting for their tool batch; unrelated workers in the room are deliberately
    excluded because their temporary occupancy should defer dispatch, not reject
    publication of an otherwise useful durable queue.
    """
    current_card = ctx.session.card()
    parent_sid = str(current_card.get("parent") or ctx.parent or "")
    if not parent_sid:
        return 0

    lineage = scope.ancestry_cards(ctx.office, ctx.sid)
    if parent_sid not in lineage:
        raise split.SplitError(prompts.SPLIT_TEAM_MEMBERS_UNAVAILABLE.format(
            error="cannot verify the nested session's parent lineage"
        ))

    room = str(current_card.get("room") or ctx.sid)
    waiting: set[str] = set()
    for ancestor_sid, card in lineage.items():
        if ancestor_sid == ctx.sid:
            continue
        if str(card.get("room") or ancestor_sid) != room:
            continue
        if card.get("state") == "done" or card.get("waiting") != "tool_calls":
            continue
        try:
            alive = ctx.office.alive(ancestor_sid, card)
        except (OSError, TypeError, ValueError, OverflowError) as exc:
            raise split.SplitError(prompts.SPLIT_TEAM_MEMBERS_UNAVAILABLE.format(
                error=exc
            )) from None
        if alive:
            waiting.add(ancestor_sid)
    return len(waiting)


def _prepare_split_plan(ctx: Context) -> None:
    """Publish root work and apply coordinator cancellation requests after each round."""
    if ctx.split_task:
        return

    def add_note(note: str) -> None:
        if note not in ctx.pending_notes:
            ctx.pending_notes.append(note)

    try:
        raw_state = load_yaml_document(ctx.manifest.read_text(encoding="utf-8")) or {}
        if not isinstance(raw_state, dict):
            raise ValueError(prompts.ERROR_MESSAGES["sessions.manifest_mapping_required"])
        protocol = raw_state.get("protocol")
        if protocol is None:
            return
        if not isinstance(protocol, dict):
            raise ValueError(prompts.ERROR_MESSAGES["sessions.protocol_mapping_required"])

        raw_plan = protocol.get("split")
        session_state = raw_state.get("state")
        existing_phases = session_state.get("phases") if isinstance(session_state, dict) else None
        if raw_plan is not None:
            if existing_phases:
                add_note(prompts.SESSION_SPLIT_MODE_CONFLICT)
            elif not SESSIONS_ENABLED or TEAM_SWARM_MEMBER_LIMIT < 2:
                add_note(prompts.SESSION_SPLIT_UNAVAILABLE_SINGLE_SESSION)
            else:
                try:
                    plan = split.validate_plan(raw_plan)
                    ancestors = _waiting_split_ancestor_count(ctx)
                    free_slots = max(0, TEAM_SWARM_MEMBER_LIMIT - 1 - ancestors)
                    if free_slots < 1:
                        add_note(prompts.SESSION_SPLIT_NESTED_CAPACITY.format(
                            ancestors=ancestors, limit=TEAM_SWARM_MEMBER_LIMIT
                        ))
                    else:
                        split.create_plan(ctx.office, ctx.session, plan)
                except (OSError, ValueError, mail.MailError, split.SplitError) as exc:
                    note = prompts.SESSION_SPLIT_PLAN_NOT_DISPATCHED % exc
                    add_note(note)
                    logger.warning(note)

        requests = protocol.get("split_cancel")
        if requests is None:
            return
        if not isinstance(requests, list) or len(requests) > split.MAX_TASKS:
            add_note(prompts.SESSION_SPLIT_CANCEL_INVALID)
            return

        remaining = []
        applied = False
        for request in requests:
            if (
                not isinstance(request, dict)
                or set(request) != {"task_id", "reason"}
                or not isinstance(request.get("task_id"), str)
                or not isinstance(request.get("reason"), str)
            ):
                remaining.append(request)
                add_note(prompts.SESSION_SPLIT_CANCEL_INVALID)
                continue
            try:
                cancelled = split.cancel_task(
                    ctx.office, ctx.sid, ctx.session,
                    request["task_id"], request["reason"],
                )
            except (OSError, ValueError, mail.MailError, split.SplitError) as exc:
                remaining.append(request)
                add_note(prompts.SESSION_SPLIT_CANCEL_NOT_APPLIED % exc)
                continue
            applied = True
            add_note(prompts.SPLIT_CANCELLED_NOTICE % ", ".join(cancelled))

        if applied:
            # Clear only successfully applied requests. If this write fails, the
            # durable queue operation is idempotent and can safely be replayed.
            protocol["split_cancel"] = remaining or None
            try:
                mail.atomic_write(ctx.manifest, mail.dump_yaml(raw_state), ctx.office.fsync)
            except (OSError, ValueError, mail.MailError) as exc:
                add_note(prompts.SESSION_SPLIT_CANCEL_ACK_FAILED % exc)
                logger.warning(prompts.SESSION_SPLIT_CANCEL_ACK_FAILED % exc)
    except (OSError, UnicodeError, ValueError, yaml.YAMLError, mail.MailError, split.SplitError) as exc:
        note = prompts.SESSION_SPLIT_PLAN_NOT_DISPATCHED % exc
        add_note(note)
        logger.warning(note)


def split_handoff(ctx: Context, *, force: bool = False) -> Optional[Dict[str, Any]]:
    """Return the next durable host handoff for a parent session, if it has runnable split work."""
    try:
        command = f'{ctx.office.cmd} --parent {ctx.sid} --split-worker "split worker"'
        return split.handoff_request(ctx.office, ctx.sid, command, force=force)
    except (OSError, ValueError, mail.MailError, split.SplitError) as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.not_prepare_split_handoff'], ctx.sid, e)
        return None


def split_status(ctx: Context) -> str:
    """A short parent-visible report from the durable worker queue."""
    try:
        state = split.read_plan(ctx.office, ctx.sid)
        tasks = state.get("tasks") if isinstance(state, dict) else {}
        lines = [f"{task_id}: {item.get('status')} — {str(item.get('result') or '')[:500]}"
                 for task_id, item in (tasks or {}).items() if isinstance(item, dict)]
        return prompts.SESSION_SPLIT_RESULTS % ("\n".join(lines) if lines else prompts.SESSION_SPLIT_RESULTS_EMPTY)
    except (OSError, ValueError, mail.MailError, split.SplitError) as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.not_read_split_status'], ctx.sid, e)
        return prompts.SESSION_SPLIT_STATUS_UNAVAILABLE % e


def round_closed(ctx: Context, rnd: int, summary: str, evidence: Optional[Dict[str, Any]] = None) -> Optional[Path]:
    """The model's round ended: record it as rounds/NNNN.mbox + NNNN.yaml, release the file leases, update the card.

    ``evidence`` is what the model said about the round (see runner._round_evidence); it goes into the .yaml.
    """
    out: Optional[Path] = None
    ctx.round.last_touched = []
    summary, evidence = mail.clean_text(summary), mail.clean_text(evidence)     # a lone surrogate cannot be written
    try:
        out = ctx.round.close(rnd, summary, evidence)
    except (OSError, ValueError, mail.MailError) as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.not_record_round_s'], rnd, e)
        try:
            ctx.session.release_all()
        except OSError:
            pass
    _prepare_split_plan(ctx)
    _publish_round(ctx, rnd, summary)
    return out


def _publish_round(ctx: Context, rnd: int, summary: str) -> None:
    """Put on the card what the others see of this round: what it tried, and which files it changed."""
    try:
        card = ctx.session.card()
        touched = mail.touched_of(card)
        for p in ctx.round.last_touched:
            touched.pop(p, None)
            touched[p] = rnd                       # re-inserted last: the dict is ordered by recency
        while len(touched) > MAX_TOUCHED:
            touched.pop(next(iter(touched)))
        fields: Dict[str, Any] = {"touched": touched}
        if summary:
            fields["doing"] = mail._short(summary, 100)
        ctx.session.beat(**fields)
    except (OSError, ValueError, mail.MailError) as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.not_update_session_card'], rnd, e)


def end(ctx: Context, *, completed: bool = False, status: str = "exit", close_children: bool = True) -> str:
    """The session is over (finished, deadlocked, aborted): free everything it held and say goodbye.

    ``completed`` is True for a run that ended on its own terms (``status``: exit, deadlock,
    hard_cap); its team (the host it joined, the helpers that joined it) is told so, with a pointer to the
    .mbox of its last rounds. Everybody else sees it leave the board (``gone``) at their next round
    start: the notice would cost them tokens for a session they do not work with. Any other end (an
    error, a signal) just frees the leases and marks the session done.

    A completed run that changed files also has its rounds collected into one .mbox and .yaml
    (export.py). What comes back is the ``[JINX_EXPORT]`` line for the editor to pass on, or "".

    ``close_children`` (default True) closes still-unfinished child runs; a
    no-progress stop passes False so it cannot orphan children (in particular
    any held for exit).
    """
    if completed:
        # Any orderly terminal stop (exit, deadlock or hard_cap) may leave live
        # teammates behind. Hand off to an unfinished host before closing this
        # session; aborted/error/signal exits still must not start new work.
        try:
            from . import barrier as _barrier
            _barrier.handoff(ctx)
        except Exception as e:
            logger.warning(prompts.LOG_MESSAGES['sessions.team_handoff_s_s'], ctx.sid, e)
    if ctx.split_team and ctx.split_task:
        try:
            result = str((ctx.session.card().get("doing") or status)[:1000])
            split.complete_task(ctx.office, ctx.split_team, ctx.session, ctx.split_task, result,
                                failed=(not completed or status != "exit"))
        except (OSError, ValueError, mail.MailError, split.SplitError) as e:
            logger.warning(prompts.LOG_MESSAGES['sessions.not_record_split_task'], ctx.split_task, e)
    try:
        for item in ctx.session.flush_outbox():     # drafts written in the last round still go out
            _note_outbox(ctx, *item)
    except (OSError, mail.MailError) as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.not_deliver_last_drafts'], e)
    try:
        if completed and ctx.office.teammates(ctx.session.sid):
            card = ctx.session.card()
            changed = sorted(ctx.session.rounds.glob("*.mbox"))
            refs = [mail.patch_ref(ctx.office, p) for p in changed[-5:]]
            task = mail._short(card.get("task"), 60)
            body: Dict[str, Any] = {"status": status, "rounds": card.get("round"), "changed_rounds": len(changed)}
            ctx.session.send("room", "tell", prompts.TEAM_FINISHED_SUMMARY.format(status=status, task=task), body=body, refs=refs)
    except (OSError, ValueError, mail.MailError) as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.not_announce_end_session'], e)
    exported = ""
    if completed:
        exported = export.auto(ctx.office, ctx.root, ctx.session.sid, export_dir())
    # No scope outlives the one it was started in: runs that are still open inside this one are closed with it.
    # A no-progress stop (close_children=False) does NOT orphan still-unfinished
    # children, in particular any child held for exit; they are left for their own
    # drivers (and anything started after this snapshot sees the closed parent).
    try:
        closed, busy = (
            scope.close_tree(ctx.office, ctx.sid, ended=scope.ORPHANED if completed else scope.CANCELLED,
                             by="self", include_self=False)
            if close_children else ([], [])
        )
        if closed:
            logger.info(prompts.LOG_MESSAGES['sessions.closed_s_s'], ctx.sid, ", ".join(closed))
        if busy:
            logger.warning(prompts.LOG_MESSAGES['sessions.still_being_advanced_so'], ctx.sid, ", ".join(busy))
    except (OSError, ValueError, TypeError, mail.MailError) as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.not_close_runs_inside'], ctx.sid, e)
    try:
        ended = (scope.COMPLETE if status == "exit" else status) if completed else scope.ABORTED
        ctx.session.close(ended=ended, closed_by="self", closed_at=mail.utc_iso())
    except OSError as e:
        logger.warning(prompts.LOG_MESSAGES['sessions.not_close_session_cleanly'], e)
    else:
        try:
            scope.discard_files(ctx.office, ctx.sid)
        except (OSError, ValueError, TypeError) as e:
            logger.warning(prompts.LOG_MESSAGES['sessions.not_discard_batch_files'], ctx.sid, e)
    return exported
