# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Several JINX sessions in one project at the same time.

Without this module every process shares one set of files in ``.agent/`` (the request,
the response, the run state, the state manifest), so two editors that start JINX at once
wipe each other's work. Here each session gets a directory of its own,

    .agent/ipc/sessions/<sid>/   jinx_request.yaml, jinx_response.yaml, jinx_run_state.yaml,
                                 JINX.yaml, mailbox, outbox, a .mbox and a .yaml per round

and the sessions talk to each other through ``mail.py``: they see who else is running, coordinate
short-lived task operations, and exchange short YAML messages.

The runner is the only caller. Most functions return model-facing diagnostics or do bookkeeping.
Session locks and atomic state updates coordinate concurrent runs. Project file reads and writes
are dispatched directly through the editor tools. Session tracking is observational.
"""

import contextlib
import logging
import os
import re
import secrets
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from .yamlutil import load_yaml_document

from . import errors, export, identity, mail, prompts, scope, split, team
from .pathutil import is_link_or_reparse_point, relative_posix
from .fileops import read_bytes
from .state import AGENT_DIR
from .config import (
    LEASE_S, SESSIONS_ENABLED, MAIL_NUDGE_TTL_S, MAIL_NUDGE_MAX, SHELL_STALE_S,
    SHELL_UNATTRIBUTED_CAP, SHELL_ADOPT_CAP,
    SHELL_WATCH_BUDGET_S, SHELL_SCRIPT_KEEP_CHARS, RECENT_READS, MAX_TOUCHED,
    SCOPE_REQUEST_READ_CAP as REQUEST_READ_CAP,
    MAX_YAML_DOCUMENT_BYTES,
    SPLIT_MAX_REPORT_FILES, SPLIT_REPORT_SUMMARY_CHARS, SPLIT_REPORT_ITEM_CHARS,
    SPLIT_STATUS_DETAIL_CHARS, SPLIT_REVIEW_REASON_CHARS,
)

logger = logging.getLogger("jinx.sessions")

# Names of the files the editor reads and writes: unchanged, only their directory differs.
REQUEST_NAME = "jinx_request.yaml"
RESPONSE_NAME = "jinx_response.yaml"
RUN_STATE_NAME = "jinx_run_state.yaml"
MANIFEST_NAME = "JINX.yaml"

# Shell commands change files without telling anybody which. Around a batch that runs one, the tree is
# compared before and after (git status), and what changed is attributed to the round. The other sessions
# learn from the card whether such a batch is out (``shell``: when it began) and when the last one ended
# (``shell_ended``), which is how they tell whether they overlapped it.



class SessionError(Exception):
    """A problem with the way the session was asked for. The message is for the person at the CLI."""


def enabled() -> bool:
    """Multi-session mode is the default. JINX_SESSIONS=0 restores the single shared set of files."""
    return SESSIONS_ENABLED


def is_swarm_worker(ctx: Optional["Context"]) -> bool:
    """Recognize assigned split workers and helpers that joined another session's room."""
    if ctx is None:
        return False
    if ctx.split_task or ctx.split_team:
        return True
    try:
        card = ctx.session.card()
        room = str(card.get("room") or ctx.sid)
        return room != ctx.sid
    except (OSError, ValueError, mail.MailError, TypeError):
        return bool(ctx.briefing or ctx.parent)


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
        self.split_generation = 0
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
    """How long a session stays live after its last heartbeat: ``JINX_LEASE_S`` (at least 30), else the default."""
    return LEASE_S


def _active(office: mail.Office) -> List[str]:
    """Sessions that have an unfinished run: their run state is the flag, as in single-session mode."""
    out = []
    for sid in office.session_ids():
        if (office.sessions_dir / sid / RUN_STATE_NAME).exists():
            out.append(sid)
    return out


def _seed(ctx: Context, office: mail.Office) -> None:
    """A manifest a person configured seeds every new session, old finished sessions are tidied away."""
    base = AGENT_DIR / MANIFEST_NAME
    if base.is_file():
        try:
            shutil.copyfile(base, ctx.manifest)
        except OSError as e:
            logger.warning(errors.LOG_MESSAGES['sessions.not_seed_s_s'], ctx.manifest, base, e)
    try:
        for sid in scope.reap(office):             # runs started inside others that nobody drives any more
            logger.info(errors.LOG_MESSAGES['sessions.session_s_closed_as'], sid)
    except (OSError, ValueError, TypeError, mail.MailError) as e:
        logger.warning(errors.LOG_MESSAGES['sessions.not_look_abandoned_runs'], e)
    office.sweep()


def _unfinished(office: mail.Office) -> str:
    """The unfinished sessions as one line of text for an error: id, round and what each was asked."""
    return ", ".join(f"{s} (r{office.card(s).get('round') or 0}: {(office.card(s).get('task') or '')[:40]})"
                     for s in _active(office))


def _resolve_bare(office: mail.Office, who: List[str]) -> mail.Session:
    """The session of a call that names none: the only unfinished one, or the one this editor has been using.

    The editor is recognised by the fingerprint its earlier calls left on the session (see identity.py). If
    any unfinished session has none, or the caller matches no session or several, nothing is guessed: giving
    one editor another's session would hand it that session's task and files.
    """
    active = _active(office)
    if not active:
        raise SessionError(errors.ERROR_MESSAGES["sessions.task_required"])
    if len(active) == 1:
        return office.session(active[0])
    marks = {s: [str(t) for t in (office.card(s).get("who") or [])] for s in active}
    if all(marks.values()):
        sid, _ = identity.identify(who, marks)
        if sid:
            return office.session(sid)
    raise SessionError(prompts.SEVERAL_SESSIONS % (_unfinished(office), office.cmd))


def _idle_help_target(office: mail.Office, exclude: Optional[str] = None) -> Optional[str]:
    """Choose one live root coordinator that can use an already-started idle editor session.

    This reuses a process the host has already started; it does not launch another
    process, create a DAG task, or choose the root swarm's staffing level.
    """
    from . import barrier

    candidates = []
    for sid in _active(office):
        if sid == exclude:
            continue
        card = office.card(sid)
        if (not _is_root_coordinator_card(sid, card) or card.get("state") == "done"
                or not office.alive(sid, card) or barrier._has_live_helper(office, card)):
            continue
        try:
            round_no = max(0, int(card.get("round") or 0))
        except (TypeError, ValueError, OverflowError):
            round_no = 0
        candidates.append((round_no, sid))
    return min(candidates)[1] if candidates else None


def _discard_unclaimed_helper(ctx: Context) -> None:
    """Close a just-created idle peer when another helper won the host claim."""
    try:
        ctx.session.close(ended=scope.CANCELLED, closed_by="self", closed_at=mail.utc_iso())
    except (OSError, mail.MailError) as exc:
        logger.warning("Could not close an unclaimed idle helper %s: %s", ctx.sid, exc)
    try:
        scope.discard_files(ctx.office, ctx.sid)
    except (OSError, ValueError, TypeError, mail.MailError) as exc:
        logger.warning("Could not discard IPC for unclaimed idle helper %s: %s", ctx.sid, exc)


def _auto_join_idle(office: mail.Office, who: List[str]) -> Optional[Context]:
    """Attach an already-started idle CLI process to one active root that needs help.

    The unique session claim prevents two idle processes from registering for the
    same root. Existing helpers are reused by the root-side barrier; idle attach
    never creates another host process or changes the root DAG/concurrency.
    """
    from . import barrier

    target = _idle_help_target(office)
    if not target:
        return None
    try:
        helper = _join(office, target, None, None, who, notify_host=False)
    except (OSError, ValueError, TypeError, mail.MailError, SessionError, scope.Refused) as exc:
        logger.info("An idle session could not join root %s: %s", target, exc)
        return None
    try:
        lock = office.path("sessions", target, "auto-helper")
    except Exception:
        # Match the root-side barrier claim path when a host exposes no path helper.
        lock = f"sessions/{target}/auto-helper"
    claim = None
    owner = None
    registered = False
    discard = False
    try:
        claim = helper.session.claim(lock)
        if not claim.ok:
            discard = True
            return None
        host_card = office.card(target)
        if (not _is_root_coordinator_card(target, host_card) or host_card.get("state") == "done"
                or not office.alive(target, host_card) or barrier._has_live_helper(office, host_card)):
            discard = True
            return None
        command = f"{office.cmd} --session {helper.sid}"
        owner = office.session(target)
        owner.beat(auto_helper=helper.sid, auto_helper_cmd=command)
        registered = True
        helper.session.send(
            target, "tell", prompts.TEAM_JOINED_SUMMARY.format(
                session=helper.sid, task=mail._short(host_card.get("task") or "", 100),
            ),
        )
        return helper
    except (OSError, ValueError, TypeError, mail.MailError) as exc:
        logger.warning("Could not attach an idle session to root %s: %s", target, exc)
        if registered and owner is not None:
            try:
                owner.beat(auto_helper="", auto_helper_cmd="")
            except (OSError, ValueError, TypeError, mail.MailError):
                logger.warning("Could not clear failed idle-helper registration for %s", target, exc_info=True)
        discard = True
        return None
    finally:
        if claim is not None and claim.ok:
            try:
                helper.session.release(lock, record={"helper": helper.sid} if not discard else None)
            except (OSError, ValueError, TypeError, mail.MailError) as exc:
                logger.warning("Could not release idle-helper claim for %s: %s", target, exc)
        if discard:
            _discard_unclaimed_helper(helper)


def _join(
    office: mail.Office, host: str, task: Optional[str], session_id: Optional[str], who: List[str],
    *, automatic_helper_by: Optional[str] = None, notify_host: bool = True,
) -> Context:
    """Join an existing root room as a non-dispatching peer.

    A manual join remains user initiated. A completed root may invoke the
    bounded automatic bridge, and an already-started idle host process may
    attach when it has no task. Neither path creates a native worker, receives
    parent/DAG authority, or changes root-selected swarm size.
    """
    hcard = office.card(host) if mail._SID_RE.match(host) else {}
    if not hcard:
        raise SessionError(prompts.SESSION_JOIN_MISSING.format(session=host, unfinished=_unfinished(office) or "none"))
    if hcard.get("state") == "done":
        raise SessionError(prompts.SESSION_JOIN_CLOSED.format(session=host, command=office.cmd))
    if session_id and (office.sessions_dir / session_id).exists():
        raise SessionError(prompts.SESSION_ALREADY_EXISTS.format(session=session_id))
    text = " ".join((task or "").split()) or prompts.SESSION_HELP_TASK.format(session=host, task=hcard.get("task") or "").strip()
    # Automatic helper attachment is a separate, bounded room-assistance path,
    # not DAG-worker creation. It is authorized only by the root coordinator
    # that is currently ending; worker/helper contexts cannot call it.
    automatic = False
    if automatic_helper_by is not None:
        caller_sid = str(automatic_helper_by).strip()
        caller_card = office.card(caller_sid) if mail._SID_RE.fullmatch(caller_sid) else {}
        automatic = bool(
            caller_sid != host
            and _is_root_coordinator_card(caller_sid, caller_card)
            and caller_card.get("state") != "done"
            and office.alive(caller_sid, caller_card)
            and _is_root_coordinator_card(host, hcard)
        )
        if not automatic:
            raise scope.Refused(prompts.SCOPE_JOIN_FROM_SESSION)
    else:
        # --join is a deliberate human-operated collaboration command, not a
        # worker delegation primitive. Refuse it from active JINX contexts or
        # detected tool batches; workers use the root-owned split DAG.
        ambient_sid = (os.environ.get("JINX_SESSION") or "").strip()
        if ambient_sid and mail._SID_RE.fullmatch(ambient_sid):
            ambient_card = office.card(ambient_sid)
            if ambient_card and ambient_card.get("state") != "done":
                raise scope.Refused(prompts.SCOPE_JOIN_FROM_SESSION)
        cards = scope.cards_of(office)
        env_parent = (os.environ.get("JINX_PARENT") or "").strip() or None
        if env_parent and not mail._SID_RE.fullmatch(env_parent):
            env_parent = None
        caller = scope.resolve_parent(office, cards, flag=None, env=env_parent, task=text)
        if caller is not None:
            raise scope.Refused(prompts.SCOPE_JOIN_FROM_SESSION)
    with scope.admission(office):
        scope.admit({}, text, None)  # a joined helper has no lineage. Session ceilings are disabled
        extra = ({
            "automatic_helper": True,
            "automatic_helper_for": host,
            "automatic_helper_authorized_by": automatic_helper_by,
        } if automatic else None)
        sess = office.new_session(text, sid=session_id or None, editor=os.environ.get("JINX_EDITOR", ""),
                                  lease_s=_lease(), room=hcard.get("room") or host, who=who,
                                  extra=extra)
    ctx = Context(office, sess)
    _seed(ctx, office)
    try:
        ctx.briefing = team.briefing(office, host, office.cmd)
    except (OSError, ValueError, mail.MailError) as e:
        logger.warning(errors.LOG_MESSAGES['sessions.not_prepare_briefing_about'], host, e)
    if notify_host:
        try:
            sess.send(host, "tell", prompts.TEAM_JOINED_SUMMARY.format(session=sess.sid, task=mail._short(text, 100)))
        except (OSError, mail.MailError) as e:
            logger.warning(errors.LOG_MESSAGES['sessions.not_tell_s_s'], host, sess.sid, e)
    return ctx


def _lineage_room(office: mail.Office, lineage: Dict[str, Any]) -> Optional[str]:
    """Return the parent's shared room for a nested run, independent runs keep their own room.

    ``root`` describes ancestry, while ``room`` describes the actual collaboration group. They
    are not always the same: a helper can join an existing room without becoming its root. The
    direct parent's room is therefore the source of truth for every nested launch.
    """
    parent = str(lineage.get("parent") or "")
    if not parent:
        return None
    card = office.card(parent)
    return str(card.get("room") or lineage.get("root") or parent)


def _is_root_coordinator_card(session_id: str, card: Dict[str, Any]) -> bool:
    """Whether a session card identifies a root coordinator rather than a worker/helper."""
    room = str(card.get("room") or session_id)
    return bool(
        session_id
        and not card.get("parent")
        and not card.get("split_task")
        and not card.get("split_team")
        and room == session_id
    )


def _validate_split_parent(cards: Dict[str, Dict[str, Any]], link: Optional[scope.Link],
                           *, split_worker: bool) -> None:
    """Require every programmatic child session to be an assignment from a root-owned split DAG."""
    if link is None:
        if split_worker:
            raise scope.Refused(prompts.SESSION_SPLIT_PARENT_INVALID)
        return
    if not split_worker:
        raise scope.Refused(prompts.SCOPE_CHILD_REQUIRES_SPLIT)
    parent_card = cards.get(link.parent)
    if not isinstance(parent_card, dict) or not _is_root_coordinator_card(link.parent, parent_card):
        raise scope.Refused(prompts.SCOPE_ONLY_ROOT_CAN_SPAWN)


def _lineage(office: mail.Office, task: str, parent: Optional[str], *,
             split_worker: bool = False) -> Dict[str, Any]:
    """Create lineage only for workers explicitly assigned by the root coordinator's split DAG.

    Arbitrary nested JINX CLI launches are not a second delegation mechanism. A linked child is
    admitted only through ``--split-worker`` and only when its parent card is a root coordinator.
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
        # When that exact caller is live and waiting, its ancestry is enough, otherwise keep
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
    _validate_split_parent(cards, link, split_worker=split_worker)
    return scope.admit(cards, task, link)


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

    The launch command is the same for every agent. A root-assigned worker must use ``split_worker`` with
    an explicit root ``parent``. ``join`` remains a user-operated room peer outside an active JINX run; it is
    not a worker/delegation mechanism. Without a task the
    session is the one named with ``--session`` (or JINX_SESSION), with neither, the session the runtime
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
                logger.info(errors.LOG_MESSAGES['sessions.jinx_session_s_names'], session_id)
                session_id = None
            with scope.admission(office):        # serialize card publication, admission no longer applies a count ceiling
                extra = _lineage(office, task, parent, split_worker=split_worker)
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
                ctx.split_generation = int(assignment.get("generation") or 0)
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
                # A host-created idle CLI process may join one active root so
                # already-available capacity is not left unused. This does not
                # spawn a process or alter staffing: root-owned protocol.split
                # remains the only path that creates/assigns native DAG workers.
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
    if is_link_or_reparse_point(ctx.response):
        raise SessionError(errors.ERROR_MESSAGES['sessions.session_response_path_is_unsafe'])
    pending_response = read_bytes(ctx.response, MAX_YAML_DOCUMENT_BYTES) if ctx.response.exists() else None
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
        try:
            ctx.split_generation = max(0, int(card.get("split_generation") or 0))
        except (TypeError, ValueError, OverflowError):
            ctx.split_generation = 0
        assignment = card.get("split_assignment")
        ctx.split_assignment = assignment if isinstance(assignment, dict) else {}
        if not fresh and ctx.split_team and ctx.split_task:
            # Presence cards intentionally hold only a bounded assignment sample.
            # Rehydrate the full canonical assignment from the durable queue on resume.
            try:
                restored = split.claim_next(ctx.office, ctx.split_team, ctx.session)
                if isinstance(restored, dict):
                    ctx.split_assignment = restored
            except (OSError, ValueError, mail.MailError, split.SplitError) as exc:
                logger.warning(errors.LOG_MESSAGES['sessions.not_restore_split_assignment'], ctx.sid, exc)
        if not fresh:
            old, n = [str(t) for t in (card.get("who") or [])], int(card.get("who_n") or 0)
            tokens, seen = identity.refine(old, who, n)
            if tokens != old or seen != n:
                ctx.session.beat(who=tokens, who_n=seen)
        ctx.resume_cmd = _resume_command(ctx)
        ctx.others = len(ctx.office.peers(exclude=ctx.sid))
    except (OSError, ValueError, mail.MailError) as e:
        logger.warning(errors.LOG_MESSAGES['sessions.not_note_which_editor'], ctx.sid, e)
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


def _vedic_presence(ctx: Context, rnd: Optional[int]) -> Dict[str, Any]:
    """Publish this session's bounded Vedic focus on its existing public presence card.

    A session reads only its own canonical manifest. Peers consume the resulting
    summary from ``card.yaml``. They never need to open another session's private
    ``JINX.yaml``. The round marker avoids recomputing the projection on every
    host heartbeat within the same round.
    """
    if rnd is None:
        return {}
    card = ctx.session.card()
    published = card.get("vedic") if isinstance(card, dict) else None
    if isinstance(published, dict) and published.get("round") == rnd:
        return {}

    state = team.read_state(ctx.dir)
    if not state:
        return {"vedic": None}

    # Keep the numerical kernel and semantic policy in their existing owners.
    # The card receives labels/reasons only, never the tensor or private prose.
    from .cognition import instant_sweep

    focus = instant_sweep(state).get("focus", [])
    public_focus = []
    for item in focus[:3] if isinstance(focus, list) else []:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        label, reason = str(item[0]).strip(), str(item[1]).strip()
        if label and reason:
            public_focus.append({"item": label[:40], "reason": reason[:48]})
    return {"vedic": {"round": rnd, "focus": public_focus}}


def heartbeat(ctx: Context, rnd: Optional[int] = None) -> None:
    """Publish liveness and this session's current advisory Vedic focus."""
    try:
        fields: Dict[str, Any] = {"state": "working"}
        if rnd is not None:
            fields["round"] = rnd
        try:
            fields.update(_vedic_presence(ctx, rnd))
        except Exception as e:
            # Vedic is advisory: a projection failure must never interrupt a run
            # or prevent the authoritative heartbeat from being written.
            logger.debug(errors.LOG_MESSAGES['sessions.vedic_focus_publish_failed'], ctx.sid, e)
        ctx.session.beat(**fields)
    except (OSError, mail.MailError) as e:
        # A malformed or legacy card must not be overwritten by a heartbeat, but
        # it must not crash the active run either. The next coordinator can
        # surface the preserved card as an unreadable peer record.
        logger.warning(errors.LOG_MESSAGES['sessions.not_refresh_session_heartbeat'], e)


def mark_waiting(ctx: Context, kind: str) -> None:
    """Records on the card what the session waits for: ``tool_calls`` (a batch that the editor runs) or ``llm_generate``.

    A run can only be started inside another one while that one waits for its tool batch, so this is the open/closed
    state of the batch that scope.py checks a launch against. A failure to write it is only logged.
    """
    try:
        ctx.session.beat(waiting=kind)
    except (OSError, mail.MailError) as e:
        logger.warning(errors.LOG_MESSAGES['sessions.not_record_what_session'], ctx.sid, e)


def declare_scope(ctx: Context, protocol: Any) -> None:
    """Puts what the model asked for in ``protocol.scope`` on the card, where the launches of the runs inside this one read it.

    The model sizes its rounds in its state block, legacy numeric scope limits are ignored. A run that never asks has no
    ``scope`` in its manifest and costs nothing here. A failure to write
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
        logger.warning(errors.LOG_MESSAGES['sessions.not_record_room_session'], ctx.sid, e)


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
    unread peer mail still hold, protected scope/mail rules are unchanged.
    """
    out: List[str] = []
    try:
        own_card = ctx.session.card()
        room = str(own_card.get("room") or ctx.sid)
        # A joined helper shares its host's room. Only the room owner coordinates
        # team readiness, helpers must not wait for that owner to finish first.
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
        request_path = sid_dir / "jinx_request.yaml"
        response_path = sid_dir / "jinx_response.yaml"
        pending_ipc = (not is_link_or_reparse_point(request_path) and request_path.is_file()
                       and (is_link_or_reparse_point(response_path) or not response_path.is_file()))
        unread = False
        try:
            new_dir = sid_dir / "inbox" / "new"
            unread = (not is_link_or_reparse_point(new_dir) and new_dir.is_dir()
                      and any(p.is_file() and p.name.endswith(".yaml") for p in new_dir.iterdir()
                              if not is_link_or_reparse_point(p)))
        except OSError:
            unread = False
        ready = False
        try:
            manifest_path = sid_dir / "JINX.yaml"
            if is_link_or_reparse_point(manifest_path) or not manifest_path.is_file():
                raise ValueError(errors.ERROR_MESSAGES['sessions.session_manifest_is_not_a_regular_file'])
            data = mail.load_yaml(read_bytes(manifest_path, mail.MAX_YAML_BYTES))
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
    than in the runner loop. A plan is first persisted by ``round_closed``,
    without this barrier the coordinator could set ``exit_ready`` in that same
    round and terminate before the editor host ever receives the first worker
    handoff. Split workers are owned by another coordinator and must not wait on
    their own queue.
    """
    if getattr(ctx, "split_task", ""):
        card = ctx.session.card()
        profile = str(card.get("split_profile") or "")
        if profile != "observer":
            return None
        parent_sid = str(card.get("split_team") or "")
        if not parent_sid:
            return None
        try:
            queue = split.read_plan(ctx.office, parent_sid)
        except (OSError, ValueError, TypeError, mail.MailError, split.SplitError) as exc:
            logger.warning(errors.LOG_MESSAGES['sessions.not_read_split_status'], parent_sid, exc)
            return prompts.SUPERVISOR_OBSERVER_QUEUE_UNAVAILABLE % exc
        tasks = queue.get("tasks") if isinstance(queue, dict) else {}
        plan = queue.get("plan") if isinstance(queue, dict) else {}
        plan_tasks = plan.get("tasks") if isinstance(plan, dict) else []
        own_assignment = card.get("split_assignment") if isinstance(card.get("split_assignment"), dict) else {}
        own_kind = str(own_assignment.get("observer_kind") or "")
        replacement_active = False
        if own_kind and isinstance(plan_tasks, list) and isinstance(tasks, dict):
            for candidate in plan_tasks:
                if not isinstance(candidate, dict) or candidate.get("profile") != "observer":
                    continue
                if candidate.get("observer_kind") != own_kind or candidate.get("id") == card.get("split_task"):
                    continue
                candidate_state = tasks.get(candidate.get("id"), {})
                candidate_worker = candidate_state.get("worker") if isinstance(candidate_state, dict) else ""
                if (isinstance(candidate_state, dict) and candidate_state.get("status") == "running"
                        and candidate_worker and candidate_worker != ctx.sid
                        and ctx.office.alive(candidate_worker, ctx.office.card(candidate_worker))):
                    replacement_active = True
                    break
        unfinished = []
        for task in plan_tasks if isinstance(plan_tasks, list) else []:
            if not isinstance(task, dict) or task.get("profile") == "observer":
                continue
            item = tasks.get(task.get("id"), {}) if isinstance(tasks, dict) else {}
            if item.get("status") not in ("completed", "failed", "blocked", "cancelled"):
                unfinished.append(str(task.get("id") or "unknown"))
        if unfinished and not replacement_active:
            return prompts.SUPERVISOR_OBSERVER_HOLD.format(tasks=", ".join(unfinished[:10]), count=len(unfinished))
        return None
    try:
        state = split.read_plan(ctx.office, ctx.sid)
    except (OSError, ValueError, TypeError, mail.MailError, split.SplitError) as exc:
        logger.warning(errors.LOG_MESSAGES['sessions.not_read_split_status'], ctx.sid, exc)
        # An unreadable durable queue cannot be assumed complete. Fail closed so
        # the coordinator can repair/report the state instead of claiming exit.
        return prompts.SESSION_SPLIT_STATUS_UNAVAILABLE % exc

    # A model-declared split plan is not executable until it has been durably
    # published. This catches disabled multi-session mode and plan-validation or
    # persistence failures, otherwise the coordinator could finish after merely
    # receiving a warning, silently dropping the requested work.
    manifest_path = getattr(ctx, "manifest", None)
    if manifest_path is not None:
        try:
            if is_link_or_reparse_point(Path(manifest_path)):
                raise ValueError(errors.ERROR_MESSAGES['sessions.session_manifest_path_is_unsafe'])
            manifest_bytes = read_bytes(Path(manifest_path), REQUEST_READ_CAP)
            manifest = load_yaml_document(manifest_bytes, max_bytes=REQUEST_READ_CAP) or {}
            protocol = manifest.get("protocol") if isinstance(manifest, dict) else None
            if isinstance(protocol, dict):
                pending_cancellations = protocol.get("split_cancel")
                if pending_cancellations not in (None, []):
                    return prompts.SESSION_SPLIT_CANCEL_PENDING_EXIT_HOLD
                pending_reviews = protocol.get("split_review")
                if pending_reviews not in (None, []):
                    return prompts.SESSION_SPLIT_REVIEW_PENDING_EXIT_HOLD
            declared_plan = protocol.get("split") if isinstance(protocol, dict) else None
        except (OSError, UnicodeError, ValueError, TypeError, yaml.YAMLError) as exc:
            logger.warning(errors.LOG_MESSAGES['sessions.not_read_split_status'], ctx.sid, exc)
            return prompts.SESSION_SPLIT_STATUS_UNAVAILABLE % exc
        if declared_plan is not None:
            try:
                split.validate_plan(declared_plan, allow_legacy_duplicates=True)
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

    Unread mail and unanswered asks are held first. Swarm mode does not release peer-mail holds after N rounds.
    Open child runs are awaited by inspecting their live state. No per-round release counter is used.
    The session's own outbox is flushed first, and answered asks are reconciled, so a model does not need
    to ask the user to relay agent-to-agent mail. Swarm work is checked before any bounded mail release:
    no final message while an active teammate is working or not ready.
    """
    flush_outbox(ctx)
    try:
        ctx.session._reconcile_awaiting()
    except (OSError, ValueError, TypeError, mail.MailError) as e:
        logger.warning(errors.LOG_MESSAGES['sessions.not_reconcile_awaited_peer'], ctx.sid, e)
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
        # No bounded release for open children in swarm mode. Wait for collective completion.
        ctx.session.beat(exit_held=held + 1)
        return scope.hold_note(ctx.office, kids)
    except (OSError, ValueError, TypeError, mail.MailError) as e:
        logger.warning(errors.LOG_MESSAGES['sessions.not_check_exit_hold'], ctx.sid, e)
        return None


def shared_refusal(run_state: Path, task: str, force: bool) -> Optional[str]:
    """With ``JINX_SESSIONS=0``: why this task must not replace the run in the shared files, or None (scope.py)."""
    try:
        agent = relative_posix(AGENT_DIR, project_root())
    except ValueError:
        agent = str(AGENT_DIR)
    return scope.shared_refusal(run_state, task, _lease(), force, mail.jinx_command(agent))


# ------------------------------------------------------------------------------ mail in the request
# RECENT_READS is configured centrally in config.py.


def working_set(ctx: Context) -> List[str]:
    """The files this session is busy with: held now, changed lately, and read most recently.

    The board tells the model about other sessions that touch these, and stays quiet about the rest.
    """
    card = ctx.session.card()
    rnd = ctx.round
    files = list(rnd.base) + list(mail.touched_of(card))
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
        logger.warning(errors.LOG_MESSAGES['sessions.not_build_mail_digest'], e)
        d = None
    extra = ctx.pending_notes
    swarm = None
    if round_start:
        try:
            swarm = team.swarm_context(ctx.office, ctx.sid)
        except (OSError, ValueError, TypeError, mail.MailError) as e:
            logger.warning(errors.LOG_MESSAGES['sessions.not_build_shared_swarm'], e)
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
        logger.warning(errors.LOG_MESSAGES['sessions.not_mark_mail_as'], e)
    flush_outbox(ctx)


def _note_outbox(ctx: Context, name: str, ok: bool, why: str) -> None:
    """A draft that was refused is reported to the model once, with the reason, next to the digest."""
    if not ok:
        ctx.pending_notes.append(prompts.SESSION_OUTBOX_NOT_SENT % (name, why))


def _auto_nudge_awaiting(ctx: Context) -> None:
    """Reserve and send one reminder for stale work replies, without racing mail.yaml writers.

    Transport receipts are deliberately excluded: the mailbox queues those automatically
    when an editor commits a message to its request. Only a human/model work response can
    benefit from a reminder. The reservation is persisted through Session.update_mail_state,
    never by an unlocked read/modify/write.
    """
    try:
        ctx.session._reconcile_awaiting()
        now = time.time()
        ttl = MAIL_NUDGE_TTL_S
        max_nudges = MAIL_NUDGE_MAX
        marker = mail.utc_iso(now)
        reservation_ids: Dict[str, str] = {}

        def reserve(state: Dict[str, Any]) -> bool:
            awaiting = state.get("awaiting")
            if not isinstance(awaiting, dict):
                return False
            changed = False
            for message_id, raw_info in list(awaiting.items()):
                if not isinstance(raw_info, dict) or raw_info.get("expects", "reply") == "ack":
                    continue
                info = dict(raw_info)
                reminders = max(0, mail._safe_int(info.get("reminders"), 0))
                if reminders >= max_nudges:
                    continue
                baseline = info.get("last_nudge") or info.get("sent")
                try:
                    age = now - mail.parse_iso(baseline) if isinstance(baseline, str) else ttl + 1
                except (TypeError, ValueError, OverflowError):
                    age = ttl + 1
                if age < ttl:
                    continue
                targets = mail.Session._awaiting_targets(info)
                live = [target for target in targets if ctx.office.alive(target)]
                if not live:
                    continue
                reservation_id = secrets.token_hex(16)
                info["reminders"] = reminders + 1
                info["last_nudge"] = marker
                info["nudge_reservation_id"] = reservation_id
                info["nudge_targets"] = live
                awaiting[message_id] = info
                reservation_ids[message_id] = reservation_id
                changed = True
            return changed

        if not ctx.session.update_mail_state(reserve):
            return

        def release(message_id: str, reservation_id: str, *, rollback: bool) -> None:
            def update(state: Dict[str, Any]) -> bool:
                awaiting = state.get("awaiting")
                info = awaiting.get(message_id) if isinstance(awaiting, dict) else None
                if (not isinstance(info, dict)
                        or info.get("nudge_reservation_id") != reservation_id):
                    return False
                info = dict(info)
                info.pop("nudge_targets", None)
                info.pop("nudge_reservation_id", None)
                if rollback:
                    info["reminders"] = max(0, mail._safe_int(info.get("reminders"), 1) - 1)
                    info.pop("last_nudge", None)
                awaiting[message_id] = info
                return True
            ctx.session.update_mail_state(update)

        for message_id, reservation_id in reservation_ids.items():
            current: Dict[str, Any] = {}

            def revalidate(state: Dict[str, Any], mid: str = message_id,
                           expected: str = reservation_id) -> bool:
                awaiting = state.get("awaiting")
                current_info = awaiting.get(mid) if isinstance(awaiting, dict) else None
                if (isinstance(current_info, dict)
                        and current_info.get("nudge_reservation_id") == expected
                        and current_info.get("last_nudge") == marker):
                    current.update(current_info)
                return False

            # Re-read under the state lock immediately before dispatch. The lock
            # cannot cover external delivery, but stale/cancelled reservations skip.
            if not ctx.session.update_mail_state(revalidate) or not current:
                release(message_id, reservation_id, rollback=True)
                continue
            targets = [target for target in current.get("nudge_targets", []) if ctx.office.alive(target)]
            if not targets:
                release(message_id, reservation_id, rollback=True)
                continue
            sent = current.get("sent")
            reminders = mail._safe_int(current.get("reminders"), 1)
            summary = prompts.MAIL_REMINDER_SUMMARY.format(mid=message_id)
            body = {
                "STATUS": "waiting",
                "DONE": prompts.MAIL_REMINDER_DONE.format(
                    message_id=message_id, summary=str(current.get("summary", ""))[:120]),
                "NOW": prompts.MAIL_REMINDER_NOW,
                "BLOCKED": prompts.MAIL_REMINDER_BLOCKED,
                "NEXT": prompts.MAIL_REMINDER_NEXT.format(mid=message_id),
                "FILES": "none",
                "EVIDENCE": prompts.MAIL_REMINDER_EVIDENCE.format(
                    sent=sent, reminders=reminders - 1),
            }
            try:
                receipt = ctx.session.send(targets, "tell", summary, body=body, re=message_id)
            except Exception:
                release(message_id, reservation_id, rollback=True)
                continue
            # A successful delivery consumes this nudge slot, last_nudge remains
            # only the cooldown timestamp, never the reservation owner token.
            release(message_id, reservation_id, rollback=not bool(receipt.delivered))
    except Exception as e:
        logger.warning(errors.LOG_MESSAGES['sessions.auto_nudge_s'], e)

def flush_outbox(ctx: Context) -> None:
    """Delivers the drafts in the outbox of this session. The ones that are refused are reported with the next
    request."""
    try:
        for item in ctx.session.flush_outbox():
            _note_outbox(ctx, *item)
    except (OSError, mail.MailError) as e:
        logger.warning(errors.LOG_MESSAGES['sessions.not_deliver_outbox_s'], e)
    _auto_nudge_awaiting(ctx)


# ------------------------------------------------------------------------------ file observations
# The passive hooks live separately from session lifecycle and coordination.
from .session_observation import (
    _in_ipc, _mentions, _own_prefixes, _shell_overlap, after_batch, before_batch,
    project_rel, record_file_read,
)


# ------------------------------------------------------------------------------ rounds and the end












def end(ctx: Context, *, completed: bool = False, status: str = "exit", close_children: bool = True) -> str:
    """The session is over (finished, deadlocked, aborted): free everything it held and say goodbye.

    ``completed`` is True for a run that ended on its own terms (``status``: exit, deadlock,
    hard_cap). Its team (the host it joined, the helpers that joined it) is told so, with a pointer to the
    .mbox of its last rounds. Everybody else sees it leave the board (``gone``) at their next round
    start: the notice would cost them tokens for a session they do not work with. Any other end (an
    error, a signal) just frees the leases and marks the session done.

    A completed run that changed files also has its rounds collected into one .mbox and .yaml
    (export.py). What comes back is the ``[JINX_EXPORT]`` line for the editor to pass on, or "".

    ``close_children`` (default True) closes still-unfinished sessions explicitly
    attached to this run. A no-progress stop passes False so it cannot orphan
    active child runs. Root-DAG workers are leaf sessions and never spawn helpers.
    """
    # Native worker assignments are dispatched only from the root's durable
    # split DAG. The separate room-helper bridge below reuses an already-running
    # root process and grants no DAG, spawn, or staffing authority.
    if ctx.split_team and ctx.split_task:
        try:
            failed = not completed or status != "exit"
            result_summary = mail._short(ctx.session.card().get("doing") or status, 1_000)
            # Failed/aborted workers report a concise failure reason, not a
            # structured success report that the queue would stringify as an error.
            result = (
                mail._short(f"{status}: {result_summary or errors.ERROR_MESSAGES['sessions.split_worker_failed']}", SPLIT_REPORT_SUMMARY_CHARS)
                if failed else _worker_split_report(ctx, result_summary)
            )
            split.complete_task(
                ctx.office, ctx.split_team, ctx.session, ctx.split_task, result,
                failed=failed,
                expected_generation=ctx.split_generation or None,
            )
        except (OSError, ValueError, mail.MailError, split.SplitError) as e:
            logger.warning(errors.LOG_MESSAGES['sessions.not_record_split_task'], ctx.split_task, e)
    try:
        for item in ctx.session.flush_outbox():     # drafts written in the last round still go out
            _note_outbox(ctx, *item)
    except (OSError, mail.MailError) as e:
        logger.warning(errors.LOG_MESSAGES['sessions.not_deliver_last_drafts'], e)
    try:
        if completed and ctx.office.teammates(ctx.session.sid):
            card = ctx.session.card()
            changed = sorted(ctx.session.rounds.glob("*.mbox"))
            refs = [mail.patch_ref(ctx.office, p) for p in changed[-5:]]
            task = mail._short(card.get("task"), 60)
            body: Dict[str, Any] = {"status": status, "rounds": card.get("round"), "changed_rounds": len(changed)}
            ctx.session.send("room", "tell", prompts.TEAM_FINISHED_SUMMARY.format(status=status, task=task), body=body, refs=refs)
    except (OSError, ValueError, mail.MailError) as e:
        logger.warning(errors.LOG_MESSAGES['sessions.not_announce_end_session'], e)
    exported = ""
    if completed:
        exported = export.auto(ctx.office, ctx.root, ctx.session.sid, export_dir())
    # Root coordinators retain the automatic helper bridge: when another
    # independent root is still active, attach to an existing live helper or
    # create exactly one room peer and publish the exact resume command. A DAG
    # worker or already-joined helper can never trigger this path.
    if completed and not ctx.split_team and not ctx.split_task:
        try:
            current_card = ctx.session.card()
            if _is_root_coordinator_card(ctx.sid, current_card):
                from . import barrier as _barrier
                _barrier.handoff(ctx)
        except (OSError, ValueError, TypeError, mail.MailError) as exc:
            logger.warning("Automatic helper handoff was not completed for %s: %s", ctx.sid, exc)
    # No scope outlives the one it was started in: runs that are still open inside this one are closed with it.
    # A no-progress stop (close_children=False) does NOT orphan still-unfinished
    # children, in particular any child held for exit. They are left for their own
    # drivers (and anything started after this snapshot sees the closed parent).
    try:
        closed, busy = (
            scope.close_tree(ctx.office, ctx.sid, ended=scope.ORPHANED if completed else scope.CANCELLED,
                             by="self", include_self=False)
            if close_children else ([], [])
        )
        if closed:
            logger.info(errors.LOG_MESSAGES['sessions.closed_s_s'], ctx.sid, ", ".join(closed))
        if busy:
            logger.warning(errors.LOG_MESSAGES['sessions.still_being_advanced_so'], ctx.sid, ", ".join(busy))
    except (OSError, ValueError, TypeError, mail.MailError) as e:
        logger.warning(errors.LOG_MESSAGES['sessions.not_close_runs_inside'], ctx.sid, e)
    try:
        ended = (scope.COMPLETE if status == "exit" else status) if completed else scope.ABORTED
        ctx.session.close(ended=ended, closed_by="self", closed_at=mail.utc_iso())
    except OSError as e:
        logger.warning(errors.LOG_MESSAGES['sessions.not_close_session_cleanly'], e)
    else:
        try:
            scope.discard_files(ctx.office, ctx.sid)
        except (OSError, ValueError, TypeError) as e:
            logger.warning(errors.LOG_MESSAGES['sessions.not_discard_batch_files'], ctx.sid, e)
    return exported


# Split plan coordination and round publication are a separate adapter layer.
from .session_split import (
    _prepare_split_plan, _publish_round, _worker_split_report, round_closed,
    split_handoff, split_status,
)
