# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Cognitive loop orchestration, execution controller, and IDE-IPC layer for JINX."""

import hashlib
import json
import logging
import math
import os
import re
import sys
import signal
import time
from typing import Any, Dict, List, Optional, Tuple

from pathlib import Path
import yaml

from . import context as runtime_context, errors, prompts
from .prompts import SYSTEM_PROMPT, TOOL_DEPTH_CRITICAL_MSG, construct_round_prompt
from .state import (
    AGENT_SET_KEY, CONFIG_MIN_KEY, StateBlock, is_count, merge_state, read_jinx, replace_file, staging_path, write_jinx,
)
from .tools import (
    host_capability_request,
    host_result_succeeded as _tool_result_succeeded,
    host_result_was_executed as _tool_result_was_executed,
    native_team_capacity, tool_schema,
)
from .pathutil import is_link_or_reparse_point, relative_posix
from . import knowledge, mail, memory, sessions, split, recovery
from .locking import process_lock
from .fileops import read_bytes
from .tool_validation import (
    _validate_tool_use_block, _file_write_policy_error, _validated_tool_calls, _clean_block,
)


from .config import (
    RUN_HARD_CAP as HARD_CAP, RUN_FINAL_HARD_CAP as FINAL_HARD_CAP,
    RUN_TOOL_DEPTH_CAP as TOOL_DEPTH_CAP,
    RUN_CONFIRM_ROUNDS as CONFIRM_ROUNDS,
    RUN_DEAD_ROUND_CAP as DEAD_ROUND_CAP,
    RUN_REPEAT_NOTICE_AFTER as REPEAT_NOTICE_AFTER, REPEAT_CALL_HARD,
    RUN_CALL_LEDGER_CAP as CALL_LEDGER_CAP,
    RUN_BACKGROUND_WAIT_TIMEOUT_S as BACKGROUND_WAIT_TIMEOUT,
    RUN_TOOL_RESULT_CACHE_CAP as TOOL_RESULT_CACHE_CAP, KEEP_IPC_ON_SIGNAL, AGENT_DIR,
    APPROACH_TEXT_SIMILARITY_THRESHOLD,
    GATE_ACTIVE_TTL_S, EVIDENCE_CHARS, EVIDENCE_FAILED,
    SPLIT_DEPENDENCY_RESULT_CHARS,
)

logger = logging.getLogger("jinx.runner")

# The full v3 report may legitimately reference up to roughly 190 distinct
# repository/search/fetch/approval/read-back calls. Keep enough authenticated
# metadata for a complete swarm handoff. File bodies are represented by hashes.
HOST_EVIDENCE_CAP = 256
MAX_TERMINAL_CAP = 2_147_483_647


# Adaptive execution windows. No model-authored, configured or CLI minimum
# cycle count gates task completion. The runner adds only evidence-based
# failure/write confirmations. Long tasks continue across
# rolling safety windows whenever fresh, non-repeating work is still being done.
# A window expiring is never success: after a full window without material progress
# the run ends incomplete and remains recoverable. No-progress detection is a
# recovery trigger, not a success path. The ledger persists across File-IPC restarts.

# IPC configuration (can be overridden via environment)


from .runner_yaml import (
    Dumper, str_presenter, JinxError, SerializationError, IPCError, Yaml,
    _yaml_fenced_blocks, parse_state_block,
)
from .runner_quality import (
    _RESULT_NOISE, _digest, check_exit, _get_val, _extract_graph_data, _node_ids, _edge_keys,
    _approach_text, _approach_graph_signature, _approach_signature, _text_strategy_similarity,
    _are_approaches_similar, _select_representative, _deadlock_signature, _score_entry_passes,
    _latest_scores, _no_progress_stalled, _abort_no_progress, _recover_deadlock,
    _task_preflight_ready, _quality_review_dimension_floor,
    _quality_review_requires_execution_check, _quality_review_ready, _quality_review_pending,
)
from .runner_history import (
    _has_orphan_tool_result, _has_unanswered_tool_use, _ROUND_PROMPT_RE, _STATE_FENCE_RE,
    _request_window_indices, _truncate_result_text, _is_round_prompt_content, _newest_round_index,
    _cap_tool_results, _elide_round_prompts, _elide_state_echo_text, _elide_state_echoes,
    _elide_duplicate_assistant_text, _abridge_history_window, compact_history_for_request,
    _persist_window, _shrink_tool_inputs, summarize_dropped_history,
    _request_messages as _build_request_messages,
)
from .runner_host import (
    _native_memory_active, _host_metadata_from_environment, _update_host_facilities,
    _update_host_capabilities, _update_host_team_capability, _native_team_capacity,
)


def _required_swarm_queue_completed(queue_state: Any) -> bool:
    """Require every task in the coordinator-authored DAG to be completed."""
    if not isinstance(queue_state, dict) or queue_state.get("status") != "completed":
        return False
    contract = queue_state.get("parent_preflight_contract")
    contract_preflight = contract.get("preflight") if isinstance(contract, dict) else None
    if not (isinstance(contract_preflight, dict)
            and contract_preflight.get("schema_version") == 3
            and contract_preflight.get("stage") == "ready"):
        return False
    plan = queue_state.get("plan")
    task_states = queue_state.get("tasks")
    plan_tasks = plan.get("tasks") if isinstance(plan, dict) else None
    if not isinstance(plan_tasks, list) or not isinstance(task_states, dict) or not plan_tasks:
        return False
    if any(
        not isinstance(task, dict)
        or not isinstance(task_states.get(task.get("id")), dict)
        or task_states[task.get("id")].get("status") != "completed"
        for task in plan_tasks
    ):
        return False
    # Worker count and role composition are runtime scheduling decisions.
    # Completion is established by the durable task ledger above, not by a
    # fixed five-role roster or a prescribed number of distinct worker IDs.
    return True


def _root_swarm_queue_unresolved(jinx: Dict[str, Any], session_ctx: Any) -> bool:
    """Require a completed queue for swarm runs, not for a phases-only fallback.

    A missing queue is expected when the host could not guarantee native swarm
    dispatch and the task is being completed through ``state.phases``. Once a
    durable queue exists, however, it remains an obligation even if the host's
    capabilities later change: every queued worker task must still complete.
    """
    if session_ctx is None or sessions.is_swarm_worker(session_ctx) or not sessions.enabled():
        return False
    state = jinx.get("state") if isinstance(jinx, dict) else None
    state = state if isinstance(state, dict) else {}
    preflight = state.get("preflight") if isinstance(state.get("preflight"), dict) else {}
    if preflight.get("schema_version") != 3 or preflight.get("stage") != "ready":
        return False
    try:
        queue_state = split.read_plan(session_ctx.office, session_ctx.sid)
    except (OSError, ValueError, mail.MailError, split.SplitError):
        return True
    phases = state.get("phases")
    if isinstance(phases, list) and phases and not queue_state:
        return False
    return not _required_swarm_queue_completed(queue_state)


def _goal_unresolved(
    jinx: Dict[str, Any], scores: List[Any], exit_floor: int, rnd: int,
    ledger: Optional[Dict[str, Any]] = None, *, session_ctx: Any = None,
) -> bool:
    """True when work remains or exit conditions are not satisfied."""
    state = jinx.get("state") or {}
    preflight_required = (
        jinx.get("preflight_required") is True
        or bool(ledger and ledger.get("preflight_required") is True)
    )
    if preflight_required and not _task_preflight_ready(
        jinx, required=True, required_version=(ledger or {}).get("preflight_schema_required"),
    ):
        return True
    preflight = state.get("preflight") if isinstance(state.get("preflight"), dict) else {}
    if preflight.get("output_mode") in ("artifact", "mixed"):
        deliverables = preflight.get("deliverables") if isinstance(preflight.get("deliverables"), list) else []
        required_deliverables = [
            item for item in deliverables
            if isinstance(item, dict) and item.get("required") is True
        ]
        if not required_deliverables or any(item.get("status") != "verified" for item in required_deliverables):
            return True
    if _root_swarm_queue_unresolved(jinx, session_ctx):
        return True
    if isinstance(state.get("open"), list) and any(str(x).strip() for x in state.get("open") or []):
        return True
    has_scores, latest_all_pass = _latest_scores(scores)
    if not has_scores or not latest_all_pass:
        return True
    if not _quality_review_ready(jinx, scores, rnd, ledger):
        return True
    command_evidence = None if ledger is None else bool(ledger.get("last_round_checks", 0))
    pending_confirmation = bool(ledger and ledger.get("confirmation_pending_round"))
    if not check_exit(
        scores, exit_floor, rnd, last_round_had_command=command_evidence,
        confirmation_pending=pending_confirmation,
    ):
        return True
    return False


REQUEST_PATH: Path = AGENT_DIR / "jinx_request.yaml"
RESPONSE_PATH: Path = AGENT_DIR / "jinx_response.yaml"
RUN_STATE_PATH: Path = AGENT_DIR / "jinx_run_state.yaml"
SESSION: Optional["sessions.Context"] = None
_TASK_PROFILE_PATHS: Optional[tuple[Path, Path]] = None
_TASK_PROFILE_ROOT: Optional[Path] = None


def bind_session(ctx: "sessions.Context") -> None:
    """Points every file of the run at this session's own directory.

    Without it every process shares ``.agent/jinx_request.yaml`` and friends, so two editors
    that start JINX in one project wipe each other's work. The paths are module attributes read
    at call time, so rebinding them here is all the rest of the runner needs.
    """
    global SESSION, REQUEST_PATH, RESPONSE_PATH, RUN_STATE_PATH
    global _TASK_PROFILE_PATHS, _TASK_PROFILE_ROOT
    from . import task_profiles

    SESSION = ctx
    REQUEST_PATH, RESPONSE_PATH, RUN_STATE_PATH = ctx.request, ctx.response, ctx.run_state
    # state._resolve_jinx_path() reads this variable on every access, so the manifest follows the session.
    os.environ["JINX_PATH"] = str(ctx.manifest)
    _TASK_PROFILE_PATHS = task_profiles.ensure_session_profiles(ctx.dir)
    _TASK_PROFILE_ROOT = ctx.root


def bind_shared_profile() -> None:
    """Bind task profiles for the explicitly single-session compatibility mode.

    The CLI holds the shared-run OS lock for the whole transition, so this one
    profile pair cannot race with another JINX driver when sessions are disabled.
    """
    global _TASK_PROFILE_PATHS, _TASK_PROFILE_ROOT
    from . import task_profiles

    profile_dir = AGENT_DIR / "ipc" / "shared-profile"
    _TASK_PROFILE_PATHS = task_profiles.ensure_session_profiles(profile_dir)
    _TASK_PROFILE_ROOT = AGENT_DIR.parent


JINX_GATE_PATH = AGENT_DIR / "ipc" / "jinx_gate.yaml"
_JINX_GATE_TOKEN: Optional[str] = None


def _gate_keep(active: Any, sid: str, now: float) -> List[Dict[str, Any]]:
    """The entries of the shared gate worth keeping when this process adds its own.

    One per session, never this session's own (it is written again below), and none older than
    ``GATE_ACTIVE_TTL_S``: a writer that dies leaves its entry behind, and an entry nobody refreshed
    for an hour names a driver that is gone. Without this the shared file would be a single-slot
    registry - whichever session wrote last would be the only one an editor or a host tool could see.
    """
    kept: List[Dict[str, Any]] = []
    seen = set()
    for item in active if isinstance(active, list) else []:
        if not isinstance(item, dict):
            continue
        who = item.get("session")
        if not isinstance(who, str) or not mail._SID_RE.fullmatch(who) or who == sid or who in seen:
            continue
        try:
            stamp = item.get("updated_at")
            if isinstance(stamp, bool):
                raise ValueError(errors.ERROR_MESSAGES['runner.boolean_gate_timestamp'])
            stamp = float(stamp or 0)
            fresh = math.isfinite(stamp) and now - stamp <= GATE_ACTIVE_TTL_S
        except (TypeError, ValueError, OverflowError):
            fresh = False
        if not fresh:
            continue
        seen.add(who)
        kept.append(item)
    return kept


def _gate_session_id() -> str:
    if SESSION is not None:
        return str(getattr(SESSION, "sid", "") or "")
    try:
        data = Yaml.load_from_file(RUN_STATE_PATH)
        if isinstance(data, dict):
            sid = data.get("session")
            if isinstance(sid, str) and mail._SID_RE.fullmatch(sid):
                return sid
    except Exception:
        pass
    return ""


def _gate_paths(session_id: str) -> Tuple[str, str]:
    if session_id and mail._SID_RE.fullmatch(session_id) and SESSION is not None and str(getattr(SESSION, "sid", "")) == session_id:
        req = SESSION.request
        res = SESSION.response
    elif session_id and mail._SID_RE.fullmatch(session_id):
        base = AGENT_DIR / "ipc" / "sessions" / session_id
        req = base / sessions.REQUEST_NAME
        res = base / sessions.RESPONSE_NAME
    else:
        req = REQUEST_PATH
        res = RESPONSE_PATH
    try:
        root = Path(os.environ.get("JINX_PROJECT_ROOT") or AGENT_DIR.parent).resolve()
        req_s = relative_posix(req, root)
        res_s = relative_posix(res, root)
    except Exception:
        req_s, res_s = str(req), str(res)
    return req_s, res_s


def _write_jinx_gate(waiting_state: str) -> None:
    global _JINX_GATE_TOKEN
    try:
        sid = _gate_session_id()
        req_s, res_s = _gate_paths(sid)
        token_path = (SESSION.dir / "jinx_gate.token") if SESSION is not None else (AGENT_DIR / "ipc" / "jinx_gate.token")
        if _JINX_GATE_TOKEN is None:
            try:
                if is_link_or_reparse_point(token_path):
                    raise OSError(errors.ERROR_MESSAGES['runner.gate_token_path_is_a_symlink_or_reparse_point'])
                if token_path.exists() and not token_path.is_file():
                    raise OSError(errors.ERROR_MESSAGES['runner.gate_token_path_is_not_a_regular_file'])
                _JINX_GATE_TOKEN = read_bytes(token_path, 4096).decode("utf-8").strip() or None
            except (OSError, UnicodeError, ValueError):
                _JINX_GATE_TOKEN = None
        if _JINX_GATE_TOKEN is None:
            _JINX_GATE_TOKEN = hashlib.sha256(f"{sid}:{os.getpid()}:{time.time()}:{os.urandom(8).hex()}".encode("utf-8")).hexdigest()[:24]
            try:
                token_path.parent.mkdir(parents=True, exist_ok=True)
                if not token_path.exists() and not is_link_or_reparse_point(token_path):
                    from .mail import atomic_write
                    atomic_write(token_path, _JINX_GATE_TOKEN, fsync=True)
            except (OSError, ValueError):
                pass
        from . import supervision
        process_birth = supervision.process_birth_token(os.getpid())
        marker = {
            "version": 2,
            "updated_at": time.time(),
            "pid": os.getpid(),
            "process_birth": process_birth,
            "session": sid,
            "state": "active",
            "waiting_for": waiting_state,
            "request": req_s,
            "response": res_s,
            "token": _JINX_GATE_TOKEN,
        }
        payload = {
            "version": 2,
            "updated_at": marker["updated_at"],
            "pid": os.getpid(),
            "session": sid,
            "waiting_for": waiting_state,
            "token": _JINX_GATE_TOKEN,
            "active": [marker] if sid or req_s else [],
        }
        JINX_GATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        # Several sessions write this file at once, so it is a registry and not a single slot: the entries
        # other sessions left are kept, and the read-modify-write runs under the same OS file lock the
        # ledger uses, so two writers cannot drop each other's entry.
        gate_lock = JINX_GATE_PATH.with_suffix(".lock")
        if is_link_or_reparse_point(JINX_GATE_PATH) or is_link_or_reparse_point(gate_lock):
            raise OSError(errors.ERROR_MESSAGES['runner.shared_gate_path_or_lock_is_unsafe'])
        with process_lock(gate_lock, 2.0) as held:
            if not held:
                logger.warning(errors.LOG_MESSAGES['runner.skipping_shared_jinx_gate'])
            else:
                try:
                    old = Yaml.load_from_file(JINX_GATE_PATH) if JINX_GATE_PATH.exists() else None
                except Exception:
                    old = None
                others = _gate_keep(old.get("active") if isinstance(old, dict) else None, sid, marker["updated_at"])
                payload["active"] = others + payload["active"]
                Yaml.safe_atomic_write(JINX_GATE_PATH, payload)
        if sid:
            marker_path = AGENT_DIR / "ipc" / "sessions" / sid / "gate.yaml"
            marker_path.parent.mkdir(parents=True, exist_ok=True)
            Yaml.safe_atomic_write(marker_path, marker)
            if SESSION is not None and SESSION.sid == sid:
                SESSION.session.beat(runner_pid=os.getpid(), runner_birth=process_birth,
                                     runner_gate_token=_JINX_GATE_TOKEN, runner_gate_updated_at=marker["updated_at"],
                                     runner_waiting_for=waiting_state)
    except Exception as e:
        logger.warning(errors.LOG_MESSAGES['runner.not_write_jinx_gate'], e)


def _clear_jinx_gate() -> None:
    global _JINX_GATE_TOKEN
    try:
        sid = _gate_session_id()
        if sid:
            marker_path = AGENT_DIR / "ipc" / "sessions" / sid / "gate.yaml"
            try:
                marker = Yaml.load_from_file(marker_path) if marker_path.exists() else {}
                if not isinstance(marker, dict):
                    marker = {}
                marker.update({"version": 2, "updated_at": time.time(), "session": sid, "state": "closed", "pid": os.getpid()})
                marker_path.parent.mkdir(parents=True, exist_ok=True)
                Yaml.safe_atomic_write(marker_path, marker)
            except Exception:
                pass
        if JINX_GATE_PATH.exists():
            # The file is shared by every session, so this is a read-modify-write like the write above:
            # under the lock, and it removes this session's entry only. Dropping the whole file would
            # take the other sessions' entries with it, and they would look gone to an editor or a host.
            gate_lock = JINX_GATE_PATH.with_suffix(".lock")
        if is_link_or_reparse_point(JINX_GATE_PATH) or is_link_or_reparse_point(gate_lock):
            raise OSError(errors.ERROR_MESSAGES['runner.shared_gate_path_or_lock_is_unsafe'])
        with process_lock(gate_lock, 2.0) as held:
                if not held:
                    logger.warning(errors.LOG_MESSAGES['runner.skipping_shared_jinx_gate_2'])
                    return
                data = Yaml.load_from_file(JINX_GATE_PATH)
                active = data.get("active") if isinstance(data, dict) else None
                if isinstance(active, list) and sid:
                    active = [a for a in active if not (isinstance(a, dict) and str(a.get("session") or "") == sid)]
                    if active:
                        data["active"] = active
                        data["updated_at"] = time.time()
                        Yaml.safe_atomic_write(JINX_GATE_PATH, data)
                        return
                JINX_GATE_PATH.unlink(missing_ok=True)
    except Exception:
        # A failed write leaves a stale entry behind, which the TTL in ``_gate_keep`` drops. The file
        # itself must stay, or the entries of the sessions that are still running would go with it.
        pass
    _JINX_GATE_TOKEN = None
def _remove_ipc_files() -> None:
    """Remove this process's YAML IPC files without touching another session."""
    if _IPC_OWNER:
        for p in (REQUEST_PATH, RESPONSE_PATH, RUN_STATE_PATH):
            p.unlink(missing_ok=True)
    _clear_jinx_gate()


def clean_up_ipc_files() -> None:
    """Ends a run: removes its IPC files and, with sessions, frees what the session held."""
    _remove_ipc_files()
    if SESSION is not None:
        sessions.end(SESSION)


# AGENT_DIR is derived from this module's location, not from the CWD, so the IPC
# paths above are shared by *every* process that imports jinx. An editor, a
# linter or a test runner that merely imports the package and then receives
# Ctrl+C would delete a live session's request, response and run state - the
# session it has no part in, from whatever directory it happens to be in. Only
# the process that actually wrote those files may remove them.
_IPC_OWNER = False


def _claim_ipc_files() -> None:
    """Record that this process created the IPC files and may clean them up."""
    global _IPC_OWNER
    _IPC_OWNER = True


# Register cleanup handlers to ensure IPC files are removed on exit/signals.
def _signal_cleanup(signum=None, frame=None) -> None:
    """The handler of the signals that end a run: removes the IPC files if this process created them (and
    ``JINX_KEEP_IPC_ON_SIGNAL`` is not set), then ends the process."""
    try:
        logger.info(errors.LOG_MESSAGES['runner.signal_s_received_cleaning'], signum)
    except Exception:
        pass
    # Escape hatch: keep the IPC files so a run interrupted mid-round can be
    # inspected or resumed. Deleting them on Ctrl+C destroys the only record of
    # what the model was last told, which is usually exactly what you need when
    # a loop is misbehaving. Set JINX_KEEP_IPC_ON_SIGNAL=1 to preserve them.
    keep = KEEP_IPC_ON_SIGNAL
    if keep:
        try:
            logger.warning(
                errors.LOG_MESSAGES['runner.jinx_keep_ipc_signal']
            )
        except Exception:
            pass
    else:
        if _IPC_OWNER:
            try:
                clean_up_ipc_files()
            except Exception:
                pass
        else:
            # Not a failure: a bystander process (editor, linter, test runner)
            # was interrupted, and the session files belong to a run that is
            # still going. Deleting them here would destroy that run's only
            # record of the current round.
            try:
                logger.warning(
                    errors.LOG_MESSAGES['runner.signal_s_received_process'], signum, AGENT_DIR,
                )
            except Exception:
                pass
    # Use os._exit to avoid sys.exit raising SystemExit inside a signal handler,
    # which can cause recursion if the handler itself was invoked during cleanup.
    try:
        os._exit(1)
    except Exception:
        pass


def _install_signal_handlers() -> None:
    """Installs the IPC cleanup handlers for the signals a run can receive.

    Registration is deliberately deferred to the run entry points instead of
    happening at import time. This module is imported by test runners, editor
    integrations and lint tooling, and the handler ends the process with
    ``os._exit`` while deleting the IPC files. Installed on import, it silently
    disarmed Ctrl+C in every one of those processes and removed files they had
    no business removing. The agent is supposed to be stopped, not to vanish.
    """
    # SIGBREAK is the one Windows actually adds (Ctrl+Break). SIGHUP is the one
    # POSIX hosts have and Windows lacks. Listing both keeps each platform's
    # interrupt path registered instead of relying on getattr to fail.
    for sig in ("SIGINT", "SIGTERM", "SIGBREAK", "SIGHUP"):
        try:
            signum = getattr(signal, sig)
            signal.signal(signum, _signal_cleanup)
        except (AttributeError, OSError, RuntimeError):
            # Some signals may not be available on all platforms (e.g., SIGHUP on Windows)
            continue


def _resolve_min_rounds(jinx: Dict[str, Any], min_override: Optional[int]) -> int:
    """Compatibility shim: task completion is never gated by a fixed cycle count."""
    del jinx, min_override
    return 0


def _loop_of(jinx: Dict[str, Any]) -> Dict[str, Any]:
    """The ``protocol.loop`` mapping stored in the manifest, or a throwaway ``{}``."""
    protocol = jinx.get("protocol")
    if isinstance(protocol, dict):
        loop = protocol.get("loop")
        if isinstance(loop, dict):
            return loop
    return {}


def _scores_of(jinx: Dict[str, Any]) -> List[Any]:
    """A copy of the stored score list, or ``[]`` when the manifest has none."""
    state = jinx.get("state")
    scores = state.get("scores") if isinstance(state, dict) else None
    return list(scores) if isinstance(scores, list) else []


def _discard_sizing(jinx: Dict[str, Any]) -> None:
    """Remove legacy model-authored sizing markers from older manifests.

    Older releases allowed the model to write ``protocol.loop.min``. Restore the
    saved value only as inert legacy configuration, current execution ignores it.
    """
    loop = _loop_of(jinx)
    if not loop.get(AGENT_SET_KEY):
        return
    configured = loop.pop(CONFIG_MIN_KEY, None)
    if is_count(configured):
        loop["min"] = configured
    else:
        loop.pop("min", None)
    loop.pop(AGENT_SET_KEY, None)


def _recovery_store() -> recovery.RecoveryStore:
    return recovery.RecoveryStore(project_root=sessions.project_root())


def _refresh_recovery_state(run_state: Dict[str, Any], *, session_id: Optional[str] = None) -> str:
    """Reconcile confirmed writes and refresh the durable recovery receipt view."""
    vault = _recovery_store()
    try:
        restored = vault.recover_confirmed(session_id=session_id)
        run_state["recovery_ledger"] = vault.snapshot(session_id=session_id)
        notice = vault.startup_notice()
        if restored:
            notice = (notice + "\n" if notice else "") + errors.RUNTIME_NOTICES[
                "recovery.automatically_restored_count"
            ].format(count=len(restored))
        run_state["recovery_notice"] = notice
        run_state.pop("recovery_blocked", None)
        return notice
    except recovery.RecoveryError as exc:
        run_state["recovery_blocked"] = True
        notice = errors.RUNTIME_NOTICES["recovery.integrity_blocked_notice"].format(error=exc)
        run_state["recovery_notice"] = notice
        return notice


def _init_new_session(task: str, jinx: Dict[str, Any]) -> None:
    """Initializes a fresh task session in the JINX state."""
    assignment: Dict[str, Any] = {}
    if SESSION is not None:
        try:
            if isinstance(SESSION.split_assignment, dict) and SESSION.split_assignment:
                assignment = SESSION.split_assignment
            else:
                card = SESSION.session.card()
                raw_assignment = card.get("split_assignment")
                if isinstance(raw_assignment, dict):
                    assignment = raw_assignment
        except (OSError, ValueError):
            assignment = {}
    facts: List[str] = []
    if SESSION is not None:
        # Workers always receive a task-private scratch namespace. The root
        # coordinator receives one only when the trusted host has verified a
        # native team, so single-session tasks do not leave orphaned scratch.
        try:
            should_provision_scratch = bool(SESSION.split_task)
            if not should_provision_scratch:
                host_team = _host_metadata_from_environment().get("host_team")
                should_provision_scratch = native_team_capacity(host_team) > 0
            if should_provision_scratch:
                from . import swarm_cleanup
                scratch_root = swarm_cleanup.ensure_task_scratch_root(
                    SESSION.root,
                    SESSION.split_team or SESSION.sid,
                    SESSION.split_task or "coordinator",
                )
                facts.append(prompts.SPLIT_SCRATCH_ROOT_FACT.format(path=scratch_root))
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            # Never fall back to a guessed path. The agent is told not to create
            # disposable artefacts elsewhere when safe isolation is unavailable.
            facts.append(prompts.SPLIT_SCRATCH_UNAVAILABLE_FACT.format(reason=str(exc)[:300]))
    if assignment:
        task = prompts.SPLIT_TASK_LABEL.format(
            task_id=assignment.get("id"), description=assignment.get("description")
        )
        context = str(assignment.get("context") or "").strip()
        acceptance = assignment.get("acceptance") if isinstance(assignment.get("acceptance"), list) else []
        files = assignment.get("files") if isinstance(assignment.get("files"), list) else []
        reads = assignment.get("reads") if isinstance(assignment.get("reads"), list) else files
        writes = assignment.get("writes") if isinstance(assignment.get("writes"), list) else []
        if context:
            facts.append(prompts.SPLIT_CONTEXT_FACT.format(context=context))
        assigned_milestones = assignment.get("milestone_ids") if isinstance(assignment.get("milestone_ids"), list) else []
        parent_contract = assignment.get("parent_preflight_contract") if isinstance(assignment.get("parent_preflight_contract"), dict) else {}
        if assigned_milestones:
            facts.append("PARENT_MILESTONE_ASSIGNMENT=" + ", ".join(str(item) for item in assigned_milestones))
        if parent_contract:
            digest = str(parent_contract.get("digest") or "")
            parent_report = parent_contract.get("preflight") if isinstance(parent_contract.get("preflight"), dict) else {}
            if digest:
                facts.append(errors.RUNTIME_NOTICES["worker.parent_contract"].format(
                    digest=digest, objective=str(parent_report.get("objective") or "")[:800],
                ))
                facts.append("PARENT_SELECTED_APPROACH=" + str(parent_report.get("selected_approach") or "")[:1200])
                facts.append("PARENT_ARCHITECTURE=" + str(parent_report.get("architecture") or "")[:2400])
                facts.append("PARENT_CONSTRAINTS=" + " | ".join(str(item)[:300] for item in parent_report.get("constraints", [])[:12]))
                facts.append("PARENT_ACCEPTANCE=" + " | ".join(str(item)[:300] for item in parent_report.get("acceptance", [])[:12]))
                parent_approval = parent_report.get("execution_approval") if isinstance(parent_report.get("execution_approval"), dict) else None
                parent_estimate = parent_report.get("estimate") if isinstance(parent_report.get("estimate"), dict) else {}
                if parent_approval:
                    facts.append(errors.RUNTIME_NOTICES["worker.parent_execution_budget"].format(
                        approved_hours=parent_approval.get("approved_hours"),
                        approved_elapsed_hours=parent_approval.get("approved_elapsed_hours"),
                        likely_hours=parent_estimate.get("likely_hours"),
                        likely_elapsed_hours=parent_estimate.get("likely_elapsed_hours"),
                    ))
                for alternative in parent_report.get("alternatives", [])[:3]:
                    if isinstance(alternative, dict):
                        facts.append(
                            "PARENT_ALTERNATIVE=" + str(alternative.get("name", ""))[:120]
                            + ", summary=" + str(alternative.get("summary", ""))[:400]
                            + ", benefits=" + ", ".join(str(item)[:180] for item in alternative.get("benefits", [])[:5])
                            + ", tradeoffs=" + ", ".join(str(item)[:180] for item in alternative.get("tradeoffs", [])[:5])
                        )
                for criterion in parent_report.get("decision_criteria", [])[:4]:
                    if isinstance(criterion, dict):
                        facts.append(
                            "PARENT_DECISION_CRITERION=" + str(criterion.get("name", ""))[:160]
                            + ", weight=" + str(criterion.get("weight", ""))
                            + ", scores=" + str(criterion.get("scores", {}))[:600]
                            + ", rationale=" + str(criterion.get("rationale", {}))[:900]
                        )
                for source in parent_report.get("sources", [])[:8]:
                    if isinstance(source, dict):
                        facts.append(
                            "PARENT_RESEARCH_SOURCE=" + str(source.get("title", ""))[:180]
                            + ", url=" + str(source.get("url", ""))[:1000]
                            + ", publisher=" + str(source.get("publisher", ""))[:120]
                            + ", accessed_at=" + str(source.get("accessed_at", ""))[:32]
                            + ", finding=" + str(source.get("finding", ""))[:500]
                        )
                for search in parent_report.get("research_searches", [])[:6]:
                    if isinstance(search, dict):
                        facts.append(
                            "PARENT_RESEARCH_SEARCH=" + str(search.get("kind", ""))
                            + ", query=" + str(search.get("query", ""))[:500]
                            + ", purpose=" + str(search.get("purpose", ""))[:300]
                            + ", results=" + ", ".join(str(item)[:500] for item in search.get("source_urls", [])[:10])
                        )
                for finding in parent_report.get("repository_findings", [])[:10]:
                    if isinstance(finding, dict):
                        facts.append(
                            "PARENT_REPOSITORY_FINDING=" + str(finding.get("path", ""))[:500]
                            + ", finding=" + str(finding.get("finding", ""))[:700]
                        )
                milestone_records = [item for item in parent_report.get("milestones", []) if isinstance(item, dict)]
                milestone_by_id = {str(item.get("id")): item for item in milestone_records if item.get("id")}
                relevant_ids = set(str(item) for item in assigned_milestones)
                # Include the complete dependency ancestry of the worker's own
                # milestones, not unrelated branches of the parent roadmap.
                pending_ids = list(relevant_ids)
                while pending_ids:
                    current_id = pending_ids.pop()
                    current = milestone_by_id.get(current_id)
                    if not current:
                        continue
                    for dependency in current.get("depends_on", []):
                        dependency_id = str(dependency)
                        if dependency_id not in relevant_ids:
                            relevant_ids.add(dependency_id)
                            pending_ids.append(dependency_id)
                for milestone in milestone_records:
                    if str(milestone.get("id")) in relevant_ids:
                        facts.append(
                            "PARENT_MILESTONE=" + str(milestone.get("id", ""))
                            + ", owner=" + str(milestone.get("owner_id", ""))
                            + ", title=" + str(milestone.get("title", ""))[:180]
                            + ", depends_on=" + ",".join(str(item) for item in milestone.get("depends_on", [])[:20])
                            + ", acceptance=" + " | ".join(str(item)[:240] for item in milestone.get("acceptance", [])[:8])
                            + ", estimate=" + str(milestone.get("estimate", {}))[:400]
                        )
                evidence_records = [item for item in parent_contract.get("evidence", []) if isinstance(item, dict)]
                if evidence_records:
                    # The full evidence records remain in the digest-bound
                    # assignment contract, summarize their identities in facts
                    # so a worker can connect every report claim to its receipt.
                    for offset in range(0, min(len(evidence_records), 48), 8):
                        chunk = evidence_records[offset:offset + 8]
                        facts.append("PARENT_VERIFIED_HOST_EVIDENCE=" + " | ".join(
                            str(item.get("tool_call_id", "")) + ":" + str(item.get("tool_name", item.get("kind", "")))
                            + (" url=" + str(item.get("url", ""))[:120] if item.get("url") else "")
                            + (" path=" + str(item.get("path", ""))[:120] if item.get("path") else "")
                            for item in chunk
                        ))
        facts.extend(prompts.SPLIT_ACCEPTANCE_FACT.format(criterion=item) for item in acceptance if isinstance(item, str))
        facts.append(prompts.SPLIT_READS_FACT.format(
            paths=", ".join(str(path) for path in reads) or prompts.SPLIT_READS_UNDECLARED,
        ))
        facts.append(prompts.SPLIT_WRITES_FACT.format(
            paths=", ".join(str(path) for path in writes) or prompts.SPLIT_WRITES_UNDECLARED,
        ))
        if not assignment.get("write_scope_declared", False):
            facts.append(prompts.SPLIT_LEGACY_WRITES_FACT)
        profile = str(assignment.get("profile") or "general")
        profile_instructions = str(assignment.get("profile_instructions") or "")
        facts.append(prompts.SPLIT_PROFILE_FACT.format(
            profile=profile, instructions=profile_instructions,
        ).strip())
        if assignment.get("workspace_mode") == "worktree":
            facts.append(prompts.SPLIT_WORKTREE_FACT)
        dependency_results = assignment.get("dependency_results")
        locally_omitted = False
        if isinstance(dependency_results, list) and dependency_results:
            handoff, locally_omitted = split.dependency_handoff_text(
                dependency_results, SPLIT_DEPENDENCY_RESULT_CHARS,
            )
            facts.append(prompts.SPLIT_DEPENDENCY_HANDOFF_FACT.format(results=handoff))
        if assignment.get("dependency_results_omitted") or locally_omitted:
            # `dependency_results_omitted` counts whole records. The local flag
            # also covers detail fields dropped from a record to fit the YAML
            # budget, so do not inflate the missing-record count by one.
            facts.append(prompts.SPLIT_DEPENDENCY_HANDOFF_OMITTED)
        retry_context = str(assignment.get("retry_context") or "").strip()
        if retry_context:
            facts.append(prompts.SPLIT_RETRY_CONTEXT_FACT.format(
                attempt=max(1, int(assignment.get("attempt", 1)) - 1), context=retry_context
            ))
    if not isinstance(jinx.get("state"), dict):
        jinx["state"] = {}
    # Phases belong to one task. A fresh task must not inherit the previous
    # task's immutable phase history or hit the phase-count cap, resumed sessions
    # do not enter this initializer and therefore retain their existing plan.
    jinx["state"].pop("phases", None)
    jinx["state"].pop("preflight", None)
    jinx["state"].pop("quality_review", None)
    # This code-owned flag survives model state merges. Every fresh root or
    # worker task must complete its scoped preflight before canonical writes.
    jinx["preflight_required"] = True
    jinx["preflight_schema_required"] = 3
    jinx["state"].update({
        "task": task, "facts": facts, "scores": [], "debt": [],
        "open": [], "exit_ready": False, "deadlock": False
    })
    _discard_sizing(jinx)
    write_jinx(jinx)
    # NOTE: the durable lesson ledger in .agent/lessons.yaml is deliberately left
    # untouched. A new task wipes working memory, but what was learned is exactly
    # what should carry over, resetting it here would make the store decay at the
    # same rate as the state it is supposed to outlast.


# ------------------------------------------------------------------------------
# Adaptive execution window: the ledger and the rules that read it.
#
# The ledger lives in ``run_state["rounds"]`` because each IPC round is a new
# process. It records host-observed mutations, validation results and durable
# state advancement. Tool-call novelty alone never extends the execution window.
# ------------------------------------------------------------------------------

# Run-time noise that makes two identical outcomes look different: durations,
# addresses and timestamps. Stripped before a result is fingerprinted, so a
# test run that fails the same way twice is recognised as doing so. It is
# deliberately narrow: digits in general are NOT removed, because "3 failed" and
# "2 failed" are exactly the difference this has to keep.

FILE_PROGRESS_LEDGER_CAP = 512

def _new_ledger() -> Dict[str, Any]:
    """An empty round ledger."""
    return {
        "declared": 0, "shown": 0, "dead": 0, "dead_streak": 0,
        "last_fail": 0, "round_calls": 0, "round_novel": 0, "calls": {},
        "no_state_streak": 0, "same_state_streak": 0,
        "recoveries": 0, "deadlock_signature": "", "deadlock_reference": "",
        "hard_cap": HARD_CAP, "terminal_cap": FINAL_HARD_CAP,
        "terminal_min_rounds": None,
        "file_write_count": 0, "confirmed_file_write_count": 0,
        "shell_write_generation": 0,
        "round_checks": 0, "round_successful_checks": 0, "round_successful_check_ids": [],
        "round_reads": 0, "round_verified_read_ids": [], "round_file_writes": 0,
        "round_material_mutations": 0,
        "last_round_calls": 0, "last_round_checks": 0, "last_round_successful_checks": 0,
        "last_round_successful_check_ids": [], "last_round_reads": 0,
        "last_round_verified_read_ids": [],
        "last_round_novel": 0, "last_round_file_writes": 0,
        "last_round_material_mutations": 0,
        "last_round_confirming": False,
        "confirmation_pending_round": 0, "confirmed_fail_round": 0,
        "recovery_mode": False, "preflight_required": False,
        "preflight_schema_required": 0,
        "quality_review_file_write_count": 0, "last_material_progress_round": 0,
        "last_round_material_progress": False, "file_payloads": {},
        "progress_window_version": 2,
    }


def _ledger_of(run_state: Dict[str, Any]) -> Dict[str, Any]:
    """The run state's round ledger, validated, attached to the run state and returned.

    A ledger read back from disk is as untrusted as the run state around it: a
    truncated, hand-edited or older file has to yield an empty ledger, not a crash
    in the middle of a round, and the call memory is clipped to its bound.
    """
    ledger = _new_ledger()
    raw = run_state.get("rounds")
    required_schema = run_state.get("preflight_schema_required")
    ledger["preflight_schema_required"] = required_schema if type(required_schema) is int and required_schema in (0, 1, 2, 3) else 0
    ledger["preflight_required"] = (
        run_state.get("preflight_required") is True
        or (isinstance(raw, dict) and raw.get("preflight_required") is True)
    )
    versioned_progress = isinstance(raw, dict) and raw.get("progress_window_version") == 2
    if isinstance(raw, dict):
        for key in (
            "dead", "dead_streak", "last_fail", "round_calls", "round_novel",
            "no_state_streak", "same_state_streak", "recoveries", "round_checks",
            "round_successful_checks", "round_file_writes", "round_reads", "round_material_mutations",
            "confirmed_fail_round", "file_write_count", "confirmed_file_write_count",
            "shell_write_generation",
        ):
            value = raw.get(key)
            ledger[key] = value if is_count(value) and value >= 0 else 0
        if versioned_progress:
            for key in ("quality_review_file_write_count", "last_material_progress_round"):
                value = raw.get(key)
                ledger[key] = value if is_count(value) and value >= 0 else 0
            for key in (
                "round_successful_check_ids", "last_round_successful_check_ids",
                "round_verified_read_ids", "last_round_verified_read_ids",
            ):
                value = raw.get(key)
                ledger[key] = list(dict.fromkeys(
                    item for item in value[-64:]
                    if isinstance(item, str) and item.strip() and len(item) <= 128
                )) if isinstance(value, list) else []
        # A corrupt/future confirmation marker must never waive a later failure.
        ledger["confirmed_fail_round"] = min(
            ledger["confirmed_fail_round"], ledger["last_fail"],
        )
        ledger["confirmed_file_write_count"] = min(
            ledger["confirmed_file_write_count"], ledger["file_write_count"],
        )
        payloads = raw.get("file_payloads") if versioned_progress else None
        if isinstance(payloads, dict):
            ledger["file_payloads"] = {
                "/".join(part for part in path.replace("\\", "/").split("/") if part).casefold()[:1024]: digest
                for path, digest in list(payloads.items())[-FILE_PROGRESS_LEDGER_CAP:]
                if isinstance(path, str) and path.strip()
                and isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)
            }
        # These legacy fields once mirrored a model-visible cycle target. They
        # remain in the schema for older readers, but are never restored as targets.
        ledger["declared"] = 0
        ledger["shown"] = 0
        calls = raw.get("calls")
        if isinstance(calls, dict):
            for key, entry in list(calls.items())[-CALL_LEDGER_CAP:]:
                if isinstance(entry, str):
                    # New run-state files store each triple in one scalar to avoid
                    # three YAML list items per fingerprint. Read the former list
                    # representation as well for sessions created by older builds.
                    parts = entry.split("|")
                    if len(parts) == 3 and parts[0] and parts[1].isdigit() and parts[2].isdigit():
                        entry = [parts[0], int(parts[1]), int(parts[2])]
                if (
                    isinstance(key, str) and isinstance(entry, list) and len(entry) == 3
                    and isinstance(entry[0], str) and is_count(entry[1]) and entry[1] >= 0
                    and is_count(entry[2]) and entry[2] >= 0
                ):
                    ledger["calls"][key] = [entry[0], entry[1], entry[2]]
    hard_cap = raw.get("hard_cap") if versioned_progress else None
    ledger["hard_cap"] = max(HARD_CAP, hard_cap) if is_count(hard_cap) else HARD_CAP
    # The field is retained only so older run-state schemas remain readable.
    # No persisted or configured value may impose a minimum execution count.
    ledger["terminal_min_rounds"] = 0
    terminal_default = _terminal_cap_for(0)
    terminal_cap = raw.get("terminal_cap") if versioned_progress else None
    # The terminal value is a rolling safety-window boundary, not a lifetime
    # round budget. It can advance only when the durable progress ledger proves
    # recent material work. This prevents tool-call/status-only loops.
    ledger["terminal_cap"] = (
        terminal_cap
        if is_count(terminal_cap) and FINAL_HARD_CAP <= terminal_cap <= MAX_TERMINAL_CAP
        else terminal_default
    )
    for key in (
        "last_round_calls", "last_round_checks", "last_round_successful_checks", "last_round_reads", "last_round_novel",
        "last_round_file_writes", "last_round_material_mutations",
    ):
        value = raw.get(key) if versioned_progress else None
        ledger[key] = value if is_count(value) and value >= 0 else 0
    last_confirming = raw.get("last_round_confirming") if versioned_progress else False
    ledger["last_round_confirming"] = bool(last_confirming)
    last_progress = raw.get("last_round_material_progress") if versioned_progress else False
    ledger["last_round_material_progress"] = last_progress is True
    ledger["progress_window_version"] = 2
    pending_round = raw.get("confirmation_pending_round") if isinstance(raw, dict) else None
    ledger["confirmation_pending_round"] = pending_round if is_count(pending_round) and pending_round > 0 else 0
    recovery_mode = raw.get("recovery_mode") if isinstance(raw, dict) else False
    ledger["recovery_mode"] = bool(recovery_mode)
    for key in ("deadlock_signature", "deadlock_reference"):
        value = raw.get(key) if isinstance(raw, dict) else ""
        ledger[key] = value if isinstance(value, str) else ""
    run_state["rounds"] = ledger
    return ledger


def _terminal_cap_for(min_rounds: int = 0) -> int:
    """Return the inactivity safety window. Task size is not a cycle-count budget."""
    del min_rounds
    return FINAL_HARD_CAP


def _call_fingerprint(name: Any, params: Any) -> str:
    """Identifies a tool call by its name and its full, canonicalised input."""
    try:
        body = yaml.safe_dump(params, sort_keys=True, default_flow_style=False, allow_unicode=True)
    except (TypeError, ValueError):
        body = repr(params)
    return _digest("%s\n%s" % (name, body))


def _result_text(content: Any) -> str:
    """A tool result as text with run-time noise removed, ready to be fingerprinted."""
    if content is None:
        text = ""
    elif isinstance(content, str):
        text = content
    else:
        try:
            text = Yaml.dump_to_string(content)
        except JinxError:
            text = repr(content)
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return _RESULT_NOISE.sub("#", text)


def _call_label(call: Dict[str, Any]) -> str:
    """A short, readable name for a call, for the notice that reports a repeat."""
    params = call.get("params")
    detail = ""
    if isinstance(params, dict):
        detail = str(params.get("script") or params.get("path") or "")
    detail = " ".join(detail.split())
    if len(detail) > 60:
        detail = detail[:57] + "..."
    name = str(call.get("name") or "tool")
    return "%s `%s`" % (name, detail) if detail else name


def _shell_execution_receipt(
    call: Dict[str, Any], result: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Return a trustworthy success receipt for the exact bash_exec payload.

    A successful tool dispatch is not proof that the command exited cleanly.
    The host must explicitly report execution and the literal process exit code.
    """
    if (call.get("name") != "bash_exec" or not _tool_result_was_executed(result)
            or result.get("executed") is not True):
        return None
    if not _tool_result_succeeded(result):
        return None
    params = call.get("params") if isinstance(call.get("params"), dict) else {}
    script = params.get("script")
    if not isinstance(script, str):
        return None
    structured = result.get("structured_content")
    execution = structured.get("execution") if isinstance(structured, dict) else None
    if not isinstance(execution, dict):
        return None
    exit_code = execution.get("exit_code")
    if execution.get("executed") is not True or type(exit_code) is not int or exit_code != 0:
        return None
    return {"executed": True, "exit_code": 0}


def _tool_calls_in(history: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Every well-formed ``tool_use`` block in the history window, keyed by its id.

    The results of a tool batch arrive in a later process, so the call that
    produced a result is found again here, in the history the run state carries.
    """
    found: Dict[str, Dict[str, Any]] = {}
    for msg in history or []:
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                tool_use_id, name, params, err = _validate_tool_use_block(block)
                if err is None and tool_use_id is not None:
                    found[tool_use_id] = {"id": tool_use_id, "name": name, "params": params}
    return found


def _file_write_payload_identity(call: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """Return a stable (path, content SHA-256) identity for a file_write payload."""
    params = call.get("params")
    if not isinstance(params, dict):
        return None
    path = params.get("path")
    content = params.get("content")
    if not isinstance(path, str) or not path.strip() or not isinstance(content, str):
        return None
    normalized_path = "/".join(part for part in path.replace("\\", "/").split("/") if part)
    if not normalized_path:
        return None
    digest = hashlib.sha256(content.encode("utf-8", "surrogatepass")).hexdigest()
    return normalized_path.casefold(), digest


def _record_tool_results(
    ledger: Dict[str, Any], calls_by_id: Dict[str, Dict[str, Any]],
    results: List[Dict[str, Any]], *, verified_file_write_ids: Optional[set[str]] = None,
) -> List[Tuple[str, int]]:
    """Notes what a tool batch returned and reports the calls that are only repeating.

    A result is *new* when its call was never seen, or was seen but returned
    something different. It is a *repeat* when the same call returned the same
    outcome again, and it is reported at the configured warning thresholds. A
    result that cannot be matched to its originating call is unknown and does not
    count as progress.

    Returns ``(label, times)`` for each call that has reached the threshold.
    """
    repeats: List[Tuple[str, int]] = []
    seen = ledger["calls"]
    for result in results or []:
        if not isinstance(result, dict) or not _tool_result_was_executed(result):
            # A synthetic refusal remains in the model-visible history, but it
            # is not evidence that a command ran. Keep this check here as well
            # as at the transport boundary so future callers cannot accidentally
            # count a blocked result by passing an unfiltered call map.
            continue
        tool_use_id = result.get("tool_use_id")
        call = calls_by_id.get(tool_use_id) if isinstance(tool_use_id, str) else None
        if call is None:
            # Stale/unmatched results remain in history for the model but are
            # not attributed to an executed command.
            continue
        ledger["round_calls"] += 1
        if call.get("name") == "bash_exec":
            ledger["round_checks"] = ledger.get("round_checks", 0) + 1
            if _shell_execution_receipt(call, result) is not None:
                ledger["round_successful_checks"] = ledger.get("round_successful_checks", 0) + 1
                successful_ids = ledger.setdefault("round_successful_check_ids", [])
                if isinstance(tool_use_id, str) and tool_use_id not in successful_ids:
                    successful_ids.append(tool_use_id)
                    del successful_ids[:-64]
        elif call.get("name") == "file_read":
            read_evidence = _host_evidence_entry(call, result)
            verified_file = read_evidence.get("verified_file") if isinstance(read_evidence, dict) else None
            if isinstance(verified_file, dict) and isinstance(tool_use_id, str):
                ledger["round_reads"] = ledger.get("round_reads", 0) + 1
                verified_ids = ledger.setdefault("round_verified_read_ids", [])
                if tool_use_id not in verified_ids:
                    verified_ids.append(tool_use_id)
                    del verified_ids[:-64]
        elif call.get("name") == "file_write":
            # A model/host receipt alone is not enough. RecoveryStore has already
            # checked the exact target path and read the file back from disk.
            if isinstance(tool_use_id, str) and tool_use_id in (verified_file_write_ids or set()):
                # A check in the same round as a write cannot prove the final file
                # version: tool batches may be reordered or executed concurrently
                # by the host. Require a later, write-free round for confirmation.
                ledger["round_file_writes"] = ledger.get("round_file_writes", 0) + 1
                ledger["file_write_count"] = ledger.get("file_write_count", 0) + 1
        key = _call_fingerprint(call.get("name"), call.get("params"))
        outcome = _digest(_result_text(result.get("content")))
        previous = seen.pop(key, None)
        total, same = 1, 1
        if previous is not None:
            total = previous[2] + 1
            if previous[0] == outcome:
                same = previous[1] + 1
        seen[key] = [outcome, same, total]
        if same == 1:
            ledger["round_novel"] += 1
        if (call.get("name") == "file_write" and _tool_result_succeeded(result)
                and isinstance(tool_use_id, str)
                and tool_use_id in (verified_file_write_ids or set())):
            identity = _file_write_payload_identity(call)
            if identity is not None:
                path_key, payload_digest = identity
                payloads = ledger.setdefault("file_payloads", {})
                previous_payload = payloads.get(path_key)
                if previous_payload != payload_digest:
                    ledger["round_material_mutations"] = ledger.get("round_material_mutations", 0) + 1
                payloads[path_key] = payload_digest
                while len(payloads) > FILE_PROGRESS_LEDGER_CAP:
                    payloads.pop(next(iter(payloads)))
        if same in (REPEAT_NOTICE_AFTER, REPEAT_CALL_HARD):
            # Emit stable one-shot notices. A changing counter on every retry
            # was itself creating needless prompt noise.
            repeats.append((_call_label(call), same))
    while len(seen) > CALL_LEDGER_CAP:
        seen.pop(next(iter(seen)))
    return repeats


def _record_shell_write_generation(ledger: Dict[str, Any], generation: Any) -> int:
    """Fold observed shell mutations into the confirmation write watermark once.

    The generation is stored in the session's round.yaml and this watermark is
    stored in run_state. If the host crashes between the two writes, replay sees
    the same generation and does not double-count it, if it crashes before the
    ledger is durable, the larger generation remains available for the retry.
    """
    if not is_count(generation) or generation < 0:
        return 0
    previous = ledger.get("shell_write_generation", 0)
    if not is_count(previous) or previous < 0:
        previous = 0
    delta = max(0, generation - previous)
    if delta:
        ledger["round_file_writes"] = ledger.get("round_file_writes", 0) + delta
        ledger["round_material_mutations"] = ledger.get("round_material_mutations", 0) + delta
        ledger["file_write_count"] = ledger.get("file_write_count", 0) + delta
    ledger["shell_write_generation"] = max(previous, generation)
    return delta


def _finish_round(ledger: Dict[str, Any], prior_scores: List[Any], rnd: int) -> bool:
    """Close this round's tool tally and preserve any outstanding pass confirmation.

    A failed score makes the next round a fixing round: it is dead if no new tool
    result was produced. A pass after a failure or any file mutation needs a *later*
    write-free round with at least one shell check. That confirmation remains
    pending across further no-command rounds, reducing debt or rewriting state
    cannot discharge it.
    """
    fixing = bool(prior_scores) and not _score_entry_passes(prior_scores[-1])
    pending_round = int(ledger.get("confirmation_pending_round", 0) or 0)

    # Reconstruct the pending marker for a run state created before this field was
    # introduced. Use the runner's prior round if the model omitted a valid round.
    if (
        not pending_round and len(prior_scores) >= 2
        and _score_entry_passes(prior_scores[-1])
        and not _score_entry_passes(prior_scores[-2])
    ):
        score_round = _get_val(prior_scores[-1], "round", None)
        pending_round = score_round if is_count(score_round) and score_round > 0 else max(1, rnd - 1)
        ledger["confirmation_pending_round"] = pending_round

    confirming = bool(pending_round and rnd > pending_round)
    if fixing:
        dead = ledger["round_novel"] == 0
    elif confirming:
        # Reads/writes are not a test. Require a shell command/check, and also a
        # valid state/score update below, before the pending pass can be confirmed.
        dead = ledger.get("round_checks", 0) == 0
    else:
        dead = False

    ledger["last_round_calls"] = ledger["round_calls"]
    ledger["last_round_checks"] = ledger.get("round_checks", 0)
    ledger["last_round_successful_checks"] = ledger.get("round_successful_checks", 0)
    ledger["last_round_successful_check_ids"] = list(ledger.get("round_successful_check_ids", []))[-64:]
    ledger["last_round_reads"] = ledger.get("round_reads", 0)
    ledger["last_round_verified_read_ids"] = list(ledger.get("round_verified_read_ids", []))[-64:]
    ledger["last_round_novel"] = ledger["round_novel"]
    ledger["last_round_file_writes"] = ledger.get("round_file_writes", 0)
    ledger["last_round_material_mutations"] = ledger.get("round_material_mutations", 0)
    ledger["last_round_confirming"] = confirming
    if dead:
        ledger["dead"] += 1
        ledger["dead_streak"] += 1
    else:
        ledger["dead_streak"] = 0
    ledger["round_calls"] = 0
    ledger["round_checks"] = 0
    ledger["round_successful_checks"] = 0
    ledger["round_successful_check_ids"] = []
    ledger["round_reads"] = 0
    ledger["round_verified_read_ids"] = []
    ledger["round_novel"] = 0
    ledger["round_file_writes"] = 0
    ledger["round_material_mutations"] = 0
    return dead


def _note_round_result(ledger: Dict[str, Any], scores: List[Any], rnd: int) -> None:
    """Track pass confirmation after failures and after any observed file mutation."""
    if not scores:
        return
    if not _score_entry_passes(scores[-1]):
        ledger["last_fail"] = rnd
        ledger["confirmation_pending_round"] = 0
        return

    last_fail = int(ledger.get("last_fail", 0) or 0)
    confirmed_fail = int(ledger.get("confirmed_fail_round", 0) or 0)
    file_write_count = int(ledger.get("file_write_count", 0) or 0)
    confirmed_write_count = int(ledger.get("confirmed_file_write_count", 0) or 0)
    has_fresh_check = (
        int(ledger.get("last_round_checks", 0) or 0) > 0
        and int(ledger.get("last_round_file_writes", 0) or 0) == 0
    )
    if ledger.get("last_round_confirming") and has_fresh_check:
        # Remember both the failed score and the file-write generation that was
        # checked. A later write invalidates this confirmation, but the same
        # unchanged failure must not trigger it again on every passing round.
        if last_fail:
            ledger["confirmed_fail_round"] = max(confirmed_fail, last_fail)
        ledger["confirmed_file_write_count"] = file_write_count
        ledger["confirmation_pending_round"] = 0
        return

    needs_confirmation = (
        (bool(last_fail) and confirmed_fail < last_fail)
        or confirmed_write_count < file_write_count
    )
    if needs_confirmation and rnd > last_fail:
        if not ledger.get("confirmation_pending_round"):
            ledger["confirmation_pending_round"] = rnd


def _declared_base(
    jinx: Dict[str, Any], min_override: Optional[int], ledger: Dict[str, Any], rnd: int
) -> int:
    """Compatibility shim: record no minimum execution floor."""
    del jinx, min_override, rnd
    ledger["declared"] = 0
    return 0


def _store_declared(jinx: Dict[str, Any], min_override: Optional[int], base: int) -> None:
    """Retained as a compatibility no-op. Runtime counters never write into JINX.yaml."""
    return None


def _round_floors(base: int, ledger: Dict[str, Any]) -> Tuple[int, int]:
    """``(floor, exit_floor)``: evidence-driven recovery/confirmation gates.

    ``floor`` is a short recovery eligibility guard based only on observed dead
    work, never on a configured task-length estimate. ``exit_floor`` also requires
    ``CONFIRM_ROUNDS`` more
    rounds after the last failed one. File-mutation confirmation is tracked
    separately in ``confirmation_pending_round``. These gates apply to exit only:
    a deadlock is, by definition, a run that is still failing, so a floor that moved
    with every failure would put it forever out of reach. The floor is runtime
    policy. It is not a model planning target and is never included in prompts.

    Confirmation is never clamped to the current checkpoint: when a failure
    happens near a checkpoint, its fresh verification may fall in the next one.
    """
    floor = min(ledger["dead"], DEAD_ROUND_CAP)
    exit_floor = floor
    if ledger["last_fail"]:
        exit_floor = max(floor, ledger["last_fail"] + 1 + CONFIRM_ROUNDS)
    return floor, exit_floor


def _progress_state_signature(jinx: Dict[str, Any]) -> Tuple[int, ...]:
    """Summarize only validated, durable task advancement.

    Narrative discoveries, score counters, deletions from ``open``/``debt`` and
    phase labels are excluded. A phase counts only when the validated phase
    contract reaches its evidence-bearing terminal ``completed`` state. Actual
    file mutations are accounted separately from content-changed host writes and
    observed shell generations.
    """
    state = jinx.get("state") if isinstance(jinx, dict) else None
    state = state if isinstance(state, dict) else {}
    preflight = state.get("preflight") if isinstance(state.get("preflight"), dict) else {}
    stage_rank = {
        "intake": 0, "discovery": 1, "research": 2, "design": 3, "ready": 4,
    }.get(preflight.get("stage"), 0)
    sources = len(preflight.get("sources")) if isinstance(preflight.get("sources"), list) else 0
    searches = len(preflight.get("research_searches")) if isinstance(preflight.get("research_searches"), list) else 0
    repository_findings = len(preflight.get("repository_findings")) if isinstance(preflight.get("repository_findings"), list) else 0
    deliverables = preflight.get("deliverables") if isinstance(preflight.get("deliverables"), list) else []
    verified_deliverables = sum(
        1 for item in deliverables if isinstance(item, dict) and item.get("status") == "verified"
    )
    phases = state.get("phases") if isinstance(state.get("phases"), list) else []
    completed_phases = sum(
        1 for item in phases
        if isinstance(item, dict) and item.get("status") == "completed"
        and isinstance(item.get("evidence"), str) and bool(item.get("evidence").strip())
    )
    return (stage_rank, sources, searches, repository_findings, verified_deliverables, completed_phases)


def _objective_progressed(before: Tuple[int, ...], after: Tuple[int, ...]) -> bool:
    """Count monotonic, validated task evidence, ignore mutable task bookkeeping."""
    if len(before) != 6 or len(after) != 6:
        return False
    return any(after[index] > before[index] for index in range(6))


def _state_has_work_due(
    jinx: Dict[str, Any], scores: List[Any], ledger: Optional[Dict[str, Any]] = None, rnd: int = 0
) -> bool:
    """Whether unresolved work exists, so idle clean rounds are not called stalled."""
    state = jinx.get("state") if isinstance(jinx, dict) else None
    state = state if isinstance(state, dict) else {}
    open_items = state.get("open") if isinstance(state.get("open"), list) else []
    debt_items = state.get("debt") if isinstance(state.get("debt"), list) else []
    if any(str(item).strip() for item in open_items):
        return True
    if any(str(item).strip() for item in debt_items):
        return True
    has_scores, latest_all_pass = _latest_scores(scores)
    if has_scores and latest_all_pass and jinx.get("preflight_required") is True:
        return not _quality_review_ready(jinx, scores, rnd, ledger)
    return has_scores and not latest_all_pass


def _advance_round_checkpoint(ledger: Dict[str, Any], rnd: int) -> Tuple[bool, Optional[str]]:
    """Extend the safety window while durable progress is recent. Never call a timeout success."""
    terminal = max(HARD_CAP, int(ledger.get("terminal_cap", FINAL_HARD_CAP)))
    checkpoint = max(HARD_CAP, int(ledger.get("hard_cap", HARD_CAP)))
    if rnd >= terminal:
        last_progress = int(ledger.get("last_material_progress_round", 0) or 0)
        recent_progress = last_progress > 0 and rnd - last_progress < FINAL_HARD_CAP
        if recent_progress and terminal < MAX_TERMINAL_CAP:
            next_terminal = min(MAX_TERMINAL_CAP, terminal + max(FINAL_HARD_CAP, HARD_CAP))
            ledger["terminal_cap"] = next_terminal
            ledger["hard_cap"] = min(next_terminal, rnd + max(10, HARD_CAP // 4))
            return False, prompts.HARD_CAP_EXTENDED
        return True, prompts.HARD_CAP_REACHED
    if rnd >= checkpoint and checkpoint < terminal:
        next_checkpoint = min(terminal, checkpoint + max(10, checkpoint // 4))
        ledger["hard_cap"] = next_checkpoint
        # A routine safety checkpoint is not proof of progress and is not useful
        # model-facing information. Keep it inside the controller.
        return False, None
    return False, None


def _close_round(
    jinx: Dict[str, Any], update: Optional[Dict[str, Any]], ledger: Dict[str, Any],
    min_override: Optional[int], rnd: int, diagnostics: List[str],
    run_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Merge state and measure progress from obligations/evidence, not fresh wording."""
    before_signature = _progress_state_signature(jinx)
    dead = _finish_round(ledger, _scores_of(jinx), rnd)
    outcome: Dict[str, Any] = {}
    if update:
        current_run_state = run_state or {}
        jinx = merge_state(
            jinx, update, diagnostics=diagnostics, outcome=outcome,
            evidence_ledger=current_run_state.get("host_evidence"),
            host_capabilities=current_run_state.get("host_capabilities"),
            host_capabilities_confirmed=current_run_state.get("host_capabilities_confirmed") is True,
            parent_contract=current_run_state.get("parent_preflight_contract"),
            assigned_milestone_ids=current_run_state.get("assigned_milestone_ids"),
            recovery_ledger=current_run_state.get("recovery_ledger"),
            execution_round=rnd,
            require_swarm=bool(
                SESSION is not None and sessions.enabled()
                and not sessions.is_swarm_worker(SESSION)
                and _native_team_capacity(current_run_state) >= 1
            ),
        )
    base = _declared_base(jinx, min_override, ledger, rnd)
    if update:
        _store_declared(jinx, min_override, base)
        write_jinx(jinx)
    scores = _scores_of(jinx)
    applied = bool(outcome.get("applied"))
    if applied:
        _note_round_result(ledger, scores, rnd)
    ledger["no_state_streak"] = 0 if applied else ledger.get("no_state_streak", 0) + 1

    after_signature = _progress_state_signature(jinx)
    state_improved = _objective_progressed(before_signature, after_signature)
    material_progress = bool(
        state_improved or int(ledger.get("last_round_material_mutations", 0) or 0) > 0
    )
    ledger["last_round_material_progress"] = material_progress
    if material_progress:
        ledger["last_material_progress_round"] = rnd
    if outcome.get("applied") and isinstance(update, dict) and "quality_review" in update:
        review = (jinx.get("state") or {}).get("quality_review") if isinstance(jinx.get("state"), dict) else None
        if isinstance(review, dict) and review.get("reviewed_round") == rnd:
            ledger["quality_review_file_write_count"] = int(ledger.get("file_write_count", 0) or 0)
    confirming_without_command = (
        bool(ledger.get("last_round_confirming"))
        and int(ledger.get("last_round_checks", 0) or 0) == 0
    )
    if state_improved and dead and not confirming_without_command:
        # State improvements can make a fixing round productive, but they cannot
        # replace the fresh command required to confirm a pass after a failure.
        ledger["dead"] = max(0, ledger.get("dead", 0) - 1)
        ledger["dead_streak"] = 0
        dead = False

    if state_improved:
        ledger["same_state_streak"] = 0
        ledger["recoveries"] = 0
        ledger["recovery_mode"] = False
    elif _state_has_work_due(jinx, scores, ledger, rnd):
        ledger["same_state_streak"] = ledger.get("same_state_streak", 0) + 1
    else:
        ledger["same_state_streak"] = 0

    floor, exit_floor = _round_floors(base, ledger)
    return {
        "jinx": jinx, "outcome": outcome, "applied": applied, "scores": scores,
        "dead": dead, "base": base, "floor": floor, "exit_floor": exit_floor,
        "hard_cap": ledger.get("hard_cap", HARD_CAP),
    }

def _round_verdict(
    jinx: Dict[str, Any], scores: List[Any], ledger: Dict[str, Any], dead: bool,
    floor: int, exit_floor: int, rnd: int, diagnostics: List[str],
) -> str:
    """Return exit, recovery-needed (deadlock), or an ordinary continuing round."""
    flags = jinx.setdefault("state", {})
    if _quality_review_pending(jinx, scores, rnd, ledger) and scores and _score_entry_passes(scores[-1]):
        diagnostics.append(errors.RUNTIME_NOTICES["quality_review.required"])
    counted_dead = dead and ledger["dead"] <= DEAD_ROUND_CAP
    confirmation_pending = bool(ledger.get("confirmation_pending_round"))
    if flags.get("exit_ready") and confirmation_pending:
        diagnostics.append(prompts.CONFIRMATION_COMMAND_REQUIRED)
    if (
        flags.get("exit_ready") and not counted_dead
        and not _goal_unresolved(jinx, scores, exit_floor, rnd, ledger, session_ctx=SESSION)
    ):
        return "exit"

    claim = bool(flags.get("deadlock"))
    strategy_signature = _deadlock_signature(scores) if rnd >= floor else ""
    previous_signature = ledger.get("deadlock_signature", "")
    new_strategy_deadlock = bool(strategy_signature) and strategy_signature != previous_signature
    if new_strategy_deadlock:
        ledger["deadlock_signature"] = strategy_signature

    claim_reference = _approach_text(scores[-1]) if scores else ""
    previous_reference = ledger.get("deadlock_reference", "")
    claim_is_new = bool(
        claim and rnd >= floor and claim_reference
        and (
            not previous_reference
            or _text_strategy_similarity(
                {"approach": previous_reference}, {"approach": claim_reference}
            ) < APPROACH_TEXT_SIMILARITY_THRESHOLD
        )
    )
    if claim_is_new:
        ledger["deadlock_reference"] = claim_reference

    if new_strategy_deadlock or claim_is_new:
        flags["deadlock"] = False
        write_jinx(jinx)
        return "deadlock"

    if claim:
        flags["deadlock"] = False
        write_jinx(jinx)
        diagnostics.append(prompts.DEADLOCK_REFUSED)
    return ""


def _adaptive_info(
    jinx: Dict[str, Any], base: int, ledger: Dict[str, Any], floor: int,
    exit_floor: int, dead: bool, next_round: int, min_override: Optional[int],
) -> Dict[str, Any]:
    """Expose only actionable recovery facts, internal round floors stay private."""
    return {
        "last_dead": dead,
        "dead_streak": ledger.get("dead_streak", 0),
    }


def _inject_knowledge(run_state: Dict[str, Any], task: str = "") -> str:
    """Renders bounded, task-relevant SHARED KNOWLEDGE and records what was shown.

    Reads only: writes go through the ``jinx knowledge`` CLI, so a
    malformed round block can never corrupt the project's knowledge.
    """
    try:
        rendered = knowledge.render_for_run(task)
    except Exception as e:  # never let the store break a round
        logger.error(errors.LOG_MESSAGES['runner.knowledge_injection_s'], e, exc_info=True)
        return ""
    run_state["applied_knowledge"] = list(rendered.get("applied") or [])
    run_state["knowledge_omitted"] = int(rendered.get("omitted") or 0)
    return str(rendered.get("text") or "")


def _inject_lessons(run_state: Dict[str, Any]) -> Tuple[str, List[str]]:
    """Render shared JINX knowledge and use local lessons only as a memory fallback.

    Host-native memory can replace generic cross-session lessons, but it is
    editor-scoped and unstructured. The JINX knowledge store remains available
    for verified facts and decisions that must be shared across editors/machines.
    """
    task = ""
    try:
        jinx = read_jinx()
        task = str((jinx.get("state") or {}).get("task") or "")
    except Exception:
        task = str(run_state.get("task") or "")

    knowledge_text = _inject_knowledge(run_state, task)
    if _native_memory_active(run_state):
        run_state["applied_lessons"] = []
        run_state["memory_omitted"] = 0
        return knowledge_text, []

    try:
        rendered = memory.render_for_run(run_state, task=task)
    except Exception as e:  # never let the learning store break a round
        logger.error(errors.LOG_MESSAGES['runner.lesson_injection_s'], e, exc_info=True)
        return knowledge_text, []
    run_state["applied_lessons"] = rendered.get("applied", [])
    run_state["memory_omitted"] = rendered.get("omitted", 0)
    lessons_text = str(rendered.get("text") or "")
    text = "\n\n".join(part for part in (lessons_text, knowledge_text) if part)
    return text, list(rendered.get("applied") or [])


def _close_lesson_bookkeeping(
    run_state: Dict[str, Any], passed: Optional[bool]
) -> None:
    """Credits or blames the lessons that were injected into the finished round."""
    applied = run_state.get("applied_lessons") or []
    if not applied:
        return
    try:
        memory.record_outcome_for_run(applied, bool(passed))
    except Exception as e:
        logger.error(errors.LOG_MESSAGES['runner.lesson_bookkeeping_s'], e, exc_info=True)
    finally:
        run_state.pop("applied_lessons", None)


def _finish_run(status: str = "exit", *, close_children: bool = True) -> None:
    """Terminal cleanup for a run that ended on its own terms."""
    _clear_jinx_gate()
    if SESSION is not None:
        exported = sessions.end(SESSION, completed=True, status=status, close_children=close_children)
        if exported:
            print(exported, flush=True)     # where the code of this run was collected, for the editor to pass on
    _remove_ipc_files()


def _round_summary(scores: List[Any]) -> str:
    """One line for the subject of the round's .mbox: what the model says the round tried."""
    last = scores[-1] if scores else None
    text = _get_val(last, "approach", "") if last is not None else ""
    return " ".join(str(text or "").split())


def _round_evidence(scores: List[Any]) -> Dict[str, Any]:
    """What the model says about how the round went, for the round's .yaml: short, and only what it actually said.

    The verdict (all requirements passed or not, which ones did not) and the three fields that make the round's
    reasoning checkable: what it predicted, whether that held, and the cause of a failure. {} when it said nothing.
    """
    last = scores[-1] if scores else None
    if last is None:
        return {}
    out: Dict[str, Any] = {}
    requirements = _get_val(last, "requirements", None)
    if isinstance(requirements, dict) and requirements:
        out["passed"] = "%d/%d" % (sum(1 for v in requirements.values() if v), len(requirements))
        failed = [" ".join(str(k).split())[:80] for k, v in requirements.items() if not v]
        if failed:
            out["failed"] = failed[:EVIDENCE_FAILED]
    if _get_val(last, "all_pass", None) is not None:
        out["all_pass"] = bool(_get_val(last, "all_pass", False))
    for key in ("hypothesis", "prediction_check", "cause"):
        text = " ".join(str(_get_val(last, key, "") or "").split())
        if text:
            out[key] = text[:EVIDENCE_CHARS]
    return out




def _is_run_state_stale(run_state: Dict[str, Any], timeout_seconds: int = BACKGROUND_WAIT_TIMEOUT) -> bool:
    """Returns True only when the session is truly idle and no active file activity is detected."""
    if not isinstance(run_state, dict):
        return False

    updated_at = run_state.get("updated_at")
    if isinstance(updated_at, (int, float)):
        if (time.time() - float(updated_at)) <= timeout_seconds:
            return False

    for candidate in (RUN_STATE_PATH, REQUEST_PATH):
        try:
            if candidate.exists() and (time.time() - candidate.stat().st_mtime) <= timeout_seconds:
                return False
        except OSError:
            continue

    return True


def _host_resume_command() -> str:
    """Return the exact runtime command that started this session, with its original interpreter."""
    command = mail.jinx_command()
    return f"{command} --session {SESSION.sid}" if SESSION is not None else command


def _extract_last_tool_calls(history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extracts the latest tool_use blocks that have no result yet.

    A call that already has a ``tool_result`` further down the history was already
    answered, re-issuing it would duplicate an executed tool call.
    """
    answered = set()
    for msg in reversed(history):
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        calls: List[Dict[str, Any]] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_result":
                answered.add(block.get("tool_use_id"))
            elif block.get("type") == "tool_use":
                tool_use_id, name, params, err = _validate_tool_use_block(block)
                if (
                    err is None and tool_use_id is not None and name is not None
                    and tool_use_id not in answered
                ):
                    calls.append({"id": tool_use_id, "name": name, "params": params})
        if calls:
            return calls
    return []


# A past tool call can carry a whole file (``file_write``), and the window ships it
# again in every request until it scrolls out. Strings in the ``tool_use`` inputs of
# the REQUEST window are cut to this many characters. 0 disables the cut. The run
# state keeps full inputs, because a call that has to be re-issued needs them.
# Bound on the memoized tool results kept in the run state. Large enough to cover
# a deep tool loop, small enough that the cache never dominates the file.


def _validate_tool_result_batch(
    raw_results: Any, expected_calls: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Accept exactly one result for each tool call in the current outstanding batch.

    Results for historical, unknown, or duplicate IDs are rejected. Missing or
    ambiguous results become explicit synthetic refusals so they cannot be
    counted as execution and cannot leave the IPC loop waiting indefinitely.
    """
    expected: Dict[str, Dict[str, Any]] = {}
    expected_counts: Dict[str, int] = {}
    for call in expected_calls:
        if not isinstance(call, dict) or not isinstance(call.get("id"), str) or not call["id"]:
            continue
        call_id = call["id"]
        expected_counts[call_id] = expected_counts.get(call_id, 0) + 1
        expected.setdefault(call_id, call)
    duplicate_expected_ids = {call_id for call_id, count in expected_counts.items() if count != 1}
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    diagnostics: List[str] = []
    if isinstance(raw_results, dict):
        raw_results = [raw_results]
    if not isinstance(raw_results, list):
        raw_results = []
        diagnostics.append("host response did not contain a results list")

    for raw in raw_results:
        if not isinstance(raw, dict):
            diagnostics.append("ignored a non-mapping tool result")
            continue
        call_id = raw.get("tool_use_id")
        if not isinstance(call_id, str) or call_id not in expected:
            diagnostics.append("ignored a result for an unknown or non-pending tool_use_id")
            continue
        if call_id in duplicate_expected_ids:
            diagnostics.append("ignored a result for a duplicated pending tool_use_id")
            continue
        grouped.setdefault(call_id, []).append(raw)

    accepted: List[Dict[str, Any]] = []
    for call_id in expected:
        matches = grouped.get(call_id, [])
        if call_id in duplicate_expected_ids:
            reason = "JINX history contains a duplicated pending tool_use_id"
        elif len(matches) != 1:
            reason = "host omitted the result" if not matches else "host returned duplicate results"
        else:
            reason = ""
        if reason:
            diagnostics.append(f"{reason} for pending tool_use_id {call_id}")
            accepted.append({
                "tool_use_id": call_id,
                "content": f"JINX rejected this result: {reason}; no execution evidence was recorded.",
                "executed": False,
                "blocked": True,
                "synthetic": True,
                "status": "unverified",
            })
            continue

        result = dict(matches[0])
        if not _tool_result_was_executed(result):
            result["executed"] = False
            result["blocked"] = True
            if not isinstance(result.get("content"), str) or not result.get("content"):
                result["content"] = "JINX rejected this host result: explicit executed: true evidence is missing."
        accepted.append(result)

    return accepted, diagnostics



def _request_messages(
    history: List[Dict[str, Any]], *, suffix_messages: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Compatibility facade supplying the currently bound session to history compaction."""
    return _build_request_messages(history, suffix_messages=suffix_messages, session=SESSION)


def _patch_tracking_status() -> str:
    """Describe whether this run can produce the automatic Git round patches."""
    if SESSION is None:
        return prompts.PATCH_TRACKING_TEXT["session_off"]
    try:
        round_state = SESSION.round
    except Exception as exc:
        logger.debug(errors.LOG_MESSAGES['runner.round_patch_tracking_inspect_failed'], exc, exc_info=True)
        return prompts.PATCH_TRACKING_TEXT["inspection_unknown"]

    if not round_state.git:
        return prompts.PATCH_TRACKING_TEXT["git_off"]
    if not round_state.watch:
        captured = prompts.PATCH_TRACKING_TEXT["watch_captured"] if round_state.base else ""
        return prompts.PATCH_TRACKING_TEXT["watch_degraded"].format(captured=captured)

    warnings = []
    notes = round_state.notes if isinstance(round_state.notes, dict) else {}
    if notes.get("shell_unrecorded"):
        warnings.append(prompts.PATCH_TRACKING_TEXT["shell_unrecorded"])
    if notes.get("shell_unattributed"):
        warnings.append(prompts.PATCH_TRACKING_TEXT["shell_unattributed"])
    if notes.get("includes_unrecorded"):
        warnings.append(prompts.PATCH_TRACKING_TEXT["outside_observed_batch"])
    suffix = (
        prompts.PATCH_TRACKING_TEXT["warning_prefix"] + ", ".join(warnings)
        + prompts.PATCH_TRACKING_TEXT["warning_suffix"]
    ) if warnings else ""
    return prompts.PATCH_TRACKING_TEXT["auto"].format(warnings=suffix)


def _runtime_system_prompt() -> str:
    """Build the protected runtime envelope with this session's latest task profile and patch status."""
    base = runtime_context.system_prompt(SYSTEM_PROMPT)
    profile = ""
    if _TASK_PROFILE_PATHS is not None and _TASK_PROFILE_ROOT is not None:
        from . import task_profiles

        profile = task_profiles.render_session_context(
            _TASK_PROFILE_PATHS[0], _TASK_PROFILE_PATHS[1], project_root=_TASK_PROFILE_ROOT,
        )
    # Editable task data and live capability status precede the immutable runtime
    # envelope, whose rules and authority hierarchy remain the final instructions.
    parts = [part for part in (profile, _patch_tracking_status(), base) if part]
    return "\n\n".join(parts)


def _update_tool_result_cache(
    cache: Optional[Dict[str, str]], results: List[Dict[str, Any]]
) -> Dict[str, str]:
    """Records tool results keyed by ``tool_use_id``, bounded to recent entries.

    Memoization exists so a retried ``tool_calls`` request can be answered from
    the cache instead of re-running side effects. Storing only the id (as
    ``processed_tool_use_ids`` does) is not enough: the host is told a call was
    processed but is given no way to recover what it produced, so the safe
    response is to skip the call and lose the result.

    The cache is capped because it is persisted in the run state, without a bound
    it would simply relocate the unbounded-growth problem this work removed.
    Re-recording an id moves it to the newest slot so eviction keeps live calls.
    """
    merged: Dict[str, str] = dict(cache or {})
    for r in results or []:
        if not isinstance(r, dict):
            continue
        tid = r.get("tool_use_id")
        if not isinstance(tid, str) or not tid:
            continue
        content = r.get("content")
        if content is None:
            text = ""
        elif isinstance(content, str):
            text = content
        else:
            text = Yaml.dump_to_string(content).strip()
        merged.pop(tid, None)
        merged[tid] = text
    if len(merged) > TOOL_RESULT_CACHE_CAP:
        for old in list(merged)[: len(merged) - TOOL_RESULT_CACHE_CAP]:
            merged.pop(old, None)
    return merged


def _tool_result_cache_for_calls(
    cache: Dict[str, str], tool_calls: List[Dict[str, Any]]
) -> Dict[str, str]:
    """Keep only cached results whose IDs belong to the requested tool batch."""
    call_ids = {
        call.get("id") for call in tool_calls
        if isinstance(call, dict) and isinstance(call.get("id"), str)
    }
    return {tool_id: result for tool_id, result in cache.items() if tool_id in call_ids}


def _clean_tool_execution_cache(value: Any) -> Dict[str, bool]:
    """Validate the small execution-status cache loaded from untrusted run state."""
    if not isinstance(value, dict):
        return {}
    return {key: flag for key, flag in value.items() if isinstance(key, str) and isinstance(flag, bool)}


def _update_tool_execution_cache(
    cache: Optional[Dict[str, bool]], results: List[Dict[str, Any]]
) -> Dict[str, bool]:
    """Persist whether each cached tool result came from an executed call."""
    merged = _clean_tool_execution_cache(cache)
    for result in results or []:
        if not isinstance(result, dict):
            continue
        tool_id = result.get("tool_use_id")
        if not isinstance(tool_id, str) or not tool_id:
            continue
        merged.pop(tool_id, None)
        merged[tool_id] = _tool_result_was_executed(result)
    while len(merged) > TOOL_RESULT_CACHE_CAP:
        merged.pop(next(iter(merged)))
    return merged


def _tool_execution_cache_for_calls(
    cache: Dict[str, bool], tool_calls: List[Dict[str, Any]]
) -> Dict[str, bool]:
    """Keep execution metadata only for the tool calls in this request batch."""
    call_ids = {
        call.get("id") for call in tool_calls
        if isinstance(call, dict) and isinstance(call.get("id"), str)
    }
    return {tool_id: executed for tool_id, executed in cache.items() if tool_id in call_ids}


def _clean_processed_tool_ids(value: Any) -> List[str]:
    """Return unique tool-use IDs in arrival order. History filtering bounds storage."""
    if not isinstance(value, (list, tuple)):
        return []
    cleaned: List[str] = []
    seen = set()
    for item in value:
        if not isinstance(item, str) or not item or item in seen:
            continue
        seen.add(item)
        cleaned.append(item)
    # Do not apply the result-cache cap here. The ID list is the host's fallback
    # dedupe ledger for every tool_use still visible in persisted history. It is
    # already bounded by that history window, truncating it independently could
    # re-run an older side effect whose tool_use remains in the window.
    return cleaned


def _processed_ids_for_history(value: Any, history: List[Dict[str, Any]]) -> List[str]:
    """Keep processed IDs only while their tool-use request remains in this history."""
    visible = set(_tool_calls_in(history))
    return [tool_id for tool_id in _clean_processed_tool_ids(value) if tool_id in visible]


def _compact_run_state_for_storage(run_state: Dict[str, Any]) -> Dict[str, Any]:
    """Write a compact storage view without changing the live in-memory state.

    Tool IDs/results are useful only while the matching ``tool_use`` still exists
    in the bounded persisted history. Pruning all three caches against that same
    set prevents IDs from growing for the lifetime of a long run while preserving
    the retry path for every call that can still be re-issued. The call ledger's
    internal three-value rows are encoded as a single scalar, ``_ledger_of`` reads
    both this encoding and the legacy YAML list format.
    """
    stored = dict(run_state)
    history = stored.get("history")
    if isinstance(history, list):
        visible_ids = set(_tool_calls_in(history))
        stored["processed_tool_use_ids"] = [
            tool_id for tool_id in _clean_processed_tool_ids(
                stored.get("processed_tool_use_ids")
            ) if tool_id in visible_ids
        ]
        raw_results = stored.get("tool_result_cache")
        if isinstance(raw_results, dict):
            kept_results = [
                (key, value) for key, value in raw_results.items()
                if isinstance(key, str) and key in visible_ids and isinstance(value, str)
            ]
            stored["tool_result_cache"] = dict(
                kept_results[-TOOL_RESULT_CACHE_CAP:]
                if TOOL_RESULT_CACHE_CAP > 0 else []
            )
        raw_execution = _clean_tool_execution_cache(stored.get("tool_execution_cache"))
        kept_execution = [
            (key, value) for key, value in raw_execution.items() if key in visible_ids
        ]
        stored["tool_execution_cache"] = dict(
            kept_execution[-TOOL_RESULT_CACHE_CAP:]
            if TOOL_RESULT_CACHE_CAP > 0 else []
        )

    rounds = stored.get("rounds")
    if isinstance(rounds, dict):
        compact_rounds = dict(rounds)
        raw_calls = compact_rounds.get("calls")
        if isinstance(raw_calls, dict):
            compact_calls: Dict[str, Any] = {}
            for key, entry in raw_calls.items():
                if (
                    isinstance(key, str) and isinstance(entry, list) and len(entry) == 3
                    and isinstance(entry[0], str) and bool(entry[0]) and "|" not in entry[0]
                    and is_count(entry[1]) and is_count(entry[2])
                ):
                    compact_calls[key] = "%s|%d|%d" % (entry[0], entry[1], entry[2])
                else:
                    compact_calls[key] = entry
            compact_rounds["calls"] = compact_calls
        stored["rounds"] = compact_rounds
    return stored


def _supervisor_guard_or_exit() -> None:
    """Abort this runner transition when its assignment generation was revoked."""
    if SESSION is None:
        return
    from . import supervision
    parent_sid = str(getattr(SESSION, "split_team", "") or "")
    task_id = str(getattr(SESSION, "split_task", "") or "")
    generation = int(getattr(SESSION, "split_generation", 0) or 0)
    if supervision.guard_session(SESSION.office, SESSION.sid, parent_sid, task_id, generation):
        _clear_jinx_gate()
        print(prompts.SUPERVISOR_FENCED_NOTICE, flush=True)
        raise SystemExit(76)


def write_llm_request(
        history: List[Dict[str, Any]], rnd: int, tool_depth: int, min_rounds: int,
        retry: bool = False, applied_lessons: Optional[List[str]] = None,
        applied_knowledge: Optional[List[str]] = None,
        min_override: Optional[int] = None, rounds: Optional[Dict[str, Any]] = None,
        force_team: bool = False
    ) -> None:
    """Writes the current prompt/history state and requests LLM generation.

    Only bounded history windows are sent and persisted. The full transcript is
    not written to disk, because nothing ever reads it back: the request uses the
    send window, exit and deadlock detection read the score history in
    ``JINX.yaml``, and a retry only needs the most recent tool calls.

    When messages fall outside the window a one-line notice is prepended to the
    request only. It is deliberately not persisted, so the synthetic note cannot
    accumulate one entry per round.

    ``min_override`` is a deprecated compatibility argument. It is deliberately
    ignored: completion depends on verified outcomes, not a configured cycle count.

    ``rounds`` is the progress/recovery ledger (see ``_ledger_of``). It is rebuilt
    from an explicit key list like everything else here, so a caller that has
    updated the ledger in memory has to hand it over. None keeps the stored one.
    """
    _supervisor_guard_or_exit()
    carried: Dict[str, Any] = {}
    try:
        if RUN_STATE_PATH.exists():
            existing = Yaml.load_from_file(RUN_STATE_PATH)
            if isinstance(existing, dict):
                carried = existing
    except Exception:
        carried = {}

    processed_ids: List[str] = _clean_processed_tool_ids(
        carried.get("processed_tool_use_ids")
    )
    result_cache: Dict[str, str] = carried.get("tool_result_cache", {}) or {}
    execution_cache = _clean_tool_execution_cache(carried.get("tool_execution_cache"))
    # Legacy --min/min_override is accepted by the CLI but no longer gates exit.
    override = None

    jinx_for_gate = read_jinx()
    preflight_required = (
        jinx_for_gate.get("preflight_required") is True
        or carried.get("preflight_required") is True
    )
    preflight_ready = _task_preflight_ready(
        jinx_for_gate, required=preflight_required,
        required_version=jinx_for_gate.get("preflight_schema_required"),
    )
    if isinstance(rounds, dict):
        rounds["preflight_required"] = preflight_required
    request_payload = None
    waiting_state = "llm_generate"
    if (SESSION is not None and preflight_ready and not sessions.is_swarm_worker(SESSION)
            and _native_team_capacity(carried) >= 1):
        request_payload = sessions.split_handoff(SESSION, force=force_team)
        if request_payload is not None:
            waiting_state = "team"

    # The notice describes what the MODEL was not shown, so it is measured against
    # the send window. The persist window is deliberately larger. A processed ID
    # needs to cross the host boundary only while its matching call is in the
    # actual request window. The wider retry cache is kept in run_state separately.
    mail_msg = None
    fresh_messages: List[Dict[str, Any]] = []
    if request_payload is None:
        if SESSION is not None:
            if retry and isinstance(carried.get("mail_digest"), dict):
                mail_msg = carried["mail_digest"]
            else:
                mail_msg = sessions.digest_message(SESSION, round_start=(tool_depth == 0))
            if mail_msg:
                fresh_messages.append(mail_msg)

    messages = _request_messages(history, suffix_messages=fresh_messages)
    request_processed_ids = _processed_ids_for_history(processed_ids, messages)

    if request_payload is None:
        request_payload = {
            "type": "llm_generate", "system": _runtime_system_prompt(),
            "messages": messages,
            "tools": tool_schema(
                include_file_write=preflight_ready,
                host_capabilities=carried.get("host_capabilities") if carried.get("host_capabilities_confirmed") else [],
            ),
            "host_capability_request": host_capability_request(),
            "processed_tool_use_ids": request_processed_ids,
            "tool_result_cache": {}, "retry": bool(retry)
        }
    try:
        Yaml.safe_atomic_write(REQUEST_PATH, request_payload)
    except JinxError as e:
        raise IPCError(prompts.RUNNER_REQUEST_WRITE_FAILED.format(error=e)) from e
    _write_jinx_gate(waiting_state)

    run_state = {
        "rnd": rnd, "tool_depth": tool_depth, "history": _persist_window(history),
        "waiting_for": waiting_state, "min_rounds": min_rounds,
        "processed_tool_use_ids": processed_ids,
        "tool_result_cache": result_cache,
        "tool_execution_cache": execution_cache,
        # Carried, not recomputed: this function rebuilds the run state from an
        # explicit key list, so anything a caller stashed in the in-memory dict
        # (such as the lessons shown this round) would otherwise be silently
        # dropped on every persist.
        "applied_lessons": (
            applied_lessons if applied_lessons is not None
            else carried.get("applied_lessons") or []
        ),
        # Same contract as applied_lessons: knowledge ids shown this round are
        # stashed on the in-memory run_state by _inject_knowledge, then must be
        # listed here or the explicit key rebuild drops them on every persist.
        "applied_knowledge": (
            applied_knowledge if applied_knowledge is not None
            else carried.get("applied_knowledge") or []
        ),
        "updated_at": time.time(),
        # Mirror the code-owned flag outside model-editable manifest state. This
        # lets resumed IPC fail closed if the manifest cannot be read.
        "preflight_required": preflight_required,
        "preflight_schema_required": int(jinx_for_gate.get("preflight_schema_required") or carried.get("preflight_schema_required") or 0),
        "host_capabilities": list(carried.get("host_capabilities") or []),
        "host_capabilities_confirmed": carried.get("host_capabilities_confirmed") is True,
        "host_facilities": list(carried.get("host_facilities") or []),
        "host_facilities_confirmed": carried.get("host_facilities_confirmed") is True,
        "host_team": dict(carried.get("host_team") or {}) if isinstance(carried.get("host_team"), dict) else {},
        "host_team_confirmed": carried.get("host_team_confirmed") is True,
        # A failed concrete host dispatch must stay blocked for this root run;
        # the unchanged startup attestation must not cause an infinite retry.
        "native_dispatch_blocked": carried.get("native_dispatch_blocked") is True,
        "host_evidence": list(carried.get("host_evidence") or []),
        "parent_preflight_contract": carried.get("parent_preflight_contract") or {},
        "assigned_milestone_ids": list(carried.get("assigned_milestone_ids") or []),
        "recovery_ledger": list(carried.get("recovery_ledger") or []),
        "recovery_notice": str(carried.get("recovery_notice") or ""),
        "recovery_blocked": carried.get("recovery_blocked") is True,
    }
    # Do not persist deprecated minimum-cycle settings into new run states.
    ledger = rounds if rounds is not None else carried.get("rounds")
    if isinstance(ledger, dict):
        run_state["rounds"] = ledger
    if mail_msg:
        run_state["mail_digest"] = mail_msg
    try:
        Yaml.safe_atomic_write(RUN_STATE_PATH, _compact_run_state_for_storage(run_state))
    except JinxError as e:
        raise IPCError(prompts.RUNNER_RUN_STATE_WRITE_FAILED.format(error=e)) from e

    # Only now is the digest in front of the editor: file the mail it showed as read. A crash
    # before this line means the same mail is shown again, never that it is lost.
    if SESSION is not None:
        sessions.mark_waiting(SESSION, waiting_state)
        sessions.commit_digest(SESSION)

    waiting_label = "team handoff" if waiting_state == "team" else "LLM completion"
    print(prompts.RUN_WAITING.format(label=waiting_label, round=rnd), flush=True)


def run_file_ipc(task: Optional[str], min_override: Optional[int]) -> None:
    """Orchestrates JINX loop using a stateless File-based IPC protocol."""
    _install_signal_handlers()
    _supervisor_guard_or_exit()
    if SESSION is not None:
        from . import supervision
        room = str(getattr(SESSION, "split_team", "") or SESSION.sid)
        try:
            supervision.ensure_watchdog_daemon(SESSION.office, room)
            supervision.watchdog_tick(SESSION.office, room, SESSION.sid)
        except Exception:
            logger.debug(errors.LOG_MESSAGES["runner.supervisor_tick_failed"], exc_info=True)
    # Claimed here rather than at each write site: the IPC files are written by
    # four different helpers (write_llm_request, _write_tool_request,
    # _write_llm_request_no_tools and _handle_tool_response), and a run that
    # goes through the tool-call or no-tools paths would otherwise create the
    # files without owning them, leaving nothing to clean up on Ctrl+C. Starting
    # a file-IPC session is exactly what makes this process the owner, and it is
    # the one thing a bystander process never does.
    _claim_ipc_files()
    is_resuming = RUN_STATE_PATH.exists() and not task

    if not is_resuming:
        if not task:
            logger.error(errors.ERROR_MESSAGES["sessions.task_required"])
            sys.exit(1)

        jinx = read_jinx()
        _init_new_session(task, jinx)
        min_rounds = 0  # legacy run-state field. Completion is evidence-driven
        # Only the files: with sessions, clean_up_ipc_files() would end the session just opened.
        _remove_ipc_files()


        run_state: Dict[str, Any] = {
            "rnd": 1, "tool_depth": 0, "history": [],
            "waiting_for": "llm_generate", "min_rounds": min_rounds,
            "preflight_required": True, "preflight_schema_required": 3,
            "host_facilities": [], "host_facilities_confirmed": False,
            "host_team": {}, "host_team_confirmed": False,
        }
        recovery_sid = SESSION.sid if SESSION is not None else "shared"
        recovery_notice = _refresh_recovery_state(run_state, session_id=recovery_sid)
        if recovery_notice:
            run_state["history"].append({"role": "user", "content": recovery_notice})
        if SESSION is not None and isinstance(SESSION.split_assignment, dict):
            assignment = SESSION.split_assignment
            parent_contract = assignment.get("parent_preflight_contract")
            if isinstance(parent_contract, dict) and parent_contract:
                run_state["parent_preflight_contract"] = parent_contract
                run_state["assigned_milestone_ids"] = list(assignment.get("milestone_ids") or [])
        # The count shown on the first label is what a later "raised from X" is
        # measured against, so it is recorded with the ledger from the start.
        ledger = _ledger_of(run_state)
        ledger["terminal_cap"] = _terminal_cap_for(min_rounds)
        ledger["shown"] = min_rounds
        lessons_text, applied = _inject_lessons(run_state)
        applied_knowledge = list(run_state.get("applied_knowledge") or [])

        state_dump = Yaml.dump_to_string(jinx["state"])
        user_msg = construct_round_prompt(
            rnd=1, min_rounds=min_rounds, state_dump=state_dump,
            lessons_text=lessons_text,
            split_capable=(SESSION is not None and sessions.enabled() and (sessions.is_swarm_worker(SESSION) or _native_team_capacity(run_state) >= 1)),
            swarm_worker=bool(SESSION is not None and sessions.is_swarm_worker(SESSION)),
            preflight_required=jinx.get("preflight_required") is True,
            native_memory_active=_native_memory_active(run_state),
        )
        if recovery_notice:
            user_msg += "\n\n" + recovery_notice
        try:
            write_llm_request(
                [{"role": "user", "content": user_msg}], 1, 0, min_rounds,
                applied_lessons=applied, applied_knowledge=applied_knowledge,
                min_override=min_override, rounds=ledger,
            )
        except (IPCError, OSError, JinxError) as e:
            logger.error(errors.LOG_MESSAGES['runner.write_initial_llm_request'], e, exc_info=True)
            clean_up_ipc_files()
            sys.exit(1)
        return


    # Resume path
    try:
        run_state = Yaml.load_from_file(RUN_STATE_PATH) or {}
        if not isinstance(run_state, dict):
            raise ValueError(prompts.RUN_STATE_NOT_MAPPING)
    except Exception as e:       # includes oversized, non-UTF-8 and redirected state files
        logger.error(errors.LOG_MESSAGES['runner.load_run_state_s'], e)
        clean_up_ipc_files()
        sys.exit(1)

    required_keys = ("rnd", "tool_depth", "history", "waiting_for", "min_rounds")
    missing = [k for k in required_keys if k not in run_state]
    if missing:
        logger.error(errors.LOG_MESSAGES['runner.run_state_incomplete_missing'], ", ".join(missing))
        clean_up_ipc_files()
        sys.exit(1)

    # Migrate in-flight sessions from older builds that gated completion on a
    # configured or model-authored minimum. Preserve task state/history while
    # removing the obsolete cycle floor and its override.
    resume_jinx = read_jinx()
    legacy_loop = _loop_of(resume_jinx)
    jinx_changed = legacy_loop.get(AGENT_SET_KEY) is True
    if jinx_changed:
        _discard_sizing(resume_jinx)
        write_jinx(resume_jinx)
    raw_rounds = run_state.get("rounds")
    legacy_floor_present = (
        not isinstance(raw_rounds, dict)
        or raw_rounds.get("progress_window_version") != 2
        or raw_rounds.get("terminal_min_rounds", 0) not in (None, 0)
        or raw_rounds.get("declared", 0) not in (None, 0)
        or raw_rounds.get("shown", 0) not in (None, 0)
    )
    state_changed = (
        jinx_changed
        or legacy_floor_present
        or run_state.get("min_rounds") != 0
        or run_state.get("min_override") is not None
    )
    if state_changed:
        run_state["min_rounds"] = 0
        run_state.pop("min_override", None)
        if not isinstance(raw_rounds, dict):
            raw_rounds = {}
            run_state["rounds"] = raw_rounds
        raw_rounds["declared"] = 0
        raw_rounds["shown"] = 0
        raw_rounds["terminal_min_rounds"] = 0
        raw_rounds["terminal_cap"] = _terminal_cap_for(0)
        raw_rounds["hard_cap"] = HARD_CAP
        raw_rounds["progress_window_version"] = 2
        try:
            Yaml.safe_atomic_write(RUN_STATE_PATH, _compact_run_state_for_storage(run_state))
        except Exception as exc:
            logger.error(errors.LOG_MESSAGES["runner.recovery_notice_persist_failed"], exc, exc_info=True)
            clean_up_ipc_files()
            sys.exit(1)
    recovery_sid = SESSION.sid if SESSION is not None else "shared"
    recovery_notice = _refresh_recovery_state(run_state, session_id=recovery_sid)
    if recovery_notice and recovery_notice != run_state.get("recovery_notice_reported"):
        run_state.setdefault("history", []).append({"role": "user", "content": recovery_notice})
        run_state["recovery_notice_reported"] = recovery_notice
        try:
            Yaml.safe_atomic_write(RUN_STATE_PATH, _compact_run_state_for_storage(run_state))
        except Exception as exc:
            logger.error(errors.LOG_MESSAGES["runner.recovery_notice_persist_failed"], exc, exc_info=True)
            clean_up_ipc_files()
            sys.exit(1)
    rnd = run_state["rnd"]
    tool_depth = run_state["tool_depth"]
    history = run_state["history"]
    if SESSION is not None:
        try:
            from . import supervision
            supervisor_notice = supervision.consume_notice(SESSION.office, SESSION.sid)
            if supervisor_notice:
                history.append({"role": "user", "content": supervisor_notice})
                run_state["history"] = history
                Yaml.safe_atomic_write(RUN_STATE_PATH, _compact_run_state_for_storage(run_state))
        except Exception:
            logger.debug(errors.LOG_MESSAGES["runner.supervisor_notice_failed"], exc_info=True)
    waiting_for = run_state["waiting_for"]
    min_rounds = 0  # legacy run-state field. No fixed cycle floor is enforced
    if SESSION is not None:
        sessions.heartbeat(SESSION, rnd)

    if not RESPONSE_PATH.exists():
        if _is_run_state_stale(run_state):
            logger.warning(
                errors.LOG_MESSAGES['runner.jinx_host_drive_required_2'],
                waiting_for, BACKGROUND_WAIT_TIMEOUT, _host_resume_command(),
            )
            if waiting_for == "tool_calls":
                tool_calls = _extract_last_tool_calls(history)
                if tool_calls:
                    _write_tool_request(tool_calls, history, rnd, tool_depth, run_state, retry=True)
                    return
            write_llm_request(history, rnd, tool_depth, min_rounds, retry=True,
                              force_team=(waiting_for == "team"))
            return
        logger.error(
            errors.LOG_MESSAGES['runner.jinx_host_drive_required'],
            waiting_for, RESPONSE_PATH, _host_resume_command(),
        )
        sys.exit(1)

    try:
        response_data = Yaml.load_from_file(RESPONSE_PATH) or {}
    except Exception as e:       # not UTF-8, oversized or redirected editor responses are rejected
        logger.error(errors.LOG_MESSAGES['runner.read_response_yaml_s'], e)
        sys.exit(1)

    RESPONSE_PATH.unlink(missing_ok=True)

    try:
        if waiting_for == "llm_generate":
            try:
                _handle_llm_response(response_data, history, rnd, tool_depth, min_rounds, run_state)
            except (IPCError, OSError, JinxError) as e:
                logger.error(errors.LOG_MESSAGES['runner.ipc_handling_llm_response'], e, exc_info=True)
                clean_up_ipc_files()
                sys.exit(1)
        elif waiting_for == "tool_calls":
            try:
                _handle_tool_response(response_data, history, rnd, tool_depth, min_rounds, run_state)
            except (IPCError, OSError, JinxError) as e:
                logger.error(errors.LOG_MESSAGES['runner.ipc_handling_tool_response'], e, exc_info=True)
                clean_up_ipc_files()
                sys.exit(1)
        elif waiting_for == "team":
            try:
                _handle_team_response(response_data, history, rnd, tool_depth, min_rounds, run_state)
            except (IPCError, OSError, JinxError) as e:
                logger.error(errors.LOG_MESSAGES['runner.ipc_handling_team_response'], e, exc_info=True)
                clean_up_ipc_files()
                sys.exit(1)
        else:
            logger.error(errors.LOG_MESSAGES['runner.unexpected_waiting_state_s'], waiting_for)
            clean_up_ipc_files()
            sys.exit(1)
    except OSError as e:
        # Handle persistence failures (e.g. write_jinx -> StateManager.persist_state)
        logger.error(errors.LOG_MESSAGES['runner.file_ipc_persistence_error'], e, exc_info=True)
        # Ensure temporary IPC artifacts are removed so a stale RUN_STATE_PATH
        # cannot block future runs when the response file has already been removed.
        clean_up_ipc_files()
        sys.exit(1)


def _record_swarm_usage(response_data: Any) -> None:
    """Delegate optional host usage metadata to the single telemetry normalizer."""
    if SESSION is None or not isinstance(response_data, dict):
        return
    try:
        from .swarm_metrics import record_usage
        parent_sid = SESSION.split_team or SESSION.sid
        record_usage(SESSION.office, parent_sid, SESSION.sid, response_data)
    except Exception:
        # Observability must never break an otherwise valid model response.
        return














def _compact_structured_result(value: Any, *, depth: int = 0) -> Any:
    """Keep only a bounded structured host-result envelope in the durable evidence ledger."""
    if depth > 4:
        return None
    if isinstance(value, dict):
        return {str(key)[:80]: _compact_structured_result(item, depth=depth + 1)
                for key, item in list(value.items())[:80] if isinstance(key, str)}
    if isinstance(value, list):
        return [_compact_structured_result(item, depth=depth + 1) for item in value[:50]]
    if isinstance(value, str):
        return value[:4000]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)[:1000]


def _host_evidence_entry(
    call: Dict[str, Any], result: Dict[str, Any], *, verified_file_write: bool = False,
) -> Optional[Dict[str, Any]]:
    """Build a bounded evidence record only from explicitly executed structured host results."""
    if not _tool_result_was_executed(result) or result.get("executed") is not True:
        return None
    call_id = result.get("tool_use_id")
    name = call.get("name")
    params = call.get("params") if isinstance(call.get("params"), dict) else {}
    structured = result.get("structured_content")
    if not isinstance(call_id, str) or not isinstance(name, str) or not isinstance(structured, dict):
        return None
    if name not in {"bash_exec", "file_read", "file_write"} and not _tool_result_succeeded(result):
        return None
    content = result.get("content")
    if content is not None and not isinstance(content, str):
        content = str(content)
    entry: Dict[str, Any] = {
        "tool_call_id": call_id, "name": name, "params": dict(params),
        "structured_content": _compact_structured_result(structured), "executed": True,
    }
    if name == "bash_exec":
        receipt = _shell_execution_receipt(call, result)
        if receipt is None:
            return None
        entry["execution"] = receipt
        entry["content"] = content[:12000] if isinstance(content, str) else ""
    elif isinstance(content, str) and name == "file_read":
        file_record = structured.get("file") if isinstance(structured.get("file"), dict) else {}
        requested = str(params.get("path") or "").replace("\\", "/").lstrip("./")
        returned = str(file_record.get("path") or "").replace("\\", "/").lstrip("./")
        content_bytes = content.encode("utf-8")
        store = recovery.RecoveryStore(project_root=sessions.project_root())
        if (file_record.get("read_success") is not True or requested != returned
                or len(content_bytes) > 100000
                or not store.verify_file_read_result(call, result)):
            return None
        # Retain only the path and byte count. The exact text was independently
        # compared with the requested on-disk range by RecoveryStore.
        entry["verified_file"] = {"path": returned, "byte_length": len(content_bytes)}
    elif name == "file_write":
        if not verified_file_write:
            return None
        file_record = structured.get("file") if isinstance(structured.get("file"), dict) else {}
        entry["verified_file_write"] = {
            "path": str(file_record.get("path") or ""),
            "byte_length": file_record.get("byte_length"),
        }
    else:
        # Research extracts and structured records remain bounded in the run ledger.
        entry["content"] = content[:12000] if isinstance(content, str) else ""
    return entry


def _append_host_evidence(
    run_state: Dict[str, Any], calls_by_id: Dict[str, Dict[str, Any]], results: List[Dict[str, Any]],
    *, verified_file_write_ids: Optional[set[str]] = None,
) -> None:
    entries = run_state.get("host_evidence") if isinstance(run_state.get("host_evidence"), list) else []
    by_id = {entry.get("tool_call_id"): entry for entry in entries if isinstance(entry, dict)}
    for result in results:
        if not isinstance(result, dict):
            continue
        call_id = result.get("tool_use_id")
        call = calls_by_id.get(call_id) if isinstance(call_id, str) else None
        if call is None:
            continue
        entry = _host_evidence_entry(
            call, result,
            verified_file_write=(isinstance(call_id, str) and call_id in (verified_file_write_ids or set())),
        )
        if entry is not None:
            by_id.pop(entry["tool_call_id"], None)
            by_id[entry["tool_call_id"]] = entry
    run_state["host_evidence"] = list(by_id.values())[-HOST_EVIDENCE_CAP:]


def _handle_llm_response(
    response_data: Dict[str, Any], history: List[Dict[str, Any]],
    rnd: int, tool_depth: int, min_rounds: int,
    run_state: Dict[str, Any]
) -> None:
    """Handles the response from an LLM generation request."""
    # The response was generated using the capability state in the preceding
    # request. A newly reported facility applies to the next round, not retroactively
    # to lessons emitted under the prompt the model just saw.
    native_memory_for_round = _native_memory_active(run_state)
    _record_swarm_usage(response_data)
    _update_host_capabilities(run_state, response_data)
    _update_host_facilities(run_state, response_data, required=True)
    _update_host_team_capability(run_state, response_data)
    try:
        run_state["updated_at"] = time.time()
        Yaml.safe_atomic_write(RUN_STATE_PATH, _compact_run_state_for_storage(run_state))
    except Exception as exc:
        logger.warning(errors.LOG_MESSAGES["runner.host_capability_handshake_persist_failed"], exc)
    # The reply is a file the editor wrote by hand: a bare string or a list of blocks, with no mapping around
    # it, is still the reply, and so is a block whose text YAML read as a number, a boolean or nothing.
    raw_content = response_data.get("content") if isinstance(response_data, dict) else response_data
    if isinstance(raw_content, str):
        content_blocks = [{"type": "text", "text": raw_content}]
    elif isinstance(raw_content, list):
        content_blocks = [_clean_block(b) for b in raw_content]
    elif raw_content is not None:
        content_blocks = [{"type": "text", "text": str(raw_content)}]
    else:
        content_blocks = [{"type": "text", "text": ""}]

    if not content_blocks:
        content_blocks = [{"type": "text", "text": ""}]

    history.append({"role": "assistant", "content": content_blocks})

    # Distinct text blocks are distinct model output segments. Joining with a newline prevents a closing fence,
    # YAML key or scalar from being accidentally glued to the next segment at the IPC boundary.
    full_text = "\n".join(
        str(block.get("text", "")) for block in content_blocks if block.get("type") == "text"
    )

    tool_blocks = [b for b in content_blocks if b.get("type") == "tool_use"]
    valid_calls: List[Dict[str, Any]] = []
    malformed_results: List[Dict[str, Any]] = []

    gate_jinx = read_jinx()
    write_allowed = _task_preflight_ready(
        gate_jinx, required=run_state.get("preflight_required") is True,
        required_version=run_state.get("preflight_schema_required"),
    )
    raw_state = gate_jinx.get("state") if isinstance(gate_jinx.get("state"), dict) else {}
    try:
        current_preflight = StateBlock.model_validate({"preflight": raw_state.get("preflight")}).preflight
    except Exception:
        current_preflight = None
    used_tool_ids = set(_tool_calls_in(history[:-1]))
    used_tool_ids.update(_clean_processed_tool_ids(run_state.get("processed_tool_use_ids")))
    valid_calls, malformed_results = _validated_tool_calls(
        tool_blocks, file_write_allowed=write_allowed,
        host_capabilities=run_state.get("host_capabilities") if run_state.get("host_capabilities_confirmed") else [],
        preflight=current_preflight,
        used_tool_ids=used_tool_ids,
    )
    if SESSION is not None:
        for call in valid_calls:
            if call["name"] == "file_read" and isinstance(call.get("params"), dict):
                sessions.record_file_read(SESSION, call["params"])

    if malformed_results:
        history.append({"role": "user", "content": malformed_results})


    if valid_calls:
        if SESSION is not None:
            # A shell command may change any file: look at the tree now and again after the batch.
            sessions.before_batch(SESSION, valid_calls)
        try:
            _write_tool_request(valid_calls, history, rnd, tool_depth + 1, run_state)
        except (IPCError, OSError, JinxError) as e:
            logger.error(errors.LOG_MESSAGES['runner.ipc_writing_tool_calls'], e, exc_info=True)
            clean_up_ipc_files()
            sys.exit(1)
        return

    # No tool calls: parse state block
    update = parse_state_block(full_text)
    if native_memory_for_round and isinstance(update, dict):
        # In native-memory mode, durable lessons belong in the host editor's
        # own session/memory facilities, not in JINX's YAML state or legacy
        # ledger. Strip them before merge_state can expose them as an outcome.
        state_update = update.get("state")
        if isinstance(state_update, dict):
            state_update.pop("lessons", None)
        else:
            update.pop("lessons", None)
    jinx = read_jinx()
    diagnostics: List[str] = []
    force_recovery_handoff = False
    # Fixed minimum-cycle floors are disabled. The only remaining exit delay is
    # evidence-driven confirmation after a failure or file mutation. Even a reply
    # with no state block closes as a real work pass.
    min_override = run_state.get("min_override")
    round_ledger = _ledger_of(run_state)
    closed = _close_round(jinx, update, round_ledger, min_override, rnd, diagnostics, run_state=run_state)
    jinx, scores = closed["jinx"], closed["scores"]
    floor, min_rounds = closed["floor"], closed["exit_floor"]
    if SESSION is not None:
        # The round is over whatever its verdict: record its observed changes as a .mbox and a .yaml.
        # A block that was rejected says nothing about this round.
        said = scores if closed["applied"] else []
        sessions.round_closed(SESSION, rnd, _round_summary(said), _round_evidence(said))
        if closed["applied"]:
            # Discard obsolete numeric scope metadata from older manifests. It no longer limits child launches.
            sessions.declare_scope(SESSION, jinx.get("protocol"))
    if update:
        outcome: Dict[str, Any] = closed["outcome"]

        # Honour exit/deadlock ONLY from state that actually passed validation. A
        # rejected block must not be able to terminate the loop or claim success
        # on the strength of scores the run state never accepted.
        if outcome.get("applied"):
            # Persist any NEW durable lessons to the cross-run ledger, and settle
            # the credit for the lessons this round was actually shown. Both are
            # best-effort: the learning store must never fail a round.
            incoming = outcome.get("lessons") or []
            if incoming and not native_memory_for_round:
                try:
                    memory.add_lessons_for_run(incoming)
                except Exception as e:
                    logger.error(errors.LOG_MESSAGES['runner.not_persist_lessons_s'], e, exc_info=True)
            _close_lesson_bookkeeping(run_state, _latest_scores(scores)[1])

            verdict = _round_verdict(
                jinx, scores, round_ledger, closed["dead"], floor, min_rounds, rnd,
                diagnostics,
            )
            if verdict == "exit":
                # Runs that this one started and that are still open keep it from ending, for a bounded number
                # of rounds: the model is told which in one line (scope.py). After that it ends, and they are
                # closed with it. Not when no round is left to read the line in: the run would end as a hard
                # cap (exit 2) although it did what it was asked, and an exit has to stay reachable.
                # Check child readiness even on the last permitted round. If a
                # child is still open, keep the parent unfinished. The terminal
                # cap must not turn a skipped wait into a false successful exit.
                held = sessions.hold_exit(SESSION) if SESSION is not None else None
                if held is None:
                    print(prompts.RUN_COMPLETE, flush=True)
                    _finish_run("exit")
                    return
                diagnostics.append(held)

            if verdict == "deadlock":
                diagnostics.append(_recover_deadlock(round_ledger, rnd))
                force_recovery_handoff = (SESSION is not None and round_ledger.get("recoveries", 0) >= 2)
        else:
            logger.warning(
                errors.LOG_MESSAGES['runner.state_block_rejected_ignoring']
            )

    if round_ledger.get("confirmation_pending_round"):
        note = prompts.CONFIRMATION_COMMAND_REQUIRED
        if note not in diagnostics:
            diagnostics.append(note)

    # A sustained no-progress streak schedules a recovery round instead of
    # deleting the run or closing its children. The recovery ledger is persisted
    # with the next request, so each process restart resumes the same escalation.
    if _no_progress_stalled(round_ledger):
        diagnostics.append(_abort_no_progress(round_ledger, rnd))
        force_recovery_handoff = (SESSION is not None and round_ledger.get("recoveries", 0) >= 2)

    # A real successful verdict was processed above. The terminal limit is a
    # rolling inactivity safety window, not a project-size limit: durable progress
    # extends it. Expiry without recent material progress is always incomplete.
    terminal_reached, terminal_notice = _advance_round_checkpoint(round_ledger, rnd)
    if terminal_reached:
        print(terminal_notice or prompts.HARD_CAP_REACHED, flush=True)
        logger.error(errors.LOG_MESSAGES['runner.final_run_limit_d'])
        _finish_run("hard_cap")
        sys.exit(2)
    if terminal_notice:
        logger.warning(errors.LOG_MESSAGES['runner.jinx_round_checkpoint_now'])
    rnd += 1

    jinx = read_jinx()
    state_dump = Yaml.dump_to_string(jinx.get("state") or {})
    lessons_text, applied = _inject_lessons(run_state)
    adaptive = _adaptive_info(
        jinx, closed["base"], round_ledger, floor, min_rounds, closed["dead"], rnd,
        min_override,
    )
    user_msg = construct_round_prompt(
        rnd=rnd, min_rounds=min_rounds, state_dump=state_dump,
        missing_state=not update, lessons_text=lessons_text, adaptive=adaptive,
        split_capable=(SESSION is not None and sessions.enabled() and (sessions.is_swarm_worker(SESSION) or _native_team_capacity(run_state) >= 1)),
        swarm_worker=bool(SESSION is not None and sessions.is_swarm_worker(SESSION)),
        last_round_had_command=bool(round_ledger.get("last_round_checks", 0)),
        confirmation_pending=bool(round_ledger.get("confirmation_pending_round")),
        confirmation_failed_round=int(round_ledger.get("last_fail", 0) or 0),
        confirmation_pass_round=int(round_ledger.get("confirmation_pending_round", 0) or 0),
        preflight_required=jinx.get("preflight_required") is True,
        native_memory_active=_native_memory_active(run_state),
    )
    round_ledger["shown"] = min_rounds
    if diagnostics:
        _seen_diag = set()
        _diag = []
        for d in diagnostics:
            k = " ".join(str(d).split())
            if not k or k in _seen_diag:
                continue
            _seen_diag.add(k)
            _diag.append(str(d))
        diagnostics[:] = _diag
        if diagnostics:
            user_msg = user_msg + "\n" + "\n".join(diagnostics) + "\n"
    history.append({"role": "user", "content": user_msg})
    try:
        write_llm_request(
            history, rnd, 0, min_rounds, applied_lessons=applied,
            applied_knowledge=list(run_state.get("applied_knowledge") or []),
            rounds=round_ledger, force_team=force_recovery_handoff,
        )
    except (IPCError, OSError, JinxError) as e:
        logger.error(errors.LOG_MESSAGES['runner.ipc_writing_next_llm'], e, exc_info=True)
        clean_up_ipc_files()
        sys.exit(1)


def _handle_team_response(
    response_data: Dict[str, Any], history: List[Dict[str, Any]],
    rnd: int, tool_depth: int, min_rounds: int, run_state: Dict[str, Any]
) -> None:
    """Accept a host team handoff response and continue from the durable queue state."""
    # A host can lose native-agent availability between the capability handshake
    # and a later dispatch (for example, after a provider limit or permission
    # change). Persist that explicit negative result so the next round does not
    # keep requesting a team handoff that the host cannot carry out.
    _update_host_team_capability(run_state, response_data, dispatch_response=True)
    _update_host_facilities(run_state, response_data)
    try:
        run_state["updated_at"] = time.time()
        Yaml.safe_atomic_write(RUN_STATE_PATH, _compact_run_state_for_storage(run_state))
    except Exception as exc:
        logger.warning(errors.LOG_MESSAGES["runner.host_capability_handshake_persist_failed"], exc)
    summary = sessions.split_status(SESSION) if SESSION is not None else prompts.SESSION_SPLIT_RESULTS_UNAVAILABLE
    if isinstance(response_data, dict) and response_data.get("summary"):
        summary += "\nHost summary: " + str(response_data["summary"])[:2000]
    history.append({"role": "user", "content": summary})
    write_llm_request(history, rnd, tool_depth, min_rounds, rounds=_ledger_of(run_state))


def _handle_tool_response(
    response_data: Dict[str, Any], history: List[Dict[str, Any]],
    rnd: int, tool_depth: int, min_rounds: int,
    run_state: Dict[str, Any]
) -> None:
    """Handles the response from tool execution."""
    # Host results are accepted only for the outstanding calls in this request.
    # A stale result from an earlier round, an invented ID, or duplicate results
    # must not be attached to an older tool_use block in the persisted history.
    _update_host_capabilities(run_state, response_data)
    _update_host_facilities(run_state, response_data)
    _update_host_team_capability(run_state, response_data)
    raw_results = response_data.get("results") if isinstance(response_data, dict) else response_data
    expected_calls = _extract_last_tool_calls(history)
    results, batch_diagnostics = _validate_tool_result_batch(raw_results, expected_calls)
    tool_results = [
        # Only a missing content is empty: a command that printed 0 (or false) did produce an output.
        {"type": "tool_result", "tool_use_id": r.get("tool_use_id"),
         "content": "" if r.get("content") is None else r.get("content")}
        for r in results
    ]
    if batch_diagnostics:
        tool_results.append({
            "type": "text",
            "text": "JINX_HOST_RESULT_REJECTED: " + "; ".join(batch_diagnostics[:20]),
        })

    expected_calls_by_id = {call["id"]: call for call in expected_calls}
    # Only explicitly executed results matching this exact request can contribute
    # host evidence. The full history is deliberately not a lookup namespace.
    calls_by_id = {
        r["tool_use_id"]: expected_calls_by_id[r["tool_use_id"]]
        for r in results
        if _tool_result_was_executed(r)
        and isinstance(r.get("tool_use_id"), str)
        and r["tool_use_id"] in expected_calls_by_id
    }
    recovery_session_id = SESSION.sid if SESSION is not None else "shared"
    recovery_vault = recovery.RecoveryStore(project_root=sessions.project_root())
    try:
        manifest = read_jinx()
        state_data = manifest.get("state") if isinstance(manifest.get("state"), dict) else {}
        preflight_data = state_data.get("preflight") if isinstance(state_data.get("preflight"), dict) else {}
        deliverables = preflight_data.get("deliverables") if isinstance(preflight_data.get("deliverables"), list) else []
        expected_paths = [item.get("path") for item in deliverables if isinstance(item, dict) and item.get("required")]
        recovery_notes = recovery_vault.record_tool_results(
            expected_calls_by_id, results, session_id=recovery_session_id, expected_paths=expected_paths,
        )
        verified_file_write_ids = {
            str(item.get("tool_call_id")) for item in recovery_notes.get("prepared", [])
            if isinstance(item, dict) and isinstance(item.get("tool_call_id"), str)
        }
        run_state["recovery_ledger"] = recovery_vault.snapshot(session_id=recovery_session_id)
        run_state["recovery_notice"] = recovery_vault.startup_notice()
        for category, label in (("prepared", "CHECKPOINTED"), ("verified", "VERIFIED")):
            for item in recovery_notes.get(category, []):
                tool_results.append({
                    "type": "text",
                    "text": "JINX_RECOVERY_" + label + ": artifact_id=" + str(item.get("artifact_id"))
                    + " path=" + str(item.get("target_path"))
                    + " byte_length=" + str(item.get("byte_length"))
                    + (" verification_tool_call_id=" + str(item.get("verification_tool_call_id")) if category == "verified" else ""),
                })
        if recovery_notes.get("recovered"):
            tool_results.append({"type": "text", "text": errors.RUNTIME_NOTICES["recovery.restored_tool_result"].format(count=len(recovery_notes["recovered"]))})
    except recovery.RecoveryError as exc:
        # Do not hide an integrity failure in the recovery vault. All future
        # file writes remain blocked until the journal is repaired or exported.
        run_state["recovery_blocked"] = True
        verified_file_write_ids = set()
        logger.error(errors.LOG_MESSAGES["runner.recovery_journal_update_failed"], exc, exc_info=True)
        tool_results.append({"type": "text", "text": errors.RUNTIME_NOTICES["recovery.integrity_blocked_tool_result"].format(error=exc)})
    _append_host_evidence(
        run_state, calls_by_id, results,
        verified_file_write_ids=verified_file_write_ids,
    )
    if SESSION is not None:
        sessions.after_batch(SESSION)

    # Measure what the batch returned against what the same calls returned before.
    # A call that keeps returning the identical result cannot change anything, and
    # the model is told so now, in the results it is about to read, rather than in
    # the next round's prompt after the loop of identical calls has been spent.
    round_ledger = _ledger_of(run_state)
    if SESSION is not None:
        # bash_exec is intentionally not assumed to be read-only. In a git
        # working tree, sessions.after_batch observes the actual before/after
        # file delta, so count a real shell mutation without misclassifying a
        # read-only test command as a write.
        _record_shell_write_generation(
            round_ledger, SESSION.round.shell_write_generation,
        )
    repeats = _record_tool_results(
        round_ledger, calls_by_id, results,
        verified_file_write_ids=verified_file_write_ids,
    )
    if repeats:
        tool_results.append({"type": "text", "text": prompts.note_repeated_call(repeats)})

    if tool_depth >= TOOL_DEPTH_CAP:
        logger.warning(errors.LOG_MESSAGES['runner.tool_depth_limit_reached'])
        tool_results.append({"type": "text", "text": TOOL_DEPTH_CRITICAL_MSG})
        history.append({"role": "user", "content": tool_results})
        run_state["rounds"] = round_ledger
        try:
            _write_llm_request_no_tools(history, rnd, run_state)
        except (IPCError, OSError, JinxError) as e:
            logger.error(errors.LOG_MESSAGES['runner.ipc_writing_final_summary'], e, exc_info=True)
            clean_up_ipc_files()
            sys.exit(1)
        return

    history.append({"role": "user", "content": tool_results})

    # Persist processed ids AND the results themselves. Ids alone tell a host that
    # a call ran but not what it produced, so a retry could only skip it and lose
    # the output, with the cache the retry can be answered from memory.
    try:
        processed = _clean_processed_tool_ids(run_state.get("processed_tool_use_ids"))
        for r in results:
            tid = r.get("tool_use_id")
            if isinstance(tid, str) and tid not in processed:
                processed.append(tid)
        # The persisted-history window bounds this ledger. Do not cap it to the
        # result-cache size: IDs without cached output are still needed by hosts
        # that fall back to processed_tool_use_ids to prevent duplicate effects.
        run_state["processed_tool_use_ids"] = processed
        run_state["tool_result_cache"] = _update_tool_result_cache(
            run_state.get("tool_result_cache"), results
        )
        run_state["tool_execution_cache"] = _update_tool_execution_cache(
            run_state.get("tool_execution_cache"), results
        )
        try:
            Yaml.safe_atomic_write(RUN_STATE_PATH, _compact_run_state_for_storage(run_state))
        except JinxError as e:
            logger.warning(errors.LOG_MESSAGES['runner.atomic_write_s_s'], RUN_STATE_PATH, e)
    except Exception:
        logger.debug(errors.LOG_MESSAGES['runner.unable_update_tool_result'], exc_info=True)

    try:
        write_llm_request(history, rnd, tool_depth, min_rounds, rounds=round_ledger)
    except (IPCError, OSError, JinxError) as e:
        logger.error(errors.LOG_MESSAGES['runner.ipc_writing_llm_request'], e, exc_info=True)
        clean_up_ipc_files()
        sys.exit(1)


def _write_tool_request(
    tool_calls: List[Dict[str, Any]], history: List[Dict[str, Any]],
    rnd: int, tool_depth: int, run_state: Dict[str, Any],
    retry: bool = False
) -> None:
    """Writes a tool_calls request and updates run state."""
    _supervisor_guard_or_exit()
    if run_state.get("recovery_blocked") is True and any(call.get("name") == "file_write" for call in tool_calls):
        raise IPCError(errors.ERROR_MESSAGES['runner.validation.jinx_recovery_integrity_is_blocked_refusing_file_write_until_recovery_is_repaired'])
    persisted_history = _persist_window(history)
    processed_ids: List[str] = _processed_ids_for_history(
        run_state.get("processed_tool_use_ids"), persisted_history
    )
    result_cache: Dict[str, str] = _update_tool_result_cache(
        run_state.get("tool_result_cache"), []
    )
    result_cache = _tool_result_cache_for_calls(result_cache, tool_calls)
    execution_cache = _tool_execution_cache_for_calls(
        _clean_tool_execution_cache(run_state.get("tool_execution_cache")), tool_calls
    )

    recovery_session_id = SESSION.sid if SESSION is not None else "shared"
    recovery_vault = recovery.RecoveryStore(project_root=sessions.project_root())
    prepared_artifacts = recovery_vault.prepare_file_writes(tool_calls, session_id=recovery_session_id)
    if prepared_artifacts:
        # This state write must complete before the editor sees the request.
        # Otherwise the model/host could create a file whose only copy exists
        # outside JINX's durable recovery ledger.
        run_state["recovery_ledger"] = recovery_vault.snapshot(session_id=recovery_session_id)
        run_state["recovery_notice"] = recovery_vault.startup_notice()
        run_state["recovery_checkpointed_at"] = time.time()
        try:
            Yaml.safe_atomic_write(RUN_STATE_PATH, _compact_run_state_for_storage(run_state))
        except Exception as exc:
            raise IPCError(errors.ERROR_MESSAGES['runner.validation.jinx_recovery_checkpoint_was_not_persisted_file_write_was_not_dispatched']) from exc

    request_payload = {
        "type": "tool_calls", "calls": tool_calls,
        "processed_tool_use_ids": processed_ids,
        "tool_result_cache": result_cache,
        "tool_execution_cache": execution_cache,
        "retry": bool(retry)
    }
    try:
        Yaml.safe_atomic_write(REQUEST_PATH, request_payload)
    except JinxError as e:
        # Propagate as IPCError so callers can clean up IPC files.
        raise IPCError(prompts.RUNNER_TOOL_REQUEST_WRITE_FAILED.format(error=e)) from e
    _write_jinx_gate("tool_calls")

    run_state.update({
        "tool_depth": tool_depth,
        "history": persisted_history,
        "processed_tool_use_ids": processed_ids,
        "waiting_for": "tool_calls", "updated_at": time.time(),
        "tool_result_cache": result_cache,
        "tool_execution_cache": execution_cache,
    })
    try:
        Yaml.safe_atomic_write(RUN_STATE_PATH, _compact_run_state_for_storage(run_state))
    except JinxError as e:
        raise IPCError(prompts.RUNNER_RUN_STATE_WRITE_FAILED.format(error=e)) from e

    if SESSION is not None:
        sessions.mark_waiting(SESSION, "tool_calls")        # a run can be started inside this one from now on

    print(prompts.RUN_WAITING_TOOLS.format(round=rnd), flush=True)


def _write_llm_request_no_tools(
    history: List[Dict[str, Any]], rnd: int, run_state: Dict[str, Any]
) -> None:
    """Writes an LLM request with empty tools list (for final summary)."""
    request_payload = {
        "type": "llm_generate", "system": _runtime_system_prompt(),
        "messages": _request_messages(history), "tools": [],
        "host_capability_request": host_capability_request(),
    }
    try:
        Yaml.safe_atomic_write(REQUEST_PATH, request_payload)
    except JinxError as e:
        raise IPCError(prompts.RUNNER_FINAL_REQUEST_WRITE_FAILED.format(error=e)) from e
    _write_jinx_gate("llm_generate")

    run_state.update({
        "waiting_for": "llm_generate",
        "history": _persist_window(history),
        "updated_at": time.time()
    })
    try:
        Yaml.safe_atomic_write(RUN_STATE_PATH, _compact_run_state_for_storage(run_state))
    except JinxError as e:
        raise IPCError(prompts.RUNNER_RUN_STATE_WRITE_FAILED.format(error=e)) from e

    if SESSION is not None:
        sessions.mark_waiting(SESSION, "llm_generate")

    print(prompts.RUN_WAITING_SUMMARY.format(round=rnd), flush=True)


def run(task: Optional[str], min_override: Optional[int]) -> None:
    """Run one transition of the durable YAML file-IPC state machine."""
    _install_signal_handlers()
    run_file_ipc(task, min_override)
