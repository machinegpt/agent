# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Detached watchdog process lifecycle.

This module owns daemon launch, single-owner locking, heartbeat publication and
terminal shutdown. The supervision policy and queue recovery decisions remain in
:mod:`jinx.supervision`; access to those functions is lazy to keep the modules
independently importable.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import errors, mail, prompts, split
from .config import AGENT_DIR, TEAM_SUPERVISOR_POLL_S, TEAM_SUPERVISOR_TERMINAL_GRACE_S
from .locking import process_lock
from .process_identity import process_birth_token

logger = logging.getLogger("jinx.supervision")


def _supervisor():
    # Avoid a module-level cycle: supervision.py re-exports these daemon APIs.
    from . import supervision

    return supervision


def _daemon_status_path(office: mail.Office, parent_sid: str) -> Path:
    return _supervisor()._supervision_dir(office, parent_sid) / "daemon.yaml"

def ensure_watchdog_daemon(office: mail.Office, parent_sid: str, *, known_active: bool = False) -> Dict[str, Any]:
    """Start one detached watchdog per active swarm, duplicate callers are harmless."""
    supervisor = _supervisor()
    parent_sid = supervisor._sid(parent_sid)
    if not known_active:
        try:
            queue = split.read_plan(office, parent_sid)
        except (OSError, ValueError, TypeError, mail.MailError, split.SplitError):
            return {"status": "queue_unavailable"}
        if queue.get("status") != "active":
            return {"status": "not_active"}

    directory = supervisor._supervision_dir(office, parent_sid)
    status_path = _daemon_status_path(office, parent_sid)
    launch_lock = directory / ".daemon-launch.lock"
    with process_lock(launch_lock, timeout=0.0) as held:
        if not held:
            return {"status": "launch_in_progress"}
        record = supervisor._read_yaml(status_path, supervisor._MAX_CONTROL_BYTES)
        pid = record.get("pid")
        birth = record.get("process_birth")
        process_state = supervisor._process_state(pid, birth)
        if record.get("state") in ("starting", "running"):
            if process_state in ("same", "unknown"):
                # Unknown is deliberately conservative: never duplicate a daemon
                # merely because this host cannot inspect another process.
                return {"status": "already_running", "pid": pid}

        command = [
            sys.executable, "-m", "jinx.cli", "--supervise", "--parent", parent_sid,
            "--session", parent_sid, "--supervise-action", "watch",
        ]
        environment = os.environ.copy()
        import_paths = [entry for entry in sys.path if isinstance(entry, str) and entry]
        inherited = environment.get("PYTHONPATH", "")
        if inherited:
            import_paths.append(inherited)
        environment["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(import_paths))
        environment["JINX_IPC_DIR"] = str(office.root.resolve())
        environment.setdefault("JINX_PROJECT_ROOT", str(AGENT_DIR.parent.resolve()))
        kwargs: Dict[str, Any] = {
            "cwd": str(AGENT_DIR.parent), "env": environment,
            "stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL, "close_fds": True,
        }
        if os.name == "posix":
            kwargs["start_new_session"] = True
        elif os.name == "nt":
            kwargs["creationflags"] = (
                getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            )
        try:
            child = subprocess.Popen(command, **kwargs)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            logger.error(errors.LOG_MESSAGES["runner.supervisor_daemon_start_failed"], exc)
            return {"status": "start_failed", "error": str(exc)[:500]}
        birth_token = None
        for _ in range(10):
            birth_token = process_birth_token(child.pid)
            if birth_token:
                break
            time.sleep(0.02)
        mail.atomic_write(status_path, mail.dump_yaml({
            "version": 1, "parent": parent_sid, "state": "starting",
            "pid": child.pid, "process_birth": birth_token,
            "started_at": time.time(), "heartbeat_at": time.time(),
        }), fsync=True)
        return {"status": "started", "pid": child.pid}

def run_watchdog_daemon(office: mail.Office, parent_sid: str) -> int:
    """Run autonomous out-of-band supervision independently of every model worker."""
    supervisor = _supervisor()
    parent_sid = supervisor._sid(parent_sid)
    if not supervisor._authorized_actor(office, parent_sid, parent_sid):
        logger.error(prompts.SUPERVISOR_COMMAND_DENIED)
        return 2
    directory = supervisor._supervision_dir(office, parent_sid)
    owner_lock = directory / ".daemon-owner.lock"
    status_path = _daemon_status_path(office, parent_sid)
    with process_lock(owner_lock, timeout=0.0) as held:
        if not held:
            return 0
        pid = os.getpid()
        birth = process_birth_token(pid)
        if not birth:
            # The service may still inspect and publish evidence, but it cannot
            # claim a stable owner identity on a host without process tokens.
            logger.error(errors.LOG_MESSAGES["supervision.daemon_unexpected_exit"], "process identity unavailable")
            return 1
        mail.atomic_write(status_path, mail.dump_yaml({
            "version": 1, "parent": parent_sid, "state": "running",
            "pid": pid, "process_birth": birth,
            "started_at": time.time(), "heartbeat_at": time.time(),
        }), fsync=True)
        terminal_since: Optional[float] = None
        try:
            while True:
                # Final swarm cleanup intentionally removes the durable queue
                # and root IPC session directory. Do not restore a last-good
                # snapshot after that point: the daemon belongs to that root.
                parent_directory = office._session_dir(parent_sid)
                parent_card = office.card(parent_sid)
                queue_path = split._queue_path(office, parent_sid)
                if (parent_directory is None
                        or (isinstance(parent_card, dict)
                            and parent_card.get("state") == "done"
                            and not queue_path.exists())):
                    mail.atomic_write(status_path, mail.dump_yaml({
                        "version": 1, "parent": parent_sid, "state": "stopped",
                        "pid": pid, "process_birth": birth, "stopped_at": time.time(),
                        "reason": "root_queue_removed",
                    }), fsync=True)
                    return 0
                try:
                    state = split.read_plan(office, parent_sid)
                except (OSError, ValueError, TypeError, mail.MailError, split.SplitError):
                    restored = supervisor.restore_last_good_queue(office, parent_sid)
                    if restored.get("status") == "restored":
                        state = split.read_plan(office, parent_sid)
                    else:
                        supervisor._append_event(office, parent_sid, {
                            "at": time.time(), "kind": "daemon_queue_unavailable",
                            "restore_status": restored.get("status"),
                        })
                        state = {}
                actions: List[Dict[str, Any]] = []
                if state:
                    actions = supervisor.watchdog_tick(office, parent_sid, parent_sid)
                    # Re-read after the watchdog: it may have repaired the queue or
                    # changed task states. A late recovery append restarts the grace.
                    try:
                        state = split.read_plan(office, parent_sid)
                    except (OSError, ValueError, TypeError, mail.MailError, split.SplitError):
                        state = {}
                queue_status = state.get("status") if state else "unavailable"
                no_running = not any(
                    isinstance(item, dict) and item.get("status") == "running"
                    for item in (state.get("tasks") or {}).values()
                ) if state else False
                if queue_status in supervisor._TERMINAL and no_running:
                    terminal_since = terminal_since or time.time()
                    if time.time() - terminal_since >= TEAM_SUPERVISOR_TERMINAL_GRACE_S:
                        break
                else:
                    terminal_since = None
                mail.atomic_write(status_path, mail.dump_yaml({
                    "version": 1, "parent": parent_sid, "state": "running",
                    "pid": pid, "process_birth": birth,
                    "started_at": float(supervisor._read_yaml(status_path, supervisor._MAX_CONTROL_BYTES).get("started_at") or time.time()),
                    "heartbeat_at": time.time(), "queue_status": queue_status,
                    "last_actions": actions[-16:],
                }), fsync=False)
                time.sleep(max(1.0, float(TEAM_SUPERVISOR_POLL_S)))
            mail.atomic_write(status_path, mail.dump_yaml({
                "version": 1, "parent": parent_sid, "state": "stopped",
                "pid": pid, "process_birth": birth, "stopped_at": time.time(),
                "reason": "queue_terminal",
            }), fsync=True)
            return 0
        except BaseException as exc:
            try:
                mail.atomic_write(status_path, mail.dump_yaml({
                    "version": 1, "parent": parent_sid, "state": "failed",
                    "pid": pid, "process_birth": birth, "failed_at": time.time(),
                    "error_type": type(exc).__name__,
                }), fsync=True)
            except Exception:
                pass
            logger.exception(errors.LOG_MESSAGES["supervision.daemon_unexpected_exit"], type(exc).__name__)
            return 1
