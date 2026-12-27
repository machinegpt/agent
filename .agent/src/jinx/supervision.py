# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Out-of-band supervision and generation-fenced worker recovery.

The supervisor deliberately does not depend on peer mail. It inspects the durable
queue, session cards, gate markers and runner ledgers directly. A fence invalidates
an assignment before a replacement may claim it. Process termination is attempted
only when the runner PID, process-start identity and session gate token agree.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from . import errors, mail, prompts, split
from .config import (
    AGENT_DIR, TEAM_SUPERVISOR_EVENT_LIMIT, TEAM_SUPERVISOR_GRACE_S,
    TEAM_SUPERVISOR_REPAIR_AFTER,
    TEAM_SUPERVISOR_LOOP_STREAK, TEAM_SUPERVISOR_REPEAT_LIMIT,
    TEAM_SUPERVISOR_STALE_S, TEAM_SUPERVISOR_POLL_S, TEAM_SUPERVISOR_TERMINAL_GRACE_S,
)
from .fileops import read_bytes
from .locking import process_lock
from .pathutil import is_link_or_reparse_point



from .yamlutil import load_yaml_document
# --------------------------------------------------------------------------- process_identity (inlined)
# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.










import ctypes
import os
import sys
from pathlib import Path
from typing import Any, Optional


class _DarwinProcBSDInfo(ctypes.Structure):
    """Stable public ``proc_bsdinfo`` prefix/layout from macOS ``sys/proc_info.h``."""

    _fields_ = [
        ("pbi_flags", ctypes.c_uint32),
        ("pbi_status", ctypes.c_uint32),
        ("pbi_xstatus", ctypes.c_uint32),
        ("pbi_pid", ctypes.c_uint32),
        ("pbi_ppid", ctypes.c_uint32),
        ("pbi_uid", ctypes.c_uint32),
        ("pbi_gid", ctypes.c_uint32),
        ("pbi_ruid", ctypes.c_uint32),
        ("pbi_rgid", ctypes.c_uint32),
        ("pbi_svuid", ctypes.c_uint32),
        ("pbi_svgid", ctypes.c_uint32),
        ("rfu_1", ctypes.c_uint32),
        ("pbi_comm", ctypes.c_char * 16),
        ("pbi_name", ctypes.c_char * 32),
        ("pbi_nfiles", ctypes.c_uint32),
        ("pbi_pgid", ctypes.c_uint32),
        ("pbi_pjobc", ctypes.c_uint32),
        ("e_tdev", ctypes.c_uint32),
        ("e_tpgid", ctypes.c_uint32),
        ("pbi_nice", ctypes.c_int32),
        ("pbi_start_tvsec", ctypes.c_uint64),
        ("pbi_start_tvusec", ctypes.c_uint64),
    ]


def _darwin_process_birth_token(pid: int) -> Optional[str]:
    """Read the kernel process start timestamp through macOS libproc.

    ``ps lstart`` has only one-second resolution and is not sufficient for a
    PID-reuse fence. ``proc_pidinfo(PROC_PIDTBSDINFO)`` exposes the kernel's
    seconds-plus-microseconds process start timestamp instead.
    """
    try:
        libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        proc_pidinfo = libproc.proc_pidinfo
        proc_pidinfo.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int,
        ]
        proc_pidinfo.restype = ctypes.c_int
        info = _DarwinProcBSDInfo()
        expected_size = ctypes.sizeof(info)
        written = proc_pidinfo(
            pid, 3, 0, ctypes.byref(info), expected_size,  # PROC_PIDTBSDINFO
        )
        if (written != expected_size or info.pbi_pid != pid
                or info.pbi_start_tvsec <= 0 or not 0 <= info.pbi_start_tvusec < 1_000_000):
            return None
        return f"darwin:{info.pbi_start_tvsec}:{info.pbi_start_tvusec}"
    except (AttributeError, OSError, TypeError, ValueError, OverflowError):
        return None


def process_birth_token(pid: int) -> Optional[str]:
    """Return a PID-reuse-resistant process identity where the OS exposes one."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return None
    if os.name == "posix" and Path("/proc").is_dir():
        try:
            stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
            close = stat_text.rfind(")")
            if close < 0:
                return None
            fields = stat_text[close + 1:].strip().split()
            start_ticks = fields[19]  # proc stat field 22, after pid/comm (fields 1-2)
            boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
            return f"linux:{boot_id}:{start_ticks}"
        except (OSError, IndexError, UnicodeError):
            return None
    if sys.platform == "darwin":
        return _darwin_process_birth_token(pid)
    if os.name == "nt":
        try:
            from ctypes import wintypes
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.GetProcessTimes.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.FILETIME),
                                                 ctypes.POINTER(wintypes.FILETIME), ctypes.POINTER(wintypes.FILETIME),
                                                 ctypes.POINTER(wintypes.FILETIME)]
            kernel32.GetProcessTimes.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                return None
            try:
                creation = wintypes.FILETIME()
                exit_time = wintypes.FILETIME()
                kernel = wintypes.FILETIME()
                user = wintypes.FILETIME()
                if not kernel32.GetProcessTimes(handle, ctypes.byref(creation), ctypes.byref(exit_time),
                                                ctypes.byref(kernel), ctypes.byref(user)):
                    return None
                created = (creation.dwHighDateTime << 32) | creation.dwLowDateTime
                return f"windows:{created}"
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return None
    return None


def _process_state(pid: Any, birth: Any) -> str:
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return "unknown"
    current = process_birth_token(pid)
    if current is None:
        try:
            os.kill(pid, 0)
            return "unknown"
        except ProcessLookupError:
            return "gone"
        except PermissionError:
            return "unknown"
        except OSError:
            return "unknown"
    if not isinstance(birth, str) or not birth:
        return "unknown"
    if current != birth:
        return "reused"
    if os.name == "posix" and Path("/proc").is_dir():
        try:
            stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
            close = stat_text.rfind(")")
            fields = stat_text[close + 1:].strip().split() if close >= 0 else []
            if fields and fields[0] in ("Z", "X"):
                # A zombie has exited and cannot execute or write, even if the
                # parent process has not yet reaped its PID.
                return "gone"
        except (OSError, IndexError, UnicodeError):
            return "gone"
    return "same"

# --------------------------------------------------------------------------- supervision_snapshots (inlined)
# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.










import hashlib
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from . import errors, mail, split
from .fileops import read_bytes
from .yamlutil import load_yaml_document
from .pathutil import is_link_or_reparse_point

_MAX_CONTROL_BYTES = 64 * 1024


def _supervision_helpers():
    # Lazy imports keep supervision.py as the compatibility facade without a
    # module-import cycle between the coordinator and snapshot implementation.
    from .supervision import (
        SupervisorError, _read_yaml, _safe_path, _sid, _supervision_dir,
    )

    return _read_yaml, _safe_path, _sid, _supervision_dir, SupervisorError


def _snapshot_paths(office: mail.Office, parent_sid: str) -> Tuple[Path, Path]:
    _read_yaml, _safe_path, _sid, _supervision_dir, SupervisorError = _supervision_helpers()
    directory = _supervision_dir(office, parent_sid)
    return directory, directory / "queue-snapshot.latest.yaml"


def _verified_snapshot_payload(directory: Path, parent_sid: str, filename: str) -> Optional[Tuple[str, str]]:
    """Read one filename-bound snapshot only after its adjacent digest record verifies."""
    _read_yaml, _safe_path, _sid, _supervision_dir, SupervisorError = _supervision_helpers()
    if (not isinstance(filename, str) or Path(filename).name != filename
            or not filename.startswith("queue-snapshot-") or not filename.endswith(".yaml")):
        return None
    snapshot = directory / filename
    metadata_path = directory / (filename + ".meta.yaml")
    if not _safe_path(snapshot) or not _safe_path(metadata_path):
        return None
    metadata = _read_yaml(metadata_path, _MAX_CONTROL_BYTES)
    if metadata.get("version") != 2 or metadata.get("parent") != parent_sid:
        return None
    try:
        payload = read_bytes(snapshot, split.MAX_QUEUE_BYTES).decode("utf-8")
    except (OSError, UnicodeError, ValueError):
        return None
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    if not isinstance(metadata.get("sha256"), str) or digest != metadata.get("sha256"):
        return None
    return payload, digest


def persist_queue_snapshot(office: mail.Office, parent_sid: str, payload: str) -> Dict[str, Any]:
    """Persist an immutable, digest-bound queue generation before moving the latest pointer.

    The previous pointer remains valid if the process crashes before the new pointer
    is atomically published. This avoids destroying the only known-good snapshot
    while replacing it.
    """
    _read_yaml, _safe_path, _sid, _supervision_dir, SupervisorError = _supervision_helpers()
    if not isinstance(payload, str) or len(payload.encode("utf-8")) > split.MAX_QUEUE_BYTES:
        raise SupervisorError(errors.ERROR_MESSAGES["supervision.snapshot_invalid_or_too_large"])
    directory, latest_path = _snapshot_paths(office, parent_sid)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    filename = f"queue-snapshot-{time.time_ns()}-{digest[:16]}.yaml"
    snapshot = directory / filename
    metadata_path = directory / (filename + ".meta.yaml")
    if not _safe_path(snapshot) or not _safe_path(metadata_path) or not _safe_path(latest_path):
        raise SupervisorError(errors.ERROR_MESSAGES["supervision.unsafe_control_path"])
    mail.atomic_write(snapshot, payload, fsync=True)
    mail.atomic_write(metadata_path, mail.dump_yaml({
        "version": 2, "parent": _sid(parent_sid), "filename": filename,
        "sha256": digest, "updated_at": time.time(),
    }), fsync=True)
    mail.atomic_write(latest_path, mail.dump_yaml({
        "version": 2, "parent": _sid(parent_sid), "filename": filename,
        "sha256": digest, "updated_at": time.time(),
    }), fsync=True)

    # Retain a few immutable generations so a later disk-level corruption of the
    # newest file does not erase every recovery point. Cleanup is best-effort.
    try:
        snapshots = sorted(
            (entry for entry in directory.glob("queue-snapshot-*.yaml")
             if not entry.name.endswith(".meta.yaml") and _safe_path(entry)),
            key=lambda entry: entry.stat().st_mtime,
            reverse=True,
        )
        for obsolete in snapshots[4:]:
            meta = directory / (obsolete.name + ".meta.yaml")
            if not is_link_or_reparse_point(obsolete) and (not meta.exists() or not is_link_or_reparse_point(meta)):
                obsolete.unlink(missing_ok=True)
                meta.unlink(missing_ok=True)
    except OSError:
        pass
    return {"sha256": digest, "filename": filename}


def restore_last_good_queue(office: mail.Office, parent_sid: str) -> Dict[str, Any]:
    """Restore the newest digest-verified, schema-valid snapshot without guessing."""
    _read_yaml, _safe_path, _sid, _supervision_dir, SupervisorError = _supervision_helpers()
    parent_sid = _sid(parent_sid)
    directory, latest_path = _snapshot_paths(office, parent_sid)
    pointer = _read_yaml(latest_path, _MAX_CONTROL_BYTES)
    candidates: List[str] = []
    if pointer.get("version") == 2 and pointer.get("parent") == parent_sid:
        filename = pointer.get("filename")
        if isinstance(filename, str):
            candidates.append(filename)
    # If the pointer or its target was corrupted, search retained immutable
    # generations from newest to oldest and accept only adjacent digest records.
    try:
        older = sorted(
            (entry for entry in directory.glob("queue-snapshot-*.yaml")
             if not entry.name.endswith(".meta.yaml") and _safe_path(entry)),
            key=lambda entry: entry.stat().st_mtime,
            reverse=True,
        )
        candidates.extend(entry.name for entry in older if entry.name not in candidates)
    except OSError:
        pass

    last_status = "no_verified_snapshot"
    for filename in candidates:
        verified = _verified_snapshot_payload(directory, parent_sid, filename)
        if verified is None:
            last_status = "snapshot_digest_or_metadata_invalid"
            continue
        payload, digest = verified
        try:
            restored = load_yaml_document(payload.encode("utf-8"), max_bytes=split.MAX_QUEUE_BYTES)
            if not isinstance(restored, dict) or restored.get("parent") != parent_sid:
                last_status = "snapshot_schema_invalid"
                continue
            contract = restored.get("parent_preflight_contract", {})
            restored["parent_preflight_contract"] = split._validate_preflight_contract(contract)
            split._validate_queue_state(
                restored, parent_sid,
                split._legacy_write_scope_markers(split._queue_path(office, parent_sid), restored.get("plan")),
            )
            normalized = mail.dump_yaml(restored)
            if len(normalized.encode("utf-8")) > split.MAX_QUEUE_BYTES:
                last_status = "snapshot_too_large"
                continue
        except (OSError, ValueError, TypeError, yaml.YAMLError, split.SplitError, RecursionError):
            last_status = "snapshot_schema_invalid"
            continue
        target = split._queue_path(office, parent_sid)
        if not _safe_path(target):
            return {"status": "queue_target_unsafe"}
        mail.atomic_write(target, normalized, office.fsync)
        # Repair the pointer to the generation actually restored.
        mail.atomic_write(latest_path, mail.dump_yaml({
            "version": 2, "parent": parent_sid, "filename": filename,
            "sha256": digest, "updated_at": time.time(),
        }), fsync=True)
        return {"status": "restored", "sha256": digest, "filename": filename}
    return {"status": last_status}

# --------------------------------------------------------------------------- supervision_daemon (inlined)
# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.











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


logger = logging.getLogger("jinx.supervision")
_MAX_CONTROL_BYTES = 64 * 1024
_MAX_STATE_BYTES = 2 * 1024 * 1024
_TERMINAL = frozenset(("completed", "failed", "blocked", "cancelled"))






class SupervisorError(RuntimeError):
    """The supervisor could not prove that an action is safe."""


def _sid(value: Any) -> str:
    if not isinstance(value, str) or not mail._SID_RE.fullmatch(value):
        raise SupervisorError(errors.ERROR_MESSAGES["supervision.invalid_session_id"])
    return value


def _safe_path(path: Path, *, directory: bool = False) -> bool:
    try:
        if is_link_or_reparse_point(path):
            return False
        if path.exists():
            return path.is_dir() if directory else path.is_file()
        return True
    except OSError:
        return False


def _read_yaml(path: Path, limit: int = _MAX_STATE_BYTES) -> Dict[str, Any]:
    if not _safe_path(path):
        return {}
    try:
        payload = read_bytes(path, limit)
        value = load_yaml_document(payload, max_bytes=limit)
    except (OSError, UnicodeError, ValueError, TypeError, yaml.YAMLError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


def _write_yaml(path: Path, value: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not _safe_path(path.parent, directory=True) or not _safe_path(path):
        raise SupervisorError(errors.ERROR_MESSAGES["supervision.unsafe_control_path"])
    mail.atomic_write(path, mail.dump_yaml(value), fsync=True)


def _supervision_dir(office: mail.Office, parent_sid: str) -> Path:
    parent_sid = _sid(parent_sid)
    base = office.root / "supervision"
    room = base / parent_sid
    for path in (base, room):
        path.mkdir(parents=True, exist_ok=True)
        if is_link_or_reparse_point(path) or not path.is_dir():
            raise SupervisorError(errors.ERROR_MESSAGES["supervision.unsafe_control_path"])
    try:
        room.resolve(strict=True).relative_to(base.resolve(strict=True))
    except (OSError, ValueError, RuntimeError):
        raise SupervisorError(errors.ERROR_MESSAGES["supervision.unsafe_control_path"]) from None
    return room


def control_path(office: mail.Office, sid: str) -> Path:
    sid = _sid(sid)
    directory = office._session_dir(sid)
    if directory is None:
        raise SupervisorError(errors.ERROR_MESSAGES["supervision.unsafe_control_path"])
    path = directory / "supervisor-control.yaml"
    if not _safe_path(path):
        raise SupervisorError(errors.ERROR_MESSAGES["supervision.unsafe_control_path"])
    return path






def _session_control(office: mail.Office, sid: str) -> Dict[str, Any]:
    return _read_yaml(control_path(office, sid), _MAX_CONTROL_BYTES)


def _write_control(office: mail.Office, sid: str, data: Dict[str, Any]) -> None:
    path = control_path(office, sid)
    _write_yaml(path, data)


def _append_event(
    office: mail.Office, parent_sid: str, event: Dict[str, Any],
    *, dedupe_event_fields: Optional[Sequence[str]] = None,
) -> bool:
    """Append one supervisor event, optionally suppressing a retained duplicate."""
    directory = _supervision_dir(office, parent_sid)
    path = directory / "latest.yaml"
    lock_path = directory / ".events.lock"
    with process_lock(lock_path, timeout=1.0) as held:
        if not held:
            return False
        current = _read_yaml(path, _MAX_CONTROL_BYTES)
        events = current.get("events") if isinstance(current.get("events"), list) else []
        if dedupe_event_fields and any(
            isinstance(existing, dict)
            and all(existing.get(key) == event.get(key) for key in dedupe_event_fields)
            for existing in events
        ):
            return False
        events.append(event)
        current = {
            "version": 1,
            "parent": parent_sid,
            "updated_at": time.time(),
            "events": events[-TEAM_SUPERVISOR_EVENT_LIMIT:],
            "latest": event,
        }
        _write_yaml(path, current)
        return True










def _file_age(path: Path, now: float) -> Optional[float]:
    try:
        if is_link_or_reparse_point(path) or not path.is_file():
            return None
        return max(0.0, now - path.stat().st_mtime)
    except OSError:
        return None


def inspect_assignment(office: mail.Office, parent_sid: str, task_id: str,
                       item: Dict[str, Any], plan: Dict[str, Any], now: Optional[float] = None) -> Dict[str, Any]:
    now = time.time() if now is None else now
    worker_sid = str(item.get("worker") or "")
    card = office.card(worker_sid) if worker_sid else {}
    session_dir = office._session_dir(worker_sid) if worker_sid else None
    gate_path = session_dir / "gate.yaml" if session_dir else None
    gate = _read_yaml(gate_path, _MAX_CONTROL_BYTES) if gate_path else {}
    run_state_path = session_dir / "jinx_run_state.yaml" if session_dir else None
    run_state = _read_yaml(run_state_path, _MAX_STATE_BYTES) if run_state_path else {}
    rounds = run_state.get("rounds") if isinstance(run_state.get("rounds"), dict) else {}
    hb = card.get("hb") if isinstance(card.get("hb"), (int, float)) else 0.0
    hb_age = max(0.0, now - float(hb)) if hb else None
    request_age = _file_age(session_dir / "jinx_request.yaml", now) if session_dir else None
    response_age = _file_age(session_dir / "jinx_response.yaml", now) if session_dir else None
    signals: List[str] = []
    if card.get("state") in ("fenced", "revoked"):
        signals.append("session_fenced")
    repeat_max = 0
    calls = rounds.get("calls") if isinstance(rounds, dict) else None
    if isinstance(calls, dict):
        for value in calls.values():
            if isinstance(value, (list, tuple)) and len(value) >= 2:
                try:
                    repeat_max = max(repeat_max, int(value[1]))
                except (TypeError, ValueError, OverflowError):
                    pass
    if repeat_max >= TEAM_SUPERVISOR_REPEAT_LIMIT:
        signals.append("repeated_tool_outcome")
    for key in ("same_state_streak", "dead_streak", "no_state_streak"):
        try:
            if int(rounds.get(key, 0) or 0) >= TEAM_SUPERVISOR_LOOP_STREAK:
                signals.append(key)
        except (TypeError, ValueError, OverflowError):
            continue
    if hb_age is not None and hb_age >= TEAM_SUPERVISOR_STALE_S:
        signals.append("stale_heartbeat")
    if request_age is not None and request_age >= TEAM_SUPERVISOR_STALE_S * 2 and (
        response_age is None or response_age > request_age
    ):
        signals.append("stale_request_without_response")
    if gate_path is not None and gate_path.exists() and not gate:
        signals.append("gate_unreadable")
    elif gate.get("state") == "active":
        gate_updated = gate.get("updated_at")
        if not isinstance(gate_updated, (int, float)) or now - float(gate_updated) >= TEAM_SUPERVISOR_STALE_S * 2:
            signals.append("stale_gate")
        if gate.get("session") != worker_sid or gate.get("pid") is None or not gate.get("process_birth"):
            signals.append("gate_identity_mismatch")
    bad_dir = session_dir / "inbox" / "bad" if session_dir else None
    bad_count = 0
    if bad_dir and _safe_path(bad_dir, directory=True):
        try:
            bad_count = sum(1 for entry in bad_dir.iterdir() if entry.is_file() and not is_link_or_reparse_point(entry))
        except OSError:
            pass
    if bad_count:
        signals.append("mailbox_rejections")
    if session_dir is not None:
        runstate_path = session_dir / "jinx_run_state.yaml"
        if runstate_path.exists() and not run_state:
            signals.append("run_state_unreadable")
    pid = gate.get("pid") or card.get("runner_pid")
    birth = gate.get("process_birth") or card.get("runner_birth")
    process_state = _process_state(pid, birth)
    return {
        "task_id": task_id, "worker": worker_sid, "generation": item.get("generation"),
        "status": item.get("status"), "profile": card.get("split_profile", ""),
        "observer_kind": card.get("split_assignment", {}).get("observer_kind", "")
            if isinstance(card.get("split_assignment"), dict) else "",
        "heartbeat_age_s": round(hb_age, 1) if hb_age is not None else None,
        "request_age_s": round(request_age, 1) if request_age is not None else None,
        "response_age_s": round(response_age, 1) if response_age is not None else None,
        "runner_pid": pid, "runner_process_state": process_state,
        "repeat_max": repeat_max, "mailbox_rejection_count": bad_count,
        "signals": sorted(set(signals)),
        "workspace_mode": plan.get("workspace_mode", "shared"),
        "workspace_root": item.get("workspace_root") or "",
    }


def inspect_room(office: mail.Office, parent_sid: str) -> Dict[str, Any]:
    parent_sid = _sid(parent_sid)
    state = split.read_plan(office, parent_sid)
    plan = state.get("plan") if isinstance(state.get("plan"), dict) else {}
    tasks = state.get("tasks") if isinstance(state.get("tasks"), dict) else {}
    task_rows = []
    now = time.time()
    plan_tasks = plan.get("tasks") if isinstance(plan.get("tasks"), list) else []
    for task in plan_tasks:
        if not isinstance(task, dict):
            continue
        item = tasks.get(task.get("id"))
        if isinstance(item, dict) and item.get("status") == "running":
            task_rows.append(inspect_assignment(office, parent_sid, str(task.get("id")), item, plan, now))
    coordinator_report = inspect_assignment(
        office, parent_sid, "coordinator",
        {"worker": parent_sid, "generation": 0, "status": "coordinator"},
        plan, now,
    )
    supervision_log = _read_yaml(
        _supervision_dir(office, parent_sid) / "latest.yaml", _MAX_CONTROL_BYTES,
    )
    events = supervision_log.get("events") if isinstance(supervision_log.get("events"), list) else []
    coordinator_actions = [
        event for event in events
        if isinstance(event, dict) and event.get("kind") == "coordinator_action_required"
    ][-8:]
    return {
        "version": 1, "parent": parent_sid, "queue_status": state.get("status"),
        "workspace_mode": plan.get("workspace_mode"), "task_count": len(plan_tasks),
        "running_count": len(task_rows), "worker_count": len({row["worker"] for row in task_rows}),
        "coordinator": coordinator_report, "workers": task_rows,
        "coordinator_actions": coordinator_actions,
    }


def _authorized_actor(office: mail.Office, parent_sid: str, actor_sid: Optional[str]) -> bool:
    """Authorize supervision only from the real root-coordinator process context.

    ``--session`` is caller-supplied CLI input, not proof of process identity. In
    particular, a leaf worker must not be able to pass the root session ID and
    impersonate the coordinator. The trusted host adapter injects a process-local
    role; the ambient session, when present, must also agree with the requested root.
    """
    if not actor_sid or actor_sid != parent_sid:
        return False
    raw = os.environ.get("JINX_HOST_METADATA_JSON")
    if not raw or len(raw.encode("utf-8")) > 32_768:
        return False
    try:
        metadata = json.loads(raw)
    except (TypeError, ValueError):
        return False
    host_team = metadata.get("host_team") if isinstance(metadata, dict) else None
    if not isinstance(host_team, dict) or host_team.get("context_role") != "root_coordinator":
        return False
    ambient_sid = (os.environ.get("JINX_SESSION") or "").strip()
    if ambient_sid and ambient_sid != parent_sid:
        return False
    card = office.card(parent_sid)
    if not isinstance(card, dict) or card.get("state") in ("done", "fenced", "revoked"):
        return False
    room = str(card.get("room") or parent_sid)
    return (not card.get("parent")
            and not card.get("split_task")
            and not card.get("split_team")
            and room == parent_sid)


def _verified_runner(office: mail.Office, worker_sid: str, card: Dict[str, Any]) -> Tuple[Optional[int], Optional[str], str]:
    session_dir = office._session_dir(worker_sid)
    if session_dir is None:
        return None, None, "unknown"
    gate_path = session_dir / "gate.yaml"
    token_path = session_dir / "jinx_gate.token"
    gate = _read_yaml(gate_path, _MAX_CONTROL_BYTES)
    if not gate or not _safe_path(token_path):
        return None, None, "unknown"
    try:
        expected_token = read_bytes(token_path, 4096).decode("utf-8").strip()
    except (OSError, UnicodeError, ValueError):
        return None, None, "unknown"
    pid = gate.get("pid")
    birth = gate.get("process_birth")
    if (gate.get("session") != worker_sid or gate.get("token") != expected_token
            or not expected_token or expected_token != card.get("runner_gate_token")
            or pid != card.get("runner_pid") or birth != card.get("runner_birth") or birth is None):
        return None, None, "unknown"
    return pid, birth, _process_state(pid, birth)


def _stop_exact_runner(office: mail.Office, worker_sid: str, card: Dict[str, Any]) -> bool:
    pid, birth, state = _verified_runner(office, worker_sid, card)
    if state in ("gone", "reused"):
        return True
    if state != "same" or pid is None or pid == os.getpid() or pid <= 1:
        return False
    try:
        if os.name == "posix":
            pidfd = None
            pidfd_signal = getattr(signal, "pidfd_send_signal", None)
            if hasattr(os, "pidfd_open") and callable(pidfd_signal):
                try:
                    pidfd = os.pidfd_open(pid, 0)
                except OSError:
                    pidfd = None
            try:
                if pidfd is not None:
                    if _process_state(pid, birth) != "same":
                        return True
                    pidfd_signal(pidfd, signal.SIGTERM)
                else:
                    # Older POSIX hosts lack pidfd signalling. Revalidate identity
                    # immediately before the legacy kill(2) fallback.
                    if _process_state(pid, birth) != "same":
                        return True
                    os.kill(pid, signal.SIGTERM)
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    if _process_state(pid, birth) != "same":
                        return True
                    time.sleep(0.05)
                if _process_state(pid, birth) == "same":
                    if pidfd is not None:
                        pidfd_signal(pidfd, signal.SIGKILL)
                    else:
                        if _process_state(pid, birth) == "same":
                            os.kill(pid, signal.SIGKILL)
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    if _process_state(pid, birth) in ("gone", "reused"):
                        return True
                    time.sleep(0.05)
            finally:
                if pidfd is not None:
                    os.close(pidfd)
        elif os.name == "nt":
            from ctypes import wintypes
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
            kernel32.TerminateProcess.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            handle = kernel32.OpenProcess(0x0001 | 0x1000, False, pid)  # TERMINATE | QUERY_LIMITED_INFORMATION
            if not handle:
                return False
            try:
                if _process_state(pid, birth) != "same":
                    return True
                if not kernel32.TerminateProcess(handle, 76):
                    return False
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    if _process_state(pid, birth) in ("gone", "reused"):
                        return True
                    time.sleep(0.05)
            finally:
                kernel32.CloseHandle(handle)
        else:
            return False
    except (OSError, ProcessLookupError, PermissionError):
        return _process_state(pid, birth) in ("gone", "reused")
    return _process_state(pid, birth) in ("gone", "reused")


def _worktree_is_isolated(office: mail.Office, state: Dict[str, Any], item: Dict[str, Any]) -> bool:
    if (state.get("plan", {}).get("workspace_mode") != "worktree"):
        return False
    root = state.get("root_workspace")
    workspace = item.get("workspace_root")
    if not isinstance(root, str) or not isinstance(workspace, str) or not workspace:
        return False
    try:
        raw_base = Path(root) / ".agent" / "worktrees"
        raw_workspace = Path(workspace)
        if is_link_or_reparse_point(raw_base) or is_link_or_reparse_point(raw_workspace):
            return False
        expected_base = raw_base.resolve(strict=False)
        resolved = raw_workspace.resolve(strict=True)
        resolved.relative_to(expected_base)
        return resolved != expected_base and resolved.is_dir()
    except (OSError, ValueError, RuntimeError):
        return False


def recover_assignment(office: mail.Office, parent_sid: str, worker_sid: str,
                       reason: str, *, task_id: Optional[str] = None, expected_generation: Optional[int] = None,
                       force: bool = False, signals: Optional[List[str]] = None) -> Dict[str, Any]:
    parent_sid = _sid(parent_sid)
    worker_sid = _sid(worker_sid)
    try:
        state = split.read_plan(office, parent_sid)
    except (OSError, ValueError, mail.MailError, split.SplitError):
        restored = restore_last_good_queue(office, parent_sid)
        if restored.get("status") != "restored":
            return {"status": "queue_unrecoverable", "worker": worker_sid, "snapshot": restored.get("status")}
        state = split.read_plan(office, parent_sid)
    tasks = state.get("tasks") if isinstance(state.get("tasks"), dict) else {}
    target_id = task_id
    item: Optional[Dict[str, Any]] = None
    if target_id:
        candidate = tasks.get(target_id)
        if isinstance(candidate, dict) and candidate.get("worker") == worker_sid:
            item = candidate
    else:
        for key, candidate in tasks.items():
            if isinstance(candidate, dict) and candidate.get("status") == "running" and candidate.get("worker") == worker_sid:
                target_id, item = str(key), candidate
                break
    if not target_id or not isinstance(item, dict) or item.get("status") != "running":
        return {"status": "not_running", "worker": worker_sid}
    generation = item.get("generation")
    if expected_generation is not None and generation != expected_generation:
        return {"status": "stale_generation", "worker": worker_sid, "task_id": target_id}
    card = office.card(worker_sid)
    if card.get("split_team") != parent_sid or card.get("split_task") != target_id or card.get("split_generation") != generation:
        return {"status": "assignment_identity_mismatch", "worker": worker_sid, "task_id": target_id}
    current = _session_control(office, worker_sid)
    if current.get("action") != "fence" or current.get("generation") != generation:
        _write_control(office, worker_sid, {
            "version": 1, "action": "fence", "parent": parent_sid, "task_id": target_id,
            "generation": generation, "reason": reason[:1200], "issued_at": time.time(),
            "notice_id": f"fence-{target_id}-{generation}-{int(time.time())}",
        })
    try:
        office.session(worker_sid).beat(state="fenced", supervisor_fenced=True,
                                        supervisor_reason=reason[:1200], supervisor_fenced_at=time.time())
    except (OSError, mail.MailError):
        pass
    process_stopped = _stop_exact_runner(office, worker_sid, card)
    isolated = _worktree_is_isolated(office, state, item)
    coordinator = office.session(parent_sid)
    result = split.requeue_fenced_task(
        office, parent_sid, coordinator, target_id, worker_sid, int(generation), reason,
        isolated_workspace=isolated, process_stopped=process_stopped,
        signal_codes=signals,
    )
    _append_event(office, parent_sid, {
        "at": time.time(), "kind": "worker_recovery", "worker": worker_sid,
        "task_id": target_id, "generation": generation, "result": result,
        "process_stopped": process_stopped, "isolated_workspace": isolated,
        "reason": reason[:600],
    })
    return {"status": result, "worker": worker_sid, "task_id": target_id,
            "generation": generation, "process_stopped": process_stopped,
            "isolated_workspace": isolated}


def promote_observer_to_recovery(
    office: mail.Office, parent_sid: str, actor_sid: str, observer_kind: str, reason: str,
    *, allow_missing_coverage: bool = False,
) -> Dict[str, Any]:
    """Promote an observer through a root-authorized, bounded recovery wave.

    The replacement observer is appended first so coverage is never dropped. The
    former observer may leave its read-only assignment only after replacement
    coverage is actually running (enforced by split.complete_task). The wave adds
    task records but never increases root-selected concurrency or host capacity.
    """
    parent_sid = _sid(parent_sid)
    actor_sid = _sid(actor_sid)
    if not _authorized_actor(office, parent_sid, actor_sid):
        return {"status": "denied"}
    if observer_kind not in split._OBSERVER_KINDS:
        return {"status": "invalid_observer_kind"}
    if not isinstance(reason, str) or not reason.strip():
        return {"status": "repair_reason_required"}
    reason = reason.strip()[:2400]
    try:
        state = split.read_plan(office, parent_sid)
    except (OSError, ValueError, mail.MailError, split.SplitError):
        restored = restore_last_good_queue(office, parent_sid)
        if restored.get("status") != "restored":
            return {"status": "queue_unrecoverable", "snapshot": restored.get("status")}
        state = split.read_plan(office, parent_sid)
    plan = state.get("plan") if isinstance(state.get("plan"), dict) else {}
    task_states = state.get("tasks") if isinstance(state.get("tasks"), dict) else {}
    contract = state.get("parent_preflight_contract") if isinstance(state.get("parent_preflight_contract"), dict) else {}
    preflight = contract.get("preflight") if isinstance(contract.get("preflight"), dict) else {}
    if preflight.get("schema_version") != 3 or preflight.get("stage") != "ready":
        return {"status": "root_contract_not_ready"}

    # Avoid duplicating a recovery wave when the CLI repeats the same command.
    reason_digest = hashlib.sha256(reason.encode("utf-8")).hexdigest()[:16]
    marker = f"SUPERVISOR_REPAIR:{reason_digest}"
    for spec in plan.get("tasks", []):
        if (isinstance(spec, dict) and spec.get("profile") == "recovery"
                and marker in str(spec.get("context") or "")):
            return {"status": "already_requested", "repair_task": spec.get("id")}

    current_observers = [
        (spec, task_states.get(spec.get("id"), {}))
        for spec in plan.get("tasks", []) if isinstance(spec, dict)
        and spec.get("profile") == "observer" and spec.get("observer_kind") == observer_kind
    ]
    if not current_observers and not allow_missing_coverage:
        return {"status": "observer_kind_not_found"}
    covered = any(
        isinstance(item, dict) and item.get("status") == "running"
        and isinstance(item.get("worker"), str) and item.get("worker")
        and office.alive(item.get("worker"), office.card(item.get("worker")))
        for _, item in current_observers
    )
    if not covered and not allow_missing_coverage:
        return {"status": "observer_coverage_missing", "observer_kind": observer_kind}

    active_assignments = sum(
        1 for item in task_states.values()
        if isinstance(item, dict) and item.get("status") in ("running", "submitted")
    )
    # Recovery work is appended to the root-owned DAG, but this subsystem never
    # enlarges the coordinator's chosen workforce or the host's native capacity.
    # The normal dispatcher starts the replacement observer and then the repair
    # task as slots become available; the verifier follows the repair dependency.

    stamp = time.time_ns()
    observer_id = f"obs_{observer_kind}_{stamp}"
    repair_id = f"jrepair_{stamp}"
    verify_id = f"jverify_{stamp}"
    task_text = prompts.SUPERVISOR_RECOVERY_TASKS
    common_context = task_text["evidence_context"].format(marker=marker, reason=reason)
    additions = [
        {
            "id": observer_id,
            "description": task_text["observer_description"].format(observer_kind=observer_kind),
            "acceptance": [
                task_text["observer_acceptance"][key].format(observer_kind=observer_kind)
                for key in sorted(task_text["observer_acceptance"])
            ],
            "depends_on": [], "reads": [], "writes": [], "artifacts": [],
            "profile": "observer", "observer_kind": observer_kind,
            "context": task_text["observer_context"].format(context=common_context),
        },
        {
            "id": repair_id,
            "description": task_text["repair_description"],
            "acceptance": [task_text["repair_acceptance"][key] for key in sorted(task_text["repair_acceptance"])],
            "depends_on": [], "reads": [".agent/src/jinx/"], "writes": [".agent/src/jinx/"],
            "artifacts": [".agent/src/jinx/"], "profile": "recovery",
            "context": task_text["repair_context"].format(context=common_context),
        },
        {
            "id": verify_id,
            "description": task_text["verification_description"],
            "acceptance": [task_text["verification_acceptance"][key] for key in sorted(task_text["verification_acceptance"])],
            "depends_on": [repair_id], "reads": [".agent/src/jinx/"], "writes": [],
            "artifacts": [], "profile": "verification",
            "context": task_text["verification_context"].format(repair_task=repair_id),
        },
    ]
    raw_plan = dict(plan)
    raw_plan["tasks"] = []
    for spec in plan.get("tasks", []):
        clean = dict(spec)
        clean.pop("_write_scope_declared", None)
        raw_plan["tasks"].append(clean)
    raw_plan["tasks"].extend(additions)
    try:
        coordinator = office.session(parent_sid)
        extended = split.create_plan(
            office, coordinator, raw_plan,
            parent_preflight=contract.get("preflight"),
            parent_evidence_ledger=contract.get("evidence"),
            parent_host_capabilities=contract.get("host_capabilities"),
        )
    except (OSError, ValueError, TypeError, mail.MailError, split.SplitError) as exc:
        return {"status": "plan_extension_failed", "error": str(exc)[:800]}
    ensure_watchdog_daemon(office, parent_sid, known_active=True)
    result = {
        "status": "recovery_wave_appended", "observer_task": observer_id,
        "repair_task": repair_id, "verification_task": verify_id,
        "max_concurrency": extended.get("plan", {}).get("max_concurrency"),
        "active_assignments_at_promotion": active_assignments,
        "workforce_expanded": False,
        "reason_digest": reason_digest,
    }
    _append_event(office, parent_sid, {"at": time.time(), "kind": "observer_promoted_to_recovery", "actor": actor_sid, **result})
    return result

def _automatic_repair_wave(
    office: mail.Office, parent_sid: str, task_id: str, recovery_count: int, signals: List[str],
) -> Optional[Dict[str, Any]]:
    """Escalate recurring failures into a diagnostic JINX repair wave after independent retries."""
    from .config import TEAM_SUPERVISOR_REPAIR_AFTER
    if recovery_count < TEAM_SUPERVISOR_REPAIR_AFTER or not signals:
        return None
    try:
        state = split.read_plan(office, parent_sid)
    except (OSError, ValueError, TypeError, mail.MailError, split.SplitError):
        return None
    plan = state.get("plan") if isinstance(state.get("plan"), dict) else {}
    task_states = state.get("tasks") if isinstance(state.get("tasks"), dict) else {}
    current = task_states.get(task_id)
    if not isinstance(current, dict) or current.get("status") != "pending":
        return None
    # Map signal families to the observer best positioned to diagnose the repeated fault.
    preferred = (
        "communication" if any(code in signals for code in ("mailbox_rejections", "stale_request_without_response"))
        else "loop" if any(code in signals for code in ("repeated_tool_outcome", "same_state_streak", "dead_streak", "no_state_streak"))
        else "liveness"
    )
    observer_specs = [
        spec for spec in (plan.get("tasks") or [])
        if isinstance(spec, dict) and spec.get("profile") == "observer"
    ]
    existing_kinds = {spec.get("observer_kind") for spec in observer_specs}
    if preferred not in existing_kinds:
        preferred = next(iter(sorted(existing_kinds)), "liveness")
    reason = prompts.SUPERVISOR_AUTO_REPAIR_REASON.format(
        task_id=task_id, signals=", ".join(sorted(set(signals))),
    )
    result = promote_observer_to_recovery(
        office, parent_sid, parent_sid, preferred, reason, allow_missing_coverage=True,
    )
    _append_event(office, parent_sid, {
        "at": time.time(), "kind": "automatic_runtime_repair_escalation",
        "task_id": task_id, "recovery_count": recovery_count,
        "signals": sorted(set(signals)), "observer_kind": preferred,
        "result": result,
    })
    return result

def _record_root_repair_recommendation(
    office: mail.Office, parent_sid: str, task_id: str, recovery_count: int, signals: List[str],
) -> Optional[Dict[str, Any]]:
    """Persist evidence for root review after repeated recoveries; never create work.

    Staffing and DAG changes remain exclusively owned by the root coordinator. This
    helper only writes a bounded, durable recommendation into the supervisor event
    stream so the coordinator can make an evidence-backed decision.
    """
    if (isinstance(recovery_count, bool) or not isinstance(recovery_count, int)
            or recovery_count < TEAM_SUPERVISOR_REPAIR_AFTER):
        return None
    normalized_signals = sorted({
        value for value in signals
        if isinstance(value, str) and value and len(value) <= 64
    })[:16]
    if not normalized_signals:
        return None

    try:
        state = split.read_plan(office, parent_sid)
    except (OSError, ValueError, TypeError, mail.MailError, split.SplitError):
        return {
            "status": "record_failed", "task_id": task_id,
            "reason": "queue_unavailable",
        }
    tasks = state.get("tasks") if isinstance(state.get("tasks"), dict) else {}
    item = tasks.get(task_id)
    if not isinstance(item, dict) or item.get("recovery_count") != recovery_count:
        return None
    generation = item.get("generation")
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
        return None

    history = item.get("recovery_history") if isinstance(item.get("recovery_history"), list) else []
    evidence = []
    for entry in history[-3:]:
        if not isinstance(entry, dict):
            continue
        evidence.append({
            "at": entry.get("at"),
            "worker": str(entry.get("worker") or "")[:128],
            "generation": entry.get("generation"),
            "reason": str(entry.get("reason") or "")[:400],
            "process_stopped": bool(entry.get("process_stopped")),
            "isolated_workspace": bool(entry.get("isolated_workspace")),
        })

    event_id = hashlib.sha256(
        f"{parent_sid}\0{task_id}\0{generation}\0{recovery_count}".encode("utf-8")
    ).hexdigest()[:24]
    event = {
        "at": time.time(),
        "kind": "coordinator_action_required",
        "event_id": event_id,
        "coordinator": parent_sid,
        "task_id": task_id,
        "generation": generation,
        "recovery_count": recovery_count,
        "required_after": TEAM_SUPERVISOR_REPAIR_AFTER,
        "signals": normalized_signals,
        "recovery_evidence": evidence,
        "action": "root_review_required",
        "summary": (
            "Repeated independent worker recoveries require root review. Inspect the evidence; "
            "the supervisor has not changed the DAG or staffing."
        ),
    }
    appended = _append_event(office, parent_sid, event, dedupe_event_fields=("event_id",))
    if appended:
        return {
            "status": "recorded", "event_id": event_id,
            "task_id": task_id, "generation": generation,
            "recovery_count": recovery_count,
        }

    stored = _read_yaml(_supervision_dir(office, parent_sid) / "latest.yaml", _MAX_CONTROL_BYTES)
    events = stored.get("events") if isinstance(stored.get("events"), list) else []
    if any(isinstance(existing, dict) and existing.get("event_id") == event_id for existing in events):
        return {
            "status": "already_recorded", "event_id": event_id,
            "task_id": task_id, "generation": generation,
            "recovery_count": recovery_count,
        }
    return {
        "status": "record_failed", "task_id": task_id,
        "reason": "supervisor_event_store_unavailable",
    }


def watchdog_tick(office: mail.Office, parent_sid: str, actor_sid: str) -> List[Dict[str, Any]]:
    parent_sid = _sid(parent_sid)
    actor_sid = _sid(actor_sid)
    if not _authorized_actor(office, parent_sid, actor_sid):
        return []
    directory = _supervision_dir(office, parent_sid)
    actions: List[Dict[str, Any]] = []
    with process_lock(directory / ".watchdog.lock", timeout=0.0) as held:
        if not held:
            return []
        try:
            state = split.read_plan(office, parent_sid)
        except (OSError, ValueError, mail.MailError, split.SplitError):
            restored = restore_last_good_queue(office, parent_sid)
            if restored.get("status") != "restored":
                _append_event(office, parent_sid, {"at": time.time(), "kind": "queue_restore_failed", "result": restored.get("status")})
                return []
            _append_event(office, parent_sid, {"at": time.time(), "kind": "queue_restored", "digest": restored.get("sha256")})
            try:
                state = split.read_plan(office, parent_sid)
            except (OSError, ValueError, mail.MailError, split.SplitError):
                return []
        plan = state.get("plan") if isinstance(state.get("plan"), dict) else {}
        task_specs = {str(x.get("id")): x for x in plan.get("tasks", []) if isinstance(x, dict)}
        tasks = state.get("tasks") if isinstance(state.get("tasks"), dict) else {}
        now = time.time()
        coordinator_report = inspect_assignment(
            office, parent_sid, "coordinator",
            {"worker": parent_sid, "generation": 0, "status": "coordinator"}, plan, now,
        )
        coordinator_signals = coordinator_report.get("signals") or []
        coordinator_hard = any(signal_name in coordinator_signals for signal_name in (
            "repeated_tool_outcome", "same_state_streak", "dead_streak", "no_state_streak",
            "run_state_unreadable", "gate_unreadable", "gate_identity_mismatch",
        )) or ("stale_request_without_response" in coordinator_signals)
        if coordinator_hard:
            latest_file = _supervision_dir(office, parent_sid) / "latest.yaml"
            latest_event = _read_yaml(latest_file, _MAX_CONTROL_BYTES).get("latest", {})
            signature = ":".join(sorted(coordinator_signals))
            if not (isinstance(latest_event, dict)
                    and latest_event.get("kind") == "coordinator_anomaly"
                    and latest_event.get("signature") == signature):
                event = {
                    "at": now, "kind": "coordinator_anomaly", "coordinator": parent_sid,
                    "signature": signature, "signals": coordinator_signals,
                    "action": "host_resume_or_coordinator_takeover_required",
                }
                _append_event(office, parent_sid, event)
                actions.append({"status": "coordinator_anomaly", "signals": coordinator_signals,
                                "action": event["action"]})
        for task_id, item in list(tasks.items()):
            if not isinstance(item, dict) or item.get("status") != "running":
                continue
            worker_sid = str(item.get("worker") or "")
            if not worker_sid or worker_sid == actor_sid:
                continue
            report = inspect_assignment(office, parent_sid, str(task_id), item, plan, now)
            signals = report.get("signals") or []
            # Heartbeat staleness alone is weak, combine it with missing IPC response
            # or an expired gate. Repeated loop signals are independently actionable.
            immediate_signals = {"session_fenced", "run_state_unreadable", "gate_unreadable", "gate_identity_mismatch"}
            loop_signals = {"repeated_tool_outcome", "same_state_streak", "dead_streak", "no_state_streak"}
            mailbox_threshold = TEAM_SUPERVISOR_LOOP_STREAK
            severe = (
                bool(immediate_signals.intersection(signals))
                or bool(loop_signals.intersection(signals))
                or ("mailbox_rejections" in signals
                    and int(report.get("mailbox_rejection_count") or 0) >= mailbox_threshold)
                or ("stale_request_without_response" in signals)
                or ("stale_heartbeat" in signals and "stale_gate" in signals)
            )
            control = _session_control(office, worker_sid)
            signature = ":".join(sorted(signals))
            if control.get("action") == "fence" and control.get("generation") == item.get("generation"):
                result = recover_assignment(office, parent_sid, worker_sid,
                    str(control.get("reason") or prompts.SUPERVISOR_RECOVERY_REASON),
                    task_id=str(task_id), expected_generation=int(item.get("generation") or 0),
                    signals=signals)
                actions.append(result)
                if result.get("status") == "requeued":
                    queue_after = split.read_plan(office, parent_sid)
                    recovered_item = (queue_after.get("tasks") or {}).get(str(task_id), {})
                    recovery_count = int(recovered_item.get("recovery_count") or 0)
                    recovery_signals = list(recovered_item.get("supervisor_signals") or [])
                    wave = _automatic_repair_wave(
                        office, parent_sid, str(task_id), recovery_count, recovery_signals,
                    )
                    if wave:
                        actions.append({
                            "status": "automatic_recovery_wave",
                            "task_id": str(task_id), "result": wave,
                        })
                        if wave.get("status") not in ("recovery_wave_appended", "already_requested"):
                            escalation = _record_root_repair_recommendation(
                                office, parent_sid, str(task_id), recovery_count, recovery_signals,
                            )
                            if escalation:
                                actions.append({
                                    "status": "root_review_recommended",
                                    "task_id": str(task_id), "result": escalation,
                                })
                continue
            if not severe:
                if control.get("action") == "nudge" and control.get("generation") == item.get("generation"):
                    _write_control(office, worker_sid, {"version": 1, "action": "none", "updated_at": now})
                continue
            issued = control.get("issued_at") if control.get("action") == "nudge" else None
            same_nudge = control.get("action") == "nudge" and control.get("signature") == signature and isinstance(issued, (int, float))
            if same_nudge and now - float(issued) >= TEAM_SUPERVISOR_GRACE_S:
                reason = prompts.SUPERVISOR_RECOVERY_REASON + ": " + ", ".join(signals)
                result = recover_assignment(office, parent_sid, worker_sid, reason,
                    task_id=str(task_id), expected_generation=int(item.get("generation") or 0),
                    signals=signals)
                actions.append(result)
                if result.get("status") == "requeued":
                    queue_after = split.read_plan(office, parent_sid)
                    recovered_item = (queue_after.get("tasks") or {}).get(str(task_id), {})
                    recovery_count = int(recovered_item.get("recovery_count") or 0)
                    recovery_signals = list(recovered_item.get("supervisor_signals") or [])
                    wave = _automatic_repair_wave(
                        office, parent_sid, str(task_id), recovery_count, recovery_signals,
                    )
                    if wave:
                        actions.append({
                            "status": "automatic_recovery_wave",
                            "task_id": str(task_id), "result": wave,
                        })
                        if wave.get("status") not in ("recovery_wave_appended", "already_requested"):
                            escalation = _record_root_repair_recommendation(
                                office, parent_sid, str(task_id), recovery_count, recovery_signals,
                            )
                            if escalation:
                                actions.append({
                                    "status": "root_review_recommended",
                                    "task_id": str(task_id), "result": escalation,
                                })
            elif not same_nudge:
                _write_control(office, worker_sid, {
                    "version": 1, "action": "nudge", "parent": parent_sid,
                    "task_id": str(task_id), "generation": item.get("generation"),
                    "reason": prompts.SUPERVISOR_NUDGE_REASON, "signature": signature,
                    "issued_at": now, "notice_id": f"nudge-{task_id}-{item.get('generation')}-{int(now)}",
                })
                actions.append({"status": "nudged", "worker": worker_sid, "task_id": str(task_id), "signals": signals})
        return actions








def guard_session(office: mail.Office, sid: str, parent_sid: str = "",
                  task_id: str = "", generation: int = 0) -> bool:
    """Return True if this session's current assignment has been revoked/fenced."""
    sid = _sid(sid)
    control = _session_control(office, sid)
    fenced = control.get("action") == "fence"
    card = office.card(sid)
    fenced = fenced or card.get("state") in ("fenced", "revoked")
    if parent_sid and task_id:
        try:
            queue = split.read_plan(office, parent_sid)
            item = (queue.get("tasks") or {}).get(task_id, {})
            fenced = fenced or item.get("status") != "running" or item.get("worker") != sid or item.get("generation") != generation
        except (OSError, ValueError, mail.MailError, split.SplitError):
            # Fail closed on an assignment that can no longer be proven current.
            fenced = True
    if fenced:
        try:
            office.session(sid).release_all()
            office.session(sid).beat(state="fenced", supervisor_fenced=True,
                                     supervisor_reason=str(control.get("reason") or prompts.SUPERVISOR_FENCED_NOTICE)[:1200])
        except (OSError, mail.MailError):
            pass
    return fenced


def consume_notice(office: mail.Office, sid: str) -> str:
    path = control_path(office, sid)
    data = _read_yaml(path, _MAX_CONTROL_BYTES)
    if data.get("action") != "nudge":
        return ""
    notice_id = data.get("notice_id")
    if not isinstance(notice_id, str) or data.get("acknowledged") == notice_id:
        return ""
    data["acknowledged"] = notice_id
    data["acknowledged_at"] = time.time()
    _write_yaml(path, data)
    return prompts.SUPERVISOR_MODEL_NUDGE.format(reason=data.get("reason", ""), task_id=data.get("task_id", ""))


def _print_command_result(result: Any) -> None:
    """Print machine-readable supervisor results using JINX block-style YAML."""
    print(yaml.safe_dump(result, allow_unicode=True, sort_keys=False, default_flow_style=False), end="")


def command_main(office: mail.Office, parent_sid: str, worker_sid: Optional[str], action: str,
                 actor_sid: Optional[str] = None, reason: str = "",
                 observer_kind: Optional[str] = None) -> int:
    parent_sid = _sid(parent_sid)
    # The detached watchdog handles automated recovery. Interactive supervisor
    # commands are coordinator controls; workers cannot inspect/manage the team
    # or submit a forged parent identity through an omitted --session argument.
    if not actor_sid or actor_sid != parent_sid or not _authorized_actor(office, parent_sid, actor_sid):
        _print_command_result({"status": "denied", "reason": prompts.SUPERVISOR_COMMAND_DENIED})
        return 2
    try:
        if action == "inspect":
            result = inspect_room(office, parent_sid)
        elif action == "recover" and worker_sid:
            result = recover_assignment(office, parent_sid, worker_sid, prompts.SUPERVISOR_MANUAL_RECOVERY_REASON, force=True)
        elif action == "promote-observer" and observer_kind:
            result = promote_observer_to_recovery(
                office, parent_sid, actor_sid, observer_kind, reason,
            )
        else:
            _print_command_result({"status": "invalid_request"})
            return 2
    except (OSError, ValueError, TypeError, mail.MailError, split.SplitError, SupervisorError) as exc:
        _print_command_result({"status": "error", "error": str(exc)})
        return 1
    _print_command_result(result)
    return 0


# Detached watchdog lifecycle is separated from supervision policy.
