# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Cross-platform process identity and PID-reuse detection.

A PID is not a durable process identity. The supervisor records a birth token
and compares it before signalling a process, preventing a recycled PID from
being mistaken for the original worker. OS-specific probes are isolated here.
"""

from __future__ import annotations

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
