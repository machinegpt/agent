#!/usr/bin/env python3
"""Report JINX sessions that are waiting for host/editor file-IPC drive."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None


DRIVABLE_REQUEST_TYPES = {"llm_generate", "tool_calls", "team"}
CLOSED_STATES = {"done", "complete", "closed"}


def load_yaml(path: Path):
    """The mapping a YAML file holds, or {} when it is missing, unreadable or not a mapping.

    Best-effort by design: the report says who waits for host drive, so a damaged optional file (a gate
    written in rushes, a hand-edited card) must not take the whole summary down. PyYAML's ParserError is
    a YAMLError and not a ValueError, which is why the read is guarded as a whole.
    """
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    if yaml is None:
        return {}
    try:
        data = yaml.safe_load(text)
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def utf8_output() -> None:
    """Print UTF-8 whatever the console codepage is: the cards hold Cyrillic task text."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


def safe_float(value, default=0.0) -> float:
    try:
        return float(value or default)
    except (TypeError, ValueError):
        return float(default)


def pid_alive(pid: int) -> Optional[bool]:
    """Whether ``pid`` is a running process now, or None when that cannot be told here.

    The cards and the gate markers record the pid of the process that drove a session, and the whole
    point of this report is whether anybody is still driving one: a pending request whose driver is
    alive must not be handed to a second host, or two processes write one ``jinx_response.yaml``.
    ``os.kill(pid, 0)`` cannot be used on Windows - there it *terminates* the process - so Windows
    asks the kernel with ``OpenProcess``/``WaitForSingleObject`` instead.
    """
    if not pid or pid <= 0:
        return None
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes
        except Exception:  # pragma: no cover
            return None
        SYNCHRONIZE = 0x00100000
        WAIT_TIMEOUT = 0x00000102
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        kernel32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel32.OpenProcess(SYNCHRONIZE, False, int(pid))
        if not handle:
            err = ctypes.get_last_error()
            return False if err == 87 else None          # 87 = ERROR_INVALID_PARAMETER: no such process
        try:
            return kernel32.WaitForSingleObject(handle, 0) == WAIT_TIMEOUT
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return None
    return True


def active_gate_sessions(agent: Path) -> set[str]:
    """Sessions the global gate currently lists as active; best-effort only."""
    gate_path = agent / "ipc" / "jinx_gate.json"
    data = load_yaml(gate_path)
    active = data.get("active") if isinstance(data, dict) else None
    ids: set[str] = set()
    if isinstance(active, list):
        for item in active:
            if isinstance(item, dict) and item.get("session"):
                ids.add(str(item["session"]))
    if isinstance(data, dict) and data.get("session") and data.get("state") == "active":
        ids.add(str(data["session"]))
    return ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-dir", default=".agent")
    ap.add_argument("--threshold", type=int, default=0, help="seconds before pending req is reported; 0 = immediate")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--resume-cmds", action="store_true", help="print only resume commands for needs_host_drive sessions")
    args = ap.parse_args()
    utf8_output()

    agent = Path(args.agent_dir)
    sessions_dir = agent / "ipc" / "sessions"
    now = time.time()
    gate_active = active_gate_sessions(agent)
    rows = []

    session_dirs = sorted(p for p in sessions_dir.iterdir() if p.is_dir()) if sessions_dir.exists() else []

    for sid_dir in session_dirs:
        sid = sid_dir.name
        card = load_yaml(sid_dir / "card.yaml")
        run = (sid_dir / "jinx_run_state.yaml").exists()
        req_p = sid_dir / "jinx_request.yaml"
        resp_p = sid_dir / "jinx_response.yaml"
        req = req_p.exists()
        resp = resp_p.exists()
        hb = safe_float(card.get("hb", 0), 0)
        age = int(now - hb)
        state = card.get("state")
        active = bool(run and str(state or "") not in CLOSED_STATES)

        kind = None
        if req:
            kind = load_yaml(req_p).get("type")

        drivable = kind in DRIVABLE_REQUEST_TYPES if isinstance(kind, str) else False
        needs = bool(active and run and req and not resp and drivable and age >= args.threshold)

        # Who drove this session last, and is it still there? A pending request whose driver is alive is
        # being advanced by somebody: resuming it as well would put two processes on one response file.
        marker = load_yaml(sid_dir / "gate.json")
        driver_pid = 0
        for source in (marker, card):
            try:
                driver_pid = int(source.get("pid") or 0)
            except (TypeError, ValueError):
                driver_pid = 0
            if driver_pid:
                break
        driver_alive = pid_alive(driver_pid) if driver_pid else None
        safe_to_resume = bool(needs and driver_alive is not True)

        if not active and not req:
            continue

        reason = None
        if needs:
            reason = "active request has no matching response; host must write jinx_response.yaml and resume"
            if driver_alive is True:
                reason = (f"active request has no response, but its driver pid {driver_pid} is alive: it is being "
                          "advanced, and a second resume would race it for jinx_response.yaml")
        elif req and not active:
            reason = "request exists but session is not active"
        elif req and not run:
            reason = "request exists but run state is missing"
        elif req and resp:
            reason = "request already has a response"
        elif req and not drivable:
            reason = f"request type {kind!r} is not host-drivable"

        rows.append({
            "id": sid,
            "state": state,
            "round": card.get("round"),
            "waiting_for": card.get("waiting"),
            "hb_age_s": age,
            "run_state": run,
            "request": req,
            "response": resp,
            "request_type": kind,
            "drivable_request_type": drivable,
            "needs_host_drive": needs,
            "driver_pid": driver_pid,
            "driver_alive": driver_alive,
            "safe_to_resume": safe_to_resume,
            "reason": reason,
            "resume": f"python .agent/jinx.py --session {sid}" if needs else None,
            "step_lock": str(sid_dir / ".step.lock"),
            "step_lock_present": (sid_dir / ".step.lock").exists(),
            "gate_active": sid in gate_active,
            "task": str(card.get("task") or "")[:80],
        })

    needs = [r for r in rows if r["needs_host_drive"]]
    resumable = [r for r in needs if r["safe_to_resume"]]
    busy = [r for r in needs if not r["safe_to_resume"]]
    summary = {
        "total_reported": len(rows),
        "needs_host_drive": len(needs),
        "resumable": len(resumable),
        "driver_busy": [r["id"] for r in busy],
        "threshold_s": args.threshold,
        "ids": [r["id"] for r in needs],
        "resume_ids": [r["id"] for r in resumable],
    }

    if args.resume_cmds:
        for r in resumable:
            print(r["resume"])
        return 0
    if args.json:
        json.dump({"summary": summary, "rows": rows}, sys.stdout, ensure_ascii=True, indent=2)
        sys.stdout.write("\n")
    else:
        print(f"needs_host_drive={summary['needs_host_drive']} resumable={summary['resumable']} "
              f"threshold={args.threshold}s")
        for r in needs:
            flag = "" if r["safe_to_resume"] else f" [driver pid {r['driver_pid']} alive: do not double-drive]"
            print(f"{r['id']} r={r['round']} age={r['hb_age_s']}s type={r['request_type']}{flag} :: {r['task']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
