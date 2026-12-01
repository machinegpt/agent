#!/usr/bin/env python3
"""Report JINX sessions that are waiting for host/editor file-IPC drive."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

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


def safe_float(value, default=0.0) -> float:
    try:
        return float(value or default)
    except (TypeError, ValueError):
        return float(default)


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

        if not active and not req:
            continue

        reason = None
        if needs:
            reason = "active request has no matching response; host must write jinx_response.yaml and resume"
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
            "reason": reason,
            "resume": f"python .agent/jinx.py --session {sid}" if needs else None,
            "step_lock": str(sid_dir / ".step.lock"),
            "step_lock_present": (sid_dir / ".step.lock").exists(),
            "gate_active": sid in gate_active,
            "task": str(card.get("task") or "")[:80],
        })

    needs = [r for r in rows if r["needs_host_drive"]]
    summary = {
        "total_reported": len(rows),
        "needs_host_drive": len(needs),
        "threshold_s": args.threshold,
        "ids": [r["id"] for r in needs],
    }

    if args.resume_cmds:
        for r in needs:
            print(r["resume"])
        return 0
    if args.json:
        json.dump({"summary": summary, "rows": rows}, sys.stdout, ensure_ascii=True, indent=2)
        sys.stdout.write("\n")
    else:
        print(f"needs_host_drive={summary['needs_host_drive']} threshold={args.threshold}s")
        for r in needs:
            print(f"{r['id']} r={r['round']} age={r['hb_age_s']}s type={r['request_type']} :: {r['task']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
