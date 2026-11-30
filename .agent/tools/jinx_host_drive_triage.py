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


def load_yaml(path: Path):
    text = path.read_text(encoding="utf-8", errors="replace")
    if yaml is None:
        return {}
    data = yaml.safe_load(text)
    return data if isinstance(data, dict) else {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-dir", default=".agent")
    ap.add_argument("--threshold", type=int, default=60, help="seconds before pending req is reported")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--resume-cmds", action="store_true", help="print only resume commands for needs_host_drive sessions")
    args = ap.parse_args()

    agent = Path(args.agent_dir)
    sessions_dir = agent / "ipc" / "sessions"
    now = time.time()
    rows = []
    for sid_dir in sorted(p for p in sessions_dir.iterdir() if p.is_dir()):
        sid = sid_dir.name
        card = load_yaml(sid_dir / "card.yaml")
        run = (sid_dir / "jinx_run_state.yaml").exists()
        req_p = sid_dir / "jinx_request.yaml"
        resp_p = sid_dir / "jinx_response.yaml"
        req = req_p.exists()
        resp = resp_p.exists()
        age = int(now - float(card.get("hb", 0) or 0))
        state = card.get("state")
        active = run or state != "done"
        kind = None
        if req:
            kind = load_yaml(req_p).get("type")
        needs = bool(active and run and req and not resp and age >= args.threshold)
        if not active and not req:
            continue
        rows.append({
            "id": sid,
            "state": state,
            "round": card.get("round"),
            "hb_age_s": age,
            "run_state": run,
            "request": req,
            "response": resp,
            "request_type": kind,
            "needs_host_drive": needs,
            "resume": f"python .agent/jinx.py --session {sid}" if needs else None,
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
        json.dump({"summary": summary, "rows": rows}, sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
    else:
        print(f"needs_host_drive={summary['needs_host_drive']} threshold={args.threshold}s")
        for r in needs:
            print(f"{r['id']} r={r['round']} age={r['hb_age_s']}s type={r['request_type']} :: {r['task']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
