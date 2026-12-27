# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Looking at the other sessions: what each one does, what it changed, and the briefing for a helper.

Nothing here changes anything. It reads what ``mail.py`` and ``sessions.py`` keep for every session (the
presence card, the ``.mbox`` and ``.yaml`` of every round, and the file that remembers the round still in
progress) and prints a short text. An agent asks for it with one command,

    /jinx --peek <id> [--diff] [--full]

so the tokens are spent only when it wants to know (``/jinx`` is the command of the editor, see
``mail.jinx_command``). A bare ``--peek`` shows a compact preview, ``--peek --all`` lists every session,
including working, silent and finished sessions. ``--peek --stalled`` identifies sessions waiting for a
host/editor to resume a pending request.

Output size is bounded to protect context: a peek without ``--full`` never prints more than MAX_OUT
characters, and a diff shows the newest changes first, so that what is cut is what is oldest. The roster
itself is not capped. The same data, cut down to a few lines, is what a session gets once when it joins
another one to help (``--join <id>``, see :func:`briefing`).
"""
from __future__ import annotations

import difflib
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import errors
from . import config, mail, prompts
from .team_context import session_dir, _load, read_state, swarm_context
from .pathutil import relative_posix
from .config import (
    SWARM_CONTEXT_CHARS, TEAM_STALLED_MIN_AGE_S, TEAM_MAX_OUT_CHARS as MAX_OUT,
    TEAM_MAX_FULL_CHARS as MAX_FULL, TEAM_DIFF_LINES as DIFF_LINES,
    TEAM_FILE_DIFF_LINES as FILE_DIFF_LINES, TEAM_DIFF_ROUNDS as DIFF_ROUNDS,
    TEAM_ROUNDS_SHOWN as ROUNDS_SHOWN, TEAM_LIST_SHOWN as LIST_SHOWN,
    TEAM_SYNCHRONIZE_BYTES as SYNCHRONIZE, TEAM_MAX_FILE_BYTES as MAX_FILE_BYTES,
    TEAM_MAX_PATCH_BYTES as MAX_PATCH_BYTES, TEAM_METADATA_MAX_BYTES,
    TEAM_SWARM_MEMBER_LIMIT, TEAM_SWARM_TASK_LIMIT, TEAM_SWARM_QUEUE_LIMIT,
)

DRIVABLE_REQUEST_TYPES = {"llm_generate", "tool_calls", "team"}
WAIT_TIMEOUT = 0x00000102       # Windows: object still active
ERROR_INVALID_PARAMETER = 87    # Windows: no such process

# --------------------------------------------------------------------------- reading what a session left

def read_card(d: Path) -> Dict[str, Any]:
    """The presence card (``card.yaml``) in the folder ``d`` of a session."""
    return _load(d / "card.yaml")

def _stat(diff: str) -> Dict[str, Tuple[int, int]]:
    """{path: (added, removed)} lines of a git diff."""
    out: Dict[str, List[int]] = {}
    cur: Optional[str] = None
    hunk = False
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            m = re.match(r"diff --git a/(.*?) b/(.*)$", line)
            cur = m.group(2) if m else line[11:]
            out.setdefault(cur, [0, 0])
            hunk = False
        elif line.startswith("@@"):
            hunk = True
        elif hunk and cur is not None:
            if line.startswith("+"):
                out[cur][0] += 1
            elif line.startswith("-"):
                out[cur][1] += 1
    return {k: (v[0], v[1]) for k, v in out.items()}

def _chunks(diff: str) -> List[Tuple[str, List[str]]]:
    """A git diff split per file: [(path, its lines)]."""
    out: List[Tuple[str, List[str]]] = []
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            m = re.match(r"diff --git a/(.*?) b/(.*)$", line)
            out.append((m.group(2) if m else line[11:], [line]))
        elif out:
            out[-1][1].append(line)
    return out

@dataclass
class RoundInfo:
    """One round of a session as ``--peek`` shows it: its number, summary and files, how much it changed, its diff,
    whether it is intact, and what its record says about its own limits."""
    n: int
    summary: str
    files: List[str]
    plus: int = 0
    minus: int = 0
    diff: str = ""
    intact: Optional[bool] = None                       # None means integrity could not be verified
    diff_omitted_reason: str = ""
    flags: List[str] = field(default_factory=list)       # what the round's record says about its own limits

def rounds_of(d: Path) -> List[RoundInfo]:
    """The rounds of a session that changed something, oldest first (a round with no change leaves no .mbox)."""
    out: List[RoundInfo] = []
    try:
        names = sorted(p for p in (d / "rounds").iterdir() if p.name.endswith(".mbox"))
    except OSError:
        return out
    for p in names:
        if is_link_or_reparse_point(p) or not p.is_file():
            continue
        record = mail.read_record(p.with_suffix(".yaml"))
        try:
            n = mail._safe_int(record["round"] if record.get("round") is not None else p.name.split(".")[0])
        except (KeyError, TypeError, ValueError, OverflowError):
            n = 0
        big = False
        try:
            big = p.stat().st_size > MAX_PATCH_BYTES
            data = b"" if big else read_bytes(p, MAX_PATCH_BYTES)
        except (OSError, ValueError):
            continue
        fields, body = mail.split_mbox(data)
        text = ("(round patch exceeds the configured display limit)" if big
                else body.decode("utf-8", "replace"))
        stat = _stat(text) if not big else {}
        want = record.get("sha256")
        files = [str(f) for f in (record.get("touches") or [])] or sorted(stat)
        summary = record.get("summary") or fields.get("subject", "").removeprefix("[PATCH] ")
        intact = (mail.checksum(data) == want) if (want and not big) else None
        out.append(RoundInfo(
            n=n, summary=mail._short(summary, mail.MAX_SUMMARY), files=files,
            plus=sum(a for a, _ in stat.values()), minus=sum(r for _, r in stat.values()), diff=text,
            intact=intact,
            diff_omitted_reason=(prompts.TEAM_DIFF_ROUND_PATCH_TOO_LARGE.format(limit=MAX_PATCH_BYTES)
                                 if big else ""),
            flags=[f for f in mail.FLAGS if record.get(f)]))
    return out

def _is_binary(data: bytes) -> bool:
    """Whether ``data`` looks binary: there is a NUL byte in its first 8192 bytes."""
    return b"\0" in data[:8192]

def _udiff(rel: str, before: Optional[bytes], after: Optional[bytes]) -> str:
    """A unified diff of two versions of a file, or '' when they are the same."""
    if before == after:
        return ""
    if (before is not None and _is_binary(before)) or (after is not None and _is_binary(after)):
        return f"diff --git a/{rel} b/{rel}\nBinary file changed\n"
    a = (before or b"").decode("utf-8", "replace").splitlines(keepends=True)
    b = (after or b"").decode("utf-8", "replace").splitlines(keepends=True)
    body = "".join(l if l.endswith("\n") else l + "\n\\ No newline at end of file\n"
                   for l in difflib.unified_diff(a, b, f"a/{rel}" if before is not None else "/dev/null",
                                                 f"b/{rel}" if after is not None else "/dev/null", n=3))
    return f"diff --git a/{rel} b/{rel}\n{body}" if body else ""

def in_progress(root: Path, d: Path) -> List[Tuple[str, str]]:
    """What the session has changed in the round it is still in, as [(path, diff)], not in a round file yet.

    The round remembers the state of every file at the moment the session took it. Comparing that with the
    file now is the whole answer: nothing is written, and nothing about it needs git except reading the
    old content out of the object database.
    """
    base = _load(d / "round.yaml").get("base")
    out: List[Tuple[str, str]] = []
    if not isinstance(base, dict):
        return out
    for rel, ent in sorted(base.items()):
        try:
            rel = mail.check_relpath(rel)
        except mail.InvalidMail:
            continue
        before: Optional[bytes] = None
        if ent:
            try:
                before = mail.blob_bytes(root, str(ent[1]), MAX_FILE_BYTES)
            except (mail.MailError, OSError, IndexError):
                before = None
            if before is None:
                out.append((rel, prompts.TEAM_IN_PROGRESS_OLD_VERSION_MISSING.format(path=rel)))
                continue
        full = root / rel
        try:
            after = (read_bytes(full, MAX_FILE_BYTES)
                     if full.is_file() and not is_link_or_reparse_point(full) else None)
        except (OSError, ValueError):
            after = None
        if ent is not None and before is not None and not full.exists():
            after = None
        text = _udiff(rel, before, after)
        if text:
            out.append((rel, text))
    return out

# --------------------------------------------------------------------------- one line per session, and the status
def _ago(seconds: float) -> str:
    """A length of time in its shortest form: ``45s``, ``20m``, ``3h``, ``2d``."""
    s = max(0, int(seconds))
    if s < 90:
        return f"{s}s"
    if s < 5400:
        return f"{round(s / 60)}m"
    if s < 172800:
        return f"{round(s / 3600)}h"
    return f"{round(s / 86400)}d"

def state_word(card: Dict[str, Any], now: float) -> str:
    """'working', 'finished', or 'silent 20m' for a session whose editor stopped calling."""
    if not card:
        return prompts.TEAM_STATUS_UNKNOWN
    if card.get("state") == "done":
        return mail.closed_word(card)             # "finished", unless scope.py closed it from outside
    heartbeat = mail._finite_float(card.get("hb") or 0)
    lease = mail._finite_float(card.get("lease_s") or mail.DEFAULT_LEASE_S, float(mail.DEFAULT_LEASE_S))
    age = now - heartbeat
    if age <= max(0.0, lease):
        return prompts.TEAM_STATUS_WORKING
    return prompts.TEAM_STATUS_SILENT.format(age=_ago(age))

def _line(sid: str, card: Dict[str, Any], now: float, mine: Sequence[str] = ()) -> str:
    """The line of one session on the board: its id and state, the time since its last heartbeat while it works, then
    what it does and which files it recently changed."""
    word = state_word(card, now)
    age = ""
    if card.get("state") != "done" and word == prompts.TEAM_STATUS_WORKING:
        age = prompts.TEAM_SESSION_AGE.format(age=_ago(now - mail._finite_float(card.get("hb") or now, now)))
    parent = prompts.TEAM_SESSION_PARENT.format(parent=card["parent"]) if card.get("parent") else ""
    return prompts.TEAM_SESSION_LINE.format(
        session=sid, state=word, age=age, parent=parent,
        details=mail.peer_line({**card, "id": sid}, mine),
    )

def board(office: mail.Office, *, now: Optional[float] = None, cmd: Optional[str] = None,
          all_sessions: bool = False) -> str:
    """Show a compact preview, or every working, silent and finished session on request."""
    now = time.time() if now is None else now
    cards = {sid: read_card(office.sessions_dir / sid) for sid in office.session_ids()}
    live = [s for s, c in cards.items() if c and c.get("state") != "done"]
    working = sorted((s for s in live if state_word(cards[s], now) == "working"), key=lambda s: (s,))
    silent = sorted((s for s in live if state_word(cards[s], now) != "working"),
                    key=lambda s: -mail._finite_float(cards[s].get("hb") or 0))
    done = sorted((s for s, c in cards.items() if c and c.get("state") == "done"),
                  key=lambda s: -mail._finite_float(cards[s].get("hb") or 0))
    if not working and not silent and not done:
        return prompts.TEAM_BOARD_EMPTY
    waiting_host = [s for s in working
                    if (office.sessions_dir / s / "jinx_request.yaml").exists()
                    and not (office.sessions_dir / s / "jinx_response.yaml").exists()]
    host_pending = f", {len(waiting_host)} host-pending" if waiting_host else ""
    lines = [prompts.TEAM_BOARD_COUNTS.format(
        working=len(working), host_pending=host_pending, silent=len(silent), finished=len(done)
    )]
    shown = working + silent + done
    visible = shown if all_sessions else shown[:LIST_SHOWN]
    for sid in visible:
        lines.append(_line(sid, cards[sid], now))
    command = cmd or office.cmd
    if not all_sessions and len(shown) > LIST_SHOWN:
        lines.append(prompts.TEAM_BOARD_MORE.format(count=len(shown) - LIST_SHOWN, command=command))
    lines.append(prompts.TEAM_ROSTER_HINT.format(command=command))
    if waiting_host:
        lines.append(prompts.TEAM_WHO_NEEDS_RESUME.format(command=command))
    return "\n".join(lines)

def _emit(lines: List[str], text_lines: List[str], budget: List[Optional[int]], per_file: Optional[int],
          cut: List[bool]) -> bool:
    """Append diff lines within the budget (``cut[0]`` records that something was left out). False once it is spent."""
    left = budget[0]
    cap = len(text_lines) if per_file is None else min(len(text_lines), per_file)
    if left is not None:
        cap = min(cap, left)
    lines.extend(text_lines[:cap])
    if cap < len(text_lines):
        lines.append(errors.RUNTIME_NOTICES["team.more_lines"].format(count=len(text_lines) - cap))
        cut[0] = True
    if left is not None:
        budget[0] = left - cap
        return budget[0] > 0
    return True

def _host_drive(office: mail.Office, d: Path, card: Dict[str, Any], now: float, root: Path) -> Dict[str, Any]:
    req = d / "jinx_request.yaml"
    resp = d / "jinx_response.yaml"
    gate = d / "gate.yaml"
    req_age = round(now - req.stat().st_mtime, 1) if req.exists() else None
    resp_age = round(now - resp.stat().st_mtime, 1) if resp.exists() else None
    waiting = str(card.get("waiting") or "")
    pending = bool(req.exists() and not resp.exists() and card.get("state") != "done")
    drive = {
        "pending_host": pending,
        "waiting_for": waiting,
        "req_age_s": req_age,
        "resp_age_s": resp_age,
        "request": relative_posix(req, root) if req.exists() else "",
        "response": relative_posix(resp, root) if resp.exists() else "",
        "gate": relative_posix(gate, root) if gate.exists() else "",
    }
    if pending:
        driver_pid = _driver_pid(d, card)
        driver_alive = _pid_alive(driver_pid)
        drive.update({
            "driver_pid": driver_pid,
            "driver_alive": driver_alive,
            "safe_to_resume": driver_alive is not True,
            "resume": prompts.TEAM_DRIVE_RESUME_COMMAND.format(
                command=office.cmd, session=card.get("id") or d.name),
        })
    return drive

def status(office: mail.Office, root: Path, sid: str, *, diff: bool = False, full: bool = False,
           now: Optional[float] = None, cmd: Optional[str] = None) -> str:
    """What one session does and has done, with ``diff`` also what it changed, newest first.

    Raises KeyError for a session that does not exist.
    """
    d = session_dir(office, sid)
    if d is None:
        known = ", ".join(office.session_ids()) or "none"
        raise KeyError(errors.ERROR_MESSAGES["sessions.no_session"].format(session=sid, known=known))
    now = time.time() if now is None else now
    card, st = read_card(d), read_state(d)
    cmd = cmd or office.cmd
    word = state_word(card, now)
    by = str(card.get("closed_by") or "")
    if card.get("state") == "done" and by not in ("", "self"):
        word = prompts.TEAM_STATUS_CLOSED_BY.format(state=word, actor=by.replace(":", " "))              # cancelled by user, orphaned by parent s1 (scope.py)
    head = prompts.TEAM_STATUS_HEADER.format(
        session=sid, state=word, round=mail._safe_int(card.get("round") or 0))
    if card.get("editor"):
        head += prompts.TEAM_STATUS_EDITOR.format(editor=mail._short(card["editor"], 16))
    if card.get("room") and card["room"] != sid:
        head += prompts.TEAM_STATUS_TEAM.format(team=card["room"])
    if card.get("parent"):
        head += prompts.TEAM_STATUS_STARTED_INSIDE.format(parent=card["parent"])
    lines = [head, prompts.TEAM_STATUS_TASK.format(task=mail._short(st.get("task") or card.get("task"), 200))]
    if card.get("doing"):
        lines.append(prompts.TEAM_STATUS_DOING.format(doing=mail._short(card["doing"], 120)))
    drive = _host_drive(office, d, card, now, root)
    if drive.get("waiting_for") or drive.get("req_age_s") is not None:
        bits = [prompts.TEAM_DRIVE_WAITING.format(value=drive.get("waiting_for") or "-")]
        if drive.get("req_age_s") is not None:
            bits.append(prompts.TEAM_DRIVE_REQUEST_AGE.format(age=_ago(float(drive["req_age_s"]))))
        if drive.get("resp_age_s") is not None:
            bits.append(prompts.TEAM_DRIVE_RESPONSE_AGE.format(age=_ago(float(drive["resp_age_s"]))))
        bits.append(prompts.TEAM_DRIVE_PENDING_HOST.format(
            value="yes" if drive.get("pending_host") else "no"))
        if drive.get("pending_host"):
            alive = drive.get("driver_alive")
            alive_word = "unknown" if alive is None else str(alive).lower()
            bits.append(prompts.TEAM_DRIVE_PID.format(pid=drive.get("driver_pid", 0)))
            bits.append(prompts.TEAM_DRIVE_ALIVE.format(value=alive_word))
            bits.append(prompts.TEAM_DRIVE_SAFE_TO_RESUME.format(
                value=str(drive.get("safe_to_resume")).lower()))
        lines.append(prompts.TEAM_STATUS_HOST_DRIVE.format(details=", ".join(bits)))
        if drive.get("pending_host"):
            lines.append(prompts.TEAM_STATUS_RESUME.format(command=drive["resume"]))
    rounds = rounds_of(d)
    if rounds:
        shown = rounds if full else rounds[-ROUNDS_SHOWN:]
        shown_label = prompts.TEAM_STATUS_LAST_ROUNDS.format(count=len(shown)) if len(shown) < len(rounds) else ""
        lines.append(prompts.TEAM_STATUS_CHANGED.format(total=len(rounds), shown=shown_label))
        for r in shown:
            flags = prompts.TEAM_STATUS_ROUND_FLAGS.format(flags=", ".join(r.flags)) if r.flags else ""
            flags += prompts.TEAM_STATUS_ROUND_EDITED if r.intact is False else ""
            summary = prompts.TEAM_STATUS_ROUND_SUMMARY.format(
                summary=mail._short(r.summary, 70)) if r.summary else ""
            lines.append(prompts.TEAM_STATUS_ROUND.format(
                round=r.n, added=r.plus, removed=r.minus, files=mail._names(r.files, 4),
                summary=summary, flags=flags,
            ))
    else:
        lines.append(prompts.TEAM_STATUS_NO_ROUNDS)
    pending = in_progress(root, d) if word == "working" else []
    if pending:
        lines.append(prompts.TEAM_STATUS_PENDING_FILES)
        for rel, text in pending:
            a, r = _stat(text).get(rel, (0, 0))
            lines.append(prompts.TEAM_STATUS_PENDING_FILE.format(path=rel, added=a, removed=r))
    if st.get("open"):
        lines.append(prompts.TEAM_STATUS_OPEN.format(items=" | ".join(mail._short(x, 110) for x in list(st["open"])[:2])))
    if diff or full:
        budget: List[Optional[int]] = [None if full else DIFF_LINES]
        cut = [False]
        out: List[str] = []
        ok = True
        for rel, text in pending:
            if not ok:
                break
            out.append(prompts.TEAM_DIFF_PENDING_FILE.format(path=rel))
            ok = _emit(out, text.splitlines(), budget, None if full else FILE_DIFF_LINES, cut)
        shown = rounds if full else rounds[-DIFF_ROUNDS:]
        for r in reversed(shown):
            if not ok:
                break
            out.append(prompts.TEAM_DIFF_ROUND.format(round=r.n, summary=(prompts.TEAM_STATUS_ROUND_SUMMARY.format(
                    summary=mail._short(r.summary, 70)) if r.summary else "")))
            if r.diff_omitted_reason:
                out.append(prompts.TEAM_DIFF_ROUND_PATCH_OMITTED.format(reason=r.diff_omitted_reason))
                continue
            for rel, chunk in _chunks(r.diff):
                if not ok:
                    break
                ok = _emit(out, chunk, budget, None if full else FILE_DIFF_LINES, cut)
        if not ok or cut[0] or len(shown) < len(rounds):
            out.append(prompts.TEAM_DIFF_MORE.format(command=cmd, session=sid))
        lines.extend(out)
    else:
        lines.append(prompts.TEAM_DIFF_COMMAND.format(command=cmd, session=sid))
    text = "\n".join(lines)
    limit = MAX_FULL if full else MAX_OUT
    if len(text) > limit:
        suffix = "" if full else prompts.TEAM_STATUS_TRUNCATED_SUFFIX.format(
            command=cmd, session=sid,
        )
        text = text[:limit].rstrip() + prompts.TEAM_STATUS_TRUNCATED.format(
            limit=limit, suffix=suffix,
        )
    return text

# --------------------------------------------------------------------------- the briefing of a helper

def briefing(office: mail.Office, host: str, cmd: Optional[str] = None) -> Dict[str, Any]:
    """What a session that joins ``host`` is told once, before its first step, as a few short lines.

    The task in the host's own words, what its rounds changed and its open questions:
    enough to start helping without reading anything, and where to look for the rest.
    """
    d = session_dir(office, host)
    card = read_card(d) if d else {}
    st = read_state(d) if d else {}
    cmd = cmd or office.cmd
    out: Dict[str, Any] = {"host": host, "task": mail._short(st.get("task") or card.get("task"), 160)}
    if card.get("doing"):
        out["doing"] = mail._short(card["doing"], 100)
    done = [f"r{r.n} {mail._names(r.files, 2)}: {mail._short(r.summary, 60)}".rstrip(": ")
            for r in (rounds_of(d)[-3:] if d else [])]
    if done:
        out["done"] = done
    opened = [mail._short(x, 110) for x in list(st.get("open") or [])[:2]]
    if opened:
        out["open"] = opened
    out["more"] = f"{cmd} --peek {host} --diff"
    out["mail"] = prompts.TEAM_BRIEFING_MAIL_NOTE
    return out

# --------------------------------------------------------------------------- command line
def _driver_pid(d: Path, card: Dict[str, Any]) -> int:
    """PID recorded by the current host driver, from gate.yaml first and card.yaml second."""
    for source in (_load(d / "gate.yaml"), card):
        try:
            pid = int(source.get("pid") or 0)
        except (TypeError, ValueError):
            pid = 0
        if pid:
            return pid
    return 0

def _pid_alive(pid: int) -> Optional[bool]:
    """Whether ``pid`` is alive. None means cannot tell. On Windows never sends a signal."""
    if not pid or pid <= 0:
        return None
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes
        except Exception:
            return None
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel32.OpenProcess(SYNCHRONIZE, False, int(pid))
        if not handle:
            return False if ctypes.get_last_error() == ERROR_INVALID_PARAMETER else None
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

def stalled_rows(
    office: mail.Office,
    *,
    now: Optional[float] = None,
    min_age_s: float = TEAM_STALLED_MIN_AGE_S,
) -> List[Dict[str, Any]]:
    """Host-pending rows plus no-double-drive safety, pure read, no closing/completion."""
    now = time.time() if now is None else now
    rows: List[Dict[str, Any]] = []
    for sid in office.session_ids():
        d = office.sessions_dir / sid
        card = read_card(d)
        if not card or card.get("state") == "done":
            continue
        req = d / "jinx_request.yaml"
        resp = d / "jinx_response.yaml"
        run_state = d / "jinx_run_state.yaml"
        if not req.exists() or resp.exists() or not run_state.exists():
            continue
        try:
            req_age = now - req.stat().st_mtime
        except OSError:
            continue
        if req_age < min_age_s:
            continue
        request_type = str(_load(req).get("type") or "")
        if request_type not in DRIVABLE_REQUEST_TYPES:
            continue
        driver_pid = _driver_pid(d, card)
        driver_alive = _pid_alive(driver_pid)
        safe_to_resume = driver_alive is not True
        rows.append({
            "id": sid,
            "round": mail._safe_int(card.get("round") or 0),
            "waiting": str(card.get("waiting") or "-"),
            "request_type": request_type,
            "req_age_s": round(req_age, 1),
            "needs_host_drive": True,
            "driver_pid": driver_pid,
            "driver_alive": driver_alive,
            "safe_to_resume": safe_to_resume,
            "resume": f"{office.cmd} --session {sid}",
        })
    rows.sort(key=lambda row: float(row["req_age_s"]), reverse=True)
    return rows

def stalled(office: mail.Office, *, now: Optional[float] = None, min_age_s: float = TEAM_STALLED_MIN_AGE_S) -> str:
    rows = stalled_rows(office, now=now, min_age_s=min_age_s)
    if not rows:
        return prompts.TEAM_STALLED_EMPTY
    lines = [prompts.TEAM_STALLED_COUNT.format(count=len(rows))]
    for row in rows:
        alive = "unknown" if row["driver_alive"] is None else str(row["driver_alive"]).lower()
        lines.append(prompts.TEAM_STALLED_LINE.format(
            session=row["id"], round=row["round"], waiting=row["waiting"],
            age=_ago(float(row["req_age_s"])), request_type=row["request_type"],
            driver_pid=row["driver_pid"], driver_alive=alive,
            safe_to_resume=str(row["safe_to_resume"]).lower(), resume=row["resume"],
        ))
    return "\n".join(lines)

def peek_main(argv: Sequence[str], agent_dir: Path) -> int:
    """List peer sessions, show one session, or inspect stalled host requests without changing anything."""
    from .cli import parse_peek_args
    args = parse_peek_args(argv)
    if args.yaml and (not args.stalled or args.resume_cmds):
        print(prompts.CLI_TEXT["cli.yaml_stalled_only"], file=sys.stderr)
        return 2
    ipc = Path(os.environ.get("JINX_IPC_DIR") or (Path(agent_dir) / "ipc"))
    root = Path(os.environ.get("JINX_PROJECT_ROOT") or Path(agent_dir).parent).resolve()
    if not (ipc / "sessions").is_dir():
        print(prompts.TEAM_NO_SESSIONS_YET)
        return 0
    try:
        label = relative_posix(ipc, root)
        rel_agent = relative_posix(agent_dir, root)
        office = mail.Office(ipc, label=label, cmd=mail.jinx_command(rel_agent))
    except (OSError, ValueError, mail.MailError) as e:
        print(errors.ERROR_MESSAGES["ipc.cannot_read"].format(ipc=ipc, error=e))
        return 1
    try:
        if args.stalled:
            rows = stalled_rows(office, min_age_s=args.min_age)
            if args.resume_cmds:
                for row in rows:
                    if row["safe_to_resume"]:
                        print(row["resume"])
            elif args.yaml:
                print(yaml.safe_dump({"host_pending": len(rows), "rows": rows}, allow_unicode=True, sort_keys=False), end="")
            else:
                print(stalled(office, min_age_s=args.min_age))
        elif args.peek in (None, "*", ""):
            print(board(office, all_sessions=args.all))
        else:
            print(status(office, root, args.peek.strip(), diff=args.diff, full=args.full))
    except KeyError as e:
        print(str(e.args[0]) if e.args else prompts.TEAM_NO_SUCH_SESSION)
        return 1
    except (OSError, mail.MailError) as e:
        print(prompts.TEAM_CANNOT_READ_SESSION.format(error=e))
        return 1
    return 0
