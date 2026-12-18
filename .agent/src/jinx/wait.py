# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX End User License Agreement (EULA): the LICENSE.md file
# at the root of the JINX repository (https://github.com/machinegpt/agent), and in the `.agent` folder of
# a project where JINX is installed. It is free for personal, educational and non-commercial use,
# including non-commercial research; commercial use needs a commercial license (section 2 of the EULA).
# ================================================================================
"""Wait for JINX mail replies with one command instead of hand-written polling scripts."""

import argparse
import math
import os
import secrets
import sys
import time
from pathlib import Path

import yaml
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from . import identity, mail, prompts
from .pathutil import relative_posix
from .config import (
    MAIL_NUDGE_TTL_S, MAIL_NUDGE_MAX, AWAIT_TIMEOUT_S, AWAIT_POLL_S,
    AWAIT_NUDGE_EVERY_S,
)



def _office(agent_dir: Path) -> mail.Office:
    agent_dir = Path(agent_dir)
    root = Path(os.environ.get("JINX_PROJECT_ROOT") or agent_dir.parent).resolve()
    ipc = Path(os.environ.get("JINX_IPC_DIR") or (agent_dir / "ipc"))
    label = relative_posix(ipc, root)
    rel_agent = relative_posix(agent_dir, root)
    return mail.Office(ipc, label=label, cmd=mail.jinx_command(rel_agent))


def _target_session(office: mail.Office, explicit: Optional[str]) -> mail.Session:
    """Resolve the CLI caller to the same editor-owned session as the main runner."""
    named = (explicit or os.environ.get("JINX_SESSION") or "").strip()
    if named:
        return office.session(named)
    active = [sid for sid in office.session_ids() if office.alive(sid)]
    if len(active) == 1:
        return office.session(active[0])
    marks = {sid: [str(token) for token in (office.card(sid).get("who") or [])] for sid in active}
    if active and all(marks.values()):
        sid, _matches = identity.identify(identity.fingerprint(), marks)
        if sid:
            return office.session(sid)
    raise ValueError(prompts.WAIT_SESSION_REQUIRED.format(candidates=(", ".join(active) or "none")))


def _awaiting_ids(session: mail.Session) -> Dict[str, Any]:
    """Return a read-only snapshot so candidate replies are selected before reconciliation."""
    state = session._mail_state()
    awaiting = state.get("awaiting")
    return dict(awaiting) if isinstance(awaiting, dict) else {}


def _is_reply(env: mail.Envelope) -> bool:
    """Whether this message links to an ask with any protocol-level response."""
    return mail.closes_ask(env)


def _resolved_id(env: mail.Envelope) -> str:
    if not _is_reply(env):
        return ""
    if env.re:
        return str(env.re)
    summary = str(env.summary or "")
    if summary.upper().startswith("RESOLVED:"):
        parts = summary.split(None, 1)
        if len(parts) == 2:
            return parts[1].split()[0]
    return ""


def _awaiting_match(
    env: mail.Envelope, message_id: str, info: Dict[str, Any], folder: str = "new",
) -> bool:
    targets = mail.Session._awaiting_targets(info)
    if env.frm not in targets:
        return False
    expects = info.get("expects", "reply")
    if expects == "ack":
        received = info.get("received") if isinstance(info.get("received"), dict) else {}
        # A different process may already have persisted this partial receipt,
        # while the inbox file remains unread. Keep new/ visible to `--wait`.
        if env.frm in received and folder != "new":
            return False
        return mail.Session._transport_receipt_for(env, message_id)
    return mail.closes_work_ask(env)


def _matches(msg: mail.Message, args: argparse.Namespace, awaiting: Dict[str, Any]) -> bool:
    env = msg.env
    if args.sender and env.frm != args.sender:
        return False
    if args.kind != "any" and env.kind != args.kind:
        if not (args.kind == "reply" and mail.closes_work_ask(env)):
            return False
    resolved = _resolved_id(env)
    if args.for_id:
        if env.id == args.for_id:
            return True
        if resolved != args.for_id:
            return False
        info = awaiting.get(args.for_id)
        return _awaiting_match(env, args.for_id, info, msg.folder) if isinstance(info, dict) else True
    if awaiting:
        message_id = resolved or env.id
        info = awaiting.get(message_id)
        return _awaiting_match(env, message_id, info, msg.folder) if isinstance(info, dict) else False
    return True


def _scan(session: mail.Session) -> List[Tuple[Path, mail.Message]]:
    """Use the mailbox's canonical validator, expiry policy and id de-duplicator."""
    found: List[Tuple[Path, mail.Message]] = []
    for message in session.scan_inbox(folders=("cur", "new")):
        folder = session.new if message.folder == "new" else session.cur
        found.append((folder, message))
    return found


def _clear_await(session: mail.Session, matched: Sequence[Tuple[Path, mail.Message]]) -> List[str]:
    """Reconcile response contracts; never clear a group ack after only one receipt."""
    before_raw = session._mail_state().get("awaiting")
    before = before_raw if isinstance(before_raw, dict) else {}
    candidates = {_resolved_id(message.env) for _folder, message in matched}
    candidates.discard("")
    if not candidates:
        return []
    after = session._reconcile_awaiting()
    return sorted(mid for mid in candidates if mid in before and mid not in after)


def _pending_targets(info: Dict[str, Any]) -> List[str]:
    targets = mail.Session._awaiting_targets(info)
    if info.get("expects", "reply") != "ack":
        return targets
    received = info.get("received") if isinstance(info.get("received"), dict) else {}
    return [target for target in targets if target not in received]

def _close_finished(session: mail.Session, office: mail.Office, ids: Iterable[str]) -> List[Dict[str, Any]]:
    closed: List[Dict[str, Any]] = []
    wanted = set(ids)

    def update(state: Dict[str, Any]) -> bool:
        awaiting = state.get("awaiting")
        if not isinstance(awaiting, dict):
            return False
        for mid in wanted:
            info = awaiting.get(mid)
            if not isinstance(info, dict):
                continue
            targets = _pending_targets(info)
            if not targets or any(office.alive(target) for target in targets):
                continue
            awaiting.pop(mid, None)
            outcome = "terminal_no_receipt" if info.get("expects", "reply") == "ack" else "terminal_no_reply"
            closed.append({"id": mid, "to": targets, "summary": str(info.get("summary") or ""),
                           "closed": mail.utc_iso(), "outcome": outcome})
        if not closed:
            return False
        if awaiting:
            state["awaiting"] = awaiting
        else:
            state.pop("awaiting", None)
        return True

    try:
        if not session.update_mail_state(update):
            return []
    except (OSError, mail.InvalidMail, TimeoutError):
        return []
    return closed


def _remind(session: mail.Session, office: mail.Office, ids: Iterable[str]) -> List[str]:
    ttl = MAIL_NUDGE_TTL_S
    max_nudges = MAIL_NUDGE_MAX
    now = time.time()
    sent: List[str] = []
    for mid in ids:
        if not isinstance(mid, str) or not mail._MSGID_RE.fullmatch(mid):
            continue
        marker = mail.utc_iso(now)
        reservation_id = secrets.token_hex(16)

        def reserve(state_now: Dict[str, Any], message_id: str = mid) -> bool:
            awaiting = state_now.get("awaiting")
            info = awaiting.get(message_id) if isinstance(awaiting, dict) else None
            if not isinstance(info, dict) or info.get("expects", "reply") == "ack":
                return False
            reminders = mail._safe_int(info.get("reminders"), 0)
            if reminders >= max_nudges:
                return False
            # last_nudge, not the original ask's sent time, defines the next
            # reminder interval. Claim it under the shared state lock so two
            # independent `wait` processes cannot send the same reminder.
            baseline = info.get("last_nudge") or info.get("sent")
            try:
                age = now - mail.parse_iso(baseline) if isinstance(baseline, str) else ttl
            except (TypeError, ValueError, OverflowError):
                age = ttl
            if age < ttl:
                return False
            targets = _pending_targets(info)
            if not targets:
                return False
            info = dict(info)
            info["reminders"] = reminders + 1
            info["last_nudge"] = marker
            info["nudge_reservation_id"] = reservation_id
            info["nudge_targets"] = targets
            awaiting[message_id] = info
            return True

        try:
            if not session.update_mail_state(reserve):
                continue
        except (OSError, mail.InvalidMail, TimeoutError):
            continue
        current: Dict[str, Any] = {}

        def revalidate(state_now: Dict[str, Any]) -> bool:
            awaiting = state_now.get("awaiting")
            info = awaiting.get(mid) if isinstance(awaiting, dict) else None
            if (isinstance(info, dict)
                    and info.get("nudge_reservation_id") == reservation_id
                    and info.get("last_nudge") == marker):
                current.update(info)
            return False

        # The state lock is released before delivery, but this final read prevents
        # sending reminders for asks already removed or reservations already replaced.
        if not session.update_mail_state(revalidate) or not current:
            _release_reminder_reservation(session, mid, marker, reservation_id)
            continue
        targets = [target for target in _pending_targets(current) if office.alive(target)]
        if not targets:
            _release_reminder_reservation(session, mid, marker, reservation_id)
            continue
        since = current.get("sent")
        reminders = mail._safe_int(current.get("reminders"), 1)
        try:
            receipt = session.send(targets, "tell", prompts.MAIL_REMINDER_SUMMARY.format(mid=mid), re=mid, body={
                "STATUS": "waiting",
                "DONE": prompts.MAIL_REMINDER_DONE.format(message_id=mid, summary=str(current.get("summary", ""))[:120]),
                "NOW": prompts.MAIL_REMINDER_NOW,
                "BLOCKED": prompts.MAIL_REMINDER_BLOCKED,
                "NEXT": prompts.MAIL_REMINDER_NEXT.format(mid=mid),
                "FILES": "none",
                "EVIDENCE": prompts.MAIL_REMINDER_EVIDENCE.format(sent=since, reminders=reminders - 1),
            })
            if not receipt.delivered:
                _release_reminder_reservation(session, mid, marker, reservation_id)
                continue
        except (mail.MailError, OSError, TimeoutError):
            _release_reminder_reservation(session, mid, marker, reservation_id)
            continue

        def clear_marker(state_now: Dict[str, Any], message_id: str = mid) -> bool:
            awaiting = state_now.get("awaiting")
            info = awaiting.get(message_id) if isinstance(awaiting, dict) else None
            if (not isinstance(info, dict)
                    or info.get("last_nudge") != marker
                    or info.get("nudge_reservation_id") != reservation_id):
                return False
            info = dict(info)
            info.pop("nudge_targets", None)
            info.pop("nudge_reservation_id", None)
            awaiting[message_id] = info
            return True

        try:
            session.update_mail_state(clear_marker)
        except (OSError, mail.InvalidMail, TimeoutError):
            pass
        sent.append(mid)
    return sent


def _release_reminder_reservation(
    session: mail.Session, mid: str, marker: str, reservation_id: str,
) -> None:
    """Undo a failed reminder reservation only if this process still owns it."""
    def update(state_now: Dict[str, Any]) -> bool:
        awaiting = state_now.get("awaiting")
        info = awaiting.get(mid) if isinstance(awaiting, dict) else None
        if (not isinstance(info, dict)
                or info.get("last_nudge") != marker
                or info.get("nudge_reservation_id") != reservation_id):
            return False
        info = dict(info)
        info["reminders"] = max(0, mail._safe_int(info.get("reminders"), 0) - 1)
        info.pop("last_nudge", None)
        info.pop("nudge_targets", None)
        info.pop("nudge_reservation_id", None)
        awaiting[mid] = info
        return True

    try:
        session.update_mail_state(update)
    except (OSError, mail.InvalidMail, TimeoutError):
        pass


def _record(session: mail.Session, folder: Path, msg: mail.Message) -> Dict[str, Any]:
    env = msg.env
    # --ack may have moved a just-matched new/ entry before the result is rendered.
    # Report its durable post-consume location rather than a path that has vanished.
    if folder == session.new and not (session.new / msg.name).exists() and (session.cur / msg.name).exists():
        folder = session.cur
    return {
        "id": env.id,
        "from": env.frm,
        "kind": env.kind,
        "summary": env.summary,
        "needs": env.needs,
        "re": env.re,
        "body": env.body,
        "folder": folder.name,
        "file": session.office.path("sessions", session.sid, "inbox", folder.name, msg.name),
    }


def _pending_host(office: mail.Office, targets: Sequence[str]) -> bool:
    """Whether any target is waiting for host drive; read-only."""
    for target in targets:
        d = office.sessions_dir / target
        req = d / "jinx_request.yaml"
        resp = d / "jinx_response.yaml"
        try:
            card = office.card(target)
            if req.exists() and not resp.exists() and card.get("state") != "done":
                return True
        except (OSError, mail.MailError):
            continue
    return False


def _text(result: Dict[str, Any]) -> str:
    ack_lines: List[str] = []
    if result.get("ack_requested"):
        ack_lines.append(prompts.WAIT_ACK_STATUS.format(
            moved=result.get("ack_moved", 0), matched=len(result.get("matched") or []),
            queued=(result.get("ack_receipt_status") or {}).get("queued", 0),
            existing=(result.get("ack_receipt_status") or {}).get("already_present", 0),
            errors=(result.get("ack_receipt_status") or {}).get("failed", 0),
        ))
        if result.get("ack_receipt_errors"):
            ack_lines.append(prompts.WAIT_ACK_RECEIPT_ERRORS.format(
                errors="; ".join(str(x) for x in result["ack_receipt_errors"])[:500],
            ))
        if result.get("ack_operation_error"):
            ack_lines.append(prompts.WAIT_ACK_OPERATION_ERROR.format(error=result["ack_operation_error"]))
        if result.get("ack_flush_error"):
            ack_lines.append(prompts.WAIT_ACK_FLUSH_ERROR.format(error=result["ack_flush_error"]))
    if result.get("closed"):
        lines = ack_lines + [prompts.WAIT_TEXT_CLOSED.format(count=len(result["closed"]), session=result["session"])]
        for item in result["closed"]:
            lines.append(prompts.WAIT_TEXT_TERMINAL.format(
                id=item["id"], to=",".join(item["to"]), outcome=item["outcome"], summary=item["summary"]
            ))
        lines.append(prompts.WAIT_TERMINAL_CLOSE_NOTE)
        if result.get("reminded"):
            lines.append(prompts.WAIT_TEXT_REMINDERS.format(ids=", ".join(result["reminded"])))
        return "\n".join(lines)
    if not result["matched"]:
        return "\n".join(ack_lines + [prompts.WAIT_TEXT_TIMEOUT.format(
            timeout=int(result["timeout"]), session=result["session"]
        )])
    lines = ack_lines + [prompts.WAIT_TEXT_MATCHED.format(
        count=len(result["matched"]), waited=result["waited"], session=result["session"]
    )]
    for item in result["matched"]:
        lines.append(prompts.WAIT_TEXT_REPLY.format(
            id=item["id"], reply_to=item.get("re") or "-", sender=item["from"],
            kind=item["kind"], folder=item["folder"], summary=item["summary"],
        ))
        if item.get("body") not in (None, "", {}, []):
            lines.append(mail.dump_yaml({"body": item["body"]}).rstrip())
    if result.get("cleared"):
        lines.append(prompts.WAIT_TEXT_CLEARED.format(ids=", ".join(result["cleared"])))
    if result["reminded"]:
        lines.append(prompts.WAIT_TEXT_REMINDERS.format(ids=", ".join(result["reminded"])))
    return "\n".join(lines)


def wait_main(argv: Sequence[str], agent_dir: Path) -> int:
    if any(str(arg) == "--json" or str(arg).startswith("--json=") for arg in argv):
        print(prompts.WAIT_JSON_REFUSAL, file=sys.stderr)
        return 2
    from .cli import parse_wait_args
    args = parse_wait_args(argv)
    if not args.wait_mode:
        print(prompts.WAIT_USAGE_REFUSAL)
        return 1

    timeout = args.timeout if args.timeout is not None else AWAIT_TIMEOUT_S
    interval = args.interval if args.interval is not None else AWAIT_POLL_S
    # timeout<=0 means wait forever (no human babysitting)
    timeout = float(timeout)
    interval = float(interval)
    if not math.isfinite(timeout) or not math.isfinite(interval):
        print(prompts.CLI_REFUSED_PREFIX + prompts.WAIT_TIMEOUT_INTERVAL_INVALID, file=sys.stderr)
        return 2
    interval = min(30.0, max(0.2, interval))

    try:
        office = _office(Path(agent_dir))
        session = _target_session(office, args.session)
    except Exception as e:
        print(prompts.CLI_REFUSED_PREFIX + str(e))
        return 1

    start = time.monotonic()
    deadline = (start + timeout) if timeout > 0 else None
    found: List[Tuple[Path, mail.Message]] = []
    reminded: List[str] = []
    last_nudge = 0.0
    nudge_every = AWAIT_NUDGE_EVERY_S
    while True:
        try:
            session.flush_outbox()
        except Exception as e:
            print(prompts.WAIT_OUTBOX_LOG.format(error=e), file=sys.stderr)
        try:
            awaiting = _awaiting_ids(session)
            scanned = _scan(session)
            if not args.for_id and not awaiting:
                scanned = [(folder, m) for folder, m in scanned if folder == session.new]
            matches = [(folder, m) for folder, m in scanned if _matches(m, args, awaiting)]
        except Exception as e:
            print(prompts.CLI_REFUSED_PREFIX + str(e))
            return 1
        if matches:
            found = matches
            break
        # Reconciliation mutates `awaiting` (including partial ack receipts). Do
        # it only after this pass has selected all visible candidates.
        try:
            session._reconcile_awaiting()
        except (mail.MailError, OSError, TimeoutError):
            pass
        now = time.monotonic()
        if deadline is not None and now >= deadline:
            break
        if args.remind and (now - last_nudge) >= max(30.0, nudge_every):
            try:
                new_reminded = _remind(session, office, sorted(awaiting))
                if new_reminded:
                    reminded.extend([r for r in new_reminded if r not in reminded])
                last_nudge = now
            except Exception as e:
                print(prompts.WAIT_REMINDER_LOG.format(error=e), file=sys.stderr)
                last_nudge = now
        sleep_for = interval if deadline is None else min(interval, max(0.0, deadline - now))
        if sleep_for > 0:
            time.sleep(sleep_for)

    cleared: List[str] = []
    cleared_pending = False
    ack_moved = 0
    ack_receipt_errors: List[str] = []
    ack_receipt_status: Dict[str, int] = {}
    ack_operation_error = ""
    ack_flush_error = ""
    if found:
        if args.ack:
            try:
                ack_moved = session.ack(
                    [m for _folder, m in found], receipt_errors=ack_receipt_errors,
                    receipt_status=ack_receipt_status,
                )
            except mail.InvalidMail as exc:
                # The inbox rename may have happened before a receipt validation
                # failed. Report the two states separately; never claim unread.
                ack_operation_error = str(exc)
            ack_moved = max(ack_moved, (ack_receipt_status or {}).get("moved", 0))
            try:
                session.flush_outbox()
            except (mail.MailError, OSError, TimeoutError) as exc:
                ack_flush_error = str(exc)
        answered = {_resolved_id(m.env) or m.env.id for _folder, m in found}
        for attempt in range(3):
            cleared = _clear_await(session, found)
            if cleared or not (answered & set(_awaiting_ids(session))):
                break                                  # cleared, or nothing was left to clear
            # Clearing takes the session's step lock; while another call holds it, _clear_await returns []
            # without saying why. Reading the state again is what tells "nothing to clear" from "not yet".
            time.sleep(0.1 * (attempt + 1))
        cleared_pending = bool(answered & set(_awaiting_ids(session))) and not cleared

    closed: List[Dict[str, Any]] = []
    escalated: List[Dict[str, Any]] = []
    if not found:
        # No-silent-no-answer: timeout is a state transition, not a dead end.
        ids = [args.for_id] if args.for_id else sorted(_awaiting_ids(session))
        try:
            if args.close_finished:
                closed = _close_finished(session, office, ids)
            else:
                new_reminded = _remind(session, office, ids)
                for r in new_reminded:
                    if r not in reminded:
                        reminded.append(r)
                state = session._mail_state()
                awaiting = state.get("awaiting") if isinstance(state.get("awaiting"), dict) else {}
                for mid in ids:
                    info = awaiting.get(mid)
                    if not isinstance(info, dict):
                        continue
                    targets = mail.Session._awaiting_targets(info)
                    pending_targets = _pending_targets(info)
                    alive = [t for t in pending_targets if office.alive(t)]
                    if not alive and pending_targets:
                        closed.extend(_close_finished(session, office, [mid]))
                        continue
                    pending_host = _pending_host(office, pending_targets)
                    escalated.append({
                        "id": mid,
                        "to": targets,
                        "alive": alive,
                        "pending_host": pending_host,
                        "action": "reminded_or_waiting",
                        "reminders": int(info.get("reminders") or 0),
                    })
        except Exception as e:
            print(prompts.WAIT_ESCALATE_LOG.format(error=e), file=sys.stderr)

    result = {
        "session": session.sid,
        "waited": round(time.monotonic() - start, 3),
        "timeout": timeout,
        "timed_out": (not found),
        "matched": [_record(session, folder, m) for folder, m in found],
        "reminded": reminded,
        "escalated": escalated,
        "closed": closed,
        "cleared": cleared,
        "cleared_pending": cleared_pending,
        "ack_requested": bool(args.ack and found),
        "ack_moved": ack_moved,
        "ack_receipt_errors": ack_receipt_errors,
        "ack_receipt_status": ack_receipt_status,
        "ack_operation_error": ack_operation_error,
        "ack_flush_error": ack_flush_error,
        "note": prompts.WAIT_TIMEOUT_NOTE if (not found and not closed) else "",
    }
    if args.yaml:
        print(yaml.safe_dump(result, allow_unicode=True, sort_keys=False), end="")
    else:
        print(_text(result))
        if cleared_pending:
            print(prompts.WAIT_UNCLEARED_NOTE)
        if escalated and not closed:
            print(prompts.WAIT_ESCALATED_PREFIX + ", ".join(
                f"{e['id']}->{{{','.join(e['alive']) or 'none'}}} reminders={e['reminders']} pending_host={str(e['pending_host']).lower()}"
                for e in escalated
            ))
            print(prompts.WAIT_ESCALATED_NOTE)
    if closed:
        return 3
    if cleared_pending:
        return 4
    return 0 if found else 2
