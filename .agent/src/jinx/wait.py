"""Wait for JINX mail replies with one command instead of hand-written polling scripts."""

import argparse
import os
import sys
import time
from pathlib import Path

import yaml
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from . import mail, prompts
from .pathutil import relative_posix
from .config import (
    MAIL_NUDGE_TTL_S, MAIL_NUDGE_MAX, AWAIT_TIMEOUT_S, AWAIT_POLL_S,
    AWAIT_NUDGE_EVERY_S,
)

KINDS = ("any", "tell", "ask", "reply")


def _office(agent_dir: Path) -> mail.Office:
    agent_dir = Path(agent_dir)
    root = Path(os.environ.get("JINX_PROJECT_ROOT") or agent_dir.parent).resolve()
    ipc = Path(os.environ.get("JINX_IPC_DIR") or (agent_dir / "ipc"))
    label = relative_posix(ipc, root)
    rel_agent = relative_posix(agent_dir, root)
    return mail.Office(ipc, label=label, cmd=mail.jinx_command(rel_agent))


def _target_session(office: mail.Office, explicit: Optional[str]) -> mail.Session:
    named = (explicit or os.environ.get("JINX_SESSION") or "").strip()
    if named:
        return office.session(named)
    active = [s for s in office.session_ids() if office.alive(s)]
    if len(active) == 1:
        return office.session(active[0])
    raise ValueError(prompts.WAIT_SESSION_REQUIRED.format(candidates=(", ".join(active) or "none")))


def _awaiting_ids(session: mail.Session) -> Set[str]:
    state = session._mail_state()
    value = state.get("awaiting")
    return set(value) if isinstance(value, dict) else set()


def _is_reply(env: mail.Envelope) -> bool:
    """A message that answers an ask: the same rule the digest and ``await_reply`` close on (mail.closes_ask)."""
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


def _matches(msg: mail.Message, args: argparse.Namespace, awaiting: Set[str]) -> bool:
    env = msg.env
    if args.sender and env.frm != args.sender:
        return False
    if args.kind != "any" and env.kind != args.kind:
        if not (args.kind == "reply" and mail.closes_ask(env)):
            return False
    if args.for_id:
        return env.id == args.for_id or _resolved_id(env) == args.for_id
    if awaiting:
        return _resolved_id(env) in awaiting or env.id in awaiting
    return True


def _scan(session: mail.Session) -> List[Tuple[Path, mail.Message]]:
    found: List[Tuple[Path, mail.Message]] = []
    for folder in (session.new, session.cur):
        try:
            names = sorted(e.name for e in os.scandir(folder) if e.name.endswith(".yaml"))
        except OSError:
            continue
        for name in names:
            try:
                stamp = int(name.split("-", 1)[0])
                env = mail.parse_envelope((folder / name).read_bytes())
                expired = env.expires_at <= time.time()
            except (ValueError, OSError, mail.InvalidMail):
                continue
            if expired:
                continue
            found.append((folder, mail.Message(name=name, env=env, sent_ns=stamp)))
    return found


def _clear_await(session: mail.Session, matched: Sequence[Tuple[Path, mail.Message]]) -> List[str]:
    from . import scope
    with scope.step_lock(session.dir / scope.LOCK_NAME, timeout=1.0) as held:
        if not held:
            return []
        return _clear_await_unlocked(session, matched)


def _clear_await_unlocked(session: mail.Session, matched: Sequence[Tuple[Path, mail.Message]]) -> List[str]:
    state = session._mail_state()          # re-read under the lock
    awaiting = state.get("awaiting")
    if not isinstance(awaiting, dict):
        return []
    cleared: List[str] = []
    for _folder, msg in matched:
        mid = _resolved_id(msg.env) or msg.env.id
        if mid in awaiting:
            awaiting.pop(mid, None)
            cleared.append(mid)
    if not cleared:
        return []
    if awaiting:
        state["awaiting"] = awaiting
    else:
        state.pop("awaiting", None)
    mail.atomic_write(session.dir / "mail.yaml", mail.dump_yaml(state))
    return cleared


def _close_finished(session: mail.Session, office: mail.Office, ids: Iterable[str]) -> List[Dict[str, Any]]:
    state = session._mail_state()
    awaiting = state.get("awaiting")
    if not isinstance(awaiting, dict):
        return []
    closed: List[Dict[str, Any]] = []
    for mid in ids:
        info = awaiting.get(mid)
        if not isinstance(info, dict):
            continue
        targets = [t for t in (info.get("to") or []) if isinstance(t, str)]
        if not targets or any(office.alive(t) for t in targets):
            continue
        awaiting.pop(mid, None)
        closed.append({"id": mid, "to": targets, "summary": str(info.get("summary") or ""),
                       "closed": mail.utc_iso(), "outcome": "terminal_no_reply"})
    if closed:
        if awaiting:
            state["awaiting"] = awaiting
        else:
            state.pop("awaiting", None)
        mail.atomic_write(session.dir / "mail.yaml", mail.dump_yaml(state))
    return closed


def _remind(session: mail.Session, office: mail.Office, ids: Iterable[str]) -> List[str]:
    state = session._mail_state()
    awaiting = state.get("awaiting")
    if not isinstance(awaiting, dict):
        return []
    ttl = MAIL_NUDGE_TTL_S
    max_nudges = MAIL_NUDGE_MAX
    now = time.time()
    sent: List[str] = []
    for mid in ids:
        info = awaiting.get(mid)
        if not isinstance(info, dict):
            continue
        reminders = int(info.get("reminders") or 0)
        if reminders >= max_nudges:
            continue
        since = info.get("sent")
        try:
            age = now - mail.parse_iso(since) if isinstance(since, str) else ttl
        except Exception:
            age = ttl
        if age < ttl:
            continue
        targets = [t for t in (info.get("to") or []) if isinstance(t, str) and office.alive(t)]
        if not targets:
            continue
        session.send(targets, "tell", prompts.MAIL_REMINDER_SUMMARY.format(mid=mid), re=mid, body={
            "STATUS": "waiting",
            "DONE": f"Asked {mid}: {str(info.get('summary', ''))[:120]}",
            "NOW": prompts.MAIL_REMINDER_NOW,
            "BLOCKED": prompts.MAIL_REMINDER_BLOCKED,
            "NEXT": prompts.MAIL_REMINDER_NEXT.format(mid=mid),
            "FILES": "none",
            "EVIDENCE": f"awaiting since {since}, reminders={reminders}",
        })
        info["reminders"] = reminders + 1
        info["last_nudge"] = mail.utc_iso()
        awaiting[mid] = info
        sent.append(mid)
    if sent:
        state["awaiting"] = awaiting
        mail.atomic_write(session.dir / "mail.yaml", mail.dump_yaml(state))
    return sent


def _record(session: mail.Session, folder: Path, msg: mail.Message) -> Dict[str, Any]:
    env = msg.env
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
    if result.get("closed"):
        lines = [prompts.WAIT_TEXT_CLOSED.format(count=len(result["closed"]), session=result["session"])]
        for item in result["closed"]:
            lines.append(prompts.WAIT_TEXT_TERMINAL.format(
                id=item["id"], to=",".join(item["to"]), outcome=item["outcome"], summary=item["summary"]
            ))
        lines.append(prompts.WAIT_TERMINAL_CLOSE_NOTE)
        if result.get("reminded"):
            lines.append(prompts.WAIT_TEXT_REMINDERS.format(ids=", ".join(result["reminded"])))
        return "\n".join(lines)
    if not result["matched"]:
        return prompts.WAIT_TEXT_TIMEOUT.format(timeout=int(result["timeout"]), session=result["session"])
    lines = [prompts.WAIT_TEXT_MATCHED.format(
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


def add_wait_arguments(
    parser: argparse.ArgumentParser, *, include_session: bool = True, include_yaml: bool = True,
    timeout_default: Optional[float] = None, poll_default: Optional[float] = None,
) -> None:
    """Register the wait-mode options; the top-level CLI reuses this contract."""
    parser.add_argument("--wait", "--await-reply", dest="wait_mode", action="store_true",
                        help=prompts.CLI_TEXT['cli.wait_mail_reply_without'])
    if include_session:
        parser.add_argument("--session", default=None)
    parser.add_argument("--for", dest="for_id", default=None, metavar="MSGID",
                        help=prompts.CLI_TEXT['cli.wait_message_id_wait'])
    parser.add_argument("--from", dest="sender", default=None, metavar="SID",
                        help=prompts.CLI_TEXT['cli.wait_only_match_mail'])
    parser.add_argument("--kind", choices=KINDS, default="any",
                        help=prompts.CLI_TEXT['cli.wait_only_match_mail_2'])
    parser.add_argument("--timeout", type=float, default=timeout_default,
                        help=prompts.CLI_TEXT['cli.wait_seconds_wait_0'])
    parser.add_argument("--poll", "--interval", dest="interval", type=float, default=poll_default,
                        help=prompts.CLI_TEXT['cli.wait_seconds_between_mailbox'])
    parser.add_argument("--ack", action="store_true",
                        help=prompts.CLI_TEXT['cli.wait_consume_matched_mail'])
    parser.add_argument("--no-ack", dest="ack", action="store_false",
                        help=prompts.CLI_TEXT['cli.keep_matched_mail_unread'])
    parser.add_argument("--remind", action="store_true",
                        help=prompts.CLI_TEXT['cli.wait_send_bounded_reminders'])
    parser.add_argument("--close-finished", dest="close_finished", action="store_true",
                        help=prompts.CLI_TEXT['cli.wait_timeout_close_awaits'])
    if include_yaml:
        parser.add_argument("--yaml", action="store_true", help=prompts.CLI_TEXT['team.print_structured_yaml_output'])
    parser.set_defaults(ack=False)


def wait_main(argv: Sequence[str], agent_dir: Path) -> int:
    if any(str(arg) == "--json" or str(arg).startswith("--json=") for arg in argv):
        print(prompts.WAIT_JSON_REFUSAL, file=sys.stderr)
        return 2
    ap = argparse.ArgumentParser(prog="jinx.py", add_help=False)
    add_wait_arguments(ap)
    args, _ = ap.parse_known_args(list(argv))
    if not args.wait_mode:
        print(prompts.WAIT_USAGE_REFUSAL)
        return 1

    timeout = args.timeout if args.timeout is not None else AWAIT_TIMEOUT_S
    interval = args.interval if args.interval is not None else AWAIT_POLL_S
    # timeout<=0 means wait forever (no human babysitting)
    timeout = float(timeout)
    interval = min(30.0, max(0.2, float(interval)))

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
    if found:
        if args.ack:
            session.ack([m for _folder, m in found])
        answered = {_resolved_id(m.env) or m.env.id for _folder, m in found}
        for attempt in range(3):
            cleared = _clear_await(session, found)
            if cleared or not (answered & _awaiting_ids(session)):
                break                                  # cleared, or nothing was left to clear
            # Clearing takes the session's step lock; while another call holds it, _clear_await returns []
            # without saying why. Reading the state again is what tells "nothing to clear" from "not yet".
            time.sleep(0.1 * (attempt + 1))
        cleared_pending = bool(answered & _awaiting_ids(session)) and not cleared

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
                    targets = [t for t in (info.get("to") or []) if isinstance(t, str)]
                    alive = [t for t in targets if office.alive(t)]
                    if not alive and targets:
                        closed.extend(_close_finished(session, office, [mid]))
                        continue
                    pending_host = _pending_host(office, targets)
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
