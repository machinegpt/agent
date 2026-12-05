# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX End User License Agreement (EULA): the LICENSE.md file
# at the root of the JINX repository (https://github.com/machinegpt/agent), and in the `.agent` folder of
# a project where JINX is installed. It is free for personal, educational and non-commercial use,
# including non-commercial research; commercial use needs a commercial license (section 2 of the EULA).
# ==============================================================================
"""Command-line parsing interface and runner delegation module for JINX."""

import argparse
import contextlib
import logging
import os
import sys

from . import export, mail, prompts, runner, scope, sessions, team, wait
from .state import AGENT_DIR

# Setup a dedicated stderr logger for internal CLI logs
logger = logging.getLogger("jinx.cli")


def main() -> None:
    """Parses command-line arguments and invokes the JINX cognitive loop."""
    # Keep system logs on stderr so stdout remains available for progress markers.
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
        stream=sys.stderr
    )

    parser = argparse.ArgumentParser(
        description="JINX Sovereign Agent CLI (Firmware Mode)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "task",
        nargs="*",
        help="The specific task description or objective for the agent to resolve."
    )
    parser.add_argument(
        "--min",
        type=int,
        default=None,
        help="Override the minimum loop iteration rounds (loop.min) specified in JINX.yaml."
    )
    parser.add_argument(
        "--session",
        default=None,
        help="Session to resume (several JINX sessions can run in one project at the same time). "
             "Every call prints its id on the [JINX_SESSION] line; JINX_SESSION in the environment "
             "does the same. With a task, names the new session. Not needed while JINX recognises "
             "the calling editor (the [JINX_SESSION] line says when)."
    )
    parser.add_argument(
        "--join",
        default=None,
        metavar="SESSION",
        help="Start a new session as a helper of another one: it joins that session's team (mail to 'room' "
             "reaches both) and is briefed once about what the other has done. The task is optional."
    )
    parser.add_argument(
        "--peek",
        nargs="?",
        const="*",
        default=None,
        metavar="SESSION",
        help="Look at the other sessions without joining: with no id, a compact roster; add --all for every "
             "working, silent and finished session; with an id, see its task and changes. Changes nothing."
    )
    parser.add_argument(
        "--parent",
        default=None,
        metavar="SESSION",
        help="Start a new session as a run inside another one: this call is made from a tool call of SESSION. JINX "
             "finds that out by itself when it can (JINX_PARENT in the environment does the same); this says it "
             "when it cannot. Nesting and child count have no runtime ceiling by default; a child is closed with its parent."
    )
    parser.add_argument("--split-worker", action="store_true",
                        help="Claim the next ready task from the --parent session's validated split plan.")
    parser.add_argument(
        "--close",
        nargs="*",
        default=None,
        metavar="SESSION",
        help="Close the named sessions, and the runs inside them, without running anything (with JINX_SESSIONS=0 "
             "and no id: the one shared run). A session that is still alive needs --force."
    )
    parser.add_argument("--force", action="store_true",
                        help="With --close: close a session that is still alive. With JINX_SESSIONS=0 and a task: "
                             "replace the run that is waiting for its tool batch.")
    parser.add_argument("--all", action="store_true", help=prompts.TEAM_PEEK_ALL_HELP)
    parser.add_argument("--diff", action="store_true", help="With --peek <id>: also show the changes themselves.")
    parser.add_argument("--full", action="store_true",
                        help="With --peek <id>: no line limits (the output is still cut at 400,000 characters).")
    parser.add_argument(
        "--export",
        nargs="*",
        default=None,
        metavar="SESSION",
        help="Collect the rounds of the named sessions (all of them with none named) into one .mbox that "
             "`git am` applies, one commit per round, and a .yaml that records them. Changes nothing in the project."
    )
    parser.add_argument("--out", default=None, help="With --export: the folder to write to (default: .agent/export).")
    parser.add_argument("--wait", "--await-reply", dest="await_reply", action="store_true",
                        help="Wait for mail/reply without hand-written polling scripts. Flushes outbox; default timeout 0 = wait forever.")
    parser.add_argument("--for", dest="await_for", default=None, metavar="MSGID",
                        help="With --wait: message id to wait for; otherwise any matching awaited mail.")
    parser.add_argument("--timeout", type=float, default=float(os.getenv("JINX_AWAIT_TIMEOUT_S", "0")),
                        help="With --wait: seconds to wait; 0 means forever (default: JINX_AWAIT_TIMEOUT_S or 0).")
    parser.add_argument("--poll", type=float, default=float(os.getenv("JINX_AWAIT_POLL_S", "2")),
                        help="With --wait: seconds between mailbox checks (clamped to 0.2..30).")
    parser.add_argument("--from", dest="await_from", default=None, metavar="SID",
                        help="With --wait: only match mail from this session.")
    parser.add_argument("--kind", choices=("any", "tell", "ask", "reply"), default="any",
                        help="With --wait: only match this mail kind.")
    parser.add_argument("--interval", type=float, default=None,
                        help="Alias of --poll.")
    parser.add_argument("--ack", action="store_true",
                        help="With --wait: consume the matched mail and clear the await entry.")
    parser.add_argument("--no-ack", dest="ack", action="store_false",
                        help="Keep matched mail unread (the default).")
    parser.add_argument("--remind", action="store_true",
                        help="With --wait: send bounded reminders to live targets (TTL/max env-controlled).")
    parser.add_argument("--close-finished", action="store_true",
                        help="With --wait: on timeout, close awaits whose targets are finished; records terminal no-reply, not approval.")

    args = parser.parse_args()

    if args.peek is not None:
        sys.exit(team.peek_main(sys.argv[1:], AGENT_DIR))
    if args.export is not None:
        sys.exit(export.export_main(sys.argv[1:], AGENT_DIR))
    if args.close is not None:
        sys.exit(scope.close_main(sys.argv[1:], AGENT_DIR))
    if args.await_reply:
        if not sessions.enabled():
            logger.error(prompts.CLI_WAIT_NEEDS_SESSIONS)
            sys.exit(1)
        sys.exit(wait.wait_main(sys.argv[1:], AGENT_DIR))

    task_str: str = " ".join(args.task).strip()

    for option, value in (("--join", args.join), ("--parent", args.parent)):
        if value and not sessions.enabled():
            logger.error(prompts.CLI_OPTION_NEEDS_SESSIONS, option)
            sys.exit(1)
    if args.split_worker and (not args.parent or not task_str or args.join or not sessions.enabled()):
        logger.error(prompts.CLI_SPLIT_NEEDS_SESSIONS)
        sys.exit(1)

    # The step lock is held from here until the process ends: one call advances a session at a time.
    with contextlib.ExitStack() as stack:
        if sessions.enabled():
            # Every session has a directory of its own for the request, the response, the run state
            # and the manifest, so a second editor cannot overwrite the first one's files. The
            # runner reads its paths from the module, which is why they are rebound here.
            try:
                ctx = sessions.open_session(
                    task_str or None, args.session or os.environ.get("JINX_SESSION") or None, join=args.join,
                    parent=args.parent, ambient=not args.session and bool(os.environ.get("JINX_SESSION")),
                    hold=stack, split_worker=args.split_worker)
            except scope.Refused as e:
                print(prompts.CLI_REFUSED_PREFIX + str(e), flush=True)         # no [JINX_SESSION] line: no run was started
                sys.exit(3)
            except scope.Busy as e:
                # Taken before anything is written to the session, so this call has changed nothing.
                print(prompts.CLI_SESSION_BUSY.format(session=e.sid), flush=True)
                sys.exit(3)
            except scope.Closed as e:
                print(prompts.CLI_CLOSED_PREFIX + str(e), flush=True)
                sys.exit(1)
            except sessions.SessionError as e:
                logger.error("%s", e)
                sys.exit(1)
            runner.bind_session(ctx)
            print(sessions.describe(ctx), flush=True)
        else:
            # With sessions disabled every CLI invocation advances the same three YAML IPC files. Serialize the
            # entire transition (including the overwrite refusal) so two editor callbacks cannot consume or replace
            # the same response concurrently. The OS lock is released even when the process is interrupted.
            shared_lock = stack.enter_context(scope.step_lock(
                runner.RUN_STATE_PATH.parent / ".shared-run.step.lock", timeout=0.0,
            ))
            if not shared_lock:
                print(prompts.SCOPE_SHARED_RUN_BUSY, flush=True)
                sys.exit(3)
            why = sessions.shared_refusal(runner.RUN_STATE_PATH, task_str, args.force)
            if why:
                print(prompts.CLI_REFUSED_PREFIX + str(why), flush=True)       # before the [JINX_SESSION] line: no run was started
                sys.exit(3)
            print(sessions.describe_shared(), flush=True)    # JINX_SESSIONS=0: the line is there in every mode

        is_resuming = runner.RUN_STATE_PATH.exists()

        if not task_str and not is_resuming and sessions.enabled():
            # Idle agent with no task: session.open_session may have auto-joined an active peer.
            try:
                task_str = str(runner.SESSION.session.card().get("task") or "").strip() if runner.SESSION else ""
            except Exception:
                task_str = ""

        if not task_str and not is_resuming:
            logger.error(prompts.CLI_TASK_REQUIRED)
            sys.exit(1)

        try:
            runner.run(task_str if task_str else None, args.min)
        except KeyboardInterrupt:
            logger.warning("\n[JINX] Session execution interrupted by user.")
            sys.exit(1)
        except Exception as e:
            logger.critical("Unexpected runtime exception encountered: %s", e, exc_info=True)
            sys.exit(1)


if __name__ == "__main__":
    main()
