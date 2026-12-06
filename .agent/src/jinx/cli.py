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
from .config import AWAIT_TIMEOUT_S, AWAIT_POLL_S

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
        description=prompts.CLI_TEXT['cli.jinx_sovereign_agent_cli'],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "task",
        nargs="*",
        help=prompts.CLI_TEXT['cli.specific_task_description_or']
    )
    parser.add_argument("--context-cache-read", default=None, metavar="PATH",
                        help=prompts.FILE_CACHE_CLI_READ_HELP)
    parser.add_argument("--context-cache-map", nargs="?", const="", default=None, metavar="SUBSTRING",
                        help=prompts.FILE_CACHE_CLI_MAP_HELP)
    parser.add_argument("--context-cache-status", action="store_true",
                        help=prompts.FILE_CACHE_CLI_STATUS_HELP)
    parser.add_argument("--context-cache-start-line", type=int, default=None,
                        help=prompts.FILE_CACHE_CLI_LINE_HELP)
    parser.add_argument("--context-cache-end-line", type=int, default=None,
                        help=prompts.FILE_CACHE_CLI_LINE_HELP)
    parser.add_argument(
        "--min",
        type=int,
        default=None,
        help=prompts.CLI_TEXT['cli.override_minimum_loop_iteration']
    )
    parser.add_argument(
        "--session",
        default=None,
        help=prompts.CLI_TEXT['cli.session_resume_several_jinx']
    )
    parser.add_argument(
        "--join",
        default=None,
        metavar="SESSION",
        help=prompts.CLI_TEXT['cli.start_new_session_as']
    )
    parser.add_argument(
        "--parent", default=None, metavar="SESSION",
        help=prompts.CLI_TEXT['cli.start_new_session_as_2'],
    )
    parser.add_argument("--split-worker", action="store_true",
                        help=prompts.CLI_TEXT['cli.claim_next_ready_task'])
    team.add_peek_arguments(parser, include_advanced=False, include_yaml=False)
    scope.add_close_arguments(parser)
    export.add_export_arguments(parser)
    wait.add_wait_arguments(
        parser, include_session=False, include_yaml=False,
        timeout_default=AWAIT_TIMEOUT_S, poll_default=AWAIT_POLL_S,
    )

    args = parser.parse_args()

    cache_requested = (
        args.context_cache_read is not None or args.context_cache_map is not None
        or args.context_cache_status or args.context_cache_start_line is not None
        or args.context_cache_end_line is not None
    )
    if cache_requested:
        other_modes = any((
            args.task, args.session, args.join, args.parent, args.peek is not None,
            args.split_worker, args.close is not None, args.export is not None,
            args.wait_mode,
        ))
        if other_modes:
            parser.error(prompts.FILE_CACHE_STANDALONE_REQUIRED)
        from . import filecache
        root = sessions.project_root()
        selected = sum((args.context_cache_read is not None, args.context_cache_map is not None,
                        args.context_cache_status))
        if selected != 1:
            parser.error(prompts.FILE_CACHE_ONE_MODE_REQUIRED)
        if args.context_cache_read is not None:
            sys.exit(filecache.read_main(
                args.context_cache_read, root=root,
                start_line=args.context_cache_start_line, end_line=args.context_cache_end_line,
            ))
        if args.context_cache_start_line is not None or args.context_cache_end_line is not None:
            parser.error(prompts.FILE_CACHE_LINE_READ_ONLY)
        if args.context_cache_map is not None:
            sys.exit(filecache.map_main(root, args.context_cache_map))
        sys.exit(filecache.status_main(root))

    if args.peek is not None:
        sys.exit(team.peek_main(sys.argv[1:], AGENT_DIR))
    if args.export is not None:
        sys.exit(export.export_main(sys.argv[1:], AGENT_DIR))
    if args.close is not None:
        sys.exit(scope.close_main(sys.argv[1:], AGENT_DIR))
    if args.wait_mode:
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
                logger.error(prompts.LOG_MESSAGES['cli.s'], e)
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
            logger.warning(prompts.LOG_MESSAGES['cli.jinx_session_execution_interrupted'])
            sys.exit(1)
        except Exception as e:
            logger.critical(prompts.LOG_MESSAGES['cli.unexpected_runtime_exception_encountered'], e, exc_info=True)
            sys.exit(1)


if __name__ == "__main__":
    main()
