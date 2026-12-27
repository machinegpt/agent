# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Runtime command dispatch and delegation for JINX.

Argument definitions live in :mod:`jinx.cli_parser`; this module translates
parsed invocations into domain operations while preserving the public CLI
entry point and its compatibility imports.
"""

import contextlib
import logging
import os
import sys

from . import errors
from .cli_parser import (
    add_peek_arguments, add_close_arguments, add_export_arguments, add_wait_arguments,
    build_runtime_parser, parse_peek_args, parse_close_args, parse_export_args, parse_wait_args,
    build_knowledge_parser, parse_knowledge_args, build_install_parser, parse_install_args,
)
from . import export, mail, prompts, runner, scope, sessions, team, wait
from .state import AGENT_DIR

# Setup a dedicated stderr logger for internal CLI logs
logger = logging.getLogger("jinx.cli")

def main() -> None:
    """Parses command-line arguments and invokes the JINX cognitive loop."""
    # Keep system logs on stderr so stdout remains available for progress markers.
    logging.basicConfig(
        level=logging.INFO,
        format=prompts.CLI_LOG_FORMAT,
        stream=sys.stderr
    )

    parser = build_runtime_parser()
    args = parser.parse_args()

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
    if args.supervise:
        if not args.parent:
            logger.error(prompts.CLI_SUPERVISE_PARENT_REQUIRED)
            sys.exit(2)
        from . import supervision
        office = sessions._office()
        if args.supervise_action == "watch":
            sys.exit(supervision.run_watchdog_daemon(office, args.parent))
        sys.exit(supervision.command_main(
            office, args.parent, args.supervise_worker, args.supervise_action,
            actor_sid=args.session, reason=args.supervise_reason, observer_kind=args.observer_kind,
        ))

    task_str: str = " ".join(args.task).strip()

    # Retry cleanup left behind by a process crash after a swarm was fully
    # accepted. Never sweep the session explicitly requested by this invocation.
    if sessions.enabled():
        try:
            from . import swarm_cleanup
            office = sessions._office()
            excluded_sid = (args.session or os.environ.get("JINX_SESSION") or "").strip() or None
            swept = swarm_cleanup.cleanup_stale_completed_root_swarms(
                office, sessions.project_root(), exclude_sid=excluded_sid,
            )
            if swept.get("removed"):
                logger.info(
                    "Retried cleanup for %s stale completed JINX swarm(s)", swept["removed"],
                )
        except Exception:
            # Cleanup is maintenance and must never prevent a new user task.
            logger.warning("Could not run stale completed-swarm cleanup", exc_info=True)

    for option, value in (("--join", args.join), ("--parent", args.parent)):
        if value and not sessions.enabled():
            logger.error(prompts.CLI_OPTION_NEEDS_SESSIONS, option)
            sys.exit(1)
    if args.split_worker and (not args.parent or not task_str or args.join or not sessions.enabled()):
        logger.error(prompts.CLI_SPLIT_NEEDS_SESSIONS)
        sys.exit(1)

    # The step lock is held from here until the process ends: one call advances a session at a time.
    # Completed swarm cleanup must run only after this ExitStack releases the root
    # step lock; otherwise it could never safely remove the root session directory.
    cleanup_ctx = None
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
                logger.error(errors.LOG_MESSAGES['cli.s'], e)
                sys.exit(1)
            runner.bind_session(ctx)
            cleanup_ctx = ctx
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
            runner.bind_shared_profile()
            print(sessions.describe_shared(), flush=True)    # JINX_SESSIONS=0: the line is there in every mode

        is_resuming = runner.RUN_STATE_PATH.exists()

        if not task_str and not is_resuming and sessions.enabled():
            # Idle session with no claimed root-DAG assignment; no implicit peer join is performed.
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
            logger.warning(errors.LOG_MESSAGES['cli.jinx_session_execution_interrupted'])
            sys.exit(1)
        except Exception as e:
            logger.critical(errors.LOG_MESSAGES['cli.unexpected_runtime_exception_encountered'], e, exc_info=True)
            sys.exit(1)

    # A completed root swarm is now outside its session step lock. Remove only
    # this root's fully accepted JINX sessions, scratch namespace and integrated
    # clean worktrees. Interrupted, failed, unresolved, or worker sessions remain
    # available for recovery. Permanent repository tests and deliverables are not
    # part of the scratch namespace and are never deleted here.
    if cleanup_ctx is not None:
        try:
            from . import swarm_cleanup
            cleanup_result = swarm_cleanup.cleanup_completed_root_swarm(cleanup_ctx)
            if cleanup_result.get("root_session_removed"):
                logger.info(
                    "Removed completed JINX swarm %s: workers=%s scratch=%s worktrees=%s",
                    cleanup_ctx.sid,
                    cleanup_result.get("worker_sessions_removed", 0),
                    cleanup_result.get("scratch_namespaces_removed", 0),
                    cleanup_result.get("worktrees_removed", 0),
                )
                if cleanup_result.get("native_cleanup_reason"):
                    logger.warning(
                        "JINX IPC cleanup completed for %s, but native editor session deletion was not confirmed: %s",
                        cleanup_ctx.sid, cleanup_result["native_cleanup_reason"],
                    )
        except Exception:
            # Cleanup is best-effort after accepted results are safely integrated;
            # a cleanup failure must not turn a successful project task into a failure.
            logger.warning("Could not clean completed JINX swarm %s", cleanup_ctx.sid, exc_info=True)

if __name__ == "__main__":
    main()
