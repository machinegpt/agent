# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Canonical command-line parser definitions and runtime delegation for JINX.

All argparse construction, option names, defaults, and help wiring live here.
Command modules own their execution logic and obtain parsed arguments through
these factories, preventing editor/CLI entry points from drifting apart.
"""

import argparse
import contextlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Callable, Optional, Sequence

from . import errors
from . import export, hostdrive, mail, prompts, runner, scope, sessions, team, wait
from .state import AGENT_DIR
from .config import (
    AWAIT_TIMEOUT_S, AWAIT_POLL_S,
    KNOWLEDGE_SEARCH_LIMIT, KNOWLEDGE_BUDGET_CHARS, KNOWLEDGE_INJECT_LIMIT,
    TEAM_STALLED_MIN_AGE_S,
)

# Setup a dedicated stderr logger for internal CLI logs
logger = logging.getLogger("jinx.cli")


def add_peek_arguments(parser: argparse.ArgumentParser) -> None:
    """Define the CLI contract for listing peer sessions and inspecting stalled requests."""
    parser.add_argument("--peek", nargs="?", const="*", default=None, metavar="SESSION",
                        help=prompts.CLI_TEXT["cli.look_at_other_sessions"])
    parser.add_argument("--all", action="store_true", help=prompts.TEAM_PEEK_ALL_HELP)
    parser.add_argument("--diff", action="store_true", help=prompts.CLI_TEXT["cli.peek_id_also_show"])
    parser.add_argument("--full", action="store_true", help=prompts.CLI_TEXT["cli.peek_id_no_line"])
    parser.add_argument("--stalled", action="store_true", help=prompts.CLI_TEXT["cli.peek_stalled_sessions"])
    parser.add_argument("--min-age", type=float, default=TEAM_STALLED_MIN_AGE_S,
                        help=prompts.CLI_TEXT["cli.peek_minimum_stalled_age"])
    parser.add_argument("--resume-cmds", action="store_true",
                        help=prompts.CLI_TEXT["cli.peek_print_resume_commands"])
    parser.add_argument("--yaml", action="store_true",
                        help=prompts.CLI_TEXT["team.print_structured_yaml_output"])


def add_close_arguments(parser: argparse.ArgumentParser) -> None:
    """Define the single CLI contract for closing sessions."""
    parser.add_argument("--close", nargs="*", default=None, metavar="SESSION",
                        help=prompts.CLI_TEXT["cli.close_named_sessions_runs"])
    parser.add_argument("--force", action="store_true",
                        help=prompts.CLI_TEXT["cli.close_close_session_still"])


def add_export_arguments(parser: argparse.ArgumentParser) -> None:
    """Define the single CLI contract for exporting session rounds."""
    parser.add_argument("--export", nargs="*", default=None, metavar="SESSION",
                        help=prompts.CLI_TEXT["cli.collect_rounds_named_sessions"])
    parser.add_argument("--out", default=None,
                        help=prompts.CLI_TEXT["cli.export_folder_write_default"])


def add_wait_arguments(
    parser: argparse.ArgumentParser, *, include_session: bool = True, include_yaml: bool = True,
    timeout_default: Optional[float] = None, poll_default: Optional[float] = None,
) -> None:
    """Define the single CLI contract for waiting on peer mail."""
    parser.add_argument("--wait", "--await-reply", dest="wait_mode", action="store_true",
                        help=prompts.CLI_TEXT["cli.wait_mail_reply_without"])
    if include_session:
        parser.add_argument("--session", default=None,
                            help=prompts.CLI_TEXT["cli.session_resume_several_jinx"])
    parser.add_argument("--for", dest="for_id", default=None, metavar="MSGID",
                        help=prompts.CLI_TEXT["cli.wait_message_id_wait"])
    parser.add_argument("--from", dest="sender", default=None, metavar="SID",
                        help=prompts.CLI_TEXT["cli.wait_only_match_mail"])
    parser.add_argument("--kind", choices=mail.KINDS, default="any",
                        help=prompts.CLI_TEXT["cli.wait_only_match_mail_2"])
    parser.add_argument("--timeout", type=float, default=timeout_default,
                        help=prompts.CLI_TEXT["cli.wait_seconds_wait_0"])
    parser.add_argument("--poll", "--interval", dest="interval", type=float, default=poll_default,
                        help=prompts.CLI_TEXT["cli.wait_seconds_between_mailbox"])
    parser.add_argument("--ack", action="store_true",
                        help=prompts.CLI_TEXT["cli.wait_consume_matched_mail"])
    parser.add_argument("--no-ack", dest="ack", action="store_false",
                        help=prompts.CLI_TEXT["cli.keep_matched_mail_unread"])
    parser.add_argument("--remind", action="store_true",
                        help=prompts.CLI_TEXT["cli.wait_send_bounded_reminders"])
    parser.add_argument("--close-finished", dest="close_finished", action="store_true",
                        help=prompts.CLI_TEXT["cli.wait_timeout_close_awaits"])
    if include_yaml:
        parser.add_argument("--yaml", action="store_true",
                            help=prompts.CLI_TEXT["team.print_structured_yaml_output"])
    parser.set_defaults(ack=False)


def build_runtime_parser() -> argparse.ArgumentParser:
    """Build the main runtime parser. All JINX CLI options are declared here."""
    parser = argparse.ArgumentParser(
        description=prompts.CLI_TEXT["cli.jinx_sovereign_agent_cli"],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("task", nargs="*",
                        help=prompts.CLI_TEXT["cli.specific_task_description_or"])
    parser.add_argument("--min", type=int, default=None,
                        help=prompts.CLI_TEXT["cli.override_minimum_loop_iteration"])
    parser.add_argument("--session", default=None,
                        help=prompts.CLI_TEXT["cli.session_resume_several_jinx"])
    parser.add_argument("--join", default=None, metavar="SESSION",
                        help=prompts.CLI_TEXT["cli.start_new_session_as"])
    parser.add_argument("--parent", default=None, metavar="SESSION",
                        help=prompts.CLI_TEXT["cli.start_new_session_as_2"])
    parser.add_argument("--split-worker", action="store_true",
                        help=prompts.CLI_TEXT["cli.claim_next_ready_task"])
    parser.add_argument("--supervise", action="store_true", help=prompts.CLI_TEXT["cli.supervise_team_state"])
    parser.add_argument("--supervise-worker", default=None, metavar="SESSION", help=prompts.CLI_TEXT["cli.supervise_worker_session"])
    parser.add_argument("--supervise-action", choices=("inspect", "recover", "promote-observer", "watch"), default="inspect", help=prompts.CLI_TEXT["cli.supervise_action"])
    parser.add_argument("--observer-kind", choices=("liveness", "loop", "communication"), default=None, help=prompts.CLI_TEXT["cli.supervise_observer_kind"])
    parser.add_argument("--supervise-reason", default="", help=prompts.CLI_TEXT["cli.supervise_reason"])
    add_peek_arguments(parser)
    add_close_arguments(parser)
    add_export_arguments(parser)
    add_wait_arguments(
        parser, include_session=False, include_yaml=False,
        timeout_default=AWAIT_TIMEOUT_S, poll_default=AWAIT_POLL_S,
    )
    return parser


def _parse_runtime_mode(
    argv: Sequence[str], configure: Callable[[argparse.ArgumentParser], None],
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog=prompts.CLI_PROGRAMS["runtime"], add_help=False)
    configure(parser)
    args, _unknown = parser.parse_known_args(list(argv))
    return args


def parse_peek_args(argv: Sequence[str]) -> argparse.Namespace:
    return _parse_runtime_mode(argv, add_peek_arguments)


def parse_close_args(argv: Sequence[str]) -> argparse.Namespace:
    return _parse_runtime_mode(argv, add_close_arguments)


def parse_export_args(argv: Sequence[str]) -> argparse.Namespace:
    return _parse_runtime_mode(argv, add_export_arguments)


def parse_wait_args(argv: Sequence[str]) -> argparse.Namespace:
    return _parse_runtime_mode(argv, add_wait_arguments)


def build_knowledge_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prompts.CLI_PROGRAMS["knowledge"],
        description=prompts.CLI_TEXT["knowledge.shared_cross_session_knowledge"],
    )
    sub = parser.add_subparsers(dest="command", required=True)
    apply_parser = sub.add_parser("apply", help=prompts.CLI_TEXT["knowledge.validate_apply_yaml_list"])
    apply_parser.add_argument("--file", default="-",
                              help=prompts.CLI_TEXT["knowledge.yaml_file_knowledge_ops"])
    apply_parser.add_argument("--yaml", action="store_true",
                              help=prompts.CLI_TEXT["knowledge.print_full_result_as"])
    search_parser = sub.add_parser("search", help=prompts.CLI_TEXT["knowledge.rank_knowledge_records"])
    search_parser.add_argument("query", nargs="*",
                               help=prompts.CLI_TEXT["knowledge.task_or_question_search"])
    search_parser.add_argument("--limit", type=int, default=KNOWLEDGE_SEARCH_LIMIT,
                               help=prompts.CLI_TEXT["knowledge.result_limit"])
    search_parser.add_argument("--project", default="",
                               help=prompts.CLI_TEXT["knowledge.project_filter"])
    search_parser.add_argument("--component", default="",
                               help=prompts.CLI_TEXT["knowledge.component_filter"])
    search_parser.add_argument("--type", dest="types", action="append", default=[],
                               help=prompts.CLI_TEXT["knowledge.type_filter"])
    search_parser.add_argument("--status", dest="statuses", action="append", default=[],
                               help=prompts.CLI_TEXT["knowledge.status_filter"])
    search_parser.add_argument("--tag", dest="tags", action="append", default=[],
                               help=prompts.CLI_TEXT["knowledge.tag_filter"])
    search_parser.add_argument("--yaml", action="store_true",
                               help=prompts.CLI_TEXT["knowledge.print_structured_yaml_results"])
    get_parser = sub.add_parser("get", help=prompts.CLI_TEXT["knowledge.print_one_record_as"])
    get_parser.add_argument("id", help=prompts.CLI_TEXT["knowledge.record_id"])
    render_parser = sub.add_parser("render", help=prompts.CLI_TEXT["knowledge.show_block_would_be"])
    render_parser.add_argument("query", nargs="*",
                               help=prompts.CLI_TEXT["knowledge.task_or_question_search"])
    render_parser.add_argument("--budget", type=int, default=KNOWLEDGE_BUDGET_CHARS,
                               help=prompts.CLI_TEXT["knowledge.injection_budget"])
    render_parser.add_argument("--limit", type=int, default=KNOWLEDGE_INJECT_LIMIT,
                               help=prompts.CLI_TEXT["knowledge.injection_limit"])
    sub.add_parser("stats", help=prompts.CLI_TEXT["knowledge.counts_type_status"])
    sub.add_parser("path", help=prompts.CLI_TEXT["knowledge.print_store_path"])
    return parser


def parse_knowledge_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return build_knowledge_parser().parse_args(list(argv) if argv is not None else None)






def build_install_parser(kit_version: str) -> argparse.ArgumentParser:
    """Build the installer/doctor/knowledge dispatcher parser."""
    parser = argparse.ArgumentParser(
        prog=prompts.CLI_PROGRAMS["installer"],
        description=prompts.CLI_TEXT["install.install_jinx_into_project"],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=prompts.CLI_TEXT["install.two_commands_install_it"],
    )
    parser.add_argument("--version", action="version", version=prompts.CLI_VERSION_FORMAT.format(version=kit_version))
    sub = parser.add_subparsers(dest="cmd")
    install_parser = sub.add_parser("install", help=prompts.CLI_TEXT["install.put_jinx_into_project"])
    install_parser.add_argument("dir", nargs="?", default=".")
    install_parser.add_argument("--force", action="store_true",
                                help=prompts.CLI_TEXT["install.replace_runtime_files_even"])
    install_parser.add_argument("--claude-shell", choices=("bash", "powershell"), default=None,
                                help=prompts.CLI_TEXT["install.shell_claude_code_runs"])
    install_parser.add_argument("--agents-shell", choices=("bash", "powershell"), default=None,
                                help=prompts.CLI_TEXT["install.shell_agent_cli_runs"])
    doctor_parser = sub.add_parser("doctor", help=prompts.CLI_TEXT["install.check_project_can_run"])
    doctor_parser.add_argument("dir", nargs="?", default=".")
    drive_parser = sub.add_parser("drive", help=prompts.CLI_TEXT["install.drive_current_tool_batch"])
    drive_parser.add_argument("--project", default=".", help=prompts.CLI_TEXT["install.drive_project_root"])
    drive_parser.add_argument("--session", required=True, metavar="SESSION", help=prompts.CLI_TEXT["install.drive_session"])
    drive_parser.add_argument("--shell", required=True, choices=("bash", "powershell"), help=prompts.CLI_TEXT["install.drive_shell"])
    drive_parser.add_argument("--timeout", type=int, default=300, help=prompts.CLI_TEXT["install.drive_timeout"])
    recover_parser = sub.add_parser("recover", help=prompts.CLI_TEXT["recover.inspect_or_restore_checkpoints"])
    recover_group = recover_parser.add_mutually_exclusive_group(required=True)
    recover_group.add_argument("--list", dest="list_records", action="store_true", help=prompts.CLI_TEXT["recover.list_checkpoints"])
    recover_group.add_argument("--restore", metavar="ARTIFACT_ID", help=prompts.CLI_TEXT["recover.restore_checkpoint"])
    recover_parser.add_argument("--project", default=".", help=prompts.CLI_TEXT["recover.project_root"])
    knowledge_parser = sub.add_parser(
        "knowledge", help=prompts.CLI_TEXT["knowledge.shared_cross_session_knowledge"], add_help=False,
    )
    knowledge_parser.add_argument("knowledge_args", nargs=argparse.REMAINDER)
    return parser


def parse_install_args(
    argv: Sequence[str], kit_version: str,
) -> Optional[argparse.Namespace]:
    """Parse installer commands. Return None after printing help when no command is supplied."""
    parser = build_install_parser(kit_version)
    args = parser.parse_args(list(argv))
    if args.cmd is None:
        parser.print_help()
        return None
    return args


def build_host_adapter_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="jinx host-adapter")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("request", "response", "drive"):
        command_parser = commands.add_parser(command)
        command_parser.add_argument("--project", default=".")
        command_parser.add_argument("--session", required=True)
        command_parser.add_argument("--ipc-dir")
        if command == "drive":
            command_parser.add_argument(
                "--shell", required=True, choices=("bash", "powershell")
            )
            command_parser.add_argument(
                "--timeout", type=int, default=hostdrive.DEFAULT_TIMEOUT_SECONDS
            )
    return parser


def host_adapter_main(argv: Sequence[str]) -> int:
    """Parse host-adapter commands and delegate validated work to hostdrive."""
    args = build_host_adapter_parser().parse_args(list(argv))
    if args.ipc_dir:
        os.environ["JINX_IPC_DIR"] = args.ipc_dir
    project = Path(args.project)
    if args.command == "request":
        return hostdrive.read_pending_request(project, args.session)
    if args.command == "drive":
        return hostdrive.drive_tool_calls(
            project,
            args.session,
            args.shell,
            timeout_seconds=args.timeout,
        )

    from .config import CONFIG_VALUES

    max_document_bytes = CONFIG_VALUES["MAX_YAML_DOCUMENT_BYTES"]
    raw_response = sys.stdin.buffer.read(max_document_bytes + 1)
    if len(raw_response) > max_document_bytes:
        print(json.dumps(
            {
                "status": "blocked",
                "error": "model response exceeds the document size limit",
            },
            ensure_ascii=False,
        ))
        return 2
    try:
        response_data = json.loads(raw_response.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(json.dumps(
            {
                "status": "blocked",
                "error": f"model response is not valid UTF-8 JSON: {exc}",
            },
            ensure_ascii=False,
        ))
        return 2
    return hostdrive.submit_model_response(project, args.session, response_data)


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
    # step lock. Otherwise, it could never safely remove the root session directory.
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
            # Idle session with no claimed root-DAG assignment. No implicit peer join is performed.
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
            # Cleanup is best-effort after accepted results are safely integrated.
            # A cleanup failure must not turn a successful project task into a failure.
            logger.warning("Could not clean completed JINX swarm %s", cleanup_ctx.sid, exc_info=True)


if __name__ == "__main__":
    main()
