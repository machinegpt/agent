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
from typing import Callable, Optional, Sequence

from . import export, mail, prompts, runner, scope, sessions, team, wait
from .state import AGENT_DIR
from .config import (
    AWAIT_TIMEOUT_S, AWAIT_POLL_S,
    KNOWLEDGE_SEARCH_LIMIT, KNOWLEDGE_BUDGET_CHARS, KNOWLEDGE_INJECT_LIMIT,
    TEAM_STALLED_MIN_AGE_S,
)

# Setup a dedicated stderr logger for internal CLI logs
logger = logging.getLogger("jinx.cli")


def add_peek_arguments(
    parser: argparse.ArgumentParser, *, include_advanced: bool = True, include_yaml: bool = True,
) -> None:
    """Define the single CLI contract for listing peer sessions."""
    parser.add_argument("--peek", nargs="?", const="*", default=None, metavar="SESSION",
                        help=prompts.CLI_TEXT["cli.look_at_other_sessions"])
    parser.add_argument("--all", action="store_true", help=prompts.TEAM_PEEK_ALL_HELP)
    parser.add_argument("--diff", action="store_true", help=prompts.CLI_TEXT["cli.peek_id_also_show"])
    parser.add_argument("--full", action="store_true", help=prompts.CLI_TEXT["cli.peek_id_no_line"])
    if include_advanced:
        parser.add_argument("--stalled", action="store_true", help=prompts.CLI_TEXT["cli.peek_stalled_sessions"])
        parser.add_argument("--min-age", type=float, default=TEAM_STALLED_MIN_AGE_S,
                            help=prompts.CLI_TEXT["cli.peek_minimum_stalled_age"])
        parser.add_argument("--resume-cmds", action="store_true",
                            help=prompts.CLI_TEXT["cli.peek_print_resume_commands"])
    if include_yaml:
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
    """Build the main runtime parser; all JINX CLI options are declared here."""
    parser = argparse.ArgumentParser(
        description=prompts.CLI_TEXT["cli.jinx_sovereign_agent_cli"],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("task", nargs="*",
                        help=prompts.CLI_TEXT["cli.specific_task_description_or"])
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
    add_peek_arguments(parser, include_advanced=False, include_yaml=False)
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


def _build_knowledge_parser() -> argparse.ArgumentParser:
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
    return _build_knowledge_parser().parse_args(list(argv) if argv is not None else None)


def _build_skill_registry_parser() -> argparse.ArgumentParser:
    from .config import SKILL_REGISTRY_DEFAULT_LEASE_SECONDS
    from .skill_registry import SKILL_SOURCES

    parser = argparse.ArgumentParser(
        prog=prompts.CLI_PROGRAMS["skills"],
        description=prompts.CLI_TEXT["skill_registry.shared_yaml_registry_preparation"],
    )
    sub = parser.add_subparsers(dest="command", required=True)
    status_parser = sub.add_parser("status", help=prompts.SKILL_STATUS_HELP)
    status_parser.add_argument("name", nargs="?", help=prompts.SKILL_STATUS_NAME_HELP)
    inspect_parser = sub.add_parser("inspect", help=prompts.SKILL_INSPECT_HELP)
    inspect_parser.add_argument("name", help=prompts.SKILL_STATUS_NAME_HELP)
    claim_parser = sub.add_parser("claim", help=prompts.SKILL_HELP_CLAIM)
    claim_parser.add_argument("name", help=prompts.SKILL_STATUS_NAME_HELP)
    claim_parser.add_argument("--agent", required=True, help=prompts.SKILL_HELP_AGENT)
    claim_parser.add_argument("--source", default="existing",
                               choices=SKILL_SOURCES,
                               help=prompts.SKILL_HELP_SOURCE)
    claim_parser.add_argument("--path", default=None, help=prompts.SKILL_HELP_PATH_ARG)
    claim_parser.add_argument("--lease", type=int, default=SKILL_REGISTRY_DEFAULT_LEASE_SECONDS,
                               help=prompts.SKILL_HELP_LEASE)
    complete_parser = sub.add_parser("complete", help=prompts.SKILL_HELP_COMPLETE)
    complete_parser.add_argument("name", help=prompts.SKILL_STATUS_NAME_HELP)
    complete_parser.add_argument("--agent", required=True, help=prompts.SKILL_HELP_AGENT)
    complete_parser.add_argument("--evidence", required=True, help=prompts.SKILL_HELP_EVIDENCE)
    abandon_parser = sub.add_parser("abandon", help=prompts.SKILL_HELP_ABANDON)
    abandon_parser.add_argument("name", help=prompts.SKILL_STATUS_NAME_HELP)
    abandon_parser.add_argument("--agent", required=True, help=prompts.SKILL_HELP_AGENT)
    abandon_parser.add_argument("--reason", required=True, help=prompts.SKILL_HELP_REASON)
    sub.add_parser("path", help=prompts.SKILL_HELP_PATH)
    return parser


def parse_skill_registry_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return _build_skill_registry_parser().parse_args(list(argv) if argv is not None else None)


def parse_skill_claim_args(argv: Sequence[str]) -> argparse.Namespace:
    """Parse the exact claim grammar without allowing argparse to exit the runtime."""
    from .config import SKILL_REGISTRY_DEFAULT_LEASE_SECONDS
    from .skill_registry import SKILL_SOURCES

    class StrictArgumentParser(argparse.ArgumentParser):
        def error(self, message: str) -> None:
            raise ValueError(message)

    parser = StrictArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("name")
    parser.add_argument("--agent", required=True, help=prompts.SKILL_HELP_AGENT)
    parser.add_argument("--source", default="existing",
                        choices=SKILL_SOURCES,
                        help=prompts.SKILL_HELP_SOURCE)
    parser.add_argument("--path", default=None, help=prompts.SKILL_HELP_PATH_ARG)
    parser.add_argument("--lease", type=int, default=SKILL_REGISTRY_DEFAULT_LEASE_SECONDS,
                        help=prompts.SKILL_HELP_LEASE)
    return parser.parse_args(list(argv))


def parse_install_args(
    argv: Sequence[str], kit_version: str,
) -> Optional[argparse.Namespace]:
    """Parse installer commands. Return None after printing help when no command is supplied."""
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
    args = parser.parse_args(list(argv))
    if args.cmd is None:
        parser.print_help()
        return None
    return args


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
