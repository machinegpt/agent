# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Declarative argparse definitions shared by JINX command entry points.

This module owns option names, defaults, help text, and parser factories.
Command execution remains in cli.py and the domain modules.
"""

from __future__ import annotations

import argparse
from typing import Callable, Optional, Sequence

from . import mail, prompts
from .config import (
    AWAIT_TIMEOUT_S, AWAIT_POLL_S,
    KNOWLEDGE_SEARCH_LIMIT, KNOWLEDGE_BUDGET_CHARS, KNOWLEDGE_INJECT_LIMIT,
    TEAM_STALLED_MIN_AGE_S,
)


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
