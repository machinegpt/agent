# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Built-in JINX prompt catalog and rendering helpers.

Mandatory host instructions and model-facing prompt catalogs are code-owned.
System/agent methodology, CLI/help copy, install output and prompt
templates are validated from one code-owned catalog. Error, doctor diagnostic,
log and runtime-notice wording lives in errors.py. The editable
``prompts.yaml`` is a separate task-local profile copied into each session and
included as untrusted task guidance on model requests.
"""

from copy import deepcopy
from string import Formatter
from typing import Any, Dict, List, Optional, Tuple

from . import errors
from .prompt_document import (
    DEFAULT_PROMPT_DOCUMENT, _COMMON_CLOSED_BY, _COMMON_EDITOR_SUFFIX,
    _COMMON_NO_ROUNDS, _COMMON_NO_SESSIONS_YET, _COMMON_PROJECT_PATH_DESCRIPTION,
    _COMMON_SWARM_HOLD_SHARED_TEXT,
)
from .package_data import PackageDataError, _reject_recursive_aliases


# These symbols are populated from the validated built-in prompt document below.
# The sentinel gives static analyzers definite module-level bindings. The publisher
# replaces each placeholder with the validated catalog value during import.
_PROMPT_EXPORT_UNSET = object()
COGNITIVE_PROTOCOL: Any = _PROMPT_EXPORT_UNSET
TASK_PREFLIGHT_PROTOCOL: Any = _PROMPT_EXPORT_UNSET
TASK_PREFLIGHT_REMINDER: Any = _PROMPT_EXPORT_UNSET
COGNITIVE_PREFLIGHT_TEMPLATE: Any = _PROMPT_EXPORT_UNSET
FIRST_ROUND_BRIEF: Any = _PROMPT_EXPORT_UNSET
HOST_SWARM_GUIDANCE: Any = _PROMPT_EXPORT_UNSET
JINX_SKILL_DESCRIPTION: Any = _PROMPT_EXPORT_UNSET
KNOWLEDGE_PROTOCOL: Any = _PROMPT_EXPORT_UNSET
MIRROR_LOST_LABELS: Any = _PROMPT_EXPORT_UNSET
MISSING_STATE_WARNING: Any = _PROMPT_EXPORT_UNSET
NOTE_MORE_ITEMS: Any = _PROMPT_EXPORT_UNSET
PLAN_PROBE_ROOTS: Any = _PROMPT_EXPORT_UNSET
PROJECT_RULES_BLOCK: Any = _PROMPT_EXPORT_UNSET
REASONING_NOTES_HEADER: Any = _PROMPT_EXPORT_UNSET
REASONING_PROTOCOL: Any = _PROMPT_EXPORT_UNSET
RENDER_AGENTS_ARGS: Any = _PROMPT_EXPORT_UNSET
RENDER_AGENTS_COMMAND_BASH: Any = _PROMPT_EXPORT_UNSET
RENDER_AGENTS_COMMAND_POWERSHELL: Any = _PROMPT_EXPORT_UNSET
RENDER_AGENTS_HEADER: Any = _PROMPT_EXPORT_UNSET
RENDER_AGENTS_LOOP: Any = _PROMPT_EXPORT_UNSET
RENDER_CITATION_PAST_END: Any = _PROMPT_EXPORT_UNSET
RENDER_CITATION_SYMBOL_MOVED: Any = _PROMPT_EXPORT_UNSET
RENDER_CITATION_UNREADABLE: Any = _PROMPT_EXPORT_UNSET
RENDER_CLAUDE_BASH_BODY: Any = _PROMPT_EXPORT_UNSET
RENDER_CLAUDE_BASH_FRONTMATTER: Any = _PROMPT_EXPORT_UNSET
RENDER_CLAUDE_HEADER: Any = _PROMPT_EXPORT_UNSET
RENDER_CLAUDE_POWERSHELL_BODY: Any = _PROMPT_EXPORT_UNSET
RENDER_CLAUDE_POWERSHELL_FRONTMATTER: Any = _PROMPT_EXPORT_UNSET
RENDER_CONTRADICTION_ALL_PASS_FALSE: Any = _PROMPT_EXPORT_UNSET
RENDER_CONTRADICTION_ALL_PASS_TRUE: Any = _PROMPT_EXPORT_UNSET
RENDER_CONTRADICTION_NON_BOOL: Any = _PROMPT_EXPORT_UNSET
RENDER_CONTRADICTION_PASS_COUNT: Any = _PROMPT_EXPORT_UNSET
RENDER_CURRENT_STATE: Any = _PROMPT_EXPORT_UNSET
RENDER_EXIT_BLOCKER_CONFIRMATION_COMMAND: Any = _PROMPT_EXPORT_UNSET
RENDER_EXIT_BLOCKER_CONFIRMATION_PENDING: Any = _PROMPT_EXPORT_UNSET
RENDER_EXIT_BLOCKER_CURRENT_ROUND: Any = _PROMPT_EXPORT_UNSET
RENDER_EXIT_BLOCKER_EVIDENCE: Any = _PROMPT_EXPORT_UNSET
RENDER_EXIT_BLOCKER_MIN_ROUNDS: Any = _PROMPT_EXPORT_UNSET
RENDER_EXIT_BLOCKER_NOT_ALL_PASS: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_ATTRIBUTION_HEAD: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_ATTRIBUTION_MANY_CLUSTERS: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_ATTRIBUTION_ONE_CLUSTER: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_CALIBRATION_HIT: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_CALIBRATION_MISS: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_CALIBRATION_RECORD: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_CITATION: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_CONFIRM: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_DEADLOCK_HEAD: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_DEADLOCK_ITEM: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_DEAD_ROUND_FIRST: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_DEAD_ROUND_HEAD: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_DEAD_ROUND_MANY: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_DEAD_ROUND_SECOND: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_EXIT: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_MIRROR_DRIFT: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_PLAN_FAIL: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_PLAN_PASS: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_REGRESSION: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_REPEATED_CALL: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_REPEATED_CALL_HARD: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_REPEATED_CALL_ITEM: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_REPEATED_CAUSE_HEAD: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_REPEATED_CAUSE_REPEAT: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_REPEATED_CAUSE_TAIL: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_REPEAT_ATTEMPT_HEAD: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_REPEAT_ATTEMPT_LONG: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_REPEAT_ATTEMPT_MEDIUM: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_REPEAT_ATTEMPT_SHORT: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_REQUIREMENT_KEYS_FLICKER: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_REQUIREMENT_KEYS_HEAD: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_REQUIREMENT_KEYS_MISSING: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_ROUND_COUNT: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_ROUND_COUNT_BASE: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_ROUND_COUNT_DEAD: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_ROUND_COUNT_FAILED: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_SCORE_CONTRADICTION: Any = _PROMPT_EXPORT_UNSET
RENDER_NOTE_UNSIZED: Any = _PROMPT_EXPORT_UNSET
RENDER_REGRESSION_PART_BROKEN: Any = _PROMPT_EXPORT_UNSET
RENDER_REGRESSION_PART_COUNT: Any = _PROMPT_EXPORT_UNSET
RENDER_ROUND_LABEL: Any = _PROMPT_EXPORT_UNSET
RENDER_ROUND_PROBLEM: Any = _PROMPT_EXPORT_UNSET
RENDER_SHARED_KNOWLEDGE: Any = _PROMPT_EXPORT_UNSET
ROUND_REASONING_PROTOCOL: Any = _PROMPT_EXPORT_UNSET
SPLIT_GUIDANCE: Any = _PROMPT_EXPORT_UNSET
SWARM_COORDINATOR_GUIDANCE: Any = _PROMPT_EXPORT_UNSET
SWARM_WORKER_GUIDANCE: Any = _PROMPT_EXPORT_UNSET
SWARM_UNAVAILABLE_GUIDANCE: Any = _PROMPT_EXPORT_UNSET
SPLIT_PROFILE_GUIDANCE: Any = _PROMPT_EXPORT_UNSET
SWARM_CONTEXT_GUIDANCE: Any = _PROMPT_EXPORT_UNSET
SWARM_CONTEXT_GUIDANCE_COMPACT: Any = _PROMPT_EXPORT_UNSET
SPLIT_METRICS_SUMMARY: Any = _PROMPT_EXPORT_UNSET
SPLIT_READS_FACT: Any = _PROMPT_EXPORT_UNSET
SPLIT_WRITES_FACT: Any = _PROMPT_EXPORT_UNSET
SPLIT_PROFILE_FACT: Any = _PROMPT_EXPORT_UNSET
SPLIT_MODEL_HINT_FACT: Any = _PROMPT_EXPORT_UNSET
SPLIT_WORKTREE_FACT: Any = _PROMPT_EXPORT_UNSET
SPLIT_DEPENDENCY_HANDOFF_FACT: Any = _PROMPT_EXPORT_UNSET
SPLIT_DEPENDENCY_HANDOFF_OMITTED: Any = _PROMPT_EXPORT_UNSET
SPLIT_READS_UNDECLARED: Any = _PROMPT_EXPORT_UNSET
SPLIT_WRITES_UNDECLARED: Any = _PROMPT_EXPORT_UNSET
SPLIT_LEGACY_WRITES_FACT: Any = _PROMPT_EXPORT_UNSET
SPLIT_WARNING_NO_VERIFICATION: Any = _PROMPT_EXPORT_UNSET
SPLIT_WARNING_TOO_FRAGMENTED: Any = _PROMPT_EXPORT_UNSET
SPLIT_WARNING_NO_WRITES: Any = _PROMPT_EXPORT_UNSET
SPLIT_WARNING_MANY_DEPENDENCIES: Any = _PROMPT_EXPORT_UNSET
SPLIT_WARNING_ARTIFACT_OUTSIDE_WRITES: Any = _PROMPT_EXPORT_UNSET
SPLIT_WARNING_OVERLAPPING_PATHS: Any = _PROMPT_EXPORT_UNSET
SPLIT_STATUS_SUBMITTED: Any = _PROMPT_EXPORT_UNSET
SPLIT_STATUS_REVIEW: Any = _PROMPT_EXPORT_UNSET
SPLIT_STATUS_TASK_LINE: Any = _PROMPT_EXPORT_UNSET
TOOL_DEPTH_CRITICAL_MSG: Any = _PROMPT_EXPORT_UNSET
SYSTEM_PROMPT: Any = _PROMPT_EXPORT_UNSET
LEARNED_RULES_HEADER: Any = _PROMPT_EXPORT_UNSET
CODE_OWNERSHIP_PROTOCOL: Any = _PROMPT_EXPORT_UNSET
AGENT_PROFILE_DIRECTIVES: Dict[str, Any] = _PROMPT_EXPORT_UNSET
ENGINEERING_REALITY_PROTOCOL_LIGHT: Any = _PROMPT_EXPORT_UNSET
ENGINEERING_REALITY_PROTOCOL_STANDARD: Any = _PROMPT_EXPORT_UNSET
ENGINEERING_REALITY_PROTOCOL: Any = _PROMPT_EXPORT_UNSET
USER_ACCOUNTABILITY_PROTOCOL: Any = _PROMPT_EXPORT_UNSET
USER_INTENT_CONTEXT_PROTOCOL: Any = _PROMPT_EXPORT_UNSET
SUPERVISION_PROTOCOL: Any = _PROMPT_EXPORT_UNSET

# Catalog exports are loaded from the validated document in the same way as
# templates. Declare them here so static analyzers can resolve in-module uses.
CLI_TEXT: Any = _PROMPT_EXPORT_UNSET
CLI_PROGRAMS: Any = _PROMPT_EXPORT_UNSET
INSTALL_TEXT: Any = _PROMPT_EXPORT_UNSET
TOOL_TEXT: Any = _PROMPT_EXPORT_UNSET
CONFIG_TEXT: Any = _PROMPT_EXPORT_UNSET


def __getattr__(name: str) -> Any:
    """Expose prompt exports and legacy message-catalog aliases."""
    legacy_error_exports = {
        "ERROR_MESSAGES", "LOG_MESSAGES", "RUNTIME_NOTICES", "DOCTOR_TEXT",
        "YAML_BLOCK_STYLE_REQUIRED", "YAML_INPUT_TYPE_REQUIRED",
    }
    legacy_message_keys = {
        "SESSION_TASK_REQUIRED": "sessions.task_required",
        "MAIL_RECIPIENT_UNKNOWN": "sessions.no_session",
        "TEAM_STATUS_NO_SUCH_SESSION": "sessions.no_session",
        "SCOPE_CANNOT_READ_IPC": "ipc.cannot_read",
        "TEAM_CANNOT_READ_IPC": "ipc.cannot_read",
        "EXPORT_CANNOT_READ": "ipc.cannot_read",
        "MAIL_SCAN_LIMIT_INVALID": "fileops.limit_must_be_a_non_negative_integer_or_none",
        "TASK_PROFILE_INVALID_PROFILE": "task_profiles.invalid_profile",
    }
    if name in legacy_error_exports:
        return getattr(errors, name)
    if name in legacy_message_keys:
        return errors.ERROR_MESSAGES[legacy_message_keys[name]]
    try:
        return globals()[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None

# Fixed structural guardrails for the code-owned catalog while it validates itself.
_BUILTIN_PROMPT_MAX_COLLECTIONS = 200_000
_BUILTIN_PROMPT_MAX_DEPTH = 128

# Identical text shared by multiple public templates is defined once here.

_PROMPT_DOCUMENT = deepcopy(DEFAULT_PROMPT_DOCUMENT)


# These exports expose only prompt/help/install/tool/config copy. Operational
# errors, doctor diagnostics, logs and runtime notices are owned by errors.py.
_CATALOG_EXPORT_GROUPS = {
    "CLI_TEXT": "cli",
    "CLI_PROGRAMS": "cli",
    "INSTALL_TEXT": "install",
    "TOOL_TEXT": "tools",
    "CONFIG_TEXT": "config",
}


def _validate_catalog_ownership(catalogs: Dict[str, Any]) -> None:
    """Reject message catalogs placed under the wrong domain in built-in JINX prompt catalog."""
    locations: Dict[str, List[str]] = {}
    for group, entries in catalogs.items():
        if not isinstance(entries, dict):
            continue
        for export_name in entries:
            locations.setdefault(export_name, []).append(group)

    for export_name, expected_group in _CATALOG_EXPORT_GROUPS.items():
        actual = locations.get(export_name, [])
        if actual != [expected_group]:
            rendered = ", ".join(actual) if actual else "missing"
            raise PackageDataError(errors.message(
                "prompts.catalog_ownership", export_name=export_name,
                expected_group=expected_group, actual=rendered,
            ))


def validate_prompt_document(document: Dict[str, Any]) -> None:
    """Validate prompt catalog structure before exposing any runtime exports."""
    _reject_recursive_aliases(
        document, source="built-in JINX prompt catalog",
        max_nodes=_BUILTIN_PROMPT_MAX_COLLECTIONS, max_depth=_BUILTIN_PROMPT_MAX_DEPTH,
    )
    expected_root = {"schema_version", "format", "description", "templates", "catalogs"}
    if not isinstance(document, dict) or set(document) != expected_root:
        raise PackageDataError(errors.ERROR_MESSAGES["prompts.invalid_root_schema"])
    if document.get("format") != "jinx-prompts" or type(document.get("schema_version")) is not int or document["schema_version"] != 1:
        raise PackageDataError(errors.ERROR_MESSAGES["prompts.unsupported_schema"])
    description = document.get("description")
    if not isinstance(description, str) or not description.strip():
        raise PackageDataError(errors.ERROR_MESSAGES["prompts.description_required"])

    exported: set[str] = set()

    def validate_template(value: Any, path: str, format_depth: int = 0) -> None:
        if format_depth > 8:
            raise PackageDataError(errors.message("prompts.template_format_spec_depth", path=path))
        if isinstance(value, str):
            if "\x00" in value:
                raise PackageDataError(errors.message("prompts.template_nul", path=path))
            try:
                for _literal, _field, format_spec, conversion in Formatter().parse(value):
                    if conversion not in (None, "s", "r", "a"):
                        raise PackageDataError(errors.message("prompts.template_invalid_conversion", path=path))
                    if format_spec:
                        validate_template(format_spec, path + ".format_spec", format_depth + 1)
            except PackageDataError:
                raise
            except ValueError as exc:
                raise PackageDataError(errors.message("prompts.template_invalid_format", path=path, error=exc)) from exc
            return
        if isinstance(value, dict):
            for key, child in value.items():
                if not isinstance(key, (str, int)) or isinstance(key, bool):
                    raise PackageDataError(errors.message("prompts.template_invalid_mapping_key", path=path))
                validate_template(child, "%s.%s" % (path, key), format_depth)
            return
        raise PackageDataError(errors.message("prompts.template_text_or_mapping", path=path))

    catalogs = document.get("catalogs")
    if isinstance(catalogs, dict):
        _validate_catalog_ownership(catalogs)

    for section in ("templates", "catalogs"):
        groups = document.get(section)
        if not isinstance(groups, dict) or not groups:
            raise PackageDataError(errors.message("prompts.section_nonempty_mapping", section=section))
        for group_name, entries in groups.items():
            if not isinstance(group_name, str) or not group_name.isidentifier() or group_name.lower() != group_name:
                raise PackageDataError(errors.message("prompts.group_name_invalid", section=section))
            if not isinstance(entries, dict) or not entries:
                raise PackageDataError(errors.message("prompts.group_nonempty_mapping", section=section, group_name=group_name))
            for name, value in entries.items():
                if not isinstance(name, str) or not name.isidentifier() or not name.isupper():
                    raise PackageDataError(errors.message("prompts.export_name_invalid", section=section, group_name=group_name))
                if name in exported:
                    raise PackageDataError(errors.message("prompts.duplicate_export", name=name))
                exported.add(name)
                if section == "templates":
                    validate_template(value, "%s.%s.%s" % (section, group_name, name))
                else:
                    if not isinstance(value, dict) or not value:
                        raise PackageDataError(errors.message("prompts.catalog_nonempty_string_mapping", name=name))
                    if not all(
                        isinstance(key, str) and isinstance(item, str)
                        and "\x00" not in key and "\x00" not in item
                        for key, item in value.items()
                    ):
                        raise PackageDataError(errors.message(
                            "prompts.catalog_mapping_invalid", name=name,
                        ))
                    for key, item in value.items():
                        validate_template(item, "%s.%s.%s.%s" % (section, group_name, name, key))


validate_prompt_document(_PROMPT_DOCUMENT)


def _publish_prompt_groups(section: str) -> None:
    groups = _PROMPT_DOCUMENT[section]
    for entries in groups.values():
        for name, value in entries.items():
            existing = globals().get(name, _PROMPT_EXPORT_UNSET)
            if existing is not _PROMPT_EXPORT_UNSET:
                raise PackageDataError(errors.message("prompts.duplicate_export", name=name))
            globals()[name] = deepcopy(value)


_publish_prompt_groups("templates")
_publish_prompt_groups("catalogs")

_HOST_MEMORY_ADAPTERS = {
    "CLAUDE.md": """
MEMORY (Claude Code native): treat the CLI's automatically saved session transcripts as the complete history archive. Use `/resume` to search/browse earlier conversations and resume the one containing relevant evidence. Use Auto Memory for a small set of stable, reusable preferences or project discoveries, not as a copy of every task. Keep `MEMORY.md` as a short index and move detailed notes into topic files that Claude can read on demand. Only the first 200 lines or 25 KB of `MEMORY.md` load at startup, topic files are not loaded until needed. Use `/memory` to inspect or toggle Auto Memory. Never duplicate JINX task state, routine progress, tool output, or transcripts in project files. Never store secrets. See https://code.claude.com/docs/en/memory and https://code.claude.com/docs/en/sessions.
""",
    "AGENTS.md": """
MEMORY (native CLI archive first): session transcripts, resume/fork, compaction summaries and session search are history/context continuity, not automatically a durable cross-session memory store. Do not create repository memory files just to mirror transcripts. When old evidence matters, reopen only the relevant saved session and verify technical claims against the current source. Use native cross-session memory only when the active host explicitly exposes an enabled feature that reads and writes durable reusable facts. Never inspect undocumented private state, copy full transcripts, store secrets, or change global settings without user approval.

Codex CLI: local memories are off by default. The host must have `[features] memories = true` enabled, and `/memories` controls whether the current chat may use existing memories or contribute to future ones. Treat generated files under `$CODEX_HOME/memories/` or `memories_v2/` as managed state; do not hand-edit them. `codex resume` reopens conversation history but is not by itself persistent memory. See https://learn.chatgpt.com/docs/customization/memories.

OpenCode: session history and compaction summaries help continue a conversation, but the official core docs do not describe an automatically curated cross-session memory store. Keep durable project instructions in `AGENTS.md`; do not mistake the session list, ACP load/resume/fork, or compaction for persistent memory. See https://opencode.ai/docs/agents/ and https://opencode.ai/docs/compaction/.

Grok Build Terminal UI: use the current unified `grok` CLI, not legacy `cursor-agent` or the retired Grok CLI. Grok Build now has cross-session memory: it captures durable project conventions, decisions and facts in Markdown topic files in the background, then reads relevant topics in later sessions. Use `/memory` to browse/manage notes, `/dream` to consolidate them, and `/flush` only when an immediate write is needed. Keep ephemeral task progress and secrets out of memory. Grok Build also supports native subagents, skills, plugins, hooks and MCP; use those host features rather than rebuilding them in JINX. See https://docs.grok.com/build/overview, https://docs.grok.com/build/modes-and-commands, and https://grok.com/news/grok-build-memory.

Kimi Code CLI: use current Kimi Code session management for transcript history. Its `kimi acp` server supports session list/load/resume/fork and forwards MCP, but these are session/protocol capabilities, not a documented auto-curated long-term memory feature. Unless a separate enabled memory feature is explicitly exposed in this session, report native memory as unavailable and keep the JINX lesson fallback. Kimi Code already provides Agent Skills, plugins, hooks, MCP and subagents; prefer those integrations to bespoke equivalents. See https://www.kimi.com/code/docs/en/kimi-code-cli/reference/kimi-acp and https://www.kimi.com/code/docs/en/kimi-code-cli/changelog.html.

ACP: Gemini CLI (`gemini --acp`), OpenCode (`opencode acp`), Grok Build (`grok` ACP mode) and Kimi Code (`kimi acp`) expose ACP entry points. Treat ACP as an optional agent-client adapter, not a universal replacement for the host contract: Codex exposes its separate `codex app-server` JSON-RPC API, while Claude Code offers its own Agent SDK. Do not infer native memory or exact child-agent model inheritance from ACP support alone. See https://geminicli.com/docs/cli/acp-mode/, https://opencode.ai/docs/cli/acp/, https://docs.grok.com/build/overview, https://www.kimi.com/code/docs/en/kimi-code-cli/reference/kimi-acp, and https://learn.chatgpt.com/docs/app-server.
""",
    "GEMINI.md": """
MEMORY (Gemini CLI native): distinguish three layers. `GEMINI.md` files are hierarchical project/user instructions and always-loaded context; `/memory show`, `/memory list`, and `/memory refresh` inspect or reload them. For explicit durable facts, Gemini CLI can write private per-project memory files and the global `~/.gemini/GEMINI.md` file for cross-project preferences; those Markdown facts are automatically loaded in future sessions. Keep shared project rules/decisions in the checked-in project context file, private preferences in the global/private memory tier, and avoid duplicating the same fact across tiers. The separate Auto Memory feature is experimental and off by default (`experimental.autoMemory: true`): it mines idle sessions and proposes `.patch` and `SKILL.md` candidates in an inbox, but changes require user approval. Session transcripts and `/resume` are history, not by themselves durable memory. Never change settings, persist secrets, or apply Auto Memory candidates without approval. See https://geminicli.com/docs/cli/tutorials/memory-management/, https://geminicli.com/docs/tools/memory/, and https://geminicli.com/docs/cli/auto-memory/.
""",
}

NATIVE_MEMORY_PROTOCOL = """EDITOR-NATIVE MEMORY|v1
ARCHIVE=the active editor CLI normally saves session history. Treat it as the detailed archive subject to that CLI's retention policy. Do not export/copy each task into JINX or repository memory files.
RECALL=when prior work matters, search/browse the native session history, open the relevant conversation, and read only the needed turns. If search is unavailable, use the CLI session picker/resume workflow. Verify old technical claims against the current source before relying on them.
DISTILL=use the CLI's own cross-session memory only for stable preferences, repeated corrections, or high-value facts likely to matter across many tasks. Avoid saving one-off task progress, intermediate plans, raw tool output, transcripts, secrets, or facts already obvious from source code. Respect user approval and native feature opt-in.
JINX=JINX.yaml remains the bounded working state required for the active run and crash recovery. Do not use it as an archive or cross-task notebook. Leave the legacy `state.lessons` list empty while native memory is active. Keep the JINX shared knowledge store available for verified project facts/decisions that must survive switching editors or machines; do not duplicate private preferences or facts already captured by host memory there.
"""
NATIVE_MEMORY_REMINDER = """EDITOR-NATIVE MEMORY REMINDER: rely on the host CLI's saved sessions for detailed history. Search/resume old sessions only when needed. Do not write routine learnings to extra project files. Use native cross-session memory sparingly, only for durable high-signal items, and verify old facts against current sources.
"""



def project_instruction_block(editor: str = "") -> str:
    """Return the host contract plus the native-memory adapter for one editor."""
    adapter = _HOST_MEMORY_ADAPTERS.get(str(editor or ""))
    if not adapter:
        return PROJECT_RULES_BLOCK
    marker = "<!-- JINX:END -->"
    if marker not in PROJECT_RULES_BLOCK:
        raise PackageDataError(errors.ERROR_MESSAGES["prompts.project_instruction_block_missing_end_marker"])
    return PROJECT_RULES_BLOCK.replace(marker, adapter.strip() + "\n" + marker)

def claude_skill(python: str, shell: str = "bash") -> str:
    """Render the Claude Code /jinx skill from canonical YAML fragments."""
    head = RENDER_CLAUDE_HEADER % JINX_SKILL_DESCRIPTION
    if shell == "powershell":
        return (
            head
            + RENDER_CLAUDE_POWERSHELL_FRONTMATTER % python
            + RENDER_CLAUDE_POWERSHELL_BODY % python
            + HOST_SWARM_GUIDANCE
        )
    return (
        head
        + RENDER_CLAUDE_BASH_FRONTMATTER % python
        + RENDER_CLAUDE_BASH_BODY % python
        + HOST_SWARM_GUIDANCE
    )

def agents_skill(python: str, shell: str = "bash") -> str:
    """Render the shell-driven /jinx skill from canonical YAML fragments."""
    command_template = RENDER_AGENTS_COMMAND_POWERSHELL if shell == "powershell" else RENDER_AGENTS_COMMAND_BASH
    return (
        RENDER_AGENTS_HEADER % JINX_SKILL_DESCRIPTION
        + command_template % python
        + RENDER_AGENTS_ARGS
        + RENDER_AGENTS_LOOP
        + HOST_SWARM_GUIDANCE
    )

def note_name_list(names: List[str], limit: int) -> str:
    """Up to ``limit`` quoted names, saying so when the list was cut.

    Used where the note is the only place the model learns the list is partial.
    """
    shown = ", ".join("'%s'" % name for name in names[:limit])
    if len(names) > limit:
        shown += NOTE_MORE_ITEMS % (len(names) - limit)
    return shown

def note_name_list_plain(names: List[str], limit: int) -> str:
    """Up to ``limit`` quoted names, with no mention of what was left out.

    Kept separate from ``note_name_list`` because the notes that use this one
    already name a count or a bound in the same sentence, so announcing the cut
    would double-count. The behaviour is preserved rather than unified.
    """
    return ", ".join("'%s'" % name for name in names[:limit])

def note_calibration(hit: int, miss: int, partial: int, checked: int, rate: int) -> str:
    """Render the model's calibration record using centrally defined wording."""
    note = RENDER_NOTE_CALIBRATION_RECORD % (hit, miss, partial, checked, rate)
    return note + (RENDER_NOTE_CALIBRATION_MISS if miss > hit else RENDER_NOTE_CALIBRATION_HIT)

def note_deadlock_risk(items: List[Tuple[str, int]]) -> str:
    """Render repeated failure patterns without exposing internal thresholds."""
    body = ", ".join(RENDER_NOTE_DEADLOCK_ITEM % req for req, _clusters in items)
    return RENDER_NOTE_DEADLOCK_HEAD + body

def note_repeated_cause(rounds_text: str, label: str, repeats: int) -> str:
    """Render a recurring failure cause without revealing cycle identifiers."""
    del rounds_text, repeats
    return RENDER_NOTE_REPEATED_CAUSE_HEAD % label + RENDER_NOTE_REPEATED_CAUSE_TAIL

def note_regression(parts: List[str]) -> str:
    """Render previously achieved work that the latest round lost."""
    return RENDER_NOTE_REGRESSION % ", ".join(parts)

def regression_part_broken(named: str) -> str:
    """Describe a requirement that passed earlier and fails now."""
    return RENDER_REGRESSION_PART_BROKEN % named

def regression_part_count(latest: int, best: int) -> str:
    """Describe a lower pass count on the same requirement set."""
    return RENDER_REGRESSION_PART_COUNT % (latest, best)

def note_attribution(items: List[Tuple[str, int, str]]) -> str:
    """Explain where approach graph clusters and prose disagree."""
    parts = []
    for req, _count, kind in items:
        template = (
            RENDER_NOTE_ATTRIBUTION_ONE_CLUSTER
            if kind == "one_cluster"
            else RENDER_NOTE_ATTRIBUTION_MANY_CLUSTERS
        )
        parts.append(template % req)
    return RENDER_NOTE_ATTRIBUTION_HEAD + ", ".join(parts) + "."

def note_requirement_keys(dropped: str, flickering: str) -> str:
    """Report requirement keys that were measured and then dropped."""
    parts = [RENDER_NOTE_REQUIREMENT_KEYS_MISSING % dropped]
    if flickering:
        parts.append(RENDER_NOTE_REQUIREMENT_KEYS_FLICKER % flickering)
    return RENDER_NOTE_REQUIREMENT_KEYS_HEAD % ", ".join(parts)

def exit_blocker_min_rounds(min_rounds: int, rnd: int) -> str:
    """Compatibility helper. Never reveal a private execution floor to the model."""
    return RENDER_EXIT_BLOCKER_MIN_ROUNDS

def exit_blocker_evidence(count: int) -> str:
    """Describe missing plateau evidence without exposing score or cycle counts."""
    del count
    return RENDER_EXIT_BLOCKER_EVIDENCE


def exit_blocker_current_round(current: int, latest: Any) -> str:
    """Describe a stale assessment without exposing internal cycle identifiers."""
    del current, latest
    return RENDER_EXIT_BLOCKER_CURRENT_ROUND

def exit_blocker_not_all_pass() -> str:
    """Describe a latest round that did not pass all requirements."""
    return RENDER_EXIT_BLOCKER_NOT_ALL_PASS

def exit_blocker_confirmation_command() -> str:
    """Describe the missing fresh command after a failure."""
    return RENDER_EXIT_BLOCKER_CONFIRMATION_COMMAND

def exit_blocker_confirmation_pending(failed_round: int, pass_round: int) -> str:
    """Describe a provisional pass without exposing internal cycle identifiers."""
    del failed_round, pass_round
    return RENDER_EXIT_BLOCKER_CONFIRMATION_PENDING



def note_exit(blockers: List[str]) -> str:
    """Render reasons why an apparently finished run cannot exit."""
    return RENDER_NOTE_EXIT % ", ".join(blockers)

def note_confirm() -> str:
    """Render the fresh-verification requirement after a failure."""
    return RENDER_NOTE_CONFIRM

def note_repeat_attempt(rounds: List[str], approach: str, streak: int) -> str:
    """Render actionable guidance when an approach is being repeated."""
    del rounds, streak
    return RENDER_NOTE_REPEAT_ATTEMPT_HEAD % approach + RENDER_NOTE_REPEAT_ATTEMPT_LONG

def citation_unreadable(path_text: str) -> str:
    """Describe a cited file that cannot be located."""
    return RENDER_CITATION_UNREADABLE % path_text

def citation_past_end(path_text: str, cited: int, length: int) -> str:
    """Describe a citation beyond the current end of a file."""
    return RENDER_CITATION_PAST_END % (path_text, cited, length)

def citation_symbol_moved(path_text: str, cited: int, symbol: str, start: int) -> str:
    """Describe a cited symbol that moved to another line."""
    return RENDER_CITATION_SYMBOL_MOVED % (path_text, cited, symbol, start)

def note_citation(problems: List[str]) -> str:
    """Render the stale citations found in the model's facts."""
    return RENDER_NOTE_CITATION % ", ".join(problems)

def note_plan(named: str, all_pass: bool) -> str:
    """Describe a planned path that is absent from the project tree."""
    template = RENDER_NOTE_PLAN_PASS if all_pass else RENDER_NOTE_PLAN_FAIL
    return template % (named, PLAN_PROBE_ROOTS)

def contradiction_non_bool(named: str, plural: bool) -> str:
    """Describe verdicts that are not strict booleans."""
    return RENDER_CONTRADICTION_NON_BOOL % ("s" if plural else "", named, "are" if plural else "is")

def contradiction_pass_count(claimed: int, actual: int) -> str:
    """Describe a mismatch between pass_count and true requirement verdicts."""
    return RENDER_CONTRADICTION_PASS_COUNT % (claimed, actual)

def contradiction_all_pass_true(named: str, plural: bool) -> str:
    """Describe all_pass=true with false requirements."""
    return RENDER_CONTRADICTION_ALL_PASS_TRUE % (named, "are" if plural else "is")

def contradiction_all_pass_false(total: int) -> str:
    """Describe all_pass=false when every requirement is true."""
    return RENDER_CONTRADICTION_ALL_PASS_FALSE % total

def note_score_contradiction(problems: List[str]) -> str:
    """Render score contradictions and the required correction."""
    return RENDER_NOTE_SCORE_CONTRADICTION % ", ".join(problems)

def round_problem(round_number: Any, problem: str) -> str:
    """Describe a validation problem without exposing execution identifiers."""
    del round_number
    return RENDER_ROUND_PROBLEM % problem

def note_mirror_drift(keys: List[str]) -> str:
    """Render advisory notes withheld because their mirror diverged."""
    lost = [MIRROR_LOST_LABELS[key] for key in keys if key in MIRROR_LOST_LABELS]
    return RENDER_NOTE_MIRROR_DRIFT % ", ".join(lost)

def note_repeated_call(items: List[Tuple[str, int]]) -> str:
    """Render identical tool-call results and bounded retry guidance."""
    # Resolve the mutable runtime threshold lazily so config.py can own its
    # validation diagnostics in this catalog without a circular import.
    from .config import REPEAT_CALL_HARD
    body = ", ".join(RENDER_NOTE_REPEATED_CALL_ITEM % label for label, _count in items[:3])
    note = RENDER_NOTE_REPEATED_CALL % body
    if any(count >= REPEAT_CALL_HARD for _, count in items):
        note += RENDER_NOTE_REPEATED_CALL_HARD
    return note

def note_dead_round(streak: int) -> str:
    """Render action-only recovery guidance without exposing counters or streaks."""
    del streak
    return (
        RENDER_NOTE_DEAD_ROUND_HEAD
        + RENDER_NOTE_DEAD_ROUND_FIRST
        + " Do not narrate the loop or manufacture work. If blocked, state the concrete blocker and move to an independent useful task."
    )

def note_round_count(
    old: int, new: int, base: int, dead: int, failed_round: int
) -> str:
    """Compatibility helper, round-counter changes are not model-facing guidance."""
    return RENDER_NOTE_ROUND_COUNT

def note_unsized(default: int) -> str:
    """Compatibility helper. Task execution cadence is runtime/user-owned."""
    return RENDER_NOTE_UNSIZED

def note_adaptive(min_rounds: int, info: Dict[str, Any]) -> str:
    """Render only actionable recovery guidance, execution counters stay private."""
    if info.get("last_dead"):
        return note_dead_round(int(info.get("dead_streak") or 1))
    return ""


def assemble_notes(header: str, parts: List[str], max_chars: int) -> str:
    """Joins the notes that fit the budget, in the order they were produced.

    An over-budget note is dropped rather than truncated, so a late note can never
    cost an urgent one its space, and an empty part never reaches the block: a
    header with no body reads as a truncated message and spends tokens saying
    nothing. The caller owns the order, because priority is a decision about what
    the model should read first.
    """
    kept: List[str] = []
    for part in parts:
        if not part:
            continue
        projected = len(header) + 1 + sum(len(p) + 1 for p in kept) + len(part)
        if projected > max_chars:
            continue
        kept.append(part)
    if not kept:
        return ""
    return "%s\n%s" % (header, "\n".join(kept))

def profile_directive(profile: Optional[str]) -> str:
    """Return the code-owned role directive for a normalized agent profile."""
    key = str(profile or "general").strip().lower()
    return AGENT_PROFILE_DIRECTIVES.get(key, AGENT_PROFILE_DIRECTIVES["general"])


def construct_round_prompt(
    rnd: int, min_rounds: int, state_dump: str, missing_state: bool = False,
    lessons_text: str = "", adaptive: Optional[Dict[str, Any]] = None,
    split_capable: bool = False,
    swarm_worker: bool = False,
    last_round_had_command: Optional[bool] = None,
    confirmation_pending: bool = False,
    confirmation_failed_round: int = 0,
    confirmation_pass_round: int = 0,
    preflight_required: bool = False,
    native_memory_active: bool = False,
) -> str:
    """Build the structured execution-round prompt from canonical YAML fragments.

    This function owns conditional composition only. Standard instructions,
    engineering-reality checks and the mandatory user-accountability overlay
    come from the validated built-in prompt catalog. Task-specific edits are
    supplied by each session's untrusted ``prompts.yaml`` profile.
    """
    from . import reasoning

    warning_prefix = MISSING_STATE_WARNING if missing_state else ""
    compact_state = reasoning.compact_dump(state_dump)
    sections = [(RENDER_CURRENT_STATE % ((warning_prefix + '\n' if warning_prefix else '') + 'WORK PASS', compact_state)).lstrip()]
    sections.append(CODE_OWNERSHIP_PROTOCOL)
    sections.append(USER_INTENT_CONTEXT_PROTOCOL)
    sections.append(USER_ACCOUNTABILITY_PROTOCOL)
    if split_capable:
        sections.append(SUPERVISION_PROTOCOL)
    if split_capable:
        sections.append(SWARM_WORKER_GUIDANCE if swarm_worker else SWARM_COORDINATOR_GUIDANCE)
    elif rnd == 1:
        sections.append(SWARM_UNAVAILABLE_GUIDANCE)
    if rnd == 1:
        sections.append(FIRST_ROUND_BRIEF)
        if split_capable and not swarm_worker:
            sections.append(SPLIT_GUIDANCE)
    sections.append(COGNITIVE_PROTOCOL)
    # The code-owned reality-check protocol appears in every round, including
    # worker rounds, with depth-aware detail to keep routine tasks proportionate.
    preflight_state = reasoning.state_from_dump(state_dump).get("preflight")
    depth = preflight_state.get("depth") if isinstance(preflight_state, dict) else None
    if depth == "light":
        reality_protocol = ENGINEERING_REALITY_PROTOCOL_LIGHT
    elif depth == "standard":
        reality_protocol = ENGINEERING_REALITY_PROTOCOL_STANDARD
    else:
        reality_protocol = ENGINEERING_REALITY_PROTOCOL
    sections.append(reality_protocol)
    if preflight_required:
        sections.append(TASK_PREFLIGHT_PROTOCOL if rnd == 1 else TASK_PREFLIGHT_REMINDER)
    sections.append(ROUND_REASONING_PROTOCOL)
    # Cognitive context is advisory. A packaging/import problem must never stop
    # the authoritative task state and the normal execution prompt from rendering.
    try:
        from . import cognition
        cognitive_context = cognition.render_cognitive_context(
            state_dump, preflight_required=preflight_required
        )
    except Exception:
        cognitive_context = ""
    if cognitive_context:
        sections.append(cognitive_context)
    if native_memory_active:
        sections.append(NATIVE_MEMORY_PROTOCOL if rnd == 1 else NATIVE_MEMORY_REMINDER)
    try:
        from .knowledge import ENABLED as _KNOWLEDGE_ENABLED
    except Exception:
        _KNOWLEDGE_ENABLED = True
    if _KNOWLEDGE_ENABLED:
        sections.append(KNOWLEDGE_PROTOCOL if rnd == 1 else RENDER_SHARED_KNOWLEDGE)
    notes = reasoning.render_notes(
        state_dump, REASONING_NOTES_HEADER, min_rounds=min_rounds, rnd=rnd,
        last_round_had_command=last_round_had_command,
        confirmation_pending=confirmation_pending,
        confirmation_failed_round=confirmation_failed_round,
        confirmation_pass_round=confirmation_pass_round,
    )
    if notes:
        sections.append(notes)
    if adaptive:
        observed = note_adaptive(min_rounds, adaptive)
        if observed:
            sections.append(observed)
    scores = reasoning.scores_from_dump(state_dump)
    if scores:
        latest = scores[-1]
        if not (isinstance(latest, dict) and latest.get("all_pass") is True):
            sections.append(REASONING_PROTOCOL)
    if lessons_text:
        sections.append(lessons_text)
    return "\n\n".join(sections)
