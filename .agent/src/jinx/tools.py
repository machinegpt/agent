# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Canonical tool contract between JINX and the editor CLI host.

The editor owns execution of these tools. JINX declares only the stable names
and input shapes, then receives the host's results. It does not implement a
second filesystem editor, shell, or file-access policy. Keep protocol field
names stable across supported editor integrations.
"""

import copy
from typing import Any, Dict, List

from . import prompts


TOOL_SCHEMA: List[Dict[str, Any]] = [
    {
        "name": "file_read",
        "description": (
            prompts.TOOL_TEXT['file_read.description']
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": prompts.TOOL_TEXT['file_read.path.description']},
                "start_line": {
                    "type": "integer",
                    "description": prompts.TOOL_TEXT['file_read.start_line.description'],
                },
                "end_line": {
                    "type": "integer",
                    "description": prompts.TOOL_TEXT['file_read.end_line.description'],
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "bash_exec",
        "description": (
            prompts.TOOL_TEXT['bash_exec.description']
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "script": {
                    "type": "string",
                    "description": prompts.TOOL_TEXT['bash_exec.script.description'],
                },
            },
            "required": ["script"],
        },
    },
    {
        "name": "file_write",
        "description": (
            prompts.TOOL_TEXT['file_write.description']
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": prompts.TOOL_TEXT['file_write.path.description']},
                "content": {"type": "string", "description": prompts.TOOL_TEXT['file_write.content.description']},
            },
            "required": ["path", "content"],
        },
    },
]


OPTIONAL_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "web_search",
        "description": prompts.TOOL_TEXT['web_search.description'],
        "input_schema": {"type": "object", "properties": {"query": {"type": "string", "minLength": 1, "maxLength": 500}}, "required": ["query"]},
    },
    {
        "name": "web_fetch",
        "description": prompts.TOOL_TEXT['web_fetch.description'],
        "input_schema": {"type": "object", "properties": {"url": {"type": "string", "minLength": 8, "maxLength": 2048}}, "required": ["url"]},
    },
    {
        "name": "asset_search",
        "description": prompts.TOOL_TEXT['asset_search.description'],
        "input_schema": {"type": "object", "properties": {"query": {"type": "string", "minLength": 1, "maxLength": 500}}, "required": ["query"]},
    },
    {
        "name": "integration_search",
        "description": prompts.TOOL_TEXT['integration_search.description'],
        "input_schema": {"type": "object", "properties": {"query": {"type": "string", "minLength": 1, "maxLength": 500}}, "required": ["query"]},
    },
    {
        "name": "project_search",
        "description": prompts.TOOL_TEXT['project_search.description'],
        "input_schema": {"type": "object", "properties": {"query": {"type": "string", "minLength": 1, "maxLength": 500}}, "required": ["query"]},
    },
    {
        "name": "asset_inspect",
        "description": prompts.TOOL_TEXT['asset_inspect.description'],
        "input_schema": {"type": "object", "properties": {"path": {"type": "string", "minLength": 1, "maxLength": 1024}}, "required": ["path"]},
    },
    {
        "name": "user_approval",
        "description": prompts.TOOL_TEXT['user_approval.description'],
        "input_schema": {"type": "object", "properties": {
            "approval_type": {"type": "string", "enum": ["execution_estimate", "resource"]},
            "purpose": {"type": "string", "minLength": 1, "maxLength": 1000},
            "estimated_hours": {"type": "number", "minimum": 0},
            "estimated_elapsed_hours": {"type": "number", "minimum": 0},
            "resource_kind": {"type": "string", "enum": ["asset", "integration"]},
            "resource_name": {"type": "string"}, "resource_url": {"type": "string"},
            "destination": {"type": "string"}, "licence": {"type": "string"},
            "version": {"type": "string"}, "scope": {"type": "string", "enum": ["project", "user", "editor"]}
        }, "required": ["approval_type", "purpose"]},
    },
    {
        "name": "asset_download",
        "description": prompts.TOOL_TEXT['asset_download.description'],
        "input_schema": {"type": "object", "properties": {"url": {"type": "string"}, "destination": {"type": "string"}, "licence": {"type": "string"}, "resource_name": {"type": "string"}, "approval_request_id": {"type": "string"}}, "required": ["url", "destination", "licence", "resource_name", "approval_request_id"]},
    },
    {
        "name": "integration_install",
        "description": prompts.TOOL_TEXT['integration_install.description'],
        "input_schema": {"type": "object", "properties": {"name": {"type": "string"}, "version": {"type": "string"}, "url": {"type": "string"}, "scope": {"type": "string", "enum": ["project", "user", "editor"]}, "approval_request_id": {"type": "string"}}, "required": ["name", "version", "url", "scope", "approval_request_id"]},
    },
]
OPTIONAL_CAPABILITY_NAMES = tuple(item["name"] for item in OPTIONAL_TOOL_SCHEMAS)
# Host facilities are session-level native features, not tool names. A host must
# explicitly confirm that a feature is enabled and usable in the current session.
HOST_FACILITY_NAMES = ("native_memory",)
MIN_NATIVE_TEAM_WORKERS = 5
MODEL_SELECTION_SOURCES = frozenset(("user_settings", "editor_maximum"))
_NON_NATIVE_TEAM_TOOL_NAMES = {
    # Shell/process launchers are execution tools, not child-agent contexts.
    "bash", "bash_exec", "shell", "terminal", "run_in_terminal", "exec", "execute",
    "powershell", "cmd", "tmux", "spawn_process", "run_command",
    # JINX's own request tools cannot create editor-native subagents.
    "file_read", "file_write", "web_search", "web_fetch", "asset_search",
    "asset_download", "integration_install",
} | {
    str(item.get("name", "")).strip().casefold()
    for item in TOOL_SCHEMA + OPTIONAL_TOOL_SCHEMAS
    if isinstance(item, dict) and isinstance(item.get("name"), str)
}
_NON_NATIVE_TEAM_TOOL_TOKENS = {
    "bash", "shell", "terminal", "tmux", "powershell", "cmd",
    "exec", "execute", "process", "command",
}


def native_model_policy(value: Any) -> Dict[str, Any] | None:
    """Return a verified, editor-neutral model-inheritance contract.

    JINX deliberately does not rank model names or assume that every editor
    exposes the same model catalogue, tier labels, CLI flags, or reasoning
    controls. The host owns that mapping. It must confirm that the user's
    configured model is preserved, or (when the user has not selected one)
    that the editor's own maximum-capability model is active. Every child must
    then use the coordinator's exact effective model and generation settings.

    The model identifier is optional and opaque: some editors can prove model
    inheritance without exposing a stable identifier. The behavioral
    guarantees, not a guessed model name, authorize native swarm dispatch.
    """
    if not isinstance(value, dict):
        return None
    policy = value.get("model_policy")
    if not isinstance(policy, dict):
        return None
    selection_source = policy.get("selection_source")
    if (policy.get("verified") is not True
            or not isinstance(selection_source, str)
            or selection_source not in MODEL_SELECTION_SOURCES
            or policy.get("user_selection_preserved") is not True
            or policy.get("effective_model_verified") is not True
            or policy.get("workers_match_coordinator") is not True
            or policy.get("generation_settings_preserved") is not True
            or policy.get("allow_downgrade") is not False):
        return None

    normalized: Dict[str, Any] = {
        "verified": True,
        "selection_source": selection_source,
        "user_selection_preserved": True,
        "effective_model_verified": True,
        "workers_match_coordinator": True,
        "generation_settings_preserved": True,
        "allow_downgrade": False,
    }
    # Keep an optional host-native model key as opaque diagnostic evidence.
    # Never parse it, compare its spelling, or use it to infer model quality.
    model_id = policy.get("effective_model_id")
    if (isinstance(model_id, str) and model_id.strip()
            and len(model_id.strip()) <= 512
            and not any(ord(char) < 32 for char in model_id)):
        normalized["effective_model_id"] = model_id.strip()
    return normalized


def native_team_capacity(value: Any, *, confirmed: bool = True) -> int:
    """Return verified native capacity with a no-downgrade model guarantee.

    A JINX IPC session, shell process, terminal tab or helper session is not a
    native editor subagent. A host must explicitly confirm a native spawn tool,
    its supported concurrent child count, and that spawned workers preserve the
    coordinator's effective model and generation settings without downgrading.
    """
    # A capability is trusted only after an explicit boolean confirmation.
    # Truthy strings/integers must not authorize native team dispatch.
    if confirmed is not True or not isinstance(value, dict):
        return 0
    if value.get("available") is not True or value.get("native") is not True:
        return 0
    spawn_tool = value.get("spawn_tool")
    capacity = value.get("max_concurrency")
    if not isinstance(spawn_tool, str) or not spawn_tool.strip():
        return 0
    normalized_tool = spawn_tool.strip().casefold()
    if normalized_tool in _NON_NATIVE_TEAM_TOOL_NAMES:
        return 0
    name_tokens = (
        normalized_tool.replace("-", "_").replace(".", "_")
        .replace(":", "_").split("_")
    )
    if any(token in _NON_NATIVE_TEAM_TOOL_TOKENS for token in name_tokens):
        return 0
    if (not isinstance(capacity, int) or isinstance(capacity, bool)
            or capacity < MIN_NATIVE_TEAM_WORKERS):
        return 0
    if native_model_policy(value) is None:
        return 0
    return capacity


def tool_schema(*, include_file_write: bool = True, host_capabilities: Any = None) -> List[Dict[str, Any]]:
    """Return an isolated copy of the host contract for the current task stage.

    The runner withholds the canonical file-write action until the durable task
    preflight reaches ``ready``. Shell access remains editor-controlled and is
    not a security sandbox, preflight instructions therefore require read-only
    shell commands until the gate opens.
    """
    tools = TOOL_SCHEMA if include_file_write else [
        tool for tool in TOOL_SCHEMA if tool.get("name") != "file_write"
    ]
    advertised = set(host_capabilities) if isinstance(host_capabilities, list) else set()
    optional = [tool for tool in OPTIONAL_TOOL_SCHEMAS if tool.get("name") in advertised]
    return copy.deepcopy(list(tools) + optional)


def host_capability_request() -> Dict[str, Any]:
    """Describe optional tools, native facilities, model policy and native team handshake."""
    return {
        "protocol_version": 2,
        "optional_capabilities": list(OPTIONAL_CAPABILITY_NAMES),
        "host_facilities": {
            "response_field": "host_facilities",
            "supported": list(HOST_FACILITY_NAMES),
            "meaning": {
                "native_memory": (
                    "The current editor session has an enabled native cross-session memory facility "
                    "that the host can both read and write for stable reusable facts. Session transcript "
                    "archives, resume/fork, and conversation history alone do not qualify."
                ),
            },
            "response_required_on_every_llm_generate": True,
            "report_empty_list_when_unavailable": True,
            "advertise_only_if_enabled_and_usable": True,
        },
        "generation_model_policy": {
            "protocol": "jinx.model-policy.v1",
            "selection_order": ["user_settings", "editor_maximum"],
            "user_selection_has_priority": True,
            "when_no_user_selection": "use_the_highest_capability_model_available_to_this_editor_account",
            "selection_scope": "coordinator_and_every_llm_generation",
            "apply_and_verify_before_generation": True,
            "keep_selection_for_entire_jinx_run": True,
            "swarm_workers": "same_effective_model_as_coordinator",
            "preserve_generation_settings": True,
            "allow_downgrade": False,
            "if_selection_unavailable_or_unverifiable": "stop_before_generation_and_report_blocker",
            "model_ids_and_tier_names": "opaque_editor_owned_values; do_not_guess_or_rank_in_jinx",
            "task_model_hints": "ignore_legacy_model_hint; never_override_user_or_editor_selection",
            "required_host_team_confirmation": {
                "response_path": "host_team.model_policy",
                "fields": [
                    "verified", "selection_source", "user_selection_preserved",
                    "effective_model_verified", "workers_match_coordinator",
                    "generation_settings_preserved", "allow_downgrade",
                ],
                "selection_source_values": sorted(MODEL_SELECTION_SOURCES),
            },
            "if_worker_model_cannot_be_kept_identical": "do_not_dispatch_native_swarm; use_single_session_fallback",
        },
        "team_orchestration": {
            "response_field": "host_team",
            "native_only": True,
            "minimum_concurrency": MIN_NATIVE_TEAM_WORKERS,
            "required_fields_when_available": [
                "available", "native", "spawn_tool", "max_concurrency", "model_policy",
            ],
            "required_fields_when_unavailable": ["available", "native", "reason"],
            "capacity_counts_children_only": True,
            "meaning": (
                "available is true only when the current editor exposes a native child-agent spawn API, "
                "the host must run each worker inside a native child-agent context and preserve the "
                "coordinator's effective model and generation settings exactly. Shell-launched JINX "
                "processes, extra terminals, tmux panes and ordinary IPC sessions do not qualify."
            ),
            "report_unavailable_when_missing": True,
        },
        "advertise_only_if_implemented": True,
    }
