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
from typing import Any, Dict, List, Mapping

from . import prompts


_EXECUTION_REFUSAL_STATUSES = frozenset((
    "blocked", "refused", "denied", "not_executed", "not-executed",
))
_FAILURE_STATUSES = frozenset((
    "error", "failed", "failure", "timeout", "cancelled", "canceled",
))


def host_result_was_executed(result: Mapping[str, Any]) -> bool:
    """Whether the host explicitly says this exact tool call was executed.

    This is an unsigned host assertion, not cryptographic proof. Keep the
    rejection rules shared by the runner and recovery store so they cannot
    disagree about blocked, synthetic, stale or refused results.
    """
    if result.get("executed") is not True:
        return False
    if result.get("blocked") is True or result.get("synthetic") is True:
        return False
    status = result.get("status")
    return not (isinstance(status, str) and status.strip().casefold() in _EXECUTION_REFUSAL_STATUSES)


def host_result_succeeded(result: Mapping[str, Any]) -> bool:
    """Whether an executed host result is free of explicit failure metadata."""
    if not host_result_was_executed(result):
        return False
    if result.get("success") is False or result.get("ok") is False:
        return False
    status = result.get("status")
    if isinstance(status, str) and status.strip().casefold() in _FAILURE_STATUSES:
        return False
    if result.get("isError") is True or result.get("is_error") is True:
        return False
    return result.get("error") in (None, False, "", {})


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
MIN_NATIVE_TEAM_WORKERS = 1
MODEL_SELECTION_SOURCES = frozenset(("user_settings", "editor_maximum"))
WORKER_SPAWN_ENFORCEMENTS = frozenset((
    "native_tool_exclusion", "native_permission_deny", "fail_closed_hook", "enforced_depth_limit",
))
WORKER_REENTRY_ENFORCEMENTS = frozenset((
    "fail_closed_hook", "native_command_permission_deny", "shell_tool_exclusion", "host_sandbox_blocklist",
))
WORKER_CONTROL_PLANE_ENFORCEMENTS = frozenset((
    "native_permission_policy", "fail_closed_all_write_hook", "host_sandbox_blocklist",
))
COORDINATOR_SHELL_ENFORCEMENTS = frozenset((
    "fail_closed_hook", "native_command_permission_deny", "host_sandbox_blocklist",
))
NATIVE_SESSION_DELETE_METHODS = frozenset((
    "acp_session_delete", "codex_cli_delete", "gemini_cli_delete", "host_native_tool",
))
NATIVE_SESSION_DELETE_SEMANTICS = frozenset(("hard", "history_only", "unknown"))


def native_session_lifecycle(value: Any) -> Dict[str, Any] | None:
    """Validate an optional host-native child-session close/delete capability.

    This is deliberately not part of the swarm-dispatch gate. Editors that do
    not expose a safe delete API may still run a swarm; their native transcripts
    remain under host retention policy instead of being removed from disk by JINX.
    """
    if not isinstance(value, dict):
        return None
    policy = value.get("session_lifecycle")
    if not isinstance(policy, dict):
        return None
    method = policy.get("delete_method")
    semantics = policy.get("delete_semantics")
    if (policy.get("verified") is not True
            or policy.get("scope") != "root_spawned_children"
            or policy.get("handles_mapped") is not True
            or policy.get("close_supported") is not True
            or policy.get("delete_supported") is not True
            or not isinstance(method, str)
            or method not in NATIVE_SESSION_DELETE_METHODS
            or not isinstance(semantics, str)
            or semantics not in NATIVE_SESSION_DELETE_SEMANTICS):
        return None
    normalized: Dict[str, Any] = {
        "verified": True,
        "scope": "root_spawned_children",
        "handles_mapped": True,
        "close_supported": True,
        "delete_supported": True,
        "delete_method": method,
        "delete_semantics": semantics,
    }
    tool_name = policy.get("delete_tool_name")
    if method == "host_native_tool":
        if (not isinstance(tool_name, str) or not tool_name.strip()
                or len(tool_name.strip()) > 160
                or any(ord(char) < 32 for char in tool_name)):
            return None
        normalized["delete_tool_name"] = tool_name.strip()
    return normalized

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


def native_worker_spawn_policy(value: Any) -> Dict[str, Any] | None:
    """Require host-enforced denial of agent spawning in every worker context.

    Prompt text is not an enforcement boundary. The host must deny native
    spawning, shell/CLI re-entry, and writes to root-owned control-plane files
    for every child worker through effective host permissions or isolation.
    """
    if not isinstance(value, dict):
        return None
    policy = value.get("worker_spawn_policy")
    if not isinstance(policy, dict):
        return None
    enforcement = policy.get("enforcement")
    reentry_enforcement = policy.get("shell_reentry_enforcement")
    control_plane_enforcement = policy.get("control_plane_write_enforcement")
    if (policy.get("verified") is not True
            or policy.get("worker_spawn_denied") is not True
            or policy.get("shell_cli_reentry_denied") is not True
            or policy.get("root_control_plane_write_denied") is not True
            or policy.get("control_plane_write_scope") != "all_write_surfaces"
            or policy.get("scope") != "every_worker_context"
            or not isinstance(enforcement, str)
            or enforcement not in WORKER_SPAWN_ENFORCEMENTS
            or not isinstance(reentry_enforcement, str)
            or reentry_enforcement not in WORKER_REENTRY_ENFORCEMENTS
            or not isinstance(control_plane_enforcement, str)
            or control_plane_enforcement not in WORKER_CONTROL_PLANE_ENFORCEMENTS):
        return None
    return {
        "verified": True,
        "worker_spawn_denied": True,
        "shell_cli_reentry_denied": True,
        "root_control_plane_write_denied": True,
        "control_plane_write_scope": "all_write_surfaces",
        "control_plane_write_enforcement": control_plane_enforcement,
        "scope": "every_worker_context",
        "enforcement": enforcement,
        "shell_reentry_enforcement": reentry_enforcement,
    }


def native_coordinator_shell_policy(value: Any) -> Dict[str, Any] | None:
    """Require root-shell denial of JINX session creation outside native spawn.

    The root coordinator may use the supervisor CLI for existing assignments,
    but it must not create workers or independent JINX roots through shell.
    Native host spawn remains the only worker-creation path.
    """
    if not isinstance(value, dict):
        return None
    policy = value.get("coordinator_shell_policy")
    if not isinstance(policy, dict):
        return None
    enforcement = policy.get("enforcement")
    if (policy.get("verified") is not True
            or policy.get("task_cli_reentry_denied") is not True
            or policy.get("supervisor_cli_allowlist_only") is not True
            or policy.get("scope") != "root_coordinator_context"
            or not isinstance(enforcement, str)
            or enforcement not in COORDINATOR_SHELL_ENFORCEMENTS):
        return None
    return {
        "verified": True,
        "task_cli_reentry_denied": True,
        "supervisor_cli_allowlist_only": True,
        "scope": "root_coordinator_context",
        "enforcement": enforcement,
    }


def native_team_capacity(value: Any, *, confirmed: bool = True) -> int:
    """Return verified native capacity with model and single-coordinator guarantees.

    A JINX IPC session, shell process, terminal tab or helper session is not a
    native editor subagent. A host must explicitly confirm a native spawn tool,
    its supported capacity, exact coordinator model inheritance, and a native
    enforcement mechanism that prevents every worker from spawning children.
    """
    # A capability is trusted only after an explicit boolean confirmation.
    # Truthy strings/integers must not authorize native team dispatch.
    if confirmed is not True or not isinstance(value, dict):
        return 0
    if value.get("available") is not True or value.get("native") is not True:
        return 0
    # Every JINX process receives its own adapter attestation. A worker must
    # never inherit the root's team capability merely because the editor can
    # spawn agents in the parent context. Only an explicitly identified root
    # coordinator may dispatch; leaf workers remain single-session processes.
    if value.get("context_role") != "root_coordinator":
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
    if (native_model_policy(value) is None
            or native_worker_spawn_policy(value) is None
            or native_coordinator_shell_policy(value) is None):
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
    result = copy.deepcopy(list(tools) + optional)
    receipt_rule = (
        " Host result contract: include `executed: true` only after this exact call actually ran; "
        "for a refusal or synthetic result return `executed: false` and `blocked: true`. "
        "This YAML field is an unsigned host assertion, not cryptographic proof. "
        "Never fabricate a result or reuse a result from another tool_use_id."
    )
    for tool in result:
        description = tool.get("description")
        if isinstance(description, str) and "Host result contract:" not in description:
            tool["description"] = description + receipt_rule
    return result


def host_capability_request() -> Dict[str, Any]:
    """Describe optional tools, native facilities, model policy and native team handshake."""
    return {
        "protocol_version": 8,
        "optional_capabilities": list(OPTIONAL_CAPABILITY_NAMES),
        "trusted_metadata_transport": {
            "environment_variable": "JINX_HOST_METADATA_JSON",
            "producer": "trusted CLI host adapter outside model-generated response YAML",
            "model_may_author": False,
            "cryptographic_signature": False,
            "adapter_must_protect_from_model_and_worker": True,
            "max_json_bytes": 32768,
            "fields": ["host_capabilities", "host_facilities", "host_team"],
            "missing_or_invalid": "fail_closed; no native team, no native memory, no optional host capabilities",
        },
        "tool_execution_receipts": {
            "protocol": "jinx.tool-results.v2",
            "required_result_fields": ["tool_use_id", "executed"],
            "executed_true_means": "the exact requested operation actually ran",
            "refusal_fields": {"executed": False, "blocked": True},
            "result_id_scope": "exactly_one_result_for_each_call_in_the_current_pending_request",
            "unknown_stale_duplicate_or_missing_results": "rejected_and_never_count_as_execution_evidence",
            "file_read_evidence": "JINX independently reads the in-project file and compares the exact requested line range",
            "file_write_evidence": "JINX independently reads the in-project target after the host receipt and compares exact bytes, path, and byte length",
            "legacy_missing_executed_field": "unverified; never treated as success",
            "attestation": "unsigned_yaml_host_assertion; not cryptographically authenticated by JINX",
            "security_boundary": "JINX validates request/result identity and independently checks in-project file bytes, but cannot authenticate shell execution from the response YAML or prevent native editor tools outside JINX",
            "file_write_policy": "JINX rejects canonical file_write targets outside the project and protected .agent control-plane, IPC session-control, and recovery-vault paths; this does not constrain shell or other native editor write surfaces",
            "bash_exec_limit": "exit_code remains a host assertion; this protocol does not prevent native editor shell tools outside JINX",
        },
        "host_facilities": {
            "response_field": "JINX_HOST_METADATA_JSON.host_facilities",
            "supported": list(HOST_FACILITY_NAMES),
            "meaning": {
                "native_memory": (
                    "The current editor session has an enabled native cross-session memory facility "
                    "that the host can both read and write for stable reusable facts. Session transcript "
                    "archives, resume/fork, and conversation history alone do not qualify."
                ),
            },
            "adapter_refresh_required_when_session_or_host_changes": True,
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
                "response_path": "JINX_HOST_METADATA_JSON.host_team.model_policy",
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
            "response_field": "JINX_HOST_METADATA_JSON.host_team",
            "native_only": True,
            "minimum_concurrency": MIN_NATIVE_TEAM_WORKERS,
            "required_fields_when_available": [
                "available", "native", "context_role", "spawn_tool", "max_concurrency", "model_policy",
                "worker_spawn_policy", "coordinator_shell_policy",
            ],
            "optional_fields": ["session_lifecycle"],
            "session_lifecycle": {
                "response_path": "JINX_HOST_METADATA_JSON.host_team.session_lifecycle",
                "scope_value": "root_spawned_children",
                "required_fields": [
                    "verified", "scope", "handles_mapped", "close_supported",
                    "delete_supported", "delete_method", "delete_semantics",
                ],
                "delete_method_values": sorted(NATIVE_SESSION_DELETE_METHODS),
                "delete_tool_name_required_when_method": "host_native_tool",
                "delete_semantics_values": sorted(NATIVE_SESSION_DELETE_SEMANTICS),
                "meaning": (
                    "Optional capability only. It must identify a real host-native close-then-delete "
                    "API for direct child sessions spawned by this root and preserve an exact JINX-worker "
                    "to native-handle mapping. It never authorizes deleting the current root/user session "
                    "or unrelated sessions. A delete success may mean hard removal or history-only removal; "
                    "report the verified semantics and never claim physical erasure when semantics are unknown."
                ),
                "completion_receipt_fields": [
                    "requested_count", "deleted_count", "retained_count",
                    "delete_method", "delete_semantics", "blockers",
                ],
                "if_unavailable": "leave_native_editor_transcripts_under_host_retention; never_unlink_private_storage",
            },
            "required_fields_when_unavailable": ["available", "native", "reason"],
            "capacity_counts_children_only": True,
            "meaning": (
                "This object is trusted only when injected by the CLI adapter through JINX_HOST_METADATA_JSON; "
                "model-authored response YAML is never an attestation source. context_role must be "
                "root_coordinator for the root process and leaf_worker for every worker process; a "
                "leaf_worker is never authorized to dispatch, even when the host supports spawning. "
                "available is true only when the current editor exposes a native child-agent spawn API, "
                "the host runs workers inside native child-agent contexts, preserves the coordinator model "
                "and generation settings exactly, enforces worker_spawn_policy for every worker, denies "
                "writes to root-owned control-plane files through every worker write surface, and blocks "
                "root-shell JINX session creation except the supervisor control allowlist. "
                "Only the native spawn API may create a worker. Prompt-only no-delegation instructions do not qualify. Shell-launched JINX processes, "
                "extra terminals, tmux panes and ordinary IPC sessions do not qualify."
            ),
            "context_role_values": ["root_coordinator", "leaf_worker"],
            "context_role_is_process_local": True,
            "worker_process_must_receive_leaf_role": True,
            "required_worker_spawn_policy": {
                "response_path": "JINX_HOST_METADATA_JSON.host_team.worker_spawn_policy",
                "fields": [
                    "verified", "worker_spawn_denied", "shell_cli_reentry_denied",
                    "root_control_plane_write_denied", "control_plane_write_scope",
                    "control_plane_write_enforcement", "scope", "enforcement",
                    "shell_reentry_enforcement",
                ],
                "scope_value": "every_worker_context",
                "enforcement_values": sorted(WORKER_SPAWN_ENFORCEMENTS),
                "shell_reentry_enforcement_values": sorted(WORKER_REENTRY_ENFORCEMENTS),
                "control_plane_write_scope_value": "all_write_surfaces",
                "control_plane_write_enforcement_values": sorted(WORKER_CONTROL_PLANE_ENFORCEMENTS),
                "protected_paths": {
                    "root_queue": ".agent/ipc/sessions/<root_sid>/split.yaml",
                    "root_session_control": [
                        ".agent/ipc/sessions/<root_sid>/card.yaml",
                        ".agent/ipc/sessions/<root_sid>/round.yaml",
                        ".agent/ipc/sessions/<root_sid>/JINX.yaml",
                        ".agent/ipc/sessions/<root_sid>/jinx_run_state.yaml",
                        ".agent/ipc/sessions/<root_sid>/jinx_request.yaml",
                        ".agent/ipc/sessions/<root_sid>/jinx_response.yaml",
                        ".agent/ipc/sessions/<root_sid>/gate.yaml",
                        ".agent/ipc/sessions/<root_sid>/jinx_gate.token",
                        ".agent/ipc/sessions/<root_sid>/supervisor-control.yaml",
                        ".agent/ipc/sessions/<root_sid>/*.lock",
                    ],
                    "peer_session_control": "Equivalent card, round, state, request/response, gate, supervisor-control and lock files in peer sessions; except the worker's own private session directory.",
                    "allowed_worker_paths": [
                        "The worker's own private session directory",
                        ".agent/ipc/sessions/<recipient_sid>/inbox/new/**",
                        "Files explicitly granted by the root DAG assignment",
                    ],
                    "allowed_worker_path_notes": "The inbox path is write-only addressed mail delivery; it does not grant access to recipient session control files.",
                    "deny_all_write_surfaces": True,
                },
                "prompt_only_policy_is_insufficient": True,
            },
            "report_unavailable_when_missing": True,
            "required_coordinator_shell_policy": {
                "response_path": "JINX_HOST_METADATA_JSON.host_team.coordinator_shell_policy",
                "fields": [
                    "verified", "task_cli_reentry_denied", "supervisor_cli_allowlist_only",
                    "scope", "enforcement",
                ],
                "scope_value": "root_coordinator_context",
                "enforcement_values": sorted(COORDINATOR_SHELL_ENFORCEMENTS),
                "only_native_spawn_may_create_workers": True,
            },
        },
        "advertise_only_if_implemented": True,
    }
