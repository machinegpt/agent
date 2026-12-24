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
MIN_NATIVE_TEAM_WORKERS = 5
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


def native_team_capacity(value: Any, *, confirmed: bool = True) -> int:
    """Return the verified native child-agent capacity, or zero when unavailable.

    A JINX IPC session, shell process, terminal tab or helper session is not a
    native editor subagent. A host must explicitly confirm that it exposes a
    native spawn tool and report its supported concurrent child count.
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
    """Describe optional tools and the separate native child-agent handshake."""
    return {
        "protocol_version": 1,
        "optional_capabilities": list(OPTIONAL_CAPABILITY_NAMES),
        "team_orchestration": {
            "response_field": "host_team",
            "native_only": True,
            "minimum_concurrency": MIN_NATIVE_TEAM_WORKERS,
            "required_fields_when_available": ["available", "native", "spawn_tool", "max_concurrency"],
            "required_fields_when_unavailable": ["available", "native", "reason"],
            "capacity_counts_children_only": True,
            "meaning": (
                "available is true only when the current editor exposes a native child-agent spawn API, "
                "the host must run each worker inside a native child-agent context. Shell-launched JINX "
                "processes, extra terminals, tmux panes and ordinary IPC sessions do not qualify."
            ),
            "report_unavailable_when_missing": True,
        },
        "advertise_only_if_implemented": True,
    }
