# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root; installed projects receive the license files in .agent/.

"""Canonical tool contract between JINX and the editor CLI host.

The editor owns execution of these tools. JINX declares only the stable names
and input shapes, then receives the host's results; it does not implement a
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


def tool_schema(*, include_file_write: bool = True, host_capabilities: Any = None) -> List[Dict[str, Any]]:
    """Return an isolated copy of the host contract for the current task stage.

    The runner withholds the canonical file-write action until the durable task
    preflight reaches ``ready``. Shell access remains editor-controlled and is
    not a security sandbox; preflight instructions therefore require read-only
    shell commands until the gate opens.
    """
    tools = TOOL_SCHEMA if include_file_write else [
        tool for tool in TOOL_SCHEMA if tool.get("name") != "file_write"
    ]
    advertised = set(host_capabilities) if isinstance(host_capabilities, list) else set()
    optional = [tool for tool in OPTIONAL_TOOL_SCHEMAS if tool.get("name") in advertised]
    return copy.deepcopy(list(tools) + optional)


def host_capability_request() -> Dict[str, Any]:
    """Describe optional tools the current runtime knows how to validate."""
    return {
        "protocol_version": 1,
        "optional_capabilities": list(OPTIONAL_CAPABILITY_NAMES),
        "advertise_only_if_implemented": True,
    }
