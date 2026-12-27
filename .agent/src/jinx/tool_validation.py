# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Validation and normalization of tool-call payloads received over editor IPC.

This layer checks message shape, call-id integrity, advertised host capabilities,
preflight approvals and protected project paths before the runner persists or
executes a tool call. The editor/OS remains the actual execution permission
boundary; these checks validate JINX's protocol contract.
"""

from __future__ import annotations

import logging
from pathlib import PurePosixPath
from typing import Any, Dict, List, Optional, Tuple

from . import errors, prompts, recovery, sessions

logger = logging.getLogger("jinx.runner")

def _validate_tool_use_block(block: Dict[str, Any]) -> Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Validate a single `tool_use` block and normalize its `input`.

    Returns (id, name, params, error_result). If validation fails, id/name/params
    are None and error_result contains a `tool_result` dict describing the error.
    """
    tool_use_id = block.get("id")
    name = block.get("name")
    params = block.get("input") if ("input" in block) else {}

    if not isinstance(tool_use_id, str) or not isinstance(name, str):
        logger.error(errors.LOG_MESSAGES['runner.malformed_tool_use_block'], tool_use_id, name)
        return None, None, None, {
            "type": "tool_result", "tool_use_id": tool_use_id or "",
            "content": prompts.MALFORMED_TOOL_BLOCK_MSG
        }

    if params is None:
        params = {}

    if not isinstance(params, dict):
        logger.error(errors.LOG_MESSAGES['runner.malformed_tool_use_block_2'], params)
        return None, None, None, {
            "type": "tool_result", "tool_use_id": tool_use_id,
            "content": prompts.INVALID_TOOL_BLOCK_INPUT_MSG
        }

    return tool_use_id, name, params, None


def _file_write_policy_error(raw_path: Any) -> Optional[str]:
    """Reject file_write targets outside the project and JINX-owned control files.

    This is an IPC policy check, not a filesystem sandbox: native editor shell,
    patch, or external tools still require host/OS enforcement.
    """
    if not isinstance(raw_path, str) or not raw_path.strip():
        return "JINX rejected file_write: path must be a non-empty string."
    try:
        label, target = recovery._normalize_path(raw_path, sessions.project_root())
    except recovery.RecoveryError as exc:
        return f"JINX rejected this file_write path: {exc}"
    if target is None:
        return "JINX rejected file_write outside the project root. Use an approved project-relative path."

    parts = tuple(part.casefold() for part in PurePosixPath(label).parts)
    filename = parts[-1] if parts else ""
    protected_names = {
        "jinx.yaml", "jinx_run_state.yaml", "jinx_request.yaml", "jinx_response.yaml",
        "jinx_gate.yaml", "jinx_gate.token", "supervisor-control.yaml", "card.yaml",
        "round.yaml", "gate.yaml", "split.yaml",
    }
    is_agent_root_control = len(parts) == 2 and parts[0] == ".agent" and filename in {
        "jinx.yaml", "jinx_run_state.yaml", "jinx_request.yaml", "jinx_response.yaml",
        "jinx_gate.yaml", "jinx_gate.token", "supervisor-control.yaml",
    }
    is_session_control = (
        len(parts) >= 4 and parts[:3] == (".agent", "ipc", "sessions")
        and (filename in protected_names or filename.endswith(".lock"))
    )
    is_recovery_control = len(parts) >= 2 and parts[:2] == (".agent", "recovery")
    if is_agent_root_control or is_session_control or is_recovery_control:
        return f"JINX rejected file_write to protected control-plane path: {label}"
    return None


def _validated_tool_calls(
    tool_blocks: List[Dict[str, Any]], *, file_write_allowed: bool,
    host_capabilities: Any = None, preflight: Any = None,
    used_tool_ids: Optional[set[str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Validate model tool blocks and enforce the preflight write gate.

    The host still enforces actual execution permissions. This extra check is
    specifically for the canonical file_write IPC action, including stale or
    hand-crafted responses that ignore the current per-request tool schema.
    """
    valid_calls: List[Dict[str, Any]] = []
    rejections: List[Dict[str, Any]] = []
    advertised = set(host_capabilities) if isinstance(host_capabilities, list) else set()
    preflight_resources = getattr(preflight, "resources", []) if preflight is not None else []
    previously_used_ids = set(used_tool_ids or ())
    batch_id_counts: Dict[str, int] = {}
    for candidate in tool_blocks:
        if isinstance(candidate, dict):
            candidate_id = candidate.get("id")
            if isinstance(candidate_id, str) and candidate_id:
                batch_id_counts[candidate_id] = batch_id_counts.get(candidate_id, 0) + 1
    for block in tool_blocks:
        tool_use_id, name, params, error = _validate_tool_use_block(block)
        if error:
            rejections.append(error)
            continue
        if not tool_use_id.strip():
            rejections.append({
                "type": "tool_result", "tool_use_id": tool_use_id,
                "content": "JINX rejected a tool call with an empty tool_use_id.",
            })
            continue
        if tool_use_id in previously_used_ids:
            rejections.append({
                "type": "tool_result", "tool_use_id": tool_use_id,
                "content": "JINX rejected a reused tool_use_id. Every tool call ID must be unique within the run.",
            })
            continue
        if batch_id_counts.get(tool_use_id, 0) > 1:
            rejections.append({
                "type": "tool_result", "tool_use_id": tool_use_id,
                "content": "JINX rejected every call using a duplicated tool_use_id in the same response. Generate a new unique ID for each call.",
            })
            continue
        if name == "file_write":
            path_error = _file_write_policy_error(params.get("path"))
            if path_error:
                rejections.append({"type": "tool_result", "tool_use_id": tool_use_id, "content": path_error})
                continue
        if name == "file_write" and not file_write_allowed:
            rejections.append({
                "type": "tool_result", "tool_use_id": tool_use_id,
                "content": errors.ERROR_MESSAGES["preflight.file_write_blocked"],
            })
            continue
        if name not in {"file_read", "bash_exec", "file_write"} and name not in advertised:
            rejections.append({
                "type": "tool_result", "tool_use_id": tool_use_id,
                "content": errors.RUNTIME_NOTICES["tool.host_capability_unavailable"],
            })
            continue
        if name in ("asset_download", "integration_install"):
            if not file_write_allowed or getattr(preflight, "schema_version", 0) < 3 or getattr(preflight, "stage", None) != "ready":
                rejections.append({
                    "type": "tool_result", "tool_use_id": tool_use_id,
                    "content": errors.RUNTIME_NOTICES["tool.resource_install_waits_for_ready_preflight"],
                })
                continue
            expected_kind = "asset" if name == "asset_download" else "integration"
            matches = []
            for resource in preflight_resources:
                if getattr(resource, "kind", None) != expected_kind or getattr(resource, "status", None) != "approved":
                    continue
                if name == "asset_download":
                    matched = (params.get("url") == resource.url and params.get("destination") == resource.destination
                               and params.get("licence") == resource.licence and params.get("resource_name") == resource.name)
                else:
                    matched = (params.get("url") == resource.url and params.get("name") == resource.name
                               and params.get("version") == resource.version and params.get("scope") == resource.scope)
                if matched and params.get("approval_request_id") == resource.approval_request_id:
                    matches.append(resource)
            if not matches:
                rejections.append({
                    "type": "tool_result", "tool_use_id": tool_use_id,
                    "content": errors.RUNTIME_NOTICES["tool.resource_request_not_approved"],
                })
                continue
        valid_calls.append({"id": tool_use_id, "name": name, "params": params})
    return valid_calls, rejections


def _clean_block(block: Any) -> Dict[str, Any]:
    """A content block of the editor's reply as a dict whose text, for a text block, is a string.

    The editor writes the reply by hand, as YAML, and a bare scalar there becomes a number, a boolean or
    nothing (``text: 42``, ``text: yes``, an empty ``text:``). Such a reply is still a reply: its text is
    what it says, not a reason to stop the run with a traceback.
    """
    if not isinstance(block, dict):
        return {"type": "text", "text": "" if block is None else str(block)}
    if block.get("type") == "text" and not isinstance(block.get("text"), str):
        text = block.get("text")
        return {**block, "text": "" if text is None else str(text)}
    return block
