# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Trusted CLI-host metadata and capability normalization.

This module owns the adapter attestation boundary. The runner re-exports the
functions to preserve its historical import surface.
"""

import json
import os
from typing import Any, Dict

from .config import NATIVE_MEMORY_ENABLED
from .tools import (
    HOST_FACILITY_NAMES, OPTIONAL_CAPABILITY_NAMES, native_coordinator_shell_policy,
    native_model_policy, native_session_lifecycle, native_team_capacity,
    native_worker_spawn_policy,
)

def _native_memory_active(run_state: Any) -> bool:
    """Return true only when preference and session-scoped host confirmation agree."""
    if not NATIVE_MEMORY_ENABLED or not isinstance(run_state, dict):
        return False
    facilities = run_state.get("host_facilities")
    return (
        run_state.get("host_facilities_confirmed") is True
        and isinstance(facilities, list)
        and "native_memory" in facilities
    )


def _host_metadata_from_environment() -> Dict[str, Any]:
    """Read metadata injected by the CLI host adapter, never by model-authored YAML.

    JINX's response file is written by the model through editor tools, so fields
    inside that file cannot attest host permissions or native capabilities.
    A trusted host adapter must inject this JSON into the JINX process environment.
    """
    raw = os.environ.get("JINX_HOST_METADATA_JSON")
    if not raw or len(raw.encode("utf-8")) > 32_768:
        return {}
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _update_host_facilities(
    run_state: Dict[str, Any], response_data: Any, *, required: bool = False
) -> None:
    """Accept host facilities only from the trusted adapter environment."""
    host_metadata = _host_metadata_from_environment()
    if "host_facilities" not in host_metadata:
        if required:
            run_state["host_facilities"] = []
            run_state["host_facilities_confirmed"] = False
        return
    raw = host_metadata.get("host_facilities")
    if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
        run_state["host_facilities"] = []
        run_state["host_facilities_confirmed"] = False
        return
    values = [item.strip() for item in raw]
    if (len(values) != len(set(values)) or any(not item for item in values)
            or not set(values).issubset(set(HOST_FACILITY_NAMES))):
        run_state["host_facilities"] = []
        run_state["host_facilities_confirmed"] = False
        return
    run_state["host_facilities"] = values
    run_state["host_facilities_confirmed"] = True


def _update_host_capabilities(run_state: Dict[str, Any], response_data: Any) -> None:
    """Accept optional tool capabilities only from the trusted host adapter."""
    host_metadata = _host_metadata_from_environment()
    if "host_capabilities" not in host_metadata:
        # No optional adapter tools is a known, safe empty capability set.
        # Schema-v3 single-session work must not require a native swarm adapter.
        run_state["host_capabilities"] = []
        run_state["host_capabilities_confirmed"] = True
        return
    raw = host_metadata.get("host_capabilities")
    if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
        run_state["host_capabilities"] = []
        run_state["host_capabilities_confirmed"] = False
        return
    values = [item.strip() for item in raw]
    if (len(values) != len(set(values)) or any(not item for item in values)
            or not set(values).issubset(set(OPTIONAL_CAPABILITY_NAMES))):
        run_state["host_capabilities"] = []
        run_state["host_capabilities_confirmed"] = False
        return
    run_state["host_capabilities"] = values
    run_state["host_capabilities_confirmed"] = True


def _update_host_team_capability(
    run_state: Dict[str, Any], response_data: Any, *, dispatch_response: bool = False,
) -> None:
    """Accept capability from host metadata and deny-only failure from team dispatch.

    The model-authored response YAML is not an attestation channel. Without a
    host adapter setting JINX_HOST_METADATA_JSON, JINX fails closed to one session.
    """
    # A failed native dispatch is a run-local revocation. Do not re-enable it
    # from the unchanged positive startup attestation on the next model cycle.
    # The host may advertise a new capability in a fresh root JINX process.
    if run_state.get("native_dispatch_blocked") is True:
        return
    if dispatch_response and isinstance(response_data, dict):
        host_result = response_data.get("host_team")
        if isinstance(host_result, dict) and host_result.get("available") is False:
            reason = host_result.get("reason")
            run_state["native_dispatch_blocked"] = True
            run_state["host_team"] = {
                "available": False, "native": False,
                "reason": str(reason or "The native team adapter rejected this dispatch")[:500],
            }
            run_state["host_team_confirmed"] = True
            return
        if response_data.get("host_team_available") is False:
            run_state["native_dispatch_blocked"] = True
            run_state["host_team"] = {
                "available": False, "native": False,
                "reason": str(response_data.get("host_team_reason") or "The native team adapter rejected this dispatch")[:500],
            }
            run_state["host_team_confirmed"] = True
            return
    host_metadata = _host_metadata_from_environment()
    raw = host_metadata.get("host_team")
    if not isinstance(raw, dict) or type(raw.get("available")) is not bool:
        run_state["host_team"] = {
            "available": False,
            "native": False,
            "reason": "No trusted CLI host-team attestation was injected into the JINX process",
        }
        run_state["host_team_confirmed"] = True
        return
    if raw.get("available") is False:
        run_state["host_team"] = {
            "available": False,
            "native": False,
            "reason": str(raw.get("reason") or "The host did not confirm native child-agent support")[:500],
        }
        run_state["host_team_confirmed"] = True
        return
    capacity = native_team_capacity(raw)
    spawn_tool = raw.get("spawn_tool")
    if capacity < 1:
        run_state["host_team"] = {
            "available": False,
            "native": False,
            "reason": (
                "The host did not verify root-coordinator process identity, native child-agent capacity, "
                "and exact coordinator-to-worker model inheritance without downgrade"
            ),
        }
        run_state["host_team_confirmed"] = True
        return
    model_policy = native_model_policy(raw)
    worker_spawn_policy = native_worker_spawn_policy(raw)
    coordinator_shell_policy = native_coordinator_shell_policy(raw)
    # native_team_capacity() already validates this contract. Keep the explicit
    # guard here so future changes cannot accidentally persist an unverified
    # worker model policy into resumable run state.
    if (model_policy is None or worker_spawn_policy is None or coordinator_shell_policy is None):
        run_state["host_team"] = {
            "available": False,
            "native": False,
            "reason": "The host cannot verify exact model inheritance, leaf-worker no-spawn enforcement, root-control-plane write denial, and root-shell session-launch denial",
        }
        run_state["host_team_confirmed"] = True
        return
    normalized = {
        "available": True,
        "native": True,
        "context_role": "root_coordinator",
        "spawn_tool": spawn_tool.strip(),
        "max_concurrency": capacity,
        "model_policy": model_policy,
        "worker_spawn_policy": worker_spawn_policy,
        "coordinator_shell_policy": coordinator_shell_policy,
    }
    resume_tool = raw.get("resume_tool")
    if isinstance(resume_tool, str) and resume_tool.strip():
        normalized["resume_tool"] = resume_tool.strip()
    lifecycle = native_session_lifecycle(raw)
    if lifecycle is not None:
        normalized["session_lifecycle"] = lifecycle
    run_state["host_team"] = normalized
    run_state["host_team_confirmed"] = True


def _native_team_capacity(run_state: Any) -> int:
    if not isinstance(run_state, dict):
        return 0
    return native_team_capacity(
        run_state.get("host_team"),
        confirmed=run_state.get("host_team_confirmed") is True,
    )
