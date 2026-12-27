# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Canonical runtime diagnostic, error, log and notice message catalogues.

This module owns operational wording independently from model prompts and
CLI/help copy. Runtime modules depend on stable keys and formatting here.
"""

from __future__ import annotations

from string import Formatter
from typing import Any

from .error_catalog import DOCTOR_TEXT, ERROR_MESSAGES, LOG_MESSAGES, RUNTIME_NOTICES


# Domain-specific aliases share their canonical wording instead of duplicating it.
ERROR_MESSAGES["task_profiles.invalid_profile"] = "INVALID OR MISSING PROFILE: {error}\nRepair this file before relying on its contents."
ERROR_MESSAGES["recovery.project_missing"] = "Project directory does not exist: {root}"
ERROR_MESSAGES["recovery.empty"] = "No JINX recovery checkpoints found."
ERROR_MESSAGES["recovery.restored"] = "Restored {artifact_id} -> {target_path}"
ERROR_MESSAGES["recovery.failed"] = "Recovery failed: {error}"






def _validate_template(template: str, message_key: str, depth: int = 0) -> None:
    if depth > 8:
        raise ValueError(f"message {message_key!r} exceeds nested format-spec depth")
    if "\x00" in template:
        raise ValueError(f"message {message_key!r} contains a NUL character")
    try:
        for _literal, _field, format_spec, conversion in Formatter().parse(template):
            if conversion not in (None, "s", "r", "a"):
                raise ValueError(f"message {message_key!r} uses an invalid format conversion")
            if format_spec:
                _validate_template(format_spec, message_key, depth + 1)
    except ValueError as exc:
        if str(exc).startswith("message "):
            raise
        raise ValueError(f"message {message_key!r} has invalid format syntax: {exc}") from exc


def _validate_message_mapping(catalogue_name: str, catalogue: Any, prefix: str = "") -> None:
    if not isinstance(catalogue, dict) or not catalogue:
        raise ValueError(f"JINX {catalogue_name} catalogue must be a non-empty mapping")
    for message_key, template in catalogue.items():
        if not isinstance(message_key, str) or "\x00" in message_key:
            raise ValueError(f"JINX {catalogue_name} catalogue keys must be NUL-free strings")
        full_key = f"{prefix}.{message_key}" if prefix else message_key
        if isinstance(template, dict):
            _validate_message_mapping(catalogue_name, template, full_key)
            continue
        if not isinstance(template, str) or "\x00" in template:
            raise ValueError(f"JINX {catalogue_name} catalogue values must be NUL-free strings")
        _validate_template(template, f"{catalogue_name}.{full_key}")


def validate_error_catalog() -> None:
    """Validate all runtime message catalogues and their formatting syntax."""
    catalogues = (
        ("ERROR_MESSAGES", ERROR_MESSAGES),
        ("LOG_MESSAGES", LOG_MESSAGES),
        ("RUNTIME_NOTICES", RUNTIME_NOTICES),
        ("DOCTOR_TEXT", DOCTOR_TEXT),
    )
    for catalogue_name, catalogue in catalogues:
        _validate_message_mapping(catalogue_name, catalogue)


def message(message_key: str, **values: Any) -> str:
    """Format one canonical error message by key."""
    return ERROR_MESSAGES[message_key].format(**values)


validate_error_catalog()

# Stable convenience exports retained for callers that used the old aliases.
YAML_BLOCK_STYLE_REQUIRED = ERROR_MESSAGES["yaml.block_style_required"]
YAML_INPUT_TYPE_REQUIRED = ERROR_MESSAGES["yaml.input_type_required"]
