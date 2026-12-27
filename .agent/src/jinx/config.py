# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Typed JINX engine defaults and compatibility exports.

Engine defaults and host-level invariants are code-owned. The editable
``config.yaml`` is a task-local workspace copied into each JINX session. It
does not mutate the engine configuration or another worker session.

Defaults are loaded once per process. Operator environment overrides remain
available, and existing imports such as ``CONTEXT_BUDGET_CHARS`` stay stable.
"""

from __future__ import annotations

import copy
import math
import os
import re
from pathlib import Path
from typing import Any, Mapping, Optional

from .package_data import PackageDataError
from . import errors
from .config_defaults import DEFAULT_CONFIG_DOCUMENT

AGENT_DIR = Path(__file__).resolve().parent.parent.parent
PACKAGE_DIR = Path(__file__).resolve().parent
_ROOT_FIELDS = frozenset(("schema_version", "format", "description"))
_ENTRY_FIELDS = frozenset((
    "export", "default", "default_from", "derive_from", "derive", "suffix",
    "type", "base", "env", "env_cast", "minimum", "maximum",
    "minimum_from", "maximum_from", "strip", "description",
))
_TYPES = frozenset((
    "integer", "number", "boolean", "string", "path", "optional_integer",
    "mapping", "tuple",
))
_FALSE_WORDS = frozenset(("0", "false", "no", "off", "disabled"))
_TRUE_WORDS = frozenset(("1", "true", "yes", "on", "enabled"))


def _is_finite_number(value: Any) -> bool:
    """Return whether an integer/float can be represented as a finite runtime number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, TypeError, ValueError):
        return False


_MAPPING_NUMBER_SETTINGS = frozenset({
    "knowledge.knowledge_predicate_weights",
    "knowledge.knowledge_status_boosts",
    "scoped_lessons.scoped_lesson_priority",
})
_TUPLE_WEIGHT_SETTINGS = frozenset({"knowledge.knowledge_field_weights"})


def _validate_structured_default(path: str, kind: str, value: Any) -> None:
    """Validate the inner shape consumed by runtime code for structured settings.

    Mapping/tuple as an outer Python type is not enough: ranking code consumes
    these values as string-to-number maps and (field, weight) pairs. Rejecting a
    malformed inner shape here keeps an otherwise valid YAML edit from crashing
    a later transition after the configuration has already been accepted.
    """
    if path in _MAPPING_NUMBER_SETTINGS:
        if kind != "mapping" or not isinstance(value, dict):
            raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_must_be_a_mapping'] % path)
        for key, weight in value.items():
            if not isinstance(key, str) or not key.strip():
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_mapping_keys_must_be_non_empty_strings'] % path)
            if not _is_finite_number(weight):
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_mapping_values_must_be_finite_numbers'] % path)
    elif path in _TUPLE_WEIGHT_SETTINGS:
        if kind != "tuple" or not isinstance(value, (list, tuple)):
            raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_must_be_a_sequence_of_field_weights'] % path)
        seen: set[str] = set()
        for index, item in enumerate(value):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_item_d_must_be_a_field_weight_pair'] % (path, index))
            field_name, weight = item
            if not isinstance(field_name, str) or not field_name.strip():
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_field_names_must_be_non_empty_strings'] % path)
            if field_name in seen:
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_duplicate_field_name_s'] % (path, field_name))
            if not _is_finite_number(weight):
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_weights_must_be_finite_numbers'] % path)
            seen.add(field_name)


def _flatten_specs(document: Mapping[str, Any]) -> dict[str, tuple[str, dict]]:
    specs: dict[str, tuple[str, dict]] = {}
    exports: set[str] = set()
    environment_names: set[str] = set()
    for group, values in document.items():
        if group in _ROOT_FIELDS:
            continue
        if not isinstance(group, str) or not group.isidentifier() or group.lower() != group:
            raise PackageDataError(errors.ERROR_MESSAGES['config.config_group_names_must_be_lowercase_identifiers'])
        if not isinstance(values, dict):
            raise PackageDataError(errors.ERROR_MESSAGES['config.config_group_s_must_be_a_mapping'] % group)
        for key, spec in values.items():
            if not isinstance(key, str) or not key.isidentifier() or key.lower() != key:
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_names_must_be_lowercase_identifiers'])
            path = "%s.%s" % (group, key)
            if not isinstance(spec, dict):
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_must_be_a_mapping'] % path)
            export = spec.get("export")
            if not isinstance(export, str) or not export.isidentifier() or not export.isupper():
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_an_invalid_export_name'] % path)
            if export in exports:
                raise PackageDataError(errors.ERROR_MESSAGES['config.duplicate_config_export_s'] % export)
            exports.add(export)
            unknown = set(spec) - _ENTRY_FIELDS
            if unknown:
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_unknown_fields_s'] % (path, ", ".join(sorted(unknown))))
            kind = spec.get("type")
            if not isinstance(kind, str) or kind not in _TYPES:
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_an_unsupported_type'] % path)
            env_name = spec.get("env")
            if "env" in spec:
                if not isinstance(env_name, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", env_name):
                    raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_an_invalid_environment_variable_name'] % path)
                if env_name in environment_names:
                    raise PackageDataError(errors.ERROR_MESSAGES['config.duplicate_config_environment_variable_s'] % env_name)
                environment_names.add(env_name)
            env_cast = spec.get("env_cast")
            if "env_cast" in spec:
                if env_cast not in ("boolean", "float_to_integer"):
                    raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_an_unsupported_environment_cast'] % path)
                if "env" not in spec:
                    raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_an_environment_cast_without_an_enviro'] % path)
                if env_cast == "boolean" and kind != "boolean":
                    raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_boolean_environment_cast_requires_boolean'] % path)
                if env_cast == "float_to_integer" and kind != "integer":
                    raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_float_to_integer_cast_requires_integer_ty'] % path)
            if "strip" in spec and (kind != "string" or type(spec["strip"]) is not bool):
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_strip_must_be_a_boolean_on_a_string_setti'] % path)
            if "base" in spec and (kind != "path" or spec["base"] not in ("agent", "package")):
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_an_invalid_path_base'] % path)
            if kind == "path" and "default" in spec and "base" not in spec:
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_path_setting_s_needs_a_base'] % path)
            if "derive" in spec and ("derive_from" not in spec or kind != "path" or spec["derive"] != "sibling_archive"):
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_an_unsupported_path_derivation'] % path)
            if "suffix" in spec:
                suffix = spec["suffix"]
                if ("derive" not in spec or not isinstance(suffix, str) or not suffix
                    or "/" in suffix or "\\" in suffix or "\x00" in suffix):
                    raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_an_invalid_derived_path_suffix'] % path)
            for reference_field in ("default_from", "derive_from", "minimum_from", "maximum_from"):
                if reference_field in spec:
                    reference = spec[reference_field]
                    if not isinstance(reference, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", reference):
                        raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_an_invalid_s_reference'] % (path, reference_field))
            if kind in ("integer", "optional_integer"):
                for field in ("minimum", "maximum"):
                    if field in spec and spec[field] is not None and type(spec[field]) is not int:
                        raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_s_must_be_an_integer'] % (path, field))
            elif kind != "number" and any(field in spec for field in ("minimum", "maximum")):
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_uses_numeric_bounds_on_a_non_numeric_type'] % path)
            if kind in ("mapping", "tuple") and "env" in spec:
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_cannot_use_environment_overrides_for_this'] % path)
            if not isinstance(spec.get("description"), str) or not spec["description"].strip():
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_needs_a_short_description'] % path)
            for field in ("minimum", "maximum"):
                bound = spec.get(field)
                if bound is not None and not _is_finite_number(bound):
                    raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_an_invalid_s_bound'] % (path, field))
            low, high = spec.get("minimum"), spec.get("maximum")
            if low is not None and high is not None and low > high:
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_inverted_runtime_bounds'] % path)
            if "default" in spec and kind in ("mapping", "tuple"):
                _validate_structured_default(path, kind, spec["default"])
            if not any(field in spec for field in ("default", "default_from", "derive_from")):
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_no_default'] % path)
            if sum(field in spec for field in ("default", "default_from", "derive_from")) != 1:
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_conflicting_default_sources'] % path)
            specs[path] = (export, spec)
    return specs


def _to_tuple(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_to_tuple(item) for item in value)
    if isinstance(value, dict):
        return {key: _to_tuple(item) for key, item in value.items()}
    return value


def _expect_type(value: Any, kind: str, path: str) -> Any:
    if kind == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise PackageDataError(errors.ERROR_MESSAGES['config.s_must_be_an_integer'] % path)
        return value
    if kind == "number":
        if not _is_finite_number(value):
            raise PackageDataError(errors.ERROR_MESSAGES['config.s_must_be_a_finite_number'] % path)
        return float(value)
    if kind == "boolean":
        if not isinstance(value, bool):
            raise PackageDataError(errors.ERROR_MESSAGES['config.s_must_be_a_boolean'] % path)
        return value
    if kind == "string":
        if not isinstance(value, str):
            raise PackageDataError(errors.ERROR_MESSAGES['config.s_must_be_a_string'] % path)
        return value
    if kind == "path":
        if not isinstance(value, (str, Path)):
            raise PackageDataError(errors.ERROR_MESSAGES['config.s_must_be_a_path_string'] % path)
        result = Path(value)
        if "\x00" in str(result):
            raise PackageDataError(errors.ERROR_MESSAGES['config.s_cannot_contain_a_nul_character'] % path)
        return result
    if kind == "optional_integer":
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise PackageDataError(errors.ERROR_MESSAGES['config.s_must_be_an_integer_or_null'] % path)
        return value
    if kind == "mapping":
        if not isinstance(value, dict):
            raise PackageDataError(errors.ERROR_MESSAGES['config.s_must_be_a_mapping'] % path)
        return copy.deepcopy(value)
    if kind == "tuple":
        if not isinstance(value, (list, tuple)):
            raise PackageDataError(errors.ERROR_MESSAGES['config.s_must_be_a_yaml_sequence'] % path)
        return _to_tuple(copy.deepcopy(value))
    raise PackageDataError(errors.ERROR_MESSAGES['config.unsupported_type_s_for_s'] % (kind, path))


def _parse_boolean(raw: str) -> Optional[bool]:
    value = str(raw).strip().lower()
    if value in _TRUE_WORDS:
        return True
    if value in _FALSE_WORDS:
        return False
    return None


def _parse_env(raw: str, spec: Mapping[str, Any], export: str) -> Any:
    if not isinstance(raw, str):
        raise ValueError((errors.ERROR_MESSAGES['config.environment_override_for_s_must_be_text'] % export))
    kind = spec["type"]
    cast = spec.get("env_cast")
    if kind == "boolean" or cast == "boolean":
        return _parse_boolean(raw)
    if kind == "integer":
        if cast == "float_to_integer":
            return int(float(raw))
        return int(raw)
    if kind == "number":
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(errors.ERROR_MESSAGES['config.non_finite_number'])
        return value
    if kind == "optional_integer":
        return None if raw.strip().lower() in ("", "none", "null") else int(raw)
    if kind == "string":
        return raw.strip() if spec.get("strip") else raw
    if kind == "path":
        return Path(raw)
    raise ValueError((errors.ERROR_MESSAGES['config.environment_override_is_not_supported_for_s'] % export))


def _check_bounds(value: Any, spec: Mapping[str, Any], export: str, values: Mapping[str, Any]) -> Any:
    def referenced_bound(field: str) -> Optional[float | int]:
        reference = spec.get(field)
        if not reference:
            return None
        bound = values.get(reference)
        if isinstance(bound, bool) or not isinstance(bound, (int, float)):
            raise PackageDataError(errors.ERROR_MESSAGES['config.s_references_a_non_numeric_s_value'] % (export, field))
        if not _is_finite_number(bound):
            raise PackageDataError(errors.ERROR_MESSAGES['config.s_references_a_non_finite_s_value'] % (export, field))
        return bound

    minimum = spec.get("minimum")
    maximum = spec.get("maximum")
    dynamic_min = referenced_bound("minimum_from")
    dynamic_max = referenced_bound("maximum_from")
    if dynamic_min is not None:
        minimum = dynamic_min if minimum is None else max(minimum, dynamic_min)
    if dynamic_max is not None:
        maximum = dynamic_max if maximum is None else min(maximum, dynamic_max)
    if minimum is not None and maximum is not None and minimum > maximum:
        raise PackageDataError(errors.ERROR_MESSAGES['config.s_has_inverted_resolved_bounds'] % export)
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    if isinstance(value, float) and not math.isfinite(value):
        raise PackageDataError(errors.ERROR_MESSAGES['config.s_must_be_a_finite_number_before_bounds_are_applied'] % export)
    if minimum is not None:
        value = max(minimum, value)
    if maximum is not None:
        value = min(maximum, value)
    return value


def _resolve_path(value: Any, spec: Mapping[str, Any], export: str) -> Path:
    """Resolve relative path settings against their declared stable root."""
    path = _expect_type(value, "path", export)
    base = spec.get("base")
    root = AGENT_DIR if base == "agent" else PACKAGE_DIR if base == "package" else None
    if root is None:
        raise PackageDataError(errors.ERROR_MESSAGES['config.path_setting_s_needs_base_agent_or_base_package'] % export)
    return path if path.is_absolute() else root / path


def _default_value(spec: Mapping[str, Any], export: str, values: Mapping[str, Any]) -> Any:
    if "default_from" in spec:
        return _expect_type(values[spec["default_from"]], spec["type"], export)
    if "derive_from" in spec:
        source = values[spec["derive_from"]]
        if spec.get("derive") == "sibling_archive":
            return source.with_name(source.stem + spec.get("suffix", ".archive.yaml"))
        raise PackageDataError(errors.ERROR_MESSAGES['config.unsupported_derived_default_for_s'] % export)
    value = _expect_type(spec["default"], spec["type"], export)
    return _resolve_path(value, spec, export) if spec["type"] == "path" else value


def _load_document(document: Mapping[str, Any], environ: Mapping[str, str]) -> dict[str, Any]:
    if document.get("format") != "jinx-config" or type(document.get("schema_version")) is not int or document.get("schema_version") != 1:
        raise PackageDataError(errors.ERROR_MESSAGES['config.unsupported_jinx_config_format_or_schema'])
    if set(document) - (_ROOT_FIELDS | {key for key, value in document.items() if isinstance(value, dict)}):
        raise PackageDataError(errors.ERROR_MESSAGES['config.jinx_config_contains_an_unknown_root_field'])
    if not isinstance(document.get("description"), str) or not document["description"].strip():
        raise PackageDataError(errors.ERROR_MESSAGES['config.jinx_config_needs_a_description'])
    specs = _flatten_specs(document)
    # Defaults with references are ordered after the settings they depend on.
    values: dict[str, Any] = {}
    pending = dict(specs)
    while pending:
        progressed = False
        for path, (export, spec) in list(pending.items()):
            dependencies = [spec.get(key) for key in ("default_from", "derive_from", "minimum_from", "maximum_from") if spec.get(key)]
            if any(dependency not in values for dependency in dependencies):
                continue
            value = _default_value(spec, export, values)
            env_name = spec.get("env")
            if env_name and env_name in environ:
                try:
                    parsed = _parse_env(environ[env_name], spec, export)
                    if parsed is not None or spec["type"] == "optional_integer":
                        value = parsed
                except (TypeError, ValueError, OverflowError):
                    pass  # Preserve the last known-safe YAML default on malformed operator input.
            if spec["type"] == "string" and spec.get("strip"):
                value = value.strip()
            value = _check_bounds(value, spec, export, values)
            value = _expect_type(value, spec["type"], export)
            if spec["type"] == "path":
                value = _resolve_path(value, spec, export)
            values[export] = value
            pending.pop(path)
            progressed = True
        if not progressed:
            unresolved = ", ".join(pending)
            raise PackageDataError(errors.ERROR_MESSAGES['config.config_defaults_contain_an_unknown_reference_or_cycle_s'] % unresolved)
    values["AGENT_DIR"] = AGENT_DIR
    return values


def load_config(environ: Optional[Mapping[str, str]] = None) -> dict[str, Any]:
    """Load the code-owned engine defaults with operator environment overrides.

    ``config.yaml`` is a free-form, per-session task profile, not an engine
    settings file. Runtime invariants therefore cannot be replaced by loading
    a task profile or a project-local YAML document.
    """
    return _load_document(
        copy.deepcopy(DEFAULT_CONFIG_DOCUMENT),
        os.environ if environ is None else environ,
    )





# Stable Python exports consumed throughout JINX. The source is DEFAULT_CONFIG_DOCUMENT in this module.
CONFIG_VALUES = load_config()
globals().update(CONFIG_VALUES)
