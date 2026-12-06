# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# Use of this software is governed by the JINX End User License Agreement.
"""Typed runtime configuration loaded from the editable, validated ``config.yaml``.

The YAML file is the source of defaults and descriptions. This module owns only
loading, type conversion, validation, compatibility exports and the integrity
settings agents may not change. Existing imports such as
``from jinx.config import CONTEXT_BUDGET_CHARS`` remain stable.

Configuration is loaded once per JINX process. A change made by an agent takes
effect on the next JINX transition/process, never half-way through a running
transition. Environment overrides remain available for operators.
"""

from __future__ import annotations

import copy
import math
import os
import re
from pathlib import Path
from typing import Any, Mapping, Optional

from .package_data import PackageDataError, load_package_yaml, load_yaml_text

AGENT_DIR = Path(__file__).resolve().parent.parent.parent
PACKAGE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = PACKAGE_DIR / "config.yaml"

# These settings define the self-patch trust boundary itself. Agents may tune
# every other existing default, but must not disable the verifier or redirect
# the source/baseline it protects. This list is code-owned and self-patch protected.
AGENT_PROTECTED_SETTINGS = frozenset({
    "paths.self_patch_src_dir",
    "paths.self_patch_baseline_dir",
    "self_patch.self_patch_enabled",
    "self_patch.self_patch_allow_protected",
})

_ROOT_FIELDS = frozenset(("schema_version", "format", "description"))
_ENTRY_FIELDS = frozenset((
    "export", "default", "default_from", "derive_from", "derive", "suffix",
    "type", "base", "env", "env_cast", "minimum", "maximum",
    "minimum_from", "maximum_from", "strip", "mutable", "agent_minimum",
    "agent_maximum", "description",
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
            raise PackageDataError("config setting %s must be a mapping" % path)
        for key, weight in value.items():
            if not isinstance(key, str) or not key.strip():
                raise PackageDataError("config setting %s mapping keys must be non-empty strings" % path)
            if not _is_finite_number(weight):
                raise PackageDataError("config setting %s mapping values must be finite numbers" % path)
    elif path in _TUPLE_WEIGHT_SETTINGS:
        if kind != "tuple" or not isinstance(value, (list, tuple)):
            raise PackageDataError("config setting %s must be a sequence of field weights" % path)
        seen: set[str] = set()
        for index, item in enumerate(value):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise PackageDataError("config setting %s item %d must be a (field, weight) pair" % (path, index))
            field_name, weight = item
            if not isinstance(field_name, str) or not field_name.strip():
                raise PackageDataError("config setting %s field names must be non-empty strings" % path)
            if field_name in seen:
                raise PackageDataError("config setting %s has duplicate field name %s" % (path, field_name))
            if not _is_finite_number(weight):
                raise PackageDataError("config setting %s weights must be finite numbers" % path)
            seen.add(field_name)


def _flatten_specs(document: Mapping[str, Any]) -> dict[str, tuple[str, dict]]:
    specs: dict[str, tuple[str, dict]] = {}
    exports: set[str] = set()
    environment_names: set[str] = set()
    for group, values in document.items():
        if group in _ROOT_FIELDS:
            continue
        if not isinstance(group, str) or not group.isidentifier() or group.lower() != group:
            raise PackageDataError("config group names must be lowercase identifiers")
        if not isinstance(values, dict):
            raise PackageDataError("config group %s must be a mapping" % group)
        for key, spec in values.items():
            if not isinstance(key, str) or not key.isidentifier() or key.lower() != key:
                raise PackageDataError("config setting names must be lowercase identifiers")
            path = "%s.%s" % (group, key)
            if not isinstance(spec, dict):
                raise PackageDataError("config setting %s must be a mapping" % path)
            export = spec.get("export")
            if not isinstance(export, str) or not export.isidentifier() or not export.isupper():
                raise PackageDataError("config setting %s has an invalid export name" % path)
            if export in exports:
                raise PackageDataError("duplicate config export %s" % export)
            exports.add(export)
            unknown = set(spec) - _ENTRY_FIELDS
            if unknown:
                raise PackageDataError("config setting %s has unknown fields: %s" % (path, ", ".join(sorted(unknown))))
            kind = spec.get("type")
            if not isinstance(kind, str) or kind not in _TYPES:
                raise PackageDataError("config setting %s has an unsupported type" % path)
            env_name = spec.get("env")
            if "env" in spec:
                if not isinstance(env_name, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", env_name):
                    raise PackageDataError("config setting %s has an invalid environment variable name" % path)
                if env_name in environment_names:
                    raise PackageDataError("duplicate config environment variable %s" % env_name)
                environment_names.add(env_name)
            env_cast = spec.get("env_cast")
            if "env_cast" in spec:
                if env_cast not in ("boolean", "float_to_integer"):
                    raise PackageDataError("config setting %s has an unsupported environment cast" % path)
                if "env" not in spec:
                    raise PackageDataError("config setting %s has an environment cast without an environment variable" % path)
                if env_cast == "boolean" and kind != "boolean":
                    raise PackageDataError("config setting %s boolean environment cast requires boolean type" % path)
                if env_cast == "float_to_integer" and kind != "integer":
                    raise PackageDataError("config setting %s float-to-integer cast requires integer type" % path)
            if "strip" in spec and (kind != "string" or type(spec["strip"]) is not bool):
                raise PackageDataError("config setting %s strip must be a boolean on a string setting" % path)
            if "base" in spec and (kind != "path" or spec["base"] not in ("agent", "package")):
                raise PackageDataError("config setting %s has an invalid path base" % path)
            if kind == "path" and "default" in spec and "base" not in spec:
                raise PackageDataError("config path setting %s needs a base" % path)
            if "derive" in spec and ("derive_from" not in spec or kind != "path" or spec["derive"] != "sibling_archive"):
                raise PackageDataError("config setting %s has an unsupported path derivation" % path)
            if "suffix" in spec:
                suffix = spec["suffix"]
                if ("derive" not in spec or not isinstance(suffix, str) or not suffix
                    or "/" in suffix or "\\" in suffix or "\x00" in suffix):
                    raise PackageDataError("config setting %s has an invalid derived path suffix" % path)
            for reference_field in ("default_from", "derive_from", "minimum_from", "maximum_from"):
                if reference_field in spec:
                    reference = spec[reference_field]
                    if not isinstance(reference, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", reference):
                        raise PackageDataError("config setting %s has an invalid %s reference" % (path, reference_field))
            if kind in ("integer", "optional_integer"):
                for field in ("minimum", "maximum", "agent_minimum", "agent_maximum"):
                    if field in spec and spec[field] is not None and type(spec[field]) is not int:
                        raise PackageDataError("config setting %s %s must be an integer" % (path, field))
            elif kind == "number":
                pass
            elif any(field in spec for field in ("minimum", "maximum", "agent_minimum", "agent_maximum")):
                raise PackageDataError("config setting %s uses numeric bounds on a non-numeric type" % path)
            if kind in ("mapping", "tuple") and "env" in spec:
                raise PackageDataError("config setting %s cannot use environment overrides for this type" % path)
            # ``mutable`` is retained as legacy descriptive metadata. It no
            # longer grants or denies agent edits; every existing default is
            # eligible for autonomous tuning unless its path is protected above.
            if "mutable" in spec and type(spec["mutable"]) is not bool:
                raise PackageDataError("config setting %s mutable must be a boolean" % path)
            if not isinstance(spec.get("description"), str) or not spec["description"].strip():
                raise PackageDataError("config setting %s needs a short description" % path)
            for field in ("minimum", "maximum", "agent_minimum", "agent_maximum"):
                bound = spec.get(field)
                if bound is not None and not _is_finite_number(bound):
                    raise PackageDataError("config setting %s has an invalid %s bound" % (path, field))
            low, high = spec.get("minimum"), spec.get("maximum")
            agent_low, agent_high = spec.get("agent_minimum"), spec.get("agent_maximum")
            if low is not None and high is not None and low > high:
                raise PackageDataError("config setting %s has inverted runtime bounds" % path)
            if agent_low is not None and agent_high is not None and agent_low > agent_high:
                raise PackageDataError("config setting %s has inverted agent bounds" % path)
            if low is not None and agent_low is not None and agent_low < low:
                raise PackageDataError("config setting %s agent minimum is below its runtime minimum" % path)
            if high is not None and agent_high is not None and agent_high > high:
                raise PackageDataError("config setting %s agent maximum exceeds its runtime maximum" % path)
            if (agent_low is not None or agent_high is not None) and spec.get("mutable") is not True:
                raise PackageDataError("config setting %s has agent bounds without its legacy mutable marker" % path)
            if "default" in spec and kind in ("mapping", "tuple"):
                _validate_structured_default(path, kind, spec["default"])
            if not any(field in spec for field in ("default", "default_from", "derive_from")):
                raise PackageDataError("config setting %s has no default" % path)
            if sum(field in spec for field in ("default", "default_from", "derive_from")) != 1:
                raise PackageDataError("config setting %s has conflicting default sources" % path)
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
            raise PackageDataError("%s must be an integer" % path)
        return value
    if kind == "number":
        if not _is_finite_number(value):
            raise PackageDataError("%s must be a finite number" % path)
        return float(value)
    if kind == "boolean":
        if not isinstance(value, bool):
            raise PackageDataError("%s must be a boolean" % path)
        return value
    if kind == "string":
        if not isinstance(value, str):
            raise PackageDataError("%s must be a string" % path)
        return value
    if kind == "path":
        if not isinstance(value, (str, Path)):
            raise PackageDataError("%s must be a path string" % path)
        result = Path(value)
        if "\x00" in str(result):
            raise PackageDataError("%s cannot contain a NUL character" % path)
        return result
    if kind == "optional_integer":
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise PackageDataError("%s must be an integer or null" % path)
        return value
    if kind == "mapping":
        if not isinstance(value, dict):
            raise PackageDataError("%s must be a mapping" % path)
        return copy.deepcopy(value)
    if kind == "tuple":
        if not isinstance(value, (list, tuple)):
            raise PackageDataError("%s must be a YAML sequence" % path)
        return _to_tuple(copy.deepcopy(value))
    raise PackageDataError("unsupported type %s for %s" % (kind, path))


def _env_int(
    name: str,
    default: int,
    *,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> int:
    """Backward-compatible bounded environment integer reader."""
    try:
        value = int(os.environ.get(name, str(default)))
    except (TypeError, ValueError, OverflowError):
        value = default
    if minimum is not None:
        value = max(minimum, value)
    if maximum is not None:
        value = min(maximum, value)
    return value


def _env_float(
    name: str,
    default: float,
    *,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> float:
    """Backward-compatible finite environment float reader."""
    try:
        value = float(os.environ.get(name, str(default)))
        if not math.isfinite(value):
            value = default
    except (TypeError, ValueError, OverflowError):
        value = default
    if minimum is not None:
        value = max(minimum, value)
    if maximum is not None:
        value = min(maximum, value)
    return value


def _parse_boolean(raw: str) -> Optional[bool]:
    value = str(raw).strip().lower()
    if value in _TRUE_WORDS:
        return True
    if value in _FALSE_WORDS:
        return False
    return None


def _parse_env(raw: str, spec: Mapping[str, Any], export: str) -> Any:
    if not isinstance(raw, str):
        raise ValueError("environment override for %s must be text" % export)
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
            raise ValueError("non-finite number")
        return value
    if kind == "optional_integer":
        return None if raw.strip().lower() in ("", "none", "null") else int(raw)
    if kind == "string":
        return raw.strip() if spec.get("strip") else raw
    if kind == "path":
        return Path(raw)
    raise ValueError("environment override is not supported for %s" % export)


def _check_bounds(value: Any, spec: Mapping[str, Any], export: str, values: Mapping[str, Any]) -> Any:
    def referenced_bound(field: str) -> Optional[float | int]:
        reference = spec.get(field)
        if not reference:
            return None
        bound = values.get(reference)
        if isinstance(bound, bool) or not isinstance(bound, (int, float)):
            raise PackageDataError("%s references a non-numeric %s value" % (export, field))
        if not _is_finite_number(bound):
            raise PackageDataError("%s references a non-finite %s value" % (export, field))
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
        raise PackageDataError("%s has inverted resolved bounds" % export)
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    if isinstance(value, float) and not math.isfinite(value):
        raise PackageDataError("%s must be a finite number before bounds are applied" % export)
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
        raise PackageDataError("path setting %s needs base=agent or base=package" % export)
    return path if path.is_absolute() else root / path


def _default_value(spec: Mapping[str, Any], export: str, values: Mapping[str, Any]) -> Any:
    if "default_from" in spec:
        return _expect_type(values[spec["default_from"]], spec["type"], export)
    if "derive_from" in spec:
        source = values[spec["derive_from"]]
        if spec.get("derive") == "sibling_archive":
            return source.with_name(source.stem + spec.get("suffix", ".archive.yaml"))
        raise PackageDataError("unsupported derived default for %s" % export)
    value = _expect_type(spec["default"], spec["type"], export)
    return _resolve_path(value, spec, export) if spec["type"] == "path" else value


def _load_document(document: Mapping[str, Any], environ: Mapping[str, str]) -> dict[str, Any]:
    if document.get("format") != "jinx-config" or type(document.get("schema_version")) is not int or document.get("schema_version") != 1:
        raise PackageDataError("unsupported JINX config format or schema")
    if set(document) - (_ROOT_FIELDS | {key for key, value in document.items() if isinstance(value, dict)}):
        raise PackageDataError("JINX config contains an unknown root field")
    if not isinstance(document.get("description"), str) or not document["description"].strip():
        raise PackageDataError("JINX config needs a description")
    specs = _flatten_specs(document)
    # Defaults with references are ordered after the source settings in config.yaml.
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
            raise PackageDataError("config defaults contain an unknown reference or cycle: %s" % unresolved)
    values["AGENT_DIR"] = AGENT_DIR
    return values


def load_config(path: Path | str | None = None, environ: Optional[Mapping[str, str]] = None) -> dict[str, Any]:
    """Load settings from a YAML path and optional environment mapping (mainly useful to tests)."""
    document = load_package_yaml(path or CONFIG_PATH, expected_format="jinx-config")
    return _load_document(document, os.environ if environ is None else environ)


def validate_agent_update(old_text: str, new_text: str) -> list[str]:
    """Allow autonomous edits to existing config defaults, with integrity checks.

    Agents may change the default of any existing setting. The YAML schema,
    setting identities, exports, types, bounds, environment bindings and other
    metadata remain code-validated and immutable to agent writes. The small
    self-patch integrity set is also immutable so config edits cannot disable
    or redirect the verifier that protects framework source.
    """
    try:
        old_doc = load_yaml_text(old_text, source="existing config.yaml")
        new_doc = load_yaml_text(new_text, source="candidate config.yaml")
        if not isinstance(old_doc, dict) or not isinstance(new_doc, dict):
            return ["config.yaml must remain a YAML mapping"]
        old_specs = _flatten_specs(old_doc)
        new_specs = _flatten_specs(new_doc)
        if set(old_doc) != set(new_doc) or set(old_specs) != set(new_specs):
            return ["config.yaml schema, groups and setting keys are immutable to agents"]
        for field in _ROOT_FIELDS:
            if old_doc.get(field) != new_doc.get(field):
                return ["config.yaml root metadata is operator-owned"]

        violations: list[str] = []
        changed: list[tuple[str, str, dict]] = []
        for path in sorted(old_specs):
            old_export, old_spec = old_specs[path]
            new_export, new_spec = new_specs[path]
            if old_export != new_export:
                violations.append("%s export name is protected" % path)
                continue
            old_meta = {key: value for key, value in old_spec.items() if key != "default"}
            new_meta = {key: value for key, value in new_spec.items() if key != "default"}
            if old_meta != new_meta:
                violations.append("%s metadata is protected; change only default" % path)
                continue
            if old_spec.get("default") == new_spec.get("default"):
                continue
            if path in AGENT_PROTECTED_SETTINGS:
                violations.append("%s is protected self-patch integrity configuration" % path)
                continue
            try:
                value = _expect_type(new_spec.get("default"), new_spec["type"], path)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    low = new_spec.get("agent_minimum")
                    high = new_spec.get("agent_maximum")
                    if low is not None and value < low:
                        raise PackageDataError("value is below the agent minimum %s" % low)
                    if high is not None and value > high:
                        raise PackageDataError("value is above the agent maximum %s" % high)
            except (PackageDataError, TypeError, ValueError) as exc:
                violations.append("%s has an invalid value: %s" % (path, exc))
                continue
            changed.append((path, new_export, new_spec))

        if violations:
            return violations
        if not changed:
            return []

        # Run the complete runtime loader with operator environment overrides
        # omitted. _check_bounds clamps values for normal startup; compare the
        # requested defaults with the resolved values so an out-of-range edit is
        # rejected rather than silently accepted with a different effective value.
        resolved = _load_document(new_doc, {})
        for path, export, spec in changed:
            requested = _expect_type(spec["default"], spec["type"], path)
            if spec["type"] == "path":
                requested = _resolve_path(requested, spec, export)
            elif spec["type"] == "string" and spec.get("strip"):
                requested = requested.strip()
            if requested != resolved[export]:
                violations.append("%s default is outside its resolved runtime bounds" % path)
        return violations
    except (PackageDataError, TypeError, ValueError) as exc:
        return [str(exc)]


def validate_config_file(path: Path | str | None = None) -> dict[str, Any]:
    """Validate the complete shipped config and return its resolved values."""
    return load_config(path=path, environ={})


# Stable Python exports consumed throughout JINX. The data source is config.yaml.
CONFIG_VALUES = load_config()
globals().update(CONFIG_VALUES)
