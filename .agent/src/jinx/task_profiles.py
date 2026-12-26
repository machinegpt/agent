# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Per-session, editable task profiles for configuration and prompt coordination.

JINX engine defaults and mandatory host instructions live in Python code. Each
JINX session gets its own ``config.yaml`` and ``prompts.yaml`` under its private
IPC directory. Those two files are the only editable task templates, so swarm
workers can adapt their own tasks without sharing or racing on one profile.
"""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import yaml

from .fileops import read_bytes, replace_file
from .package_data import PackageDataError, load_yaml_text
from . import errors, prompts
from .config import (
    MAX_PROFILE_BYTES,
    MAX_PROFILE_RENDER_CHARS,
    PROFILE_COLLECTION_ITEMS_LIMIT,
    PROFILE_DEPTH_LIMIT,
    PROFILE_KEY_CHARS_LIMIT,
    PROFILE_NODES_LIMIT,
    PROFILE_STRING_CHARS_LIMIT,
)

CONFIG_TEMPLATE = Path(__file__).with_name("config.yaml")
PROMPTS_TEMPLATE = Path(__file__).with_name("prompts.yaml")

_PROFILE_FORMATS = {"config": "jinx-task-config", "prompts": "jinx-task-prompts"}


class TaskProfileError(ValueError):
    """An editable task profile is malformed or exceeds its bounded schema."""


def _atomic_create(path: Path, payload: bytes) -> None:
    """Publish a template without exposing a partial file or overwriting an existing edit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=path.parent)
    temp_path = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        # Session step locking prevents two JINX drivers for this directory. The
        # existence check keeps a resume or a second setup pass from resetting edits.
        if not path.exists():
            replace_file(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def ensure_session_profiles(session_dir: Path | str) -> tuple[Path, Path]:
    """Create missing session-local config/prompts files. Never replace user/agent edits."""
    folder = Path(session_dir)
    config_path = folder / "config.yaml"
    prompts_path = folder / "prompts.yaml"
    for destination, source in (
        (config_path, CONFIG_TEMPLATE),
        (prompts_path, PROMPTS_TEMPLATE),
    ):
        if destination.exists():
            continue
        try:
            _atomic_create(destination, source.read_bytes())
        except OSError:
            # Another setup pass may have created the file between the existence
            # check and publication. Treat that as success only when it now exists.
            if not destination.is_file():
                raise
    return config_path, prompts_path


def _validate_tree(value: Any, *, path: str, depth: int = 0, budget: list[int] | None = None) -> None:
    """Keep free-form task parameters YAML-safe, finite, and structurally bounded."""
    if budget is None:
        budget = [0]
    budget[0] += 1
    if budget[0] > PROFILE_NODES_LIMIT or depth > PROFILE_DEPTH_LIMIT:
        raise TaskProfileError(errors.ERROR_MESSAGES["task_profile.tree_limit"].format(path=path))
    if value is None or type(value) in (bool, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TaskProfileError(errors.ERROR_MESSAGES["task_profile.non_finite_number"].format(path=path))
        return
    if isinstance(value, str):
        if len(value) > PROFILE_STRING_CHARS_LIMIT or "\x00" in value:
            raise TaskProfileError(errors.ERROR_MESSAGES["task_profile.invalid_string"].format(path=path))
        return
    if isinstance(value, list):
        if len(value) > PROFILE_COLLECTION_ITEMS_LIMIT:
            raise TaskProfileError(errors.ERROR_MESSAGES["task_profile.too_many_items"].format(path=path))
        for index, item in enumerate(value):
            _validate_tree(item, path="%s[%d]" % (path, index), depth=depth + 1, budget=budget)
        return
    if isinstance(value, dict):
        if len(value) > PROFILE_COLLECTION_ITEMS_LIMIT:
            raise TaskProfileError(errors.ERROR_MESSAGES["task_profile.too_many_fields"].format(path=path))
        for key, item in value.items():
            if not isinstance(key, str) or not key or len(key) > PROFILE_KEY_CHARS_LIMIT or "\x00" in key:
                raise TaskProfileError(errors.ERROR_MESSAGES["task_profile.invalid_mapping_key"].format(path=path))
            _validate_tree(item, path="%s.%s" % (path, key), depth=depth + 1, budget=budget)
        return
    raise TaskProfileError(errors.ERROR_MESSAGES["task_profile.unsupported_value"].format(path=path))


def _validate_document(document: Any, *, kind: str) -> dict[str, Any]:
    """Validate the small stable header and allow arbitrary task-specific YAML data."""
    if kind not in _PROFILE_FORMATS:
        raise TaskProfileError(errors.ERROR_MESSAGES["task_profile.unknown_kind"])
    if not isinstance(document, dict):
        raise TaskProfileError(errors.ERROR_MESSAGES["task_profile.root_mapping_required"])
    if type(document.get("schema_version")) is not int or document.get("schema_version") != 1:
        raise TaskProfileError(errors.ERROR_MESSAGES["task_profile.schema_version_invalid"])
    if document.get("format") != _PROFILE_FORMATS[kind]:
        raise TaskProfileError(errors.ERROR_MESSAGES["task_profile.format_invalid"])
    for key, value in document.items():
        if key in ("schema_version", "format"):
            continue
        if not isinstance(key, str) or not key or len(key) > PROFILE_KEY_CHARS_LIMIT or "\x00" in key:
            raise TaskProfileError(errors.ERROR_MESSAGES["task_profile.top_level_key_invalid"])
        _validate_tree(value, path=key)
    return document


def load_profile(path: Path | str, *, kind: str) -> dict[str, Any]:
    """Read and validate one task profile. Invalid edits are reported, not executed."""
    source = Path(path)
    try:
        raw = read_bytes(source, MAX_PROFILE_BYTES).decode("utf-8")
    except (OSError, UnicodeError, ValueError) as exc:
        raise TaskProfileError(errors.ERROR_MESSAGES["task_profile.read_failed"].format(name=source.name, error=exc)) from exc
    try:
        document = load_yaml_text(raw, source=str(source))
    except PackageDataError as exc:
        raise TaskProfileError(str(exc)) from exc
    return _validate_document(document, kind=kind)


def _dump(document: Mapping[str, Any]) -> str:
    return yaml.safe_dump(dict(document), allow_unicode=True, sort_keys=False, default_flow_style=False, width=100)


def render_session_context(
    config_path: Path | str,
    prompts_path: Path | str,
    *,
    project_root: Path | str,
) -> str:
    """Render the current profile content for the next model request."""
    root = Path(project_root).resolve()
    paths = (Path(config_path), Path(prompts_path))
    rendered: list[str] = list(prompts.TASK_PROFILE_CONTEXT.values())
    names = ("config.yaml", "prompts.yaml")
    kinds = ("config", "prompts")
    for path, name, kind in zip(paths, names, kinds):
        try:
            display = path.resolve().relative_to(root).as_posix()
        except ValueError:
            display = str(path)
        rendered.append(prompts.TASK_PROFILE_FILE_HEADER.format(name=name, path=display))
        try:
            document = load_profile(path, kind=kind)
            payload = _dump(document)
            if len(payload) > MAX_PROFILE_RENDER_CHARS:
                raise TaskProfileError(errors.ERROR_MESSAGES["task_profile.render_limit"].format(limit=MAX_PROFILE_RENDER_CHARS))
            rendered.append(payload.rstrip())
        except TaskProfileError as exc:
            rendered.append(errors.ERROR_MESSAGES["task_profiles.invalid_profile"].format(error=exc))
    return "\n".join(rendered)
