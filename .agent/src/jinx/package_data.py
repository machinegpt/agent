# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Strict YAML parsing shared by task-local profile handling.

Engine defaults and built-in prompt text are code-owned. This module parses
editable per-session YAML without importing the runtime modules that consume it.
The catalog is resolved lazily for runtime diagnostics. During prompts.py
self-validation, a minimal bootstrap catalog in prompts.py supplies the small
set of messages needed before the full catalog is published.
"""

from __future__ import annotations

from typing import Any

import yaml


class PackageDataError(ValueError):
    """A packaged YAML resource is missing, malformed, or has an invalid header."""


def _message(message_key: str, **values: Any) -> str:
    """Resolve a package-data diagnostic from the canonical prompt catalog.

    ``prompts.py`` publishes its bootstrap map before importing this module, so
    the few failures possible while that catalog validates itself still resolve
    from the same text-owning module without retaining duplicate fallbacks here.
    """
    from . import prompts

    catalog = getattr(prompts, "ERROR_MESSAGES", None)
    template = catalog.get(message_key) if isinstance(catalog, dict) else None
    if not isinstance(template, str):
        bootstrap = getattr(prompts, "_BOOTSTRAP_ERROR_MESSAGES", {})
        template = bootstrap.get(message_key) if isinstance(bootstrap, dict) else None
    if not isinstance(template, str):
        raise KeyError(message_key)
    return template.format(**values)


class UniqueKeySafeLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate mapping keys instead of overwriting them."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        if not isinstance(node, yaml.MappingNode):
            raise PackageDataError(_message("package_data.root_mapping_required"))
        seen = set()
        for key_node, _value_node in node.value:
            key = self.construct_object(key_node, deep=True)
            try:
                duplicate = key in seen
            except TypeError:
                continue
            if duplicate:
                raise yaml.constructor.ConstructorError(
                    None,
                    None,
                    _message("package_data.duplicate_yaml_key", key=key),
                    key_node.start_mark,
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def _reject_recursive_aliases(
    value: Any, *, source: str, max_nodes: int, max_depth: int,
) -> None:
    """Reject cyclic YAML aliases while allowing ordinary shared aliases.

    PyYAML's safe loader intentionally supports recursive aliases. They are
    valid YAML, but cyclic configuration/prompt data is not a useful runtime
    representation and can trigger unbounded recursion in later consumers.
    The iterative walk also applies a conservative structural depth/node cap.
    """
    active: set[int] = set()
    complete: set[int] = set()
    stack: list[tuple[Any, bool, int]] = [(value, False, 0)]
    visited_nodes = 0

    while stack:
        current, leaving, depth = stack.pop()
        if not isinstance(current, (dict, list, tuple, set, frozenset)):
            continue
        identity = id(current)
        if leaving:
            active.discard(identity)
            complete.add(identity)
            continue
        if identity in active:
            raise PackageDataError(_message("package_data.recursive_alias", source=source))
        if identity in complete:
            continue
        if depth > max_depth:
            raise PackageDataError(_message("package_data.nesting_limit", source=source))
        visited_nodes += 1
        if visited_nodes > max_nodes:
            raise PackageDataError(_message("package_data.collection_limit", source=source))
        active.add(identity)
        stack.append((current, True, depth))
        if isinstance(current, dict):
            children = []
            for key, item in current.items():
                children.append(key)
                children.append(item)
        else:
            children = list(current)
        for child in reversed(children):
            if isinstance(child, (dict, list, tuple, set, frozenset)):
                stack.append((child, False, depth + 1))


def load_yaml_text(text: str, *, source: str = "<memory>") -> Any:
    """Parse text with safe constructors and duplicate-key rejection."""
    # Imported lazily: config.py imports PackageDataError from this module, but
    # every runtime parse happens after the config and prompt catalogs are ready.
    from .config import (
        MAX_PACKAGE_YAML_DOCUMENT_BYTES,
        MAX_YAML_COLLECTIONS,
        MAX_YAML_DEPTH,
        MAX_YAML_TOKENS,
    )

    if not isinstance(text, str):
        raise PackageDataError(_message("package_data.input_must_be_utf8_text", source=source))
    try:
        encoded_size = len(text.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise PackageDataError(_message("package_data.invalid_unicode_text", source=source)) from exc
    if encoded_size > MAX_PACKAGE_YAML_DOCUMENT_BYTES:
        raise PackageDataError(_message(
            "package_data.document_byte_limit", source=source,
            limit=MAX_PACKAGE_YAML_DOCUMENT_BYTES,
        ))
    try:
        normalized_text = text.lstrip("\ufeff")
        for token_count, _token in enumerate(yaml.scan(normalized_text), start=1):
            if token_count > MAX_YAML_TOKENS:
                raise PackageDataError(_message(
                    "package_data.token_limit", source=source, limit=MAX_YAML_TOKENS,
                ))
        value = yaml.load(normalized_text, Loader=UniqueKeySafeLoader)
        _reject_recursive_aliases(
            value, source=source, max_nodes=MAX_YAML_COLLECTIONS, max_depth=MAX_YAML_DEPTH,
        )
        return value
    except PackageDataError:
        raise
    except (yaml.YAMLError, RecursionError) as exc:
        raise PackageDataError(_message("package_data.parse_failed", source=source, error=exc)) from exc
