# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Strict YAML parsing shared by task-local profile handling.

Engine defaults and built-in prompt text are code-owned. This module parses
editable per-session YAML without importing the runtime modules that consume it.
Diagnostic wording is resolved lazily from errors.py, which has no dependency
on the prompt catalog and is available during prompt self-validation.
"""

from __future__ import annotations

from typing import Any

import yaml


class PackageDataError(ValueError):
    """A packaged YAML resource is missing, malformed, or has an invalid header."""


def _message(message_key: str, **values: Any) -> str:
    """Resolve a canonical package-data error without importing prompt code."""
    from .errors import message

    return message(message_key, **values)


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
    """Reject cyclic aliases and enforce depth on the longest shared path.

    YAML aliases form an object graph rather than necessarily a tree. Marking a
    shared collection complete after visiting it at a shallow path is unsafe:
    the same collection may be reached later through a deeper path, where its
    descendants exceed the nesting limit. Compute each collection's descendant
    height once (iterative post-order), then validate the longest path. This
    keeps ordinary shared aliases valid, rejects cycles, and avoids recursion.
    """
    active: set[int] = set()
    heights: dict[int, int] = {}
    stack: list[tuple[Any, bool]] = [(value, False)]
    visited_nodes = 0
    collections = (dict, list, tuple, set, frozenset)

    while stack:
        current, leaving = stack.pop()
        if not isinstance(current, collections):
            continue
        identity = id(current)
        if leaving:
            active.discard(identity)
            if isinstance(current, dict):
                children = [part for pair in current.items() for part in pair]
            else:
                children = list(current)
            child_heights = [heights[id(child)] for child in children
                             if isinstance(child, collections)]
            height = 1 + max(child_heights) if child_heights else 0
            if height > max_depth:
                raise PackageDataError(_message("package_data.nesting_limit", source=source))
            heights[identity] = height
            continue
        if identity in active:
            raise PackageDataError(_message("package_data.recursive_alias", source=source))
        if identity in heights:
            continue
        visited_nodes += 1
        if visited_nodes > max_nodes:
            raise PackageDataError(_message("package_data.collection_limit", source=source))
        active.add(identity)
        stack.append((current, True))
        if isinstance(current, dict):
            children = [part for pair in current.items() for part in pair]
        else:
            children = list(current)
        for child in reversed(children):
            if not isinstance(child, collections):
                continue
            child_id = id(child)
            if child_id in active:
                raise PackageDataError(_message("package_data.recursive_alias", source=source))
            if child_id not in heights:
                stack.append((child, False))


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
