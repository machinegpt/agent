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

from typing import Any, NoReturn

import yaml
# --------------------------------------------------------------------------- yamlcore (inlined)
# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.












from collections.abc import Callable, Iterable
from typing import Any, NoReturn

COLLECTION_TYPES = (dict, list, tuple, set, frozenset)
GraphFailure = Callable[[str, int | None], NoReturn]


def duplicate_mapping_key(loader: Any, node: Any) -> tuple[Any, Any] | None:
    """Return the first duplicate YAML key and its node, if one exists.

    Key construction is delegated to PyYAML's active loader so custom scalar
    resolvers and the C-backed mail loader retain their normal behavior. An
    unhashable key is left for PyYAML to reject with its canonical error.
    """
    seen: set[Any] = set()
    for key_node, _value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        try:
            if key in seen:
                return key, key_node
            seen.add(key)
        except TypeError:
            # SafeLoader will reject unhashable mapping keys when it builds the
            # mapping. Do not replace its more precise constructor diagnostic.
            continue
    return None


def validate_collection_graph(
    value: Any,
    *,
    max_nodes: int,
    max_depth: int,
    on_failure: GraphFailure,
) -> None:
    """Reject cycles and overlarge/deep collection graphs without recursion.

    YAML aliases create object graphs rather than necessarily creating trees.
    Counting depth only on the first encounter of an object is unsafe: a
    shared subtree may first be reached shallowly and later through a much
    deeper path. This post-order traversal computes each collection's height
    once and folds that height into every parent, so the root height represents
    the longest path through the complete graph.

    ``max_depth`` follows the project's existing convention: a scalar root has
    depth zero, and each nested collection adds one level. ``max_nodes`` counts
    unique collection objects, not alias references.
    """
    if isinstance(max_nodes, bool) or not isinstance(max_nodes, int) or max_nodes < 0:
        raise ValueError("max_nodes must be a non-negative integer")
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
        raise ValueError("max_depth must be a non-negative integer")

    if not isinstance(value, COLLECTION_TYPES):
        return

    active: set[int] = set()
    heights: dict[int, int] = {}
    stack: list[tuple[Any, bool]] = [(value, False)]
    visited = 0

    while stack:
        current, leaving = stack.pop()
        if not isinstance(current, COLLECTION_TYPES):
            continue

        identity = id(current)
        if leaving:
            active.discard(identity)
            children: Iterable[Any]
            if isinstance(current, dict):
                children = (part for pair in current.items() for part in pair)
            else:
                children = current

            child_height = -1
            for child in children:
                if isinstance(child, COLLECTION_TYPES):
                    # Every child is post-ordered before its parent. A missing
                    # height here would indicate an internal traversal defect.
                    child_height = max(child_height, heights[id(child)])
            # A leaf collection has height/depth zero. Each nested collection
            # adds one edge, matching both pre-existing validators' contract.
            height = child_height + 1
            if height > max_depth:
                on_failure("nesting_limit", max_depth)
            heights[identity] = height
            continue

        if identity in active:
            on_failure("recursive_alias", None)
        if identity in heights:
            continue

        visited += 1
        if visited > max_nodes:
            on_failure("collection_limit", max_nodes)

        active.add(identity)
        stack.append((current, True))
        if isinstance(current, dict):
            children = (part for pair in current.items() for part in pair)
        else:
            children = current
        for child in reversed(list(children)):
            if not isinstance(child, COLLECTION_TYPES):
                continue
            child_id = id(child)
            if child_id in active:
                on_failure("recursive_alias", None)
            if child_id not in heights:
                stack.append((child, False))



class PackageDataError(ValueError):
    """A packaged YAML resource is missing, malformed, or has an invalid header."""


def _message(message_key: str, **values: Any) -> str:
    """Resolve a canonical package-data error without importing prompt code."""
    from .errors import message

    return message(message_key, **values)


class UniqueKeySafeLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate mapping keys."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        if not isinstance(node, yaml.MappingNode):
            raise PackageDataError(_message("package_data.root_mapping_required"))


        duplicate = duplicate_mapping_key(self, node)
        if duplicate is not None:
            key, key_node = duplicate
            raise yaml.constructor.ConstructorError(
                None, None, _message("package_data.duplicate_yaml_key", key=key),
                key_node.start_mark,
            )
        return super().construct_mapping(node, deep=deep)


def _reject_recursive_aliases(
    value: Any, *, source: str, max_nodes: int, max_depth: int,
) -> None:
    """Reject cyclic or over-deep aliases in built-in and task-local data."""


    def fail(kind: str, limit: int | None) -> NoReturn:
        if kind == "recursive_alias":
            raise PackageDataError(_message("package_data.recursive_alias", source=source))
        if kind == "nesting_limit":
            raise PackageDataError(_message("package_data.nesting_limit", source=source))
        raise PackageDataError(_message("package_data.collection_limit", source=source))

    validate_collection_graph(
        value, max_nodes=max_nodes, max_depth=max_depth, on_failure=fail,
    )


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
