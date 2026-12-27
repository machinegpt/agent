# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Shared, dependency-light validation primitives for parsed YAML graphs.

The runtime has more than one YAML boundary because mail, built-in package
resources and persisted IPC documents have different format and error
contracts. Their structural safety checks must nevertheless be identical.
This module owns those graph-level invariants without importing configuration,
prompt catalogues or runtime services.
"""

from __future__ import annotations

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
