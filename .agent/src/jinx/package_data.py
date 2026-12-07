# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# Use of this software is governed by the JINX End User License Agreement.
"""Strict YAML parsing shared by task-local profile handling.

Engine defaults and built-in prompt text are code-owned. This module parses
editable per-session YAML without importing the runtime modules that consume it.
"""

from __future__ import annotations

from typing import Any

import yaml


class PackageDataError(ValueError):
    """A packaged YAML resource is missing, malformed, or has an invalid header."""


class UniqueKeySafeLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate mapping keys instead of overwriting them."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        if not isinstance(node, yaml.MappingNode):
            raise PackageDataError("packaged YAML root must be a mapping")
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
                    "duplicate YAML key %r" % (key,),
                    key_node.start_mark,
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def _reject_recursive_aliases(value: Any, *, source: str) -> None:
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
    max_nodes = 200_000
    max_depth = 128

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
            raise PackageDataError("%s contains a recursive YAML alias" % source)
        if identity in complete:
            continue
        if depth > max_depth:
            raise PackageDataError("%s exceeds the YAML nesting limit" % source)
        visited_nodes += 1
        if visited_nodes > max_nodes:
            raise PackageDataError("%s exceeds the YAML collection limit" % source)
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
    if not isinstance(text, str):
        raise PackageDataError("%s must contain UTF-8 text" % source)
    try:
        encoded_size = len(text.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise PackageDataError("%s contains invalid Unicode text" % source) from exc
    if encoded_size > 2 * 1024 * 1024:
        raise PackageDataError("%s exceeds the 2 MiB YAML data limit" % source)
    try:
        value = yaml.load(text.lstrip("\ufeff"), Loader=UniqueKeySafeLoader)
        _reject_recursive_aliases(value, source=source)
        return value
    except PackageDataError:
        raise
    except (yaml.YAMLError, RecursionError) as exc:
        raise PackageDataError("cannot parse %s: %s" % (source, exc)) from exc
