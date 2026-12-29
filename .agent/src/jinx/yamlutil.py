# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Canonical YAML loading and human-readable serialization for JINX.

JINX persists and exchanges structured data as block-style YAML. Enforce that
convention at the parsing boundary and use one serializer for stable layout.
Large documents carry a generated comment index with section paths and line
ranges, so readers can locate relevant data without loading the entire file.
"""

from __future__ import annotations

import json
from typing import Any, Optional, Type

from . import errors
from .config import (
    MAX_YAML_COLLECTIONS,
    MAX_YAML_DEPTH,
    MAX_YAML_DOCUMENT_BYTES,
    MAX_YAML_TOKENS,
)

import yaml
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode


YAML_INDEX_MIN_BYTES = 8 * 1024
YAML_INDEX_MAX_DEPTH = 4
YAML_INDEX_MAX_ENTRIES = 128


def reject_duplicate_mapping_keys(loader: yaml.Loader, node: yaml.MappingNode) -> None:
    """Reject duplicate hashable keys before a PyYAML mapping silently overwrites one.

    Kept separate from the loader class so the same validation also protects the
    optional LibYAML-backed mail loader without giving up its faster parser.
    """
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=True)
        try:
            duplicate = key in seen
        except TypeError:
            continue  # The parent loader will raise its usual unhashable-key error.
        if duplicate:
            raise yaml.constructor.ConstructorError(
                None, None, errors.ERROR_MESSAGES['yaml.duplicate_key'].format(key=key),
                key_node.start_mark,
            )
        seen.add(key)


class StrictSafeLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate mapping keys instead of losing data."""

    def construct_mapping(self, node, deep=False):
        reject_duplicate_mapping_keys(self, node)
        return super().construct_mapping(node, deep=deep)


def _yaml_node_kind(node: Node) -> tuple[str, Optional[int]]:
    if isinstance(node, MappingNode):
        return "mapping", len(node.value)
    if isinstance(node, SequenceNode):
        return "sequence", len(node.value)
    return "scalar", None


def _yaml_pointer_segment(value: str) -> str:
    return value.replace("~", "~0").replace("/", "~1")


def _yaml_section_index(raw: str) -> str:
    """Prepend a bounded RFC 6901 section index to a large YAML document."""
    root = yaml.compose(raw, Loader=StrictSafeLoader)
    if not isinstance(root, (MappingNode, SequenceNode)):
        return raw

    entries: list[tuple[str, Node, int]] = []
    active: set[int] = set()
    visited: set[int] = set()
    truncated = False
    aliases_omitted = False

    def visit(node: Node, pointer: str, depth: int) -> None:
        nonlocal aliases_omitted, truncated
        if len(entries) >= YAML_INDEX_MAX_ENTRIES:
            truncated = True
            return
        identity = id(node)
        if identity in active:
            return
        if identity in visited:
            aliases_omitted = True
            return
        visited.add(identity)
        kind, _count = _yaml_node_kind(node)
        if depth == 0 or depth == 1 or kind != "scalar":
            entries.append((pointer or "/", node, node.start_mark.line))
        if not isinstance(node, (MappingNode, SequenceNode)) or depth >= YAML_INDEX_MAX_DEPTH:
            return

        active.add(identity)
        try:
            if isinstance(node, MappingNode):
                children = []
                for index, (key, value) in enumerate(node.value):
                    segment = key.value if isinstance(key, ScalarNode) else f"#key-{index}"
                    child_pointer = f"{pointer}/{_yaml_pointer_segment(segment)}"
                    children.append((value, child_pointer))
            else:
                children = [
                    (value, f"{pointer}/{index}")
                    for index, value in enumerate(node.value)
                ]

            for child, child_pointer in children:
                if len(entries) >= YAML_INDEX_MAX_ENTRIES:
                    truncated = True
                    break
                child_kind, _child_count = _yaml_node_kind(child)
                child_depth = depth + 1
                if child_depth <= 1 or child_kind != "scalar":
                    visit(child, child_pointer, child_depth)
        finally:
            active.remove(identity)

    visit(root, "", 0)
    if not entries:
        return raw

    index_lines = [
        "# JINX YAML SECTION INDEX v1",
        "# Paths use RFC 6901 JSON Pointer. Line ranges are inclusive and 1-based.",
    ]
    if truncated:
        index_lines.append("# index_truncated: true")
    if aliases_omitted:
        index_lines.append("# index_aliases_omitted: true")
    # The serialized document starts after the index and its separating blank
    # line. Node start marks are zero-based; end marks point at the first line
    # after a node, so they become inclusive one-based lines after this shift.
    line_shift = len(index_lines) + len(entries) + 1
    for pointer, node, node_start_line in entries:
        kind, count = _yaml_node_kind(node)
        start_line = node_start_line + line_shift + 1
        end_line = max(start_line, node.end_mark.line + line_shift)
        label = json.dumps(pointer, ensure_ascii=False)
        detail = f"{kind}, {count} entries" if count is not None else kind
        index_lines.append(
            f"# {label} | {detail} | lines {start_line}-{end_line}"
        )
    return "\n".join(index_lines) + "\n\n" + raw


def dump_yaml_document(
    value: Any, *, Dumper: Type[yaml.Dumper] = yaml.SafeDumper,
    width: int = 100, sort_keys: bool = False, explicit_start: bool = False,
    include_index: bool = True,
) -> str:
    """Serialize readable block YAML and index large mapping/sequence documents.

    The index is comment-only, so existing YAML schemas and consumers see the
    same data. Keys keep schema-defined order unless a caller explicitly asks
    for sorted keys, and every document ends in one newline.
    """
    if isinstance(width, bool) or not isinstance(width, int) or width < 1:
        raise ValueError(errors.ERROR_MESSAGES['yaml.dump_width_invalid'])
    raw = yaml.dump(
        value, Dumper=Dumper, allow_unicode=True, default_flow_style=False,
        sort_keys=sort_keys, width=width, indent=2, explicit_start=explicit_start,
        line_break="\n",
    )
    if raw and not raw.endswith("\n"):
        raw += "\n"
    if include_index and len(raw.encode("utf-8")) >= YAML_INDEX_MIN_BYTES:
        raw = _yaml_section_index(raw)
    return raw


def canonical_yaml_bytes(value: Any, *, width: int = 80) -> bytes:
    """Return deterministic block-style YAML bytes for internal digests."""
    return dump_yaml_document(
        value, width=width, sort_keys=True, include_index=False,
    ).encode("utf-8")


def _reject_nonempty_flow_collections(
    raw: str, *, reject_flow: bool = True, max_tokens: Optional[int] = MAX_YAML_TOKENS,
) -> None:
    """Enforce the token budget and optionally reject non-empty flow collections."""
    if max_tokens is not None and (isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 0):
        raise ValueError(errors.ERROR_MESSAGES['yaml.max_tokens_invalid'])
    tokens = iter(yaml.scan(raw))
    token = next(tokens, None)
    count = 0
    while token is not None:
        count += 1
        if max_tokens is not None and count > max_tokens:
            raise yaml.YAMLError(errors.ERROR_MESSAGES['yaml.token_limit'].format(limit=max_tokens))
        if reject_flow and isinstance(token, (yaml.tokens.FlowMappingStartToken,
                                              yaml.tokens.FlowSequenceStartToken)):
            end_type = (yaml.tokens.FlowMappingEndToken
                        if isinstance(token, yaml.tokens.FlowMappingStartToken)
                        else yaml.tokens.FlowSequenceEndToken)
            following = next(tokens, None)
            if following is not None:
                count += 1
                if max_tokens is not None and count > max_tokens:
                    raise yaml.YAMLError(errors.ERROR_MESSAGES['yaml.token_limit'].format(limit=max_tokens))
            if not isinstance(following, end_type):
                raise yaml.YAMLError(errors.ERROR_MESSAGES['yaml.block_style_required'])
            token = next(tokens, None)
            continue
        token = next(tokens, None)


def _reject_recursive_aliases(value: Any) -> None:
    """Reject cyclic aliases and graphs whose *longest path* is too deep.

    YAML aliases can make a collection reachable at several depths. A simple
    ``complete`` set that skips a previously visited object misses a deeper
    second path. Compute each shared node's height once (iterative post-order),
    then enforce the depth limit using the longest descendant path.
    """
    active: set[int] = set()
    heights: dict[int, int] = {}
    stack: list[tuple[Any, bool]] = [(value, False)]
    visited = 0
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
            if height > MAX_YAML_DEPTH:
                raise yaml.YAMLError(
                    errors.ERROR_MESSAGES['yaml.nesting_limit'].format(limit=MAX_YAML_DEPTH)
                )
            heights[identity] = height
            continue
        if identity in active:
            raise yaml.YAMLError(errors.ERROR_MESSAGES['yaml.recursive_alias'])
        if identity in heights:
            continue
        visited += 1
        if visited > MAX_YAML_COLLECTIONS:
            raise yaml.YAMLError(
                errors.ERROR_MESSAGES['yaml.collection_limit'].format(limit=MAX_YAML_COLLECTIONS)
            )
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
                raise yaml.YAMLError(errors.ERROR_MESSAGES['yaml.recursive_alias'])
            if child_id not in heights:
                stack.append((child, False))


def _read_yaml_text(source: Any, max_bytes: Optional[int]) -> str:
    if max_bytes is not None:
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int):
            raise ValueError(errors.ERROR_MESSAGES['yaml.max_bytes_invalid'])
        if max_bytes < 0:
            raise ValueError(errors.ERROR_MESSAGES['yaml.max_bytes_invalid'])
    raw = source.read(max_bytes + 1) if hasattr(source, "read") and max_bytes is not None else (
        source.read() if hasattr(source, "read") else source
    )
    if isinstance(raw, bytes):
        if max_bytes is not None and len(raw) > max_bytes:
            raise yaml.YAMLError(errors.ERROR_MESSAGES['yaml.byte_limit'].format(limit=max_bytes))
        raw = raw.decode("utf-8-sig")
    elif isinstance(raw, str):
        raw = raw.lstrip("\ufeff")
    else:
        raise TypeError(errors.ERROR_MESSAGES['yaml.input_type_required'])

    if max_bytes is not None and len(raw.encode("utf-8")) > max_bytes:
        raise yaml.YAMLError(errors.ERROR_MESSAGES['yaml.byte_limit'].format(limit=max_bytes))
    return raw


def load_yaml_documents(
    source: Any, *, Loader: Optional[Type[yaml.Loader]] = None, allow_flow: bool = False,
    max_bytes: Optional[int] = MAX_YAML_DOCUMENT_BYTES,
    max_tokens: Optional[int] = MAX_YAML_TOKENS,
    max_documents: Optional[int] = None,
) -> list[Any]:
    """Load a bounded YAML document stream with the same strictness as single documents."""
    if max_documents is not None and (
        isinstance(max_documents, bool) or not isinstance(max_documents, int) or max_documents < 0
    ):
        raise ValueError(errors.ERROR_MESSAGES['yaml.max_documents_invalid'])
    raw = _read_yaml_text(source, max_bytes)

    _reject_nonempty_flow_collections(
        raw, reject_flow=not allow_flow, max_tokens=max_tokens,
    )
    values = []
    for value in yaml.load_all(raw, Loader=Loader or StrictSafeLoader):
        if max_documents is not None and len(values) >= max_documents:
            raise yaml.YAMLError(errors.ERROR_MESSAGES['yaml.document_limit'].format(limit=max_documents))
        _reject_recursive_aliases(value)
        values.append(value)
    return values


def load_yaml_document(
    source: Any, *, Loader: Optional[Type[yaml.Loader]] = None, allow_flow: bool = False,
    max_bytes: Optional[int] = MAX_YAML_DOCUMENT_BYTES,
) -> Any:
    """Load one YAML document; new protocol data requires block collections."""
    values = load_yaml_documents(
        source, Loader=Loader, allow_flow=allow_flow, max_bytes=max_bytes,
    )
    if len(values) > 1:
        raise yaml.YAMLError("expected a single document in the stream")
    return values[0] if values else None
