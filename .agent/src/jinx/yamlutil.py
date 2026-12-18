# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX End User License Agreement (EULA): the LICENSE.md file
# at the root of the JINX repository (https://github.com/machinegpt/agent), and in the `.agent` folder of
# a project where JINX is installed. It is free for personal, educational and non-commercial use,
# including non-commercial research; commercial use needs a commercial license (section 2 of the EULA).
# ================================================================================
"""Strict block-style YAML loading shared by the JINX runtime.

JINX persists and exchanges structured data as block-style YAML. Enforce that
convention at the parsing boundary instead of accepting flow-style mappings
or sequences that make documents look like a different serialization format.
"""

from __future__ import annotations

from typing import Any, Optional, Type

from . import prompts
from .config import (
    MAX_YAML_COLLECTIONS,
    MAX_YAML_DEPTH,
    MAX_YAML_DOCUMENT_BYTES,
    MAX_YAML_TOKENS,
)

import yaml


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
                None, None, prompts.ERROR_MESSAGES['yaml.duplicate_key'].format(key=key),
                key_node.start_mark,
            )
        seen.add(key)


class StrictSafeLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate mapping keys instead of losing data."""

    def construct_mapping(self, node, deep=False):
        reject_duplicate_mapping_keys(self, node)
        return super().construct_mapping(node, deep=deep)


def _reject_nonempty_flow_collections(raw: str, *, reject_flow: bool = True) -> None:
    """Enforce the token budget and optionally reject non-empty flow collections."""
    tokens = iter(yaml.scan(raw))
    token = next(tokens, None)
    count = 0
    while token is not None:
        count += 1
        if count > MAX_YAML_TOKENS:
            raise yaml.YAMLError(prompts.ERROR_MESSAGES['yaml.token_limit'].format(limit=MAX_YAML_TOKENS))
        if reject_flow and isinstance(token, (yaml.tokens.FlowMappingStartToken,
                                              yaml.tokens.FlowSequenceStartToken)):
            end_type = (yaml.tokens.FlowMappingEndToken
                        if isinstance(token, yaml.tokens.FlowMappingStartToken)
                        else yaml.tokens.FlowSequenceEndToken)
            following = next(tokens, None)
            if following is not None:
                count += 1
                if count > MAX_YAML_TOKENS:
                    raise yaml.YAMLError(prompts.ERROR_MESSAGES['yaml.token_limit'].format(limit=MAX_YAML_TOKENS))
            if not isinstance(following, end_type):
                raise yaml.YAMLError(prompts.ERROR_MESSAGES['yaml.block_style_required'])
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
                    prompts.ERROR_MESSAGES['yaml.nesting_limit'].format(limit=MAX_YAML_DEPTH)
                )
            heights[identity] = height
            continue
        if identity in active:
            raise yaml.YAMLError(prompts.ERROR_MESSAGES['yaml.recursive_alias'])
        if identity in heights:
            continue
        visited += 1
        if visited > MAX_YAML_COLLECTIONS:
            raise yaml.YAMLError(
                prompts.ERROR_MESSAGES['yaml.collection_limit'].format(limit=MAX_YAML_COLLECTIONS)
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
                raise yaml.YAMLError(prompts.ERROR_MESSAGES['yaml.recursive_alias'])
            if child_id not in heights:
                stack.append((child, False))


def load_yaml_document(
    source: Any, *, Loader: Optional[Type[yaml.Loader]] = None, allow_flow: bool = False,
    max_bytes: Optional[int] = MAX_YAML_DOCUMENT_BYTES,
) -> Any:
    """Load YAML; new protocol documents require block collections unless explicitly reading legacy data."""
    if max_bytes is not None:
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int):
            raise ValueError(prompts.ERROR_MESSAGES['yaml.max_bytes_invalid'])
        if max_bytes < 0:
            raise ValueError(prompts.ERROR_MESSAGES['yaml.max_bytes_invalid'])
    raw = source.read(max_bytes + 1) if hasattr(source, "read") and max_bytes is not None else (
        source.read() if hasattr(source, "read") else source
    )
    if isinstance(raw, bytes):
        if max_bytes is not None and len(raw) > max_bytes:
            raise yaml.YAMLError(prompts.ERROR_MESSAGES['yaml.byte_limit'].format(limit=max_bytes))
        raw = raw.decode("utf-8-sig")
    elif isinstance(raw, str):
        raw = raw.lstrip("\ufeff")
    else:
        raise TypeError(prompts.ERROR_MESSAGES['yaml.input_type_required'])

    if max_bytes is not None and len(raw.encode("utf-8")) > max_bytes:
        raise yaml.YAMLError(prompts.ERROR_MESSAGES['yaml.byte_limit'].format(limit=max_bytes))

    _reject_nonempty_flow_collections(raw, reject_flow=not allow_flow)
    value = yaml.load(raw, Loader=Loader or StrictSafeLoader)
    _reject_recursive_aliases(value)
    return value
