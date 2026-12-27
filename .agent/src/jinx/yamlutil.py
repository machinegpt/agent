# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Strict block-style YAML loading shared by the JINX runtime.

JINX persists and exchanges structured data as block-style YAML. Enforce that
convention at the parsing boundary instead of accepting flow-style mappings
or sequences that make documents look like a different serialization format.
"""

from __future__ import annotations

from typing import Any, NoReturn, Optional, Type

from . import errors
from .package_data import duplicate_mapping_key, validate_collection_graph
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
    duplicate = duplicate_mapping_key(loader, node)
    if duplicate is not None:
        key, key_node = duplicate
        raise yaml.constructor.ConstructorError(
            None, None, errors.ERROR_MESSAGES['yaml.duplicate_key'].format(key=key),
            key_node.start_mark,
        )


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
            raise yaml.YAMLError(errors.ERROR_MESSAGES['yaml.token_limit'].format(limit=MAX_YAML_TOKENS))
        if reject_flow and isinstance(token, (yaml.tokens.FlowMappingStartToken,
                                              yaml.tokens.FlowSequenceStartToken)):
            end_type = (yaml.tokens.FlowMappingEndToken
                        if isinstance(token, yaml.tokens.FlowMappingStartToken)
                        else yaml.tokens.FlowSequenceEndToken)
            following = next(tokens, None)
            if following is not None:
                count += 1
                if count > MAX_YAML_TOKENS:
                    raise yaml.YAMLError(errors.ERROR_MESSAGES['yaml.token_limit'].format(limit=MAX_YAML_TOKENS))
            if not isinstance(following, end_type):
                raise yaml.YAMLError(errors.ERROR_MESSAGES['yaml.block_style_required'])
            token = next(tokens, None)
            continue
        token = next(tokens, None)


def _reject_recursive_aliases(value: Any) -> None:
    """Reject cycles and collection graphs deeper/larger than runtime limits."""
    def fail(kind: str, limit: int | None) -> NoReturn:
        if kind == "recursive_alias":
            raise yaml.YAMLError(errors.ERROR_MESSAGES['yaml.recursive_alias'])
        if kind == "nesting_limit":
            raise yaml.YAMLError(errors.ERROR_MESSAGES['yaml.nesting_limit'].format(limit=limit))
        raise yaml.YAMLError(errors.ERROR_MESSAGES['yaml.collection_limit'].format(limit=limit))

    validate_collection_graph(
        value, max_nodes=MAX_YAML_COLLECTIONS, max_depth=MAX_YAML_DEPTH, on_failure=fail,
    )


def load_yaml_document(
    source: Any, *, Loader: Optional[Type[yaml.Loader]] = None, allow_flow: bool = False,
    max_bytes: Optional[int] = MAX_YAML_DOCUMENT_BYTES,
) -> Any:
    """Load YAML, new protocol documents require block collections unless explicitly reading legacy data."""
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

    _reject_nonempty_flow_collections(raw, reject_flow=not allow_flow)
    value = yaml.load(raw, Loader=Loader or StrictSafeLoader)
    _reject_recursive_aliases(value)
    return value
