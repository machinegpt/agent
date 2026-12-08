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


def _reject_nonempty_flow_collections(raw: str) -> None:
    """Reject non-empty flow maps/sequences while permitting YAML's `{}` and `[]` empties."""
    tokens = iter(yaml.scan(raw))
    for token in tokens:
        if isinstance(token, yaml.tokens.FlowMappingStartToken):
            end_type = yaml.tokens.FlowMappingEndToken
        elif isinstance(token, yaml.tokens.FlowSequenceStartToken):
            end_type = yaml.tokens.FlowSequenceEndToken
        else:
            continue
        following = next(tokens, None)
        if not isinstance(following, end_type):
            raise yaml.YAMLError(prompts.YAML_BLOCK_STYLE_REQUIRED)


def load_yaml_document(
    source: Any, *, Loader: Optional[Type[yaml.Loader]] = None, allow_flow: bool = False,
) -> Any:
    """Load YAML; new protocol documents require block collections unless explicitly reading legacy data."""
    raw = source.read() if hasattr(source, "read") else source
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8-sig")
    elif isinstance(raw, str):
        raw = raw.lstrip("\ufeff")
    else:
        raise TypeError(prompts.YAML_INPUT_TYPE_REQUIRED)

    if not allow_flow:
        _reject_nonempty_flow_collections(raw)
    return yaml.load(raw, Loader=Loader or StrictSafeLoader)
