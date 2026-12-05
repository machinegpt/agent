"""Strict block-style YAML loading shared by the JINX runtime.

JINX persists and exchanges structured data as block-style YAML. Enforce that
convention at the parsing boundary instead of accepting flow-style mappings
or sequences that make documents look like a different serialization format.
"""

from __future__ import annotations

from typing import Any, Optional, Type

import yaml


def _reject_nonempty_flow_collections(raw: str) -> None:
    """Reject non-empty flow maps/sequences while permitting YAML's `{}` and `[]` empties."""
    tokens = list(yaml.scan(raw))
    for index, token in enumerate(tokens):
        if isinstance(token, yaml.tokens.FlowMappingStartToken):
            end_type = yaml.tokens.FlowMappingEndToken
        elif isinstance(token, yaml.tokens.FlowSequenceStartToken):
            end_type = yaml.tokens.FlowSequenceEndToken
        else:
            continue
        following = tokens[index + 1] if index + 1 < len(tokens) else None
        if not isinstance(following, end_type):
            raise yaml.YAMLError("Use block-style YAML mappings and sequences")


def load_yaml_document(source: Any, *, Loader: Optional[Type[yaml.Loader]] = None) -> Any:
    """Load a YAML document and reject non-empty flow-style collections."""
    raw = source.read() if hasattr(source, "read") else source
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8-sig")
    elif isinstance(raw, str):
        raw = raw.lstrip("\ufeff")
    else:
        raise TypeError("YAML input must be text, bytes, or a readable stream")

    _reject_nonempty_flow_collections(raw)
    return yaml.load(raw, Loader=Loader or yaml.SafeLoader)
