"""Block-style YAML reader for the standalone skill-creator utilities."""

from __future__ import annotations

from typing import Any

import yaml


def load_yaml_document(source: Any) -> Any:
    raw = source.read() if hasattr(source, "read") else source
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8-sig")
    elif isinstance(raw, str):
        raw = raw.lstrip("\ufeff")
    else:
        raise TypeError("YAML input must be text, bytes, or a readable stream")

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
    return yaml.safe_load(raw)
