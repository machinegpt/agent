"""Block-style YAML reader for the standalone skill-creator utilities."""

from __future__ import annotations

from typing import Any

import yaml


class StrictSafeLoader(yaml.SafeLoader):
    """Safe loader that reports duplicate keys instead of silently discarding data."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=True)
            try:
                duplicate = key in seen
            except TypeError:
                continue
            if duplicate:
                raise yaml.constructor.ConstructorError(
                    None, None, f"duplicate key {key!r}", key_node.start_mark,
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def load_yaml_document(source: Any) -> Any:
    raw = source.read() if hasattr(source, "read") else source
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8-sig")
    elif isinstance(raw, str):
        raw = raw.lstrip("\ufeff")
    else:
        raise TypeError("YAML input must be text, bytes, or a readable stream")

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
            raise yaml.YAMLError("Use block-style YAML mappings and sequences")
    return yaml.load(raw, Loader=StrictSafeLoader)
