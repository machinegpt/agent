# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX End User License Agreement: the LICENSE.md file
# at the root of the JINX repository (https://github.com/machinegpt/agent), and in the `.agent` folder of
# a project where JINX is installed. It is free for personal, educational and non-commercial use,
# including non-commercial research; commercial use needs a commercial license (section 2 of the EULA).
# ==============================================================================
"""Canonical tool contract between JINX and the editor CLI host.

The editor owns execution of these tools. JINX declares the stable names and
input shapes, applies its policy gates, and receives the host's results; it does
not implement a second filesystem editor or shell. Keep protocol field names
stable across supported editor integrations. Descriptions may explain JINX
policy that the host's native tools do not know.
"""

import copy
from typing import Any, Dict, List


TOOL_SCHEMA: List[Dict[str, Any]] = [
    {
        "name": "file_read",
        "description": (
            "Read a project text file; fallback when cache is missing/stale/excluded. A successful read "
            "seeds fingerprint-verified reuse. Use line bounds for large files; editor-added line numbers "
            "are not file content."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Project-relative or absolute path"},
                "start_line": {
                    "type": "integer",
                    "description": "First line, 1-indexed, inclusive (optional)",
                },
                "end_line": {
                    "type": "integer",
                    "description": "Last line, 1-indexed, inclusive (optional)",
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "bash_exec",
        "description": (
            "Run a bounded project shell command. Before inspection, only exact JINX `--context-cache-read` "
            "with a valid fingerprint is allowed; otherwise blocked until successful `file_read`. Show concise output."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "script": {
                    "type": "string",
                    "description": "Command to run (a fresh shell per call: no variables carry over)",
                },
            },
            "required": ["script"],
        },
    },
    {
        "name": "file_write",
        "description": (
            "Create or fully replace a file: `content` is the complete file, never fragments, "
            "placeholders or line-number prefixes. Blocked until successful `file_read` or fingerprint-valid "
            "cache inspection this round. For small edits in large files, use `bash_exec` and inspect the diff."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Project-relative or absolute path"},
                "content": {"type": "string", "description": "The complete new content of the file"},
            },
            "required": ["path", "content"],
        },
    },
]


def tool_schema() -> List[Dict[str, Any]]:
    """Return an isolated copy so a host adapter cannot mutate the shared contract."""
    return copy.deepcopy(TOOL_SCHEMA)
