# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX End User License Agreement: the LICENSE.md file
# at the root of the JINX repository (https://github.com/machinegpt/agent), and in the `.agent` folder of
# a project where JINX is installed. It is free for personal, educational and non-commercial use,
# including non-commercial research; commercial use needs a commercial license (section 2 of the EULA).
# ==============================================================================
"""Canonical tool contract between JINX and the editor CLI host.

The editor owns execution of these tools. JINX declares only the stable names
and input shapes, then receives the host's results; it does not implement a
second filesystem editor, shell, or file-access policy. Keep protocol field
names stable across supported editor integrations.
"""

import copy
from typing import Any, Dict, List


TOOL_SCHEMA: List[Dict[str, Any]] = [
    {
        "name": "file_read",
        "description": (
            "Read a project text file using the editor's native file access. Use line bounds for large files; "
            "editor-added line numbers are not file content."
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
            "Run a project shell command using the editor's native shell. Show concise output. "
            "For focused edits to existing source files, prefer applying one complete unified diff "
            "in a single command (`git apply --check` before `git apply`); do not assemble source "
            "files from appended or partial code fragments. Inspect `git diff --check` and `git diff` "
            "after the edit. Never combine edits and `git commit` in the same command: JINX records "
            "the round patch from the post-command working tree."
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
            "Create a file or replace the ENTIRE contents of an existing file in one operation. "
            "Before replacing an existing file, read it fully and preserve all unchanged sections. "
            "`content` MUST be the complete final file from first line to last; never send a diff, "
            "snippet, single function, changed lines, append-only fragment, ellipsis, placeholder "
            "or line-number prefix. A partial payload erases the omitted contents. For a focused "
            "edit in a large existing file, use one complete unified diff via `bash_exec` and inspect "
            "the resulting diff instead of sending partial `file_write` calls."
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
