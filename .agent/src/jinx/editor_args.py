# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Translate editor skill input into the JINX runtime's argv contract.

Agent Skills are prompt-based across the supported editor CLIs. The model
therefore passes a short text payload to the runtime, rather than relying on a
shell's quoting rules to reconstruct the user's original message. Keep this
adapter independent of the runtime CLI so the launcher can use it before the
Python-version guard and so the parsing contract can be tested in isolation.
"""

from __future__ import annotations

import re
from typing import Pattern

_SESSION_ID = re.compile(r"[a-z][a-z0-9]{2,31}")
_MESSAGE_ID = re.compile(r"[a-z][a-z0-9]{2,31}-[0-9]{1,9}")
_NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")
_INTEGER = re.compile(r"[0-9]+")
_PEEK_TARGET = re.compile(r"(?:\*|[a-z][a-z0-9]{2,31})")
_KIND = re.compile(r"(?:any|tell|ask|reply|patch|conflict|ack|nack)")
_SUPERVISE_ACTION = re.compile(r"(?:inspect|recover|promote-observer|watch)")
_OBSERVER_KIND = re.compile(r"(?:liveness|loop|communication)")
_TEXT_VALUE = re.compile(r"[^-].*", re.S)

# Each entry is (number of values, accepted value shape). Keep cardinality in
# sync with cli.build_runtime_parser(); the regression tests verify that link.
EDITOR_OPTIONS: dict[str, tuple[str, Pattern[str] | None]] = {
    "--session": ("1", _SESSION_ID),
    "--join": ("1", _SESSION_ID),
    "--parent": ("1", _SESSION_ID),
    "--split-worker": ("0", None),
    "--supervise": ("0", None),
    "--supervise-worker": ("1", _SESSION_ID),
    "--supervise-action": ("1", _SUPERVISE_ACTION),
    "--observer-kind": ("1", _OBSERVER_KIND),
    "--supervise-reason": ("1", _TEXT_VALUE),
    "--peek": ("?", _PEEK_TARGET),
    "--all": ("0", None),
    "--stalled": ("0", None),
    "--min-age": ("1", _NUMBER),
    "--resume-cmds": ("0", None),
    "--yaml": ("0", None),
    "--diff": ("0", None),
    "--full": ("0", None),
    "--export": ("*", _SESSION_ID),
    "--close": ("*", _SESSION_ID),
    "--force": ("0", None),
    "--out": ("1", re.compile(r"[^-].*", re.S)),
    "--min": ("1", _INTEGER),
    "--wait": ("0", None),
    "--await-reply": ("0", None),
    "--for": ("1", _MESSAGE_ID),
    "--from": ("1", _SESSION_ID),
    "--kind": ("1", _KIND),
    "--timeout": ("1", _NUMBER),
    "--poll": ("1", _NUMBER),
    "--interval": ("1", _NUMBER),
    "--ack": ("0", None),
    "--no-ack": ("0", None),
    "--remind": ("0", None),
    "--close-finished": ("0", None),
}

_TASK_AFTER = frozenset(("--join", "--parent"))
_WORD = re.compile(r"\"[^\"]*\"|'[^']*'|\S+")


def _unquote(word: str) -> str:
    """Remove one matching pair of simple surrounding quotes."""
    if len(word) >= 2 and word[0] in "\"'" and word[-1] == word[0] and word.count(word[0]) == 2:
        return word[1:-1]
    return word


def _message(text: str) -> list[str]:
    """Keep arbitrary text as one positional task, even when it starts with ``-``."""
    return ["--", text] if text.startswith("-") else [text]


def split_editor_words(text: str) -> list[str]:
    """Convert editor-provided text to argv without shell re-parsing.

    A payload is considered an option-only invocation only when every word is
    a known JINX option and the values those options accept. Otherwise the
    entire payload remains one task message. The sole exception is a task
    following ``--join`` or ``--parent``; that task is preserved verbatim.
    """
    text = text.strip()
    if not text:
        return []

    words = [(match.group(), match.start()) for match in _WORD.finditer(text)]
    args: list[str] = []
    index = 0
    task_may_follow = False

    while index < len(words):
        name, equals, value = words[index][0].partition("=")
        spec = EDITOR_OPTIONS.get(name)
        if spec is None:
            break

        count, shape = spec
        index += 1
        if equals:
            if count == "0" or shape is None or not shape.fullmatch(_unquote(value)):
                return _message(text)
            args.append(name)
            args.append(_unquote(value))
        else:
            args.append(name)
            taken = 0
            while (
                count != "0"
                and shape is not None
                and index < len(words)
                and (count == "*" or not taken)
                and shape.fullmatch(_unquote(words[index][0]))
            ):
                args.append(_unquote(words[index][0]))
                index += 1
                taken += 1
            if count == "1" and not taken:
                return _message(text)

        task_may_follow = task_may_follow or name in _TASK_AFTER

    if index < len(words):
        if not task_may_follow:
            return _message(text)
        args.append(_unquote(text[words[index][1]:]))

    return args
