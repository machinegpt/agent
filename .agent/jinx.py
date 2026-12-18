#!/usr/bin/env python3
# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX End User License Agreement (EULA): the LICENSE.md file
# at the root of the JINX repository (https://github.com/machinegpt/agent), and in the `.agent` folder of
# a project where JINX is installed. It is free for personal, educational and non-commercial use,
# including non-commercial research; commercial use needs a commercial license (section 2 of the EULA).
# ================================================================================
"""
Direct entry point for JINX.
Designed to be executed when the repository is dropped into a project as a `.agent` folder
(`uv tool install --managed-python --python 3.15 git+https://github.com/machinegpt/agent`, then
`jinx install` in the project, does that for you).

An editor calls it as its own command, `/jinx` (the skill that `jinx install` sets up for it).
"""
import platform
import re
import sys
from pathlib import Path

# Insert the local src/ directory into sys.path so 'import jinx' resolves correctly
# without a separately installed runtime package; the skill uses the managed interpreter.
src_path = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(src_path))


# An editor that has JINX as a command of its own (Claude Code: the `/jinx` skill) does not build a shell command line
# out of what the person wrote. The skill hands the words over in one piece:
#
#     jinx.py --via /jinx --stdin       the words are on stdin (a here-document of the skill)
#     jinx.py --via /jinx --args ...    the words are everything after --args (for a shell without here-documents)
#
# so a message with quotes, `$`, backticks or any language in it arrives exactly as it was written. The words are
# either options of JINX (`--session s3fa1`, `--peek s7b2e --diff`, or nothing at all: go on) or a message to start a run with.
# `--via NAME` is the name the editor calls JINX by: it is what JINX tells the editor to run next (JINX_CMD, see
# mail.jinx_command). Without --via none of this applies, and a call by hand is parsed as it always was.
#
# What each option takes after it, as cli.py declares them: (how many values, what a value looks like). The "how many" is
# "0", "1", "?" (at most one) or "*". This file cannot import cli.py before
# anything of the package does), so the id of a session is written out here as it is in mail._SID_RE.
_SESSION_ID = re.compile(r"[a-z][a-z0-9]{2,31}")
_MSG_ID = re.compile(r"[a-z][a-z0-9]{2,31}-\d+")
_NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")
_OPTIONS = {
    "--session": ("1", _SESSION_ID),
    "--join": ("1", _SESSION_ID),
    "--parent": ("1", _SESSION_ID),
    "--split-worker": ("0", None),
    "--peek": ("?", _SESSION_ID),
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
    "--min": ("1", re.compile(r"[0-9]+")),
    "--wait": ("0", None),
    "--await-reply": ("0", None),
    "--for": ("1", _MSG_ID),
    "--from": ("1", _SESSION_ID),
    "--kind": ("1", re.compile(r"any|tell|ask|reply")),
    "--timeout": ("1", _NUMBER),
    "--poll": ("1", _NUMBER),
    "--interval": ("1", _NUMBER),
    "--ack": ("0", None),
    "--no-ack": ("0", None),
    "--remind": ("0", None),
    "--close-finished": ("0", None),
}
_TASK_AFTER = ("--join", "--parent")    # `--join <id> ["task"]`, `--parent <id> "task"`: the calls of an editor with a message behind their options
_WORD = re.compile(r"\"[^\"]*\"|'[^']*'|\S+")
_KNOWLEDGE_COMMANDS = frozenset({"apply", "search", "get", "render", "stats", "path"})


def _unquote(word):
    """``"a b"`` or ``'a b'`` as ``a b``; anything else as it is."""
    if len(word) >= 2 and word[0] in "\"'" and word[-1] == word[0] and word.count(word[0]) == 2:
        return word[1:-1]
    return word


def _message(text):
    """The words as one message. A message that begins with ``-`` goes behind ``--``, so that it is never read as an option."""
    return ["--", text] if text.startswith("-") else [text]


def _split_words(text):
    """The words of an editor's call as a command line's arguments: options as they are, anything else one message.

    The words are options only when they are nothing but options and the values those take, and, after ``--join <id>``,
    the task of the new session, which stays as it was written (blanks and line breaks included). Anything else is a
    message, even when it begins like an option: ``--peek is broken`` is a sentence of the person's and must start a
    run, not look at the sessions.
    """
    text = text.strip()
    if not text:
        return []
    words = [(m.group(), m.start()) for m in _WORD.finditer(text)]
    # Knowledge commands have their own parser and accept a subcommand plus free-form arguments.
    if len(words) >= 2 and words[0][0] == "--knowledge" and words[1][0] in _KNOWLEDGE_COMMANDS:
        return ["--knowledge", *(_unquote(word) for word, _ in words[1:])]
    args, i, task_may_follow = [], 0, False
    while i < len(words):
        name, eq, value = words[i][0].partition("=")
        spec = _OPTIONS.get(name)
        if spec is None:
            break                                       # not an option: from here on it is the message
        count, shape = spec
        i += 1
        args.append(name)
        if eq:                                          # --session=s1
            if count == "0" or not shape.fullmatch(_unquote(value)):
                return _message(text)
            args.append(_unquote(value))
        else:
            taken = 0
            while (count != "0" and i < len(words) and (count == "*" or not taken)
                   and shape.fullmatch(_unquote(words[i][0]))):
                args.append(_unquote(words[i][0]))
                i += 1
                taken += 1
            if count == "1" and not taken:              # --session, and no id behind it
                return _message(text)
        task_may_follow = task_may_follow or name in _TASK_AFTER
    if i < len(words):
        if not task_may_follow:                         # words that no option takes: it was a message after all
            return _message(text)
        args.append(_unquote(text[words[i][1]:]))
    return args


def _expand_call():
    """Rewrites ``sys.argv`` for a call made through the editor's command. True when it was one."""
    args = sys.argv[1:]
    if args[:1] != ["--via"] or len(args) < 2:
        return False
    import os
    os.environ["JINX_CMD"] = args[1]
    rest = args[2:]
    if rest[:1] == ["--stdin"]:
        raw = b"" if sys.stdin is None or sys.stdin.isatty() else sys.stdin.buffer.read()
        rest = _split_words(raw.decode("utf-8", "replace").lstrip("﻿"))
    elif rest[:1] == ["--args"]:
        rest = _split_words(" ".join(rest[1:]))
    sys.argv[1:] = rest
    return True


_VIA = _expand_call()


def _code(code):
    """The exit code to leave with.

    Through the editor's command a call is a success only when it exits 0, and one that does not is handed to the model
    as a command that failed, not as what JINX printed. So there the code is printed on a line of its own and the call
    ends well: that is how the model learns that a run ended without success (exit code 2) or that a launch failed (1).
    """
    if isinstance(code, str):       # sys.exit("message")
        print(code, file=sys.stderr)
        code = 1
    if _VIA and code not in (None, 0):
        print("[JINX_EXIT] %s" % code, flush=True)
        return 0
    return code



def _utf8_output():
    """Print as UTF-8, and never fail on a character that cannot be printed.

    A pipe (which is what an editor reads) gets the ANSI code page on Windows, cp1251 or cp1252: a Cyrillic task or file
    name then reaches an editor that reads UTF-8 as garbage, and an arrow or an emoji in a name or a diff (``--peek``,
    ``--export``) raises UnicodeEncodeError instead of being printed. The same goes for the bytes of a POSIX file name that
    are not UTF-8: they are printed as U+FFFD instead of ending the run.
    """
    for stream, errors in ((sys.stdout, "replace"), (sys.stderr, None)):
        try:
            if errors:
                stream.reconfigure(encoding="utf-8", errors=errors)
            else:
                stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError, OSError):
            pass                              # no such stream (pythonw), or one that cannot be changed

_utf8_output()

# Dependencies are installed with the package in the interpreter recorded by the editor skill.
if platform.python_implementation() != "CPython" or sys.version_info < (3, 15):
    print(
        "JINX requires CPython 3.15 or newer. With uv 0.13.15+, run: "
        "uv python install 3.15 && uv python upgrade 3.15 && "
        "uv tool install --force --managed-python --python 3.15 git+https://github.com/machinegpt/agent && jinx install",
        file=sys.stderr,
    )
    sys.exit(1)

# Looking at the other sessions (--peek) does not need the runner. Collecting the rounds
# into one .mbox (--export) reads the round files and writes nothing but its own output (.agent/export/).
# Closing sessions (--close) touches only their own files and cards, never JINX's source, so it needs neither.
if "--peek" in sys.argv[1:]:
    from jinx.team import peek_main
    sys.exit(_code(peek_main(sys.argv[1:], src_path.parent)))
if "--export" in sys.argv[1:]:
    from jinx.export import export_main
    sys.exit(_code(export_main(sys.argv[1:], src_path.parent)))
if "--close" in sys.argv[1:]:
    from jinx.scope import close_main
    sys.exit(_code(close_main(sys.argv[1:], src_path.parent)))
if "--wait" in sys.argv[1:] or "--await-reply" in sys.argv[1:]:
    from jinx.wait import wait_main
    sys.exit(_code(wait_main(sys.argv[1:], src_path.parent)))

# The shared knowledge store is a runtime command of its own: it validates and persists
# knowledge operations without starting a loop, so every session writes to one file.
# Dispatch rules match the other runtime commands (--peek, --export, --wait):
#   * only tokens before a bare `--` separator count as JINX options;
#   * the editor may rewrite argv to the bare subcommand (apply/search/...);
#   * task text after `--` must never trip this path.
_KNOWLEDGE_SUBS = frozenset({"apply", "search", "get", "render", "stats", "path"})

def _argv_before_separator(argv):
    out = []
    for a in argv:
        if a == "--":
            break
        out.append(a)
    return out

_pre = _argv_before_separator(sys.argv[1:])
_other_runtime = any(
    flag in _pre
    for flag in ("--peek", "--export", "--close", "--wait", "--await-reply", "--via", "--session", "--join")
)
if (
    "--knowledge" in _pre
    or (
        _pre
        and _pre[0] in _KNOWLEDGE_SUBS
        and not _other_runtime
    )
):
    from jinx.knowledge import main as knowledge_main
    knowledge_argv = [arg for arg in _pre if arg != "--knowledge"]
    sys.exit(_code(knowledge_main(knowledge_argv)))

try:
    from jinx.cli import main
except ImportError as e:
    print("JINX runtime modules could not be imported: %s" % e, file=sys.stderr)
    sys.exit(_code(1))

if __name__ == "__main__":
    if _VIA:
        try:
            main()
        except SystemExit as e:
            sys.exit(_code(e.code))
    else:
        main()
