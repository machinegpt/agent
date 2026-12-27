#!/usr/bin/env python3
# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""
Direct entry point for JINX.
Designed to be executed when the repository is dropped into a project as a `.agent` folder
(`uv tool install --managed-python --python 3.15 git+https://github.com/machinegpt/agent`, then
`jinx install` in the project, does that for you).

An editor calls it as its own command, `/jinx` (the skill that `jinx install` sets up for it).
"""
import platform
import sys
from pathlib import Path

# Insert the local src/ directory into sys.path so 'import jinx' resolves correctly
# without a separately installed runtime package. The skill uses the managed interpreter.
src_path = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(src_path))

# Keep the input adapter separate from the runtime parser: it must run before
# the Python-version check and must not import the heavier cognitive runtime.
from jinx.editor_args import split_editor_words as _split_words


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
def _consume_host_shell():
    """Consume the shell selected by the installed skill and preserve it for resume commands."""
    args = sys.argv[1:]
    if args[:1] != ["--host-shell"]:
        return
    if len(args) < 2 or args[1] not in ("bash", "powershell"):
        raise SystemExit("--host-shell must be bash or powershell")
    import os
    os.environ["JINX_SHELL"] = args[1]
    sys.argv[1:] = args[2:]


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


_consume_host_shell()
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
        "uv python install 3.15, then upgrade the existing JINX tool with "
        "uv tool upgrade jinx --python 3.15, or install it without --force if absent. "
        "run uv tool update-shell and jinx install",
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
