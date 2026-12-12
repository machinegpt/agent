# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX End User License Agreement.
# ==============================================================================
"""Small cross-platform file operations shared by JINX persistence layers."""

from __future__ import annotations

import os
import secrets
import time
from pathlib import Path
from typing import Union

PathLike = Union[str, os.PathLike[str]]


def staging_path(path: PathLike) -> Path:
    """A unique sibling temp path for an atomic write of ``path``.

    The name is unique per process and per write, so two sessions writing one
    shared document (lessons, the knowledge store, the gate marker) never stage
    into the same file: a fixed ``<name>.tmp`` makes the second writer either
    fail to open it or replace a file the first one already renamed away. The
    leading dot keeps it inside the runtime's ``.tmp`` housekeeping pattern.
    """
    target = Path(path)
    return target.with_name(f".{target.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")


def read_text(path: PathLike, encoding: str = "utf-8", errors: str = "strict") -> str:
    """Read a shared text file, retrying the brief lock an atomic replace creates.

    On Windows a destination being replaced is momentarily unopenable, so a
    reader that lands in that window gets ``PermissionError`` even though the
    file exists and is about to be complete. Coordinating sessions read each
    other's cards and state constantly; a failed read there makes a live
    session look absent. Retry the transient case only, and only on Windows.
    """
    target = Path(path)
    for attempt in range(25):
        try:
            return target.read_text(encoding=encoding, errors=errors)
        except PermissionError:
            if os.name != "nt" or attempt >= 24:
                raise
            time.sleep(0.01 * (attempt + 1))
    raise AssertionError("unreachable")


def replace_file(src: PathLike, dst: PathLike) -> None:
    """Atomically replace ``dst`` with ``src``, retrying transient Windows sharing locks.

    Antivirus scanners, indexers and editors can hold a destination briefly on
    Windows. POSIX PermissionError is not treated as transient and is raised
    immediately. The caller owns cleanup of ``src`` if replacement fails.
    """
    source, target = Path(src), Path(dst)
    for attempt in range(25):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if os.name != "nt" or attempt >= 24:
                raise
            time.sleep(0.01 * (attempt + 1))
