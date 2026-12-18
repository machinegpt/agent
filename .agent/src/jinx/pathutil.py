# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX End User License Agreement.
# ==============================================================================
"""Path presentation helpers shared by project-facing JINX commands."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Union

PathLike = Union[str, os.PathLike[str]]


def relative_posix(path: PathLike, root: PathLike) -> str:
    """Render ``path`` relative to ``root`` with forward slashes where possible.

    On Windows, paths on different drives cannot be made relative. In that case
    preserve the original path text rather than raising from a status/export view.
    This is presentation only; security decisions must use resolved-path checks.
    """
    try:
        return Path(os.path.relpath(path, root)).as_posix()
    except (ValueError, OSError):
        return str(path)


def is_link_or_reparse_point(path: PathLike) -> bool:
    """Return whether the path itself is a symlink or Windows reparse point.

    ``Path.is_symlink()`` does not identify every Windows junction/reparse point.
    ``lstat()`` exposes the Windows file attributes, so check both representations.
    Inspection errors fail closed; a missing path is not a link.
    """
    candidate = Path(path)
    try:
        info = candidate.lstat()
    except FileNotFoundError:
        return False
    except OSError:
        return True

    if stat.S_ISLNK(info.st_mode):
        return True
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(getattr(info, "st_file_attributes", 0) & reparse_flag)
