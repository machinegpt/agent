# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX End User License Agreement.
# ==============================================================================
"""Path presentation helpers shared by project-facing JINX commands."""

from __future__ import annotations

import os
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
    except ValueError:
        return str(path)
