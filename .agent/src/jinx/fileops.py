# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX End User License Agreement.
# ==============================================================================
"""Small cross-platform file operations shared by JINX persistence layers."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Union

PathLike = Union[str, os.PathLike[str]]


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
