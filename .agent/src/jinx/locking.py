# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX Enterprise User License Agreement.
# ==============================================================================
"""Cross-process locks for synchronous JINX state transitions."""
from __future__ import annotations

from contextlib import contextmanager
import math
from pathlib import Path
from typing import Iterator, Optional, Union

from filelock import FileLock, Timeout

from .config import DEFAULT_FILE_LOCK_TIMEOUT_S, LOCK_POLL_INTERVAL_S as POLL_INTERVAL
from . import prompts

PathLike = Union[str, Path]


def _timeout(value: Optional[float]) -> float:
    """filelock uses -1 for an unbounded wait; zero means one non-blocking attempt."""
    if value is None:
        return -1.0
    if isinstance(value, bool):
        raise ValueError(prompts.ERROR_MESSAGES['locking.lock_timeout_must_be_a_finite_number_or_none'])
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(prompts.ERROR_MESSAGES['locking.lock_timeout_must_be_a_finite_number_or_none']) from exc
    if not math.isfinite(result):
        raise ValueError(prompts.ERROR_MESSAGES['locking.lock_timeout_must_be_a_finite_number_or_none'])
    return max(0.0, result)


@contextmanager
def process_lock(path: PathLike, timeout: Optional[float] = DEFAULT_FILE_LOCK_TIMEOUT_S,
                 *, create_parent: bool = True) -> Iterator[bool]:
    """Acquire an OS-backed lock; yield False on contention or lock setup failure.

    Lock acquisition is deliberately fail-closed. A caller must never enter a
    read/modify/write critical section merely because the filesystem or platform
    could not provide a lock. FileLock handles POSIX and Windows primitives and
    releases ownership when its process exits, including abnormal termination.
    ``create_parent=False`` is for locks inside a directory that must already
    exist: a concurrent rename must not be undone by recreating the old parent.
    """
    try:
        lock_path = Path(path)
        if create_parent:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
        elif not lock_path.parent.is_dir():
            raise FileNotFoundError(lock_path.parent)
        lock = FileLock(str(lock_path), timeout=_timeout(timeout), poll_interval=POLL_INTERVAL)
        lock.acquire()
    except (Timeout, OSError, ValueError):
        yield False
        return
    try:
        yield True
    finally:
        lock.release()
