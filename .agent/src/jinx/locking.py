# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX Enterprise User License Agreement.
# ==============================================================================
"""Cross-process locks shared by synchronous and asynchronous JINX code."""
from __future__ import annotations

from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import AsyncIterator, Iterator, Optional, Union

from filelock import AsyncFileLock, FileLock, Timeout

PathLike = Union[str, Path]
POLL_INTERVAL = 0.02


def _timeout(value: Optional[float]) -> float:
    """filelock uses -1 for an unbounded wait; zero means one non-blocking attempt."""
    return -1.0 if value is None else max(0.0, float(value))


@contextmanager
def process_lock(path: PathLike, timeout: Optional[float] = 5.0) -> Iterator[bool]:
    """Acquire an OS-backed lock; yield False on contention or lock setup failure.

    Lock acquisition is deliberately fail-closed. A caller must never enter a
    read/modify/write critical section merely because the filesystem or platform
    could not provide a lock. FileLock handles POSIX and Windows primitives and
    releases ownership when the process exits, including abnormal termination.
    """
    try:
        lock_path = Path(path)
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        # ``poll_interval`` is supplied to ``acquire`` for compatibility with the
        # supported filelock range (3.15+); it is not a constructor option.
        lock = FileLock(str(lock_path), timeout=_timeout(timeout))
        lock.acquire(poll_interval=POLL_INTERVAL)
    except (Timeout, OSError):
        yield False
        return
    try:
        yield True
    finally:
        lock.release()


@asynccontextmanager
async def async_process_lock(
    path: PathLike, timeout: Optional[float] = 5.0,
) -> AsyncIterator[bool]:
    """Async counterpart for async integrations; waiting never blocks the event loop."""
    try:
        lock_path = Path(path)
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock = AsyncFileLock(str(lock_path), timeout=_timeout(timeout))
        await lock.acquire(poll_interval=POLL_INTERVAL)
    except (Timeout, OSError):
        yield False
        return
    try:
        yield True
    finally:
        await lock.release()
