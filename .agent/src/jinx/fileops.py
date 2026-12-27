# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Small cross-platform file operations shared by JINX persistence layers."""

from __future__ import annotations

import os
import secrets
import stat
import time
from pathlib import Path
from typing import Optional, Union

from . import errors, prompts

PathLike = Union[str, os.PathLike[str]]


def read_bytes(path: PathLike, limit: Optional[int] = None) -> bytes:
    """Read a file, optionally enforcing a hard byte limit while reading.

    The size check is performed on the opened stream rather than relying only
    on ``stat()``: a writer can replace or grow a file between those operations.
    A bounded read consumes at most ``limit + 1`` bytes, so damaged IPC files
    cannot force an unbounded allocation.
    """
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError(errors.ERROR_MESSAGES['fileops.limit_must_be_a_non_negative_integer_or_none'])
    target = Path(path)
    for attempt in range(25):
        descriptor: Optional[int] = None
        try:
            flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_CLOEXEC", 0)
            # On POSIX, refuse symlink substitution and avoid blocking forever if
            # a regular file is swapped for a FIFO between validation and open.
            flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
            descriptor = os.open(target, flags)
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise ValueError(errors.ERROR_MESSAGES['fileops.path_is_not_a_regular_file'].format(path=target))
            with os.fdopen(descriptor, "rb") as stream:
                descriptor = None
                data = stream.read() if limit is None else stream.read(limit + 1)
            if limit is not None and len(data) > limit:
                raise ValueError(errors.ERROR_MESSAGES['fileops.path_exceeds_the_limit_byte_read_limit'].format(path=target, limit=limit))
            return data
        except PermissionError:
            if os.name != "nt" or attempt >= 24:
                raise
            time.sleep(0.01 * (attempt + 1))
        finally:
            if descriptor is not None:
                os.close(descriptor)
    raise AssertionError(errors.ERROR_MESSAGES['fileops.unreachable'])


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




def durable_atomic_write_bytes(path: PathLike, data: bytes, *, keep_backup: bool = False) -> None:
    """Atomically persist bytes, fsync the file and directory, and optionally keep a last-good copy.

    Existing regular files retain their permission bits across the inode swap.
    ``keep_backup`` writes the previous regular file to ``<name>.bak`` before
    replacing it. If staging or backup persistence fails, the original remains
    untouched and the exception is propagated to the caller.
    """
    target = Path(path)
    if not isinstance(data, bytes):
        raise TypeError(errors.ERROR_MESSAGES['fileops.validation.durable_atomic_write_bytes_requires_bytes'])
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        raise ValueError(errors.ERROR_MESSAGES['fileops.validation.refusing_to_atomically_replace_a_symbolic_link_value'].format(target=target))

    # Atomic replacement swaps the inode. Preserve an existing regular file's
    # permission bits (especially executable bits) on the staging inode.
    existing_mode: Optional[int] = None
    try:
        existing_stat = target.lstat()
    except FileNotFoundError:
        pass
    else:
        if stat.S_ISREG(existing_stat.st_mode):
            existing_mode = stat.S_IMODE(existing_stat.st_mode)

    temp = staging_path(target)
    backup = target.with_name(target.name + ".bak")
    backup_temp = staging_path(backup) if keep_backup else None
    try:
        with open(temp, "xb") as stream:
            stream.write(data)
            stream.flush()
            if existing_mode is not None:
                os.chmod(temp, existing_mode)
            os.fsync(stream.fileno())

        if keep_backup and target.exists():
            if target.is_symlink() or not target.is_file():
                raise ValueError(errors.ERROR_MESSAGES['fileops.validation.refusing_to_back_up_a_non_regular_state_file_value'].format(target=target))
            with open(target, "rb") as source, open(backup_temp, "xb") as destination:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    destination.write(chunk)
                destination.flush()
                os.fsync(destination.fileno())
            replace_file(backup_temp, backup)
            backup_temp = None
            fsync_directory(target.parent)

        replace_file(temp, target)
        temp = None
        fsync_directory(target.parent)
    finally:
        for candidate in (temp, backup_temp):
            if candidate is not None:
                try:
                    candidate.unlink(missing_ok=True)
                except OSError:
                    pass


def fsync_directory(path: PathLike) -> Optional[OSError]:
    """Sync a directory entry where supported, returning rather than raising OS errors.

    File contents are fsync'd before this helper is called. Some platforms and
    filesystems cannot fsync directory handles, so callers choose whether that
    durability limitation is silent or should be recorded in their own receipt.
    """
    if os.name == "nt":
        return None
    descriptor: Optional[int] = None
    failure: Optional[OSError] = None
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        os.fsync(descriptor)
    except OSError as exc:
        failure = exc
    finally:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError as exc:
                if failure is None:
                    failure = exc
    return failure


def read_text(path: PathLike, encoding: str = "utf-8", errors: str = "strict") -> str:
    """Read a shared text file, retrying the brief lock an atomic replace creates.

    ``read_bytes`` owns the cross-platform retry policy, so this wrapper keeps
    decoding in one place and does not multiply the retry window.
    """
    return read_bytes(path).decode(encoding, errors=errors)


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
