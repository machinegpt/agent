# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Low-level filesystem primitives for the daemonless mail transport.

This layer owns atomic publication, cross-process file locks and bounded reads.
It has no knowledge of message routing or Git round semantics.
"""

from __future__ import annotations

import errno
import os
import secrets
import shutil
import stat
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from . import errors, prompts
from .config import DEFAULT_FILE_LOCK_TIMEOUT_S, MAX_YAML_BYTES
from .fileops import fsync_directory, read_bytes, replace_file
from .locking import process_lock
from .mail_protocol import InvalidMail
from .pathutil import is_link_or_reparse_point

def _is_regular_file(path: Path) -> bool:
    """Return true only for a real regular file (never a symlink, FIFO or device)."""
    try:
        return stat.S_ISREG(path.lstat().st_mode) and not is_link_or_reparse_point(path)
    except OSError:
        return False


def _read_mail_bytes(path: Path) -> bytes:
    """Read one protocol YAML file within the configured mail byte budget."""
    try:
        return read_bytes(path, MAX_YAML_BYTES)
    except ValueError as exc:
        raise InvalidMail(prompts.MAIL_YAML_TOO_LARGE.format(size=MAX_YAML_BYTES + 1,
                                                            limit=MAX_YAML_BYTES)) from exc


def _unlink(p: Path) -> None:
    for attempt in range(25):
        try:
            p.unlink(missing_ok=True)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            if os.name != "nt" or attempt >= 24:
                raise
            try:
                p.chmod(p.stat().st_mode | 0o200)
            except OSError:
                pass
            time.sleep(0.02 * (attempt + 1))


def _tmp_name() -> str:
    return f".{os.getpid()}.{secrets.token_hex(4)}.tmp"


_BINARY = getattr(os, "O_BINARY", 0)       # Windows only: without it os.open() makes a text file and os.write() adds a CR to every LF


def _write_new(path: Path, data: bytes, fsync: bool = False) -> None:
    """Create path exclusively and write all of data, byte for byte. The caller decides when it becomes visible."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _BINARY, 0o644)
    try:
        view = memoryview(data)
        while view:
            try:
                written = os.write(fd, view)
            except InterruptedError:
                continue
            if written <= 0:
                raise OSError(errno.EIO, "short write while publishing mail", str(path))
            view = view[written:]
        if fsync:
            os.fsync(fd)
    finally:
        os.close(fd)


# A fixed set of locks avoids a table that grows with every file written by a long-lived process. A fixed set, picked by the path's hash, serialises writers of the same path just as
# well, two different paths that share a lock only wait for each other for the length of one small write.
_ATOMIC_WRITE_LOCKS = tuple(threading.Lock() for _ in range(64))
_CARD_WRITE_LOCKS = tuple(threading.Lock() for _ in range(64))


def atomic_write(path: Path, text: "str | bytes", fsync: bool = False) -> None:
    """Replace path with text. Readers see the whole old file or the whole new one."""
    if not isinstance(text, (str, bytes)):
        raise TypeError(errors.ERROR_MESSAGES['mail.atomic_write_content_must_be_str_or_bytes'])
    lock = _ATOMIC_WRITE_LOCKS[hash(str(path)) % len(_ATOMIC_WRITE_LOCKS)]
    with lock:
        for attempt in range(25):
            tmp = path.with_name(_tmp_name())
            try:
                _write_new(tmp, text if isinstance(text, bytes) else text.encode("utf-8"), fsync)
            except FileExistsError:
                # A random temporary-name collision did not create ``tmp``,
                # leave the existing file alone and choose another name.
                if attempt >= 24:
                    raise
                continue
            except PermissionError:
                _unlink(tmp)
                if os.name != "nt" or attempt >= 24:
                    raise
                time.sleep(0.01 * (attempt + 1))
                continue
            try:
                replace_file(tmp, path)
                if fsync:
                    fsync_directory(path.parent)
                return
            except BaseException:
                _unlink(tmp)
                raise


@contextmanager
def _exclusive_file_lock(path: Path, timeout: float = DEFAULT_FILE_LOCK_TIMEOUT_S):
    """A bounded cross-process lock for read/modify/write files such as session cards.

    ``atomic_write`` prevents torn files, but its threading lock is process-local: two
    sessions can still read the same old card and atomically replace one another's
    unrelated fields. The lock file is deliberately persistent so a waiter never locks
    an inode that another process has unlinked and replaced. A busy lock times out rather
    than hanging a session forever. A lock that cannot be provided fails closed, because
    proceeding unlocked would silently lose another session's card fields.
    """
    with process_lock(path, timeout) as held:
        if not held:
            raise TimeoutError(prompts.MAIL_SESSION_CARD_LOCK_TIMEOUT.format(path=path))
        yield


def _annotate(path: Path, note: str) -> None:
    """Put the reason a file was set aside on its first line, as a YAML comment.

    One file keeps both the content and the reason, and a comment changes nothing about how the
    content reads (or fails to read): the file can still be opened and fixed as it is.
    """
    try:
        atomic_write(path, ("# " + " ".join(note.split())[:300] + "\n").encode("utf-8")
                     + _read_mail_bytes(path))
    except (OSError, InvalidMail):
        pass


_NO_HARDLINKS = (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS, errno.EXDEV)


def link_new(src: Path, dst: Path, *, exclusive: bool = True) -> bool:
    """Give src a second name, dst, but only if dst does not exist yet.

    Returns False when dst already existed. Hard links are used so one write can be
    delivered to many inboxes. A file system without them gets a copy instead, and then
    the two guarantees can no longer both be kept with what every platform offers:

    * ``exclusive=True`` (the default. A coordination-claim generation, where two claimers must never
      both get the same name) creates dst with O_EXCL and writes into it, so a reader can
      see it half written for the length of one small write. A reader of such a file already
      treats an unreadable one as a claim nobody holds. ``os.rename`` would not do:
      on POSIX it replaces an existing file, and on Windows it raises.
    * ``exclusive=False`` (a message, whose name is unique anyway) copies under a temporary
      name and renames, which keeps the "never half visible" rule.
    """
    try:
        os.link(src, dst)
        return True
    except FileExistsError:
        return False
    except OSError as e:
        if e.errno not in _NO_HARDLINKS:
            raise
    if exclusive:
        try:
            fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _BINARY, 0o644)
        except FileExistsError:
            return False
        try:
            with os.fdopen(fd, "wb") as out, open(src, "rb") as data:
                shutil.copyfileobj(data, out)
        except BaseException:
            _unlink(dst)                  # never leave a half written file under the final name
            raise
        return True
    tmp = dst.with_name(_tmp_name())
    shutil.copyfile(src, tmp)
    try:
        replace_file(tmp, dst)
        return True
    finally:
        _unlink(tmp)
