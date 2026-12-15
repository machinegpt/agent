# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX End User License Agreement (EULA): the LICENSE.md file
# at the root of the JINX repository (https://github.com/machinegpt/agent), and in the `.agent` folder of
# a project where JINX is installed. It is free for personal, educational and non-commercial use,
# including non-commercial research; commercial use needs a commercial license (section 2 of the EULA).
# ================================================================================
"""mail - a daemonless local post office for AI agents, built from files only.

Several JINX sessions can run in one project at the same time. This module is what
keeps them from overwriting or ignoring each other: they exchange short messages,
announce who is working on what, and coordinate short-lived task operations.

Everything stored on disk is one of two formats:

    *.yaml    messages, presence cards, coordination claims, the record of a round
    *.mbox    the code of one round, as a mail message `git am` can apply (see "round files" below)

There is no database and no server process. The file system is the broker, and
four rules make it safe for any number of agents on one machine:

  1. ONE WRITER PER FILE. Shared state is a *set* of files, never one file that
     several writers edit in place. Session cards are the exception: their
     read/modify/write is protected by a cross-process OS lock.
  2. PUBLISH BY LINK. A file is written completely under a hidden temporary name
     and only then given its final name in a single atomic step, so a reader can
     never see half a message.
  3. CONSUME BY RENAME. The reader moves new/X to cur/X. If two readers race,
     exactly one rename succeeds.
  4. UNIQUE NAMES. time + sender + sequence, so senders never need a lock and
     can never overwrite each other.

Layout under the office root (JINX uses .agent/ipc/):

    sessions/<sid>/card.yaml          presence: task, room, round, what it is doing, recently changed
                                      files, heartbeat, Vedic focus summary, editor fingerprint
    sessions/<sid>/.card.lock         serialises read/modify/write updates to the presence card
    sessions/<sid>/mail.yaml          what the session has been shown, and the drafts it has under way
    sessions/<sid>/round.yaml         the round in progress: first-observed file snapshots for patch attribution
    sessions/<sid>/inbox/{new,cur,bad}/   mail for <sid>: many writers, one reader
    sessions/<sid>/outbox/            drafts the agent writes; the runner delivers
    sessions/<sid>/rounds/NNNN.mbox   the change of one round, as one mail message (`git am` applies it)
    sessions/<sid>/rounds/NNNN.yaml   its record: tree ids, checksum, files, flags, what the model said
    claims/<key>/<generation>.yaml    short-lived coordination claims

Dependencies: the standard library, pyyaml, pydantic and filelock (JINX already needs them).
"""
from __future__ import annotations

import email.utils
import errno
import hashlib
import logging
import math
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple

import yaml
from . import prompts
from .config import (
    PROTOCOL, MAX_YAML_BYTES, MAX_SUMMARY, MAX_UNREAD, TMP_MAX_AGE_S,
    DEFAULT_LEASE_S, DEFAULT_TTL_S, SEQ_BLOCK, MAX_SHOWN, DEDUP_WINDOW_S,
    BOARD_REFRESH_ROUNDS, MAX_BOARD, DOING_CHARS,
    MAX_RECORDED_TOUCHES, MAIL_SEEN_CAP, MAIL_FORCE_PURE_YAML,
    DEFAULT_FILE_LOCK_TIMEOUT_S, MAIL_NAMES_PREVIEW_LIMIT, MAIL_BLOB_MAX_BYTES,
    MAIL_SWEEP_CURRENT_AGE_S, MAIL_SWEEP_ARCHIVE_AGE_S,
    MAIL_DIGEST_LIMIT, MAIL_DIGEST_INLINE_CHARS,
)
from .yamlutil import load_yaml_document, reject_duplicate_mapping_keys
from .locking import process_lock
from .fileops import replace_file
from .pathutil import is_link_or_reparse_point
from .timeutil import utc_timestamp_iso
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

logger = logging.getLogger("jinx.mail")

# Mail defaults are code-owned in config.py.
# Model-facing mail wording is owned by the built-in prompt catalog in prompts.py.

KINDS = ("tell", "ask", "reply", "patch", "conflict", "ack", "nack")


# --------------------------------------------------------------------------- errors
class MailError(Exception):
    """Base class for everything this module raises on purpose."""


class UnknownSession(MailError):
    pass


class InvalidMail(MailError):
    """The YAML or its schema is wrong. The message is written for the agent that must fix it."""


def _safe_int(value: Any, default: int = 0) -> int:
    """Parse optional on-disk integer metadata without leaking conversion errors."""
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _finite_float(value: Any, default: float = 0.0) -> float:
    """Parse an on-disk numeric field without allowing NaN/Infinity into lifecycle decisions."""
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


# --------------------------------------------------------------------------- small helpers
_SID_RE = re.compile(r"^[a-z][a-z0-9]{2,31}$")
_MSGID_RE = re.compile(r"^[a-z][a-z0-9]{2,31}-[0-9]{1,9}$")
_CLAIM_FILE_RE = re.compile(r"^[0-9]{8}\.yaml$")
_TMP_FILE_RE = re.compile(r"^\..*\.tmp$")
SESSION_STEP_LOCK_NAME = ".step.lock"  # legacy path retained for session layout validation


def session_step_lock_path(sessions_dir: Path, sid: str) -> Path:
    """A stable per-session lock outside the directory that archival renames.

    Keeping the lock beside the session directories is required on Windows: an
    open lock file inside a directory prevents that directory from being renamed.
    """
    if not isinstance(sid, str) or not _SID_RE.fullmatch(sid):
        raise ValueError("invalid session id")
    return Path(sessions_dir) / f".{sid}.step.lock"


def utc_iso(t: Optional[float] = None) -> str:
    return utc_timestamp_iso(time.time() if t is None else t, timespec="seconds")


def parse_iso(s: str) -> float:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _signature_parts(*, to: Iterable[Any], kind: Any, summary: Any, needs: Any = "none",
                     re: Any = None, thread: Any = None, body: Any = None,
                     refs: Optional[Iterable[Any]] = None) -> str:
    try:
        body_text = dump_yaml(body)
    except Exception:
        body_text = str(body)
    # Attachments are part of a message's meaning. Omitting refs made two patch
    # mails with the same summary/body but different files or checksums collide,
    # causing the newer patch to be suppressed by sender- and receiver-side
    # deduplication. Ref instances are normalized to plain data so the draft and
    # its serialized envelope produce the same signature.
    normalized_refs = [
        ref.model_dump(exclude_none=True, exclude_defaults=True)
        if isinstance(ref, BaseModel) else ref
        for ref in (refs or [])
    ]
    try:
        refs_text = dump_yaml(normalized_refs)
    except Exception:
        refs_text = repr(normalized_refs)
    parts = [
        "|".join(sorted(str(x) for x in to)),
        str(kind),
        " ".join(str(summary).split()),
        str(needs),
        str(re or ""),
        str(thread or ""),
        body_text,
        refs_text,
    ]
    return "\x1e".join(parts)


def _content_signature(draft: "Draft") -> str:
    """Fingerprint the *meaning* of a draft, not its filename, id or send time.

    Two agents that independently write the same message must not flood the
    recipients' contexts with two copies. The volatile fields (``id``, ``sent``,
    ``ttl``) are deliberately left out; recipients, message content and attachment
    references are included so a new patch cannot be mistaken for an old one.
    """
    raw = _signature_parts(to=draft.to, kind=draft.kind, summary=draft.summary, needs=draft.needs,
                           re=draft.re, thread=draft.thread, body=draft.body, refs=draft.refs)
    return sha256_hex(raw.encode("utf-8", "replace"))


def _envelope_signature(env: "Envelope") -> str:
    """The delivery-time twin of :func:`_content_signature`, plus the sender.

    The sender is part of what a received message means. Two agents can honestly send the same
    words to a third one (both answer "tests pass", both report the same STATUS); those are two
    pieces of news, not one delivered twice. Dedup exists for a copy of one message that slipped
    through the sender-side check, and that copy always has the same ``frm``. Leaving the sender
    out made :meth:`Session.receive` quarantine the second agent's message as a duplicate, so the
    recipient never saw what that agent said.
    """
    raw = _signature_parts(to=env.to, kind=env.kind, summary=env.summary, needs=env.needs,
                           re=env.re, thread=env.thread, body=env.body, refs=env.refs)
    raw = str(env.frm) + "\x1e" + raw
    return sha256_hex(raw.encode("utf-8", "replace"))

def _message_payload_signature(message: Any, recipients: Optional[Iterable[str]] = None) -> str:
    """Fingerprint a draft or stored envelope for same-id retry comparisons.

    ``recipients`` overrides the stored recipient list when comparing an older
    envelope whose broadcast audience was resolved at send time. A sender-side
    id record always fingerprints the original draft selectors and TTL.
    """
    raw = _signature_parts(
        to=message.to if recipients is None else recipients,
        kind=message.kind, summary=message.summary, needs=message.needs,
        re=message.re, thread=message.thread, body=message.body, refs=message.refs,
    )
    raw += "\x1e" + str(message.ttl)
    return sha256_hex(raw.encode("utf-8", "replace"))


def check_relpath(p: Any) -> str:
    """Normalise a project-relative path and refuse anything that could leave the project."""
    if not isinstance(p, str) or not p.strip():
        raise ValueError(prompts.MAIL_PATH_EMPTY)
    s = p.replace("\\", "/").strip()
    if s.startswith("/") or re.match(r"^[A-Za-z]:", s):
        raise ValueError(prompts.MAIL_PATH_ABSOLUTE.format(path=p))
    parts: List[str] = []
    for part in s.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            raise ValueError(prompts.MAIL_PATH_PARENT.format(path=p))
        if "\x00" in part:
            raise ValueError(prompts.MAIL_PATH_NUL)
        parts.append(part)
    if not parts:
        raise ValueError(prompts.MAIL_PATH_EMPTY)
    return "/".join(parts)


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
            view = view[os.write(fd, view):]
        if fsync:
            os.fsync(fd)
    finally:
        os.close(fd)


# A fixed set of locks avoids a table that grows with every file written by a long-lived process. A fixed set, picked by the path's hash, serialises writers of the same path just as
# well; two different paths that share a lock only wait for each other for the length of one small write.
_ATOMIC_WRITE_LOCKS = tuple(threading.Lock() for _ in range(64))
_CARD_WRITE_LOCKS = tuple(threading.Lock() for _ in range(64))


def atomic_write(path: Path, text: "str | bytes", fsync: bool = False) -> None:
    """Replace path with text. Readers see the whole old file or the whole new one."""
    lock = _ATOMIC_WRITE_LOCKS[hash(str(path)) % len(_ATOMIC_WRITE_LOCKS)]
    with lock:
        for attempt in range(25):
            tmp = path.with_name(_tmp_name())
            try:
                _write_new(tmp, text if isinstance(text, bytes) else text.encode("utf-8"), fsync)
            except PermissionError:
                _unlink(tmp)
                if os.name != "nt" or attempt >= 24:
                    raise
                time.sleep(0.01 * (attempt + 1))
                continue
            try:
                replace_file(tmp, path)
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
    than hanging a session forever; a lock that cannot be provided fails closed, because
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
        atomic_write(path, ("# " + " ".join(note.split())[:300] + "\n").encode("utf-8") + path.read_bytes())
    except OSError:
        pass


_NO_HARDLINKS = (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS, errno.EXDEV)


def link_new(src: Path, dst: Path, *, exclusive: bool = True) -> bool:
    """Give src a second name, dst, but only if dst does not exist yet.

    Returns False when dst already existed. Hard links are used so one write can be
    delivered to many inboxes. A file system without them gets a copy instead, and then
    the two guarantees can no longer both be kept with what every platform offers:

    * ``exclusive=True`` (the default; a coordination-claim generation, where two claimers must never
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


# --------------------------------------------------------------------------- YAML in and out
# libyaml (the C parser) is about ten times faster than the pure-Python one, and it ships in the
# standard PyYAML wheels. Without it everything still works, just slower.
_LIBYAML = bool(getattr(yaml, "__with_libyaml__", False)) and not MAIL_FORCE_PURE_YAML
_BaseLoader = yaml.CSafeLoader if _LIBYAML else yaml.SafeLoader
_BaseDumper = yaml.CSafeDumper if _LIBYAML else yaml.SafeDumper


class _StrictLoader(_BaseLoader):
    """SafeLoader that also refuses duplicate keys, which silently drop data.

    (Aliases are refused separately, in load_yaml, before this loader runs.)
    """

    def construct_mapping(self, node, deep=False):
        reject_duplicate_mapping_keys(self, node)
        return super().construct_mapping(node, deep=deep)


class _Dumper(_BaseDumper):
    def ignore_aliases(self, data):  # never emit &anchors / *aliases
        return True


def _repr_str(dumper, data: str):
    return dumper.represent_scalar("tag:yaml.org,2002:str", data, style="|" if "\n" in data else None)


def _repr_list(dumper, data: list):
    """Always emit block sequences; compact flow lists violate the project YAML contract."""
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=False)


_Dumper.add_representer(str, _repr_str)
_Dumper.add_representer(list, _repr_list)


def _reject_aliases(text: str) -> None:
    """An alias ("*x") lets a few kilobytes expand into an enormous structure the moment
    something walks it. Plain mail never needs one, so it is refused with a clear error."""
    if "*" not in text:                       # no asterisk, no alias: the common case costs nothing
        return
    for ev in yaml.parse(text, Loader=_BaseLoader):
        if isinstance(ev, yaml.AliasEvent):
            raise InvalidMail(prompts.MAIL_ALIAS_REFUSED)


def _one_line(e: Exception) -> str:
    return " ".join(str(e).split())[:300]


def load_yaml(text: "str | bytes", limit: int = MAX_YAML_BYTES) -> Any:
    raw = text if isinstance(text, bytes) else text.encode("utf-8")
    if len(raw) > limit:
        raise InvalidMail(prompts.MAIL_YAML_TOO_LARGE.format(size=len(raw), limit=limit))
    try:
        doc = raw.decode("utf-8")
        _reject_aliases(doc)
        return load_yaml_document(doc, Loader=_StrictLoader, allow_flow=True)
    except UnicodeDecodeError:
        raise InvalidMail(prompts.MAIL_INVALID_UTF8) from None
    except ValueError as e:        # a date or timestamp that cannot exist (2026-02-30): the constructor's own ValueError
        raise InvalidMail(prompts.MAIL_INVALID_YAML.format(error=_one_line(e))) from None
    except yaml.YAMLError as e:
        raise InvalidMail(prompts.MAIL_INVALID_YAML.format(error=_one_line(e))) from None
    except RecursionError:
        raise InvalidMail(prompts.MAIL_YAML_TOO_DEEP) from None


def dump_yaml(obj: Any) -> str:
    return yaml.dump(obj, Dumper=_Dumper, sort_keys=False, allow_unicode=True,
                     default_flow_style=False, width=100)


def _problems(e: ValidationError) -> str:
    out = []
    for err in e.errors():
        loc = ".".join(str(x) for x in err["loc"]) or "(message)"
        out.append(f"{loc}: {err['msg']}")
    return "; ".join(out)


# --------------------------------------------------------------------------- schema
class Ref(BaseModel):
    """An attachment: a round's .mbox (or any other patch or file) inside the office, with its checksum."""
    model_config = ConfigDict(extra="forbid")
    patch: Optional[str] = None
    file: Optional[str] = None
    sha256: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    size: Optional[int] = Field(default=None, ge=0)
    round: Optional[int] = Field(default=None, ge=0)
    touches: List[str] = Field(default_factory=list, max_length=200)

    @model_validator(mode="after")
    def _one_target(self) -> "Ref":
        if bool(self.patch) == bool(self.file):
            raise ValueError(prompts.MAIL_REF_TARGET_REQUIRED)
        if self.patch:
            self.patch = check_relpath(self.patch)
        if self.file:
            self.file = check_relpath(self.file)
        self.touches = [check_relpath(t) for t in self.touches]
        return self


class Draft(BaseModel):
    """What an agent writes into its outbox. Sender, id and time are stamped by the runner,
    so an agent cannot send as somebody else and never has to invent an id."""
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    to: List[str] = Field(min_length=1)
    kind: Literal["tell", "ask", "reply", "patch", "conflict", "ack", "nack"]
    summary: str = Field(min_length=1, max_length=MAX_SUMMARY)
    needs: Literal["none", "ack", "reply"] = "none"
    re: Optional[str] = None
    thread: Optional[str] = None
    ttl: int = Field(default=DEFAULT_TTL_S, ge=10, le=7 * 86400)
    body: Any = None
    refs: List[Ref] = Field(default_factory=list, max_length=20)

    @field_validator("to", mode="before")
    @classmethod
    def _to_list(cls, v: Any) -> Any:
        if isinstance(v, (str, int)):
            v = [v]
        if not isinstance(v, list):
            raise ValueError(prompts.MAIL_RECIPIENT_LIST_REQUIRED)
        return [str(x).strip() for x in v]

    @field_validator("to")
    @classmethod
    def _to_valid(cls, v: List[str]) -> List[str]:
        for x in v:
            if x not in ("*", "room") and not _SID_RE.match(x):
                raise ValueError(prompts.MAIL_RECIPIENT_INVALID.format(recipient=x))
        return list(dict.fromkeys(v))

    @field_validator("summary", mode="before")
    @classmethod
    def _one_line_summary(cls, v: Any) -> Any:
        if v is not None and not isinstance(v, str):
            raise ValueError("summary must be a string")
        return " ".join(v.split()) if v is not None else v

    @field_validator("re", "thread")
    @classmethod
    def _msg_id(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not _MSGID_RE.match(v):
            raise ValueError(prompts.MAIL_MESSAGE_ID_INVALID.format(message_id=v))
        return v


class Envelope(BaseModel):
    """The stored form. Reading is lenient (unknown keys ignored) so a newer sender cannot
    make an older reader quarantine its mail; writing is strict (see Draft)."""
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    jinx: int = PROTOCOL
    id: str
    frm: str = Field(alias="from")
    to: List[str] = Field(min_length=1)
    kind: Literal["tell", "ask", "reply", "patch", "conflict", "ack", "nack"]
    needs: Literal["none", "ack", "reply"] = "none"
    re: Optional[str] = None
    thread: Optional[str] = None
    sent: str
    ttl: int = Field(default=DEFAULT_TTL_S, ge=10, le=7 * 86400)
    summary: str = Field(min_length=1, max_length=MAX_SUMMARY)
    body: Any = None
    refs: List[Ref] = Field(default_factory=list)

    @field_validator("sent", mode="before")
    @classmethod
    def _sent_str(cls, v: Any) -> Any:  # an unquoted timestamp is loaded by YAML as a datetime
        return utc_iso(v.timestamp()) if isinstance(v, datetime) else v

    @field_validator("id")
    @classmethod
    def _id_ok(cls, v: str) -> str:
        if not _MSGID_RE.fullmatch(v):
            raise ValueError(prompts.MAIL_BAD_MESSAGE_ID.format(message_id=v))
        return v

    @field_validator("frm")
    @classmethod
    def _sender_ok(cls, v: str) -> str:
        if not _SID_RE.fullmatch(v):
            raise ValueError(prompts.MAIL_BAD_SESSION_ID.format(session_id=v))
        return v

    @field_validator("to")
    @classmethod
    def _recipients_ok(cls, v: List[str]) -> List[str]:
        if any(not isinstance(item, str) or not _SID_RE.fullmatch(item) for item in v):
            raise ValueError(prompts.MAIL_RECIPIENT_LIST_REQUIRED)
        if len(set(v)) != len(v):
            raise ValueError("stored message recipients must be unique")
        return v

    @field_validator("summary")
    @classmethod
    def _summary_ok(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("summary must not be empty")
        return v

    @field_validator("sent")
    @classmethod
    def _sent_valid(cls, v: str) -> str:
        try:
            parse_iso(v)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("sent must be a UTC timestamp in YYYY-MM-DDTHH:MM:SSZ format") from None
        return v

    @model_validator(mode="after")
    def _sender_stamp_matches(self) -> "Envelope":
        if not self.id.startswith(self.frm + "-"):
            raise ValueError("message id must be stamped with the sender session id")
        return self

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"jinx": self.jinx, "id": self.id, "from": self.frm, "to": list(self.to), "kind": self.kind}
        if self.needs != "none":
            d["needs"] = self.needs
        if self.re:
            d["re"] = self.re
        if self.thread:
            d["thread"] = self.thread
        d["sent"] = self.sent
        if self.ttl != DEFAULT_TTL_S:
            d["ttl"] = self.ttl
        d["summary"] = self.summary
        if self.body not in (None, "", {}, []):
            d["body"] = self.body
        if self.refs:
            d["refs"] = [r.model_dump(exclude_none=True, exclude_defaults=False) for r in self.refs]
            for r in d["refs"]:
                if not r.get("touches"):
                    r.pop("touches", None)
        return d

    def to_yaml(self) -> str:
        return dump_yaml(self.to_dict())

    @property
    def expires_at(self) -> float:
        return parse_iso(self.sent) + self.ttl


def parse_envelope(text: "str | bytes") -> Envelope:
    data = load_yaml(text)
    if not isinstance(data, dict):
        raise InvalidMail(prompts.MAIL_MAPPING_REQUIRED)
    try:
        return Envelope.model_validate(data)
    except ValidationError as e:
        raise InvalidMail(_problems(e)) from None


def parse_draft(text: "str | bytes") -> Draft:
    data = load_yaml(text)
    if not isinstance(data, dict):
        raise InvalidMail(prompts.MAIL_MAPPING_REQUIRED)
    try:
        return Draft.model_validate(data)
    except ValidationError as e:
        raise InvalidMail(_problems(e)) from None


@dataclass
class Message:
    name: str            # file name inside inbox/new
    env: Envelope

    @property
    def id(self) -> str:
        return self.env.id


@dataclass
class Receipt:
    id: str
    delivered: List[str] = field(default_factory=list)
    full: List[str] = field(default_factory=list)    # only when an operator explicitly configures an inbox cap
    stale: List[str] = field(default_factory=list)   # delivered, but that session's heartbeat has expired


# The kinds that answer the ask they name in ``re``: a reply is a full answer, an ack or a nack a short
# one. A ``tell`` answers only when its summary starts with ``RESOLVED:``. The digest and ``--wait`` share this
# rule; three separate rules once showed an answered ask as still pending.
CLOSING_KINDS = frozenset({"reply", "ack", "nack"})


def closes_ask(env: Any) -> bool:
    """Whether a message answers the ask it names in ``re`` (see :data:`CLOSING_KINDS`)."""
    if not str(getattr(env, "re", "") or ""):
        return False
    if str(getattr(env, "kind", "") or "") in CLOSING_KINDS:
        return True
    return str(getattr(env, "summary", "") or "").upper().startswith("RESOLVED:")


@dataclass
class ClaimResult:
    ok: bool
    path: str
    gen: Optional[int] = None
    holder: Optional[str] = None
    task: Optional[str] = None
    since: Optional[str] = None



@dataclass
class Digest:
    text: str
    auto_ack: List[str]            # shown once, asked nothing of the reader: moved to cur/ by commit_digest()
    shown: List[str]               # every message the digest displays
    unread: int
    peers: int
    intro: bool = False            # the one-time explanation of the protocol is in the text
    known: Optional[Dict[str, Any]] = None     # what the other sessions looked like when this was shown (see Session.digest)
    board_round: Optional[int] = None          # this session's round when the whole list of the others was shown


# --------------------------------------------------------------------------- the office
_COMMAND_OK = re.compile(r'[^"\x00-\x1f\x7f]+')      # it is printed inside resume="..." on a single line
_WORD_OK = re.compile(r"[A-Za-z0-9_.+/-]+")          # a word that a bash and a PowerShell line both take as it is


def _interpreter() -> str:
    """The word that starts this Python where JINX was started: ``python``, ``python3``, ``py`` or a path.

    ``python`` is not there everywhere (Debian, Ubuntu and macOS have ``python3`` only), and a command that names the
    wrong word fails with "command not found" for the editor that was told to run it. ``sys.orig_argv[0]`` is the word
    this process was started with, so it is one that worked from where JINX was started. A word that cannot go into a
    shell line as it is (the full path that ``py`` starts the interpreter by, with its backslashes) is not used: the
    first of ``python``, ``python3`` and ``py`` that is on PATH is.
    """
    argv = getattr(sys, "orig_argv", None) or []
    word = str(argv[0]) if argv else ""
    if word and _WORD_OK.fullmatch(word):
        return word
    for name in ("python", "python3", "py"):
        if shutil.which(name):
            return name
    return "python"


def jinx_command(agent: str = ".agent") -> str:
    """The command the model is told to run JINX with, in every line and digest it reads.

    An editor that has JINX as a command of its own (Claude Code: the ``/jinx`` skill that ``jinx install`` writes)
    starts ``jinx.py`` with ``--via /jinx``, which sets ``JINX_CMD=/jinx`` for the process: the editor is then given
    its own command to resume a session, to look at another one (``--peek``) or to collect the rounds (``--export``).
    A run that was started the long way (``python <agent>/jinx.py``, or ``python3`` where that is the one there is)
    names that, so that every command the model is shown is one that works from where it was started. A ``JINX_CMD``
    that cannot sit in such a line is ignored.
    """
    cmd = (os.environ.get("JINX_CMD") or "").strip()
    if cmd and _COMMAND_OK.fullmatch(cmd):
        return cmd
    return f"{_interpreter()} {agent}/jinx.py"


class Office:
    def __init__(self, root: "str | Path", fsync: bool = False, max_unread: Optional[int] = MAX_UNREAD,
                 label: Optional[str] = None, cmd: Optional[str] = None):
        """``root``: the folder of the post office (made if it is missing). ``fsync``: flush every write to disk.
        ``max_unread``: optional operator-configured inbox backpressure (unlimited by default). ``label``: how
        ``root`` is written in text the model reads. ``cmd``: the command that runs JINX, as the model should write it
        (by default ``jinx_command()``)."""
        self.root = Path(root)
        self.fsync = fsync
        self.max_unread = max_unread
        # How the office root is written in text the model reads (".agent/ipc" for JINX), so the
        # paths in a digest can be pasted straight into file_read / file_write.
        self.label = (label or "").strip("/")
        # The command that runs JINX, as the model should write it (to name --peek in the digest).
        self.cmd = cmd or jinx_command()
        self.sessions_dir = self.root / "sessions"
        self.claims_dir = self.root / "claims"
        if is_link_or_reparse_point(self.root):
            raise MailError("IPC office root must not be a symlink or reparse point")
        self.root.mkdir(parents=True, exist_ok=True)
        if is_link_or_reparse_point(self.root):
            raise MailError("IPC office root must be a real directory")
        self.sessions_dir.mkdir(exist_ok=True)
        self.claims_dir.mkdir(exist_ok=True)

    # -- sessions -----------------------------------------------------------------
    def _session_dir(self, sid: str) -> Optional[Path]:
        """Return a session with a safe on-disk layout, never one redirected by symlinks."""
        if not isinstance(sid, str) or not _SID_RE.fullmatch(sid):
            return None
        directory = self.sessions_dir / sid
        try:
            if (
                is_link_or_reparse_point(self.root)
                or is_link_or_reparse_point(self.sessions_dir)
                or not self.root.is_dir()
                or not self.sessions_dir.is_dir()
            ):
                return None
            if is_link_or_reparse_point(directory) or not directory.is_dir():
                return None
            directory.resolve(strict=True).relative_to(self.sessions_dir.resolve(strict=True))
            # The stable lock lives beside session directories and must not be
            # redirected independently of the session it protects.
            if is_link_or_reparse_point(session_step_lock_path(self.sessions_dir, sid)):
                return None
            # Session operations use these fixed children for reads, atomic writes,
            # locks and mail delivery. A symlink in any of them can redirect an
            # otherwise valid session outside the IPC tree.
            children = (
                "inbox", "inbox/new", "inbox/cur", "inbox/bad", "inbox/tmp",
                "outbox", "outbox/sent", "outbox/rejected", "outbox/duplicates", "outbox/.tmp",
                "rounds",
                "card.yaml", "mail.yaml", "round.yaml", "JINX.yaml",
                "jinx_request.yaml", "jinx_response.yaml", "jinx_run_state.yaml",
                ".card.lock", SESSION_STEP_LOCK_NAME,
            )
            if any(is_link_or_reparse_point(directory / child) for child in children):
                return None
        except (OSError, RuntimeError, ValueError):
            return None
        return directory

    def new_session(self, task: str = "", *, sid: Optional[str] = None, editor: str = "",
                    lease_s: int = DEFAULT_LEASE_S, room: Optional[str] = None,
                    who: Optional[Sequence[str]] = None, extra: Optional[Dict[str, Any]] = None) -> "Session":
        """Create a session. ``room`` joins it to the team of another session (default: a room of its own);
        ``who`` is the fingerprint of the editor that starts it (see identity.py). ``extra`` are more fields of
        its first card (the lineage of a run that was started inside another one, see scope.py): they are there
        from the first moment the session exists, never added later."""
        if (
            is_link_or_reparse_point(self.root)
            or is_link_or_reparse_point(self.sessions_dir)
            or not self.root.is_dir()
            or not self.sessions_dir.is_dir()
        ):
            raise MailError("IPC root and sessions directory must be real directories")
        while True:
            cand = sid or "s" + secrets.token_hex(12)  # 96 random bits; starts with a letter and remains YAML-safe
            if not _SID_RE.match(cand):
                raise ValueError(prompts.MAIL_BAD_SESSION_ID.format(session_id=cand))
            try:
                os.mkdir(self.sessions_dir / cand)      # atomic: exactly one creator wins
            except FileExistsError:
                if sid:
                    raise MailError(prompts.MAIL_SESSION_EXISTS.format(session_id=sid)) from None
                continue
            s = Session(self, cand)
            s._make_dirs()
            s.beat(task=" ".join(task.split())[:200], editor=editor, lease_s=lease_s, state="working",
                   round=0, holds={}, seq=0, pid=os.getpid(), started=utc_iso(), room=room or cand,
                   who=list(who or []), who_n=1 if who else 0, **(extra or {}))
            return s

    def session(self, sid: str) -> "Session":
        if self._session_dir(sid) is None:
            raise UnknownSession(prompts.MAIL_SESSION_UNKNOWN.format(session_id=sid))
        return Session(self, sid)

    def session_ids(self) -> List[str]:
        try:
            if (
                is_link_or_reparse_point(self.root)
                or is_link_or_reparse_point(self.sessions_dir)
                or not self.root.is_dir()
                or not self.sessions_dir.is_dir()
            ):
                return []
            return sorted(
                e.name for e in os.scandir(self.sessions_dir)
                if e.is_dir(follow_symlinks=False) and _SID_RE.fullmatch(e.name)
                and self._session_dir(e.name) is not None
            )
        except FileNotFoundError:
            return []

    def _read_card(self, sid: str) -> Dict[str, Any]:
        directory = self._session_dir(sid)
        if directory is None:
            return {}
        path = directory / "card.yaml"
        if not path.exists():
            return {}
        try:
            data = load_yaml(path.read_text("utf-8", errors="replace"))
        except (OSError, InvalidMail) as exc:
            raise InvalidMail(prompts.MAIL_SESSION_CARD_UPDATE_FAILED.format(session_id=sid, error=exc)) from exc
        if not isinstance(data, dict):
            raise InvalidMail(prompts.MAIL_SESSION_CARD_MAPPING.format(session_id=sid))
        return data

    def card(self, sid: str) -> Dict[str, Any]:
        try:
            return self._read_card(sid)
        except (OSError, InvalidMail):
            return {}

    def alive(self, sid: str, card: Optional[Dict[str, Any]] = None, now: Optional[float] = None) -> bool:
        c = card if card is not None else self.card(sid)
        if not c:
            # No card at all means no such session. A card that exists but could not be read (a
            # transient error) must not make a live session look dead and lose its claims.
            return (self.sessions_dir / sid / "card.yaml").exists()
        if c.get("state") == "done":
            return False
        now = time.time() if now is None else now
        heartbeat = _finite_float(c.get("hb", 0))
        lease = _finite_float(c.get("lease_s", DEFAULT_LEASE_S), float(DEFAULT_LEASE_S))
        return heartbeat + max(0.0, lease) >= _finite_float(now, time.time())

    def peers(self, exclude: Optional[str] = None) -> List[Dict[str, Any]]:
        out = []
        now = time.time()
        for sid in self.session_ids():
            if sid == exclude:
                continue
            c = self.card(sid)
            if self.alive(sid, c, now):
                out.append({"id": sid, **c})
        return out

    def teammates(self, sid: str, card: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """The other live sessions in the same room (a helper that joined a session shares its room)."""
        room = (card if card is not None else self.card(sid)).get("room") or sid
        return [p for p in self.peers(exclude=sid) if (p.get("room") or p["id"]) == room]

    def path(self, *parts: str) -> str:
        """A path inside the office as the model should write it (see ``label``)."""
        rel = "/".join(p.strip("/") for p in parts)
        return f"{self.label}/{rel}" if self.label else rel

    # -- housekeeping -------------------------------------------------------------
    def sweep(
        self,
        *,
        now: Optional[float] = None,
        tmp_age: float = TMP_MAX_AGE_S,
        cur_age: float = MAIL_SWEEP_CURRENT_AGE_S,
        archive_age: Optional[float] = MAIL_SWEEP_ARCHIVE_AGE_S,
    ) -> Dict[str, int]:
        """Remove what crashes and time leave behind. Safe to run from any process at any time."""
        now = time.time() if now is None else now
        stats = {"tmp": 0, "expired": 0, "old": 0, "archived": 0}

        def old(p: Path, age: float) -> bool:
            try:
                return now - p.stat().st_mtime > age
            except FileNotFoundError:
                return False

        def sweep_tmp(d: Path, only_dotted: bool) -> None:
            for p in _files(d):
                if (not only_dotted or _TMP_FILE_RE.match(p.name)) and old(p, tmp_age):
                    _unlink(p)
                    stats["tmp"] += 1

        sweep_tmp(self.root, True)
        try:
            claim_dirs = [Path(e.path) for e in os.scandir(self.claims_dir) if e.is_dir()]
        except FileNotFoundError:
            claim_dirs = []
        for d in claim_dirs:
            sweep_tmp(d, True)                    # a claimer killed between writing and linking
        for sid in self.session_ids():
            base = self.sessions_dir / sid
            for d in (base / "inbox" / "tmp", base / "outbox" / ".tmp"):
                sweep_tmp(d, False)               # staging areas hold nothing but temporary files
            for d in (base, base / "outbox", base / "outbox" / "rejected", base / "inbox" / "bad"):
                sweep_tmp(d, True)                # an atomic_write killed between write and replace
            for p in _files(base / "inbox" / "new"):
                if not p.name.endswith(".yaml"):
                    continue
                try:
                    ts = int(p.name.split("-", 1)[0]) / 1e9
                    if ts + parse_envelope(p.read_bytes()).ttl < now:
                        _unlink(p)
                        stats["expired"] += 1
                except (OSError, ValueError, InvalidMail):
                    continue
            for d in (base / "inbox" / "cur", base / "inbox" / "bad"):
                for p in _files(d):
                    if old(p, cur_age):
                        _unlink(p)
                        stats["old"] += 1
        if archive_age is not None:
            stats["archived"] = len(_archive_stale(self, archive_age, now))
        return stats


def _archive_stale(office: "Office", max_age_s: float, now: float) -> List[str]:
    """Move finished or long-silent sessions to archive/ so sessions/ does not grow forever.

    A session counts as silent from its last heartbeat, or from its directory's modification
    time while it has no readable card, so one that is being created right now is never touched.
    """
    out: List[str] = []
    archive = office.root / "archive"
    for sid in office.session_ids():
        base = office.sessions_dir / sid
        # A session step can be between its initial card read and heartbeat refresh
        # while another process starts and sweeps the office. Never move a session
        # directory while its runner owns the same lock used by scope.step_lock().
        # Re-read the card under that lock: the snapshot from session_ids() may be stale.
        try:
            lock_path = session_step_lock_path(office.sessions_dir, sid)
            if (
                is_link_or_reparse_point(office.root)
                or is_link_or_reparse_point(office.sessions_dir)
                or is_link_or_reparse_point(lock_path)
                or not office.sessions_dir.is_dir()
            ):
                continue
            with process_lock(lock_path, timeout=0.0, create_parent=False) as held:
                if not held or office._session_dir(sid) is None:
                    continue
                c = office.card(sid)
                try:
                    last = _finite_float(c.get("hb", 0) or 0) if c else base.stat().st_mtime
                except FileNotFoundError:
                    continue
                finished = c.get("state") == "done" or not office.alive(sid, c, now)
                if finished and now - last > max_age_s:
                    if is_link_or_reparse_point(office.root) or is_link_or_reparse_point(archive):
                        continue
                    archive.mkdir(exist_ok=True)
                    if is_link_or_reparse_point(archive):
                        continue
                    # The lock file is a sibling of ``base``, not a child, so an
                    # open FileLock handle does not prevent directory rename on Windows.
                    destination = archive / f"{sid}-{int(now)}"
                    if destination.exists() or is_link_or_reparse_point(destination):
                        continue
                    os.rename(base, destination)
                    out.append(sid)
        except OSError:
            continue
    return out


def _files(d: Path) -> List[Path]:
    try:
        return [Path(e.path) for e in os.scandir(d) if e.is_file(follow_symlinks=False)]
    except FileNotFoundError:
        return []


def _count_capped(d: Path, cap: Optional[int]) -> int:
    """Count an inbox, optionally stopping at an explicitly configured cap."""
    try:
        with os.scandir(d) as it:
            source = it if cap is None else islice(it, max(0, cap))
            return sum(1 for _ in source)
    except FileNotFoundError:
        return 0


# --------------------------------------------------------------------------- the board: who runs, doing what
def _short(text: Any, n: int) -> str:
    """One line of at most ``n`` characters; an ellipsis marks a cut."""
    s = " ".join(str(text or "").split())
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def _names(files: Iterable[str], cap: int = MAIL_NAMES_PREVIEW_LIMIT) -> str:
    """'a.py, b.py +2': the first ``cap`` names, then how many more there are."""
    fs = list(files)
    return ", ".join(fs[:cap]) + (f" +{len(fs) - cap}" if len(fs) > cap else "")


def touched_of(card: Dict[str, Any]) -> Dict[str, int]:
    """The files a session changed in its last rounds, oldest first: {path: round of the last change}."""
    raw = card.get("touched")
    if isinstance(raw, dict):
        out: Dict[str, int] = {}
        for k, v in raw.items():
            out[str(k)] = _safe_int(v)
        return out
    if isinstance(raw, list):
        return {str(k): 0 for k in raw}
    return {}


CLOSED_FROM_OUTSIDE = ("cancelled", "orphaned", "lost")   # how scope.py ends a session that did not end by itself


def closed_word(card: Dict[str, Any]) -> str:
    """What the board and ``--peek`` call a session that is done: ``finished``, as it always was, except for one that was
    closed from outside (scope.py), which says how: cancelled, orphaned or lost."""
    ended = str(card.get("ended") or "")
    return ended if ended in CLOSED_FROM_OUTSIDE else "finished"


def peer_line(p: Dict[str, Any], mine: Iterable[str] = (), reader: str = "", parent: str = "") -> str:
    """Describe a live session and call out recent changes to files the reader uses."""
    mine = set(mine)
    touched = touched_of(p)
    both = sorted(set(touched) & mine)
    head = prompts.MAIL_PEER_ROUND.format(round=_safe_int(p.get("round") or 0))
    if reader and p.get("parent") == reader:
        head += prompts.MAIL_PEER_CHILD
    elif parent and p.get("id") == parent:
        head += prompts.MAIL_PEER_PARENT
    if p.get("editor"):
        head += prompts.MAIL_PEER_EDITOR.format(editor=_short(p["editor"], 16))
    bits = [prompts.MAIL_PEER_DOING.format(
        head=head, doing=_short(p.get("doing") or p.get("task"), DOING_CHARS)
    ).rstrip()]
    last = max(touched.values(), default=None)
    fresh = [f for f, r in touched.items() if r == last and f not in both] if last is not None else []
    if fresh:
        bits.append(prompts.MAIL_PEER_CHANGED.format(files=_names(fresh)))
    if both:
        bits.append(prompts.MAIL_PEER_ON_FILES.format(files=_names(both)))
    vedic = p.get("vedic") if isinstance(p.get("vedic"), dict) else {}
    focus = vedic.get("focus") if isinstance(vedic.get("focus"), list) else []
    focus_bits = []
    for item in focus[:3]:
        if not isinstance(item, dict):
            continue
        label = _short(item.get("item"), 40)
        reason = _short(item.get("reason"), 48)
        if label and reason:
            focus_bits.append(f"{label} ({reason})")
    if focus_bits:
        bits.append("Vedic focus: " + ", ".join(focus_bits))
    return "; ".join(bits)


def _snapshot(peers: Sequence[Dict[str, Any]], mine: Set[str]) -> Dict[str, Dict[str, Any]]:
    """The latest touched-file revisions and Vedic focus of every live session."""
    out: Dict[str, Dict[str, Any]] = {}
    for p in peers:
        vedic = p.get("vedic") if isinstance(p.get("vedic"), dict) else {}
        raw_focus = vedic.get("focus") if isinstance(vedic.get("focus"), list) else []
        focus = [
            {"item": _short(item.get("item"), 40), "reason": _short(item.get("reason"), 48)}
            for item in raw_focus[:3] if isinstance(item, dict)
            and _short(item.get("item"), 40) and _short(item.get("reason"), 48)
        ]
        out[p["id"]] = {
            "t": {f: r for f, r in touched_of(p).items() if f in mine},
            "v": focus,
        }
    return out


def _news(prev: Dict[str, Any], now: Dict[str, Dict[str, Any]]) -> List[str]:
    """What changed, in the files the reader works with, since the board was last shown. Empty when nothing did."""
    out: List[str] = []
    for sid, cur in now.items():
        was = prev.get(sid)
        if not isinstance(was, dict):
            continue                                    # it joined since: the board names it
        was_t = was.get("t") if isinstance(was.get("t"), dict) else {}
        changed = [f for f, r in cur["t"].items() if was_t.get(f) != r]
        bits = []
        if changed:
            bits.append("changed " + _names(changed))
        if cur.get("v", []) != was.get("v", []):
            current_focus = cur.get("v") if isinstance(cur.get("v"), list) else []
            focus_bits = [
                f"{_short(item.get('item'), 40)} ({_short(item.get('reason'), 48)})"
                for item in current_focus[:2] if isinstance(item, dict)
            ]
            bits.append("Vedic focus: " + (", ".join(focus_bits) if focus_bits else "cleared"))
        if bits:
            out.append(f"{sid} " + "; ".join(bits))
    return out


# --------------------------------------------------------------------------- one session = one address
class Session:
    def __init__(self, office: Office, sid: str):
        self.office = office
        self.sid = sid
        self.dir = office.sessions_dir / sid
        self.new = self.dir / "inbox" / "new"
        self.cur = self.dir / "inbox" / "cur"
        self.bad = self.dir / "inbox" / "bad"
        self.outbox = self.dir / "outbox"
        self.rounds = self.dir / "rounds"
        self._seq = 0
        self._seq_reserved = 0
        self._last_ts = 0
        self._alive_cache: Dict[str, Tuple[float, bool]] = {}

    def _make_dirs(self) -> None:
        for d in (self.new, self.cur, self.bad, self.dir / "inbox" / "tmp", self.outbox,
                  self.outbox / "sent", self.outbox / "rejected", self.outbox / "duplicates",
                  self.outbox / ".tmp", self.rounds):
            d.mkdir(parents=True, exist_ok=True)

    # -- presence -----------------------------------------------------------------
    def card(self) -> Dict[str, Any]:
        return self.office.card(self.sid)

    def beat(self, **fields: Any) -> Dict[str, Any]:
        """Refresh this session card without losing concurrent updates from another process.

        Most card writes come from the session's own step, but handoff and recovery
        paths can update a peer's card from a different process. Serialize the entire
        read/merge/write transaction; an atomic replace alone only prevents torn YAML.
        A field given as None is removed.
        """
        card_path = self.dir / "card.yaml"
        lock_key = os.path.normcase(str(card_path.resolve()))
        local_lock = _CARD_WRITE_LOCKS[hash(lock_key) % len(_CARD_WRITE_LOCKS)]
        with local_lock:
            with _exclusive_file_lock(self.dir / ".card.lock"):
                c = self.office._read_card(self.sid)
                for k, v in fields.items():
                    if v is None:
                        c.pop(k, None)
                    else:
                        c[k] = v
                c["id"] = self.sid
                c["hb"] = round(time.time(), 3)
                atomic_write(card_path, dump_yaml(c), self.office.fsync)
                return c

    def close(self, **fields: Any) -> None:
        """Release every coordination claim and mark the session done. ``fields`` go on the card with it: how it
        ended and who closed it (see scope.py).

        A caller that already names the state (``close(state="done")``, or a scope that passes the whole ending
        as one mapping) used to reach ``beat`` with ``state`` twice and raise TypeError, leaving the session
        alive with its claims still held. The closing state is what this method is for, so it wins and the
        duplicate is dropped instead of crashing.
        """
        fields.pop("state", None)
        self.release_all()
        self.beat(state="done", **fields)

    # -- sending ------------------------------------------------------------------
    def _next_seq(self) -> int:
        if self._seq >= self._seq_reserved:
            base = max(int(self.card().get("seq", 0) or 0), self._seq)
            self._seq = base
            self._seq_reserved = base + SEQ_BLOCK
            self.beat(seq=self._seq_reserved)        # persist the reservation; a crash only skips numbers
        self._seq += 1
        return self._seq

    def _stamp(self) -> int:
        self._last_ts = max(time.time_ns(), self._last_ts + 1)
        return self._last_ts

    def send(self, to: "str | Sequence[str]", kind: str, summary: str, body: Any = None, *,
             needs: str = "none", re: Optional[str] = None, thread: Optional[str] = None,
             ttl: int = DEFAULT_TTL_S, refs: Optional[List[Dict[str, Any]]] = None,
             id: Optional[str] = None) -> Receipt:
        try:
            draft = Draft(to=[to] if isinstance(to, str) else list(to), kind=kind, summary=summary, body=body,
                          needs=needs, re=re, thread=thread, ttl=ttl, refs=refs or [])
        except ValidationError as e:
            raise InvalidMail(_problems(e)) from None
        receipt = self.deliver(draft, id=id)
        try:
            state = self._mail_state()
            awaiting = state.get("awaiting") if isinstance(state.get("awaiting"), dict) else {}
            changed = False
            if needs == "reply" and receipt.delivered:
                awaiting[receipt.id] = {"id": receipt.id, "to": list(receipt.delivered or []), "summary": str(summary)[:160], "sent": utc_iso(), "reminders": 0, "full": list(receipt.full or [])}
                changed = True
            if re and (str(summary).upper().startswith("RESOLVED:") or kind == "reply"):
                if awaiting.pop(str(re), None) is not None:
                    changed = True
            if changed:
                state["awaiting"] = awaiting if awaiting else {}
                if not awaiting: state.pop("awaiting", None)
                atomic_write(self.dir / "mail.yaml", dump_yaml(state))
        except Exception:
            pass
        return receipt

    def _resolve(self, to: List[str]) -> List[str]:
        out: List[str] = []
        for x in to:
            if x == "*":
                out.extend(s for s in self.office.session_ids() if s != self.sid and self.office.alive(s))
            elif x == "room":
                mates = [p["id"] for p in self.office.teammates(self.sid)]
                if not mates and len(to) == 1:
                    raise UnknownSession(prompts.MAIL_NO_RECIPIENTS)
                # A room is strictly the current team. Broadcast is an explicit '*' recipient.
                out.extend(mates)
            else:
                recipient_dir = self.office._session_dir(x)
                inbox_dir = recipient_dir / "inbox" if recipient_dir is not None else None
                new_dir = inbox_dir / "new" if inbox_dir is not None else None
                if (
                    new_dir is None or inbox_dir.is_symlink() or new_dir.is_symlink()
                    or not new_dir.is_dir()
                ):
                    known = ", ".join(s for s in self.office.session_ids() if s != self.sid) or "none"
                    raise UnknownSession(prompts.MAIL_RECIPIENT_UNKNOWN.format(session=x, known=known))
                if (self.office.card(x) or {}).get("state") == "done":
                    # A finished session never reads its inbox again: a message to it would be a dead letter
                    # that its sender believes was heard.
                    raise UnknownSession(prompts.MAIL_RECIPIENT_CLOSED.format(session=x, command=self.office.cmd))
                out.append(x)
        return list(dict.fromkeys(out))

    def _recipient_alive(self, sid: str) -> bool:
        """alive() with a two-second per-process cache: a sender in a loop must not re-read the
        recipient's card for every message just to fill in an informational field."""
        now = time.monotonic()
        hit = self._alive_cache.get(sid)
        if hit and now - hit[0] < 2.0:
            return hit[1]
        ok = self.office.alive(sid)
        self._alive_cache[sid] = (now, ok)
        return ok

    def deliver(self, draft: Draft, id: Optional[str] = None, retry: Optional[bool] = None) -> Receipt:
        """Validate, stamp and deliver one draft to every recipient. One write, N hard links.

        Passing the same ``id`` again is a safe retry: a recipient that already has the
        message (unread or read) is skipped instead of receiving a duplicate. A caller that
        chose the id itself, but has not sent the message before, passes ``retry=False`` and
        saves the look into every recipient's folders.
        """
        # Caller-supplied ids are used by outbox retries and may be sent by overlapping
        # runner processes. Serialize preflight + publish for this session so two payloads
        # cannot both claim the same id after independently observing an empty inbox.
        lock_path = self.office.sessions_dir / f".{self.sid}.mail-send.lock"
        with process_lock(lock_path) as held:
            if not held:
                # A temporary lock timeout must leave an outbox draft retryable.
                raise TimeoutError("could not acquire the session mail-send lock")
            return self._deliver_locked(draft, id=id, retry=retry)

    def _check_message_id_record(self, msg_id: str, draft: Draft) -> Optional[Path]:
        """Check the session-local immutable record for an explicitly supplied id.

        The record lets retries detect id reuse even when a changed explicit
        recipient list has no overlap with the original audience.
        """
        if (not isinstance(msg_id, str) or not _MSGID_RE.fullmatch(msg_id)
                or not msg_id.startswith(self.sid + "-")):
            raise InvalidMail(prompts.MAIL_BAD_MESSAGE_ID.format(message_id=msg_id))
        records = self.dir / ".mail-ids"
        try:
            records.mkdir(exist_ok=True)
        except OSError as exc:
            raise InvalidMail(f"cannot prepare message-id records: {exc}") from None
        if is_link_or_reparse_point(records) or not records.is_dir():
            raise InvalidMail("message-id record directory is unsafe")
        path = records / f"{msg_id}.yaml"
        if is_link_or_reparse_point(path):
            raise InvalidMail(f"message-id record for {msg_id!r} is unsafe")
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return path
        try:
            record = load_yaml(raw)
        except Exception as exc:
            raise InvalidMail(f"message-id record for {msg_id!r} cannot be verified: {exc}") from None
        if (not isinstance(record, dict) or record.get("id") != msg_id
                or record.get("signature") != _message_payload_signature(draft)):
            raise InvalidMail(f"message id {msg_id!r} is already used for different content or recipients")
        return None

    def _reserve_message_id(self, path: Path, msg_id: str, draft: Draft) -> None:
        """Persist a new id before publishing mail, so a crash can safely retry it."""
        record = {"id": msg_id, "signature": _message_payload_signature(draft)}
        try:
            _write_new(path, dump_yaml(record).encode("utf-8"), self.office.fsync)
        except FileExistsError:
            # The per-session send lock normally makes this impossible, but fail
            # closed if another process or older code created the record anyway.
            self._check_message_id_record(msg_id, draft)
        except OSError as exc:
            raise InvalidMail(f"cannot reserve message id {msg_id!r}: {exc}") from None

    def _deliver_locked(self, draft: Draft, id: Optional[str] = None,
                        retry: Optional[bool] = None) -> Receipt:
        targets = self._resolve(draft.to)
        retry = (id is not None) if retry is None else retry
        msg_id = id if id is not None else f"{self.sid}-{self._next_seq()}"
        id_record = self._check_message_id_record(msg_id, draft) if id is not None else None
        # An explicit broadcast can legitimately resolve to no peers (for
        # example, ``*`` in a one-session office). Preserve the empty receipt
        # behavior without constructing an invalid stored envelope.
        if not targets:
            if id_record is not None:
                self._reserve_message_id(id_record, msg_id, draft)
            return Receipt(id=msg_id)
        env = Envelope(id=msg_id, frm=self.sid, to=targets, kind=draft.kind, needs=draft.needs, re=draft.re,
                       thread=draft.thread, sent=utc_iso(), ttl=draft.ttl, summary=draft.summary,
                       body=draft.body, refs=draft.refs)
        data = env.to_yaml().encode("utf-8")
        if len(data) > MAX_YAML_BYTES:
            raise InvalidMail(prompts.MAIL_MESSAGE_TOO_LARGE.format(size=len(data), limit=MAX_YAML_BYTES))
        dynamic_audience = any(target in ("room", "*") for target in draft.to)
        signature_recipients = () if dynamic_audience else targets
        payload_signature = _message_payload_signature(draft, signature_recipients)
        retry_targets: Set[str] = set()
        # Preflight every recipient before writing to any inbox. Reusing an id
        # for different content must not produce a partly delivered message.
        for recipient in targets:
            inbox = self.office.sessions_dir / recipient / "inbox"
            existing = (
                _messages_with_id(inbox / "new", msg_id)
                + _messages_with_id(inbox / "cur", msg_id)
            )
            if not existing:
                continue
            if not retry:
                raise InvalidMail(f"message id {msg_id!r} already exists; retry was not requested")
            if any(_message_payload_signature(env, () if dynamic_audience else env.to) != payload_signature
                   for env in existing):
                raise InvalidMail(f"message id {msg_id!r} is already used for different content")
            retry_targets.add(recipient)

        if id_record is not None:
            self._reserve_message_id(id_record, msg_id, draft)

        receipt = Receipt(id=msg_id)
        staging = self.outbox / ".tmp" / _tmp_name()
        _write_new(staging, data, self.office.fsync)
        try:
            for r in targets:
                if r in retry_targets:
                    receipt.delivered.append(r)
                    continue
                inbox = self.office.sessions_dir / r / "inbox"
                if self.office.max_unread is not None and _count_capped(
                    inbox / "new", self.office.max_unread
                ) >= self.office.max_unread:
                    receipt.full.append(r)
                    continue
                name = f"{self._stamp():019d}-{msg_id}.yaml"
                linked = link_new(staging, inbox / "new" / name, exclusive=False)
                if not linked:
                    # Another sender process may have won the same-id race
                    # after preflight. Accept only an identical idempotent retry.
                    raced = (
                        _messages_with_id(inbox / "new", msg_id)
                        + _messages_with_id(inbox / "cur", msg_id)
                    )
                    if (not retry or not raced
                            or any(_message_payload_signature(env, () if dynamic_audience else env.to) != payload_signature
                                   for env in raced)):
                        raise InvalidMail(f"message id {msg_id!r} is already used for different content")
                receipt.delivered.append(r)
                if not self._recipient_alive(r):
                    receipt.stale.append(r)
        finally:
            _unlink(staging)
        return receipt

    def flush_outbox(self) -> List[Tuple[str, bool, str]]:
        """Deliver every draft the agent wrote into its outbox; report each outcome.

        The agent only needs file_write to send mail. A draft that fails validation is moved
        to outbox/rejected/ with the reason, so the agent gets an exact error to fix.
        """
        results: List[Tuple[str, bool, str]] = []
        drafts = [p for p in _files(self.outbox) if p.name.endswith(".yaml")]
        drafts.sort(key=lambda p: (p.stat().st_mtime_ns, p.name))
        # A draft that stays in the outbox (a full inbox, a failing disk) is tried again, and must go out
        # under the id of its first attempt: with a new one, everybody who already has the message would
        # get it again. The id is kept in the mail state, which survives the process, and is saved before
        # the first copy goes out. A draft is identified by its name and content, so one that the agent
        # has rewritten meanwhile is a new message.
        stored: Dict[str, str] = dict(self._mail_state().get("pending") or {})
        contents: Dict[Path, Tuple[str, bytes]] = {}
        for p in drafts:
            try:
                raw = p.read_bytes()
            except OSError:
                continue
            contents[p] = (f"{p.name}:{sha256_hex(raw)[:12]}", raw)
        # Only what is still in the outbox, exactly as it was written, can be a retry.
        pending = {k: v for k, v in stored.items() if k in {key for key, _ in contents.values()}}
        sent_signatures: Set[str] = set()
        sent_paths: Dict[str, Path] = {}
        try:
            for p in _files(self.outbox / "sent"):
                if not p.name.endswith(".yaml"):
                    continue
                try:
                    sent_signatures.add(_content_signature(parse_draft(p.read_bytes())))
                except Exception:
                    continue
        except OSError:
            pass
        for p in drafts:
            if p not in contents:
                continue
            key, raw = contents[p]
            try:
                draft = parse_draft(raw)
                signature = _content_signature(draft)
                draft_re = draft.re
                # Only suppress exact duplicates; partial deliveries keep their id.
                # Dynamic groups may have changed; do not suppress without a recipient snapshot.
                dynamic_audience = any(target in ("room", "*") for target in draft.to)
                if signature in sent_signatures and key not in pending and not dynamic_audience:
                    pending.pop(key, None)
                    dup_dir = self.outbox / "duplicates"
                    dup_dir.mkdir(parents=True, exist_ok=True)
                    replace_file(p, self.outbox / "duplicates" / p.name)
                    _annotate(self.outbox / "duplicates" / p.name, prompts.RUNTIME_NOTICES["mail.duplicate_annotation"])
                    results.append((p.name, True, prompts.RUNTIME_NOTICES["mail.duplicate_delivery"].format(
                        signature=signature[:12])))
                    continue
                sent_signatures.add(signature)
                again = key in pending
                if not again:
                    pending[key] = f"{self.sid}-{self._next_seq()}"
                    self._save_pending(pending)
                receipt = self.deliver(draft, id=pending[key], retry=again)
            except OSError as e:                  # disk full, permissions: keep the draft and try again later
                results.append((p.name, False, prompts.RUNTIME_NOTICES["mail.delivery_failed"].format(
                    error=e.strerror or e)))
                continue
            except (InvalidMail, UnknownSession) as e:
                pending.pop(key, None)
                replace_file(p, self.outbox / "rejected" / p.name)
                _annotate(self.outbox / "rejected" / p.name,
                          prompts.RUNTIME_NOTICES["mail.rejected_annotation"].format(error=e))
                results.append((p.name, False, str(e)))
                continue
            if receipt.full:
                results.append((p.name, False, prompts.RUNTIME_NOTICES["mail.inbox_full"].format(
                    targets=", ".join(receipt.full))))
                continue
            pending.pop(key, None)
            dest = self._sent_dest(p.name)
            replace_file(p, dest)
            sent_paths[p.name] = dest
            results.append((p.name, True, prompts.RUNTIME_NOTICES["mail.delivery_success"].format(
                message_id=receipt.id, recipients=", ".join(receipt.delivered) or "nobody")))
            summary = " ".join(str(getattr(draft, "summary", "") or "").split())
            if draft_re and (draft.kind in ("reply", "ack", "nack") or summary.upper().startswith("RESOLVED:")):
                self._ack_by_id(draft_re)            # answering/resolving closes the thread for this session
        if pending != stored:
            self._save_pending(pending)
        try:
            state = self._mail_state()
            awaits = state.get("awaiting") if isinstance(state.get("awaiting"), dict) else {}
            changed = False
            for name, ok, why in results:
                if not ok or " -> " not in why:
                    continue
                msg_id = why.split(" -> ", 1)[0].strip()
                sent_path = sent_paths.get(name) or (self.outbox / "sent" / name)
                try:
                    d = parse_draft(sent_path.read_bytes())
                except Exception:
                    continue
                if getattr(d, "needs", "none") == "reply":
                    tail = why.split("->", 1)[1] if "->" in why else ""
                    delivered = [x.strip() for x in tail.split(",") if x.strip() and x.strip() != "nobody"]
                    if delivered:
                        awaits[msg_id] = {
                            "id": msg_id,
                            "to": delivered,
                            "summary": str(getattr(d, "summary", "") or "")[:160],
                            "sent": utc_iso(),
                            "reminders": 0,
                        }
                        changed = True
                if str(getattr(d, "summary", "") or "").upper().startswith("RESOLVED:") and getattr(d, "re", None):
                    if awaits.pop(str(d.re), None) is not None:
                        changed = True
            if changed:
                if awaits:
                    state["awaiting"] = awaits
                else:
                    state.pop("awaiting", None)
                atomic_write(self.dir / "mail.yaml", dump_yaml(state))
        except Exception as e:
            logger.warning(prompts.LOG_MESSAGES['mail.not_update_awaiting_mail'], e)
        return results

    def _sent_dest(self, name: str) -> Path:
        """Where a delivered draft is kept: its own name, or a stamped one when that name is taken.

        A draft keeps the name the agent gave it (``reply.yaml``, ``answer.yaml``), and the sent copies are the
        record of which asks were answered (:meth:`_answered_message_ids`) and of what was already sent
        (``flush_outbox``). A session that answers a second ask with the same file would overwrite the first
        copy, and the ask it answered would look unanswered again. Stamped names keep both.
        """
        sent = self.outbox / "sent"
        target = sent / name
        if not target.exists():
            return target
        stamp = int(time.time() * 1_000_000)
        while True:
            candidate = sent / f"{stamp}-{name}"
            if not candidate.exists():
                return candidate
            stamp += 1

    def _save_pending(self, pending: Dict[str, str]) -> None:
        """Remember the ids of the drafts that have been tried but are not finished (see flush_outbox)."""
        state = self._mail_state()
        if pending:
            state["pending"] = pending
        else:
            state.pop("pending", None)
        atomic_write(self.dir / "mail.yaml", dump_yaml(state))

    def _ack_by_id(self, msg_id: str) -> None:
        suffix = f"-{msg_id}.yaml"
        try:
            names = [e.name for e in os.scandir(self.new) if e.name.endswith(suffix)]
        except FileNotFoundError:
            return
        self.ack(names)

    # -- receiving ----------------------------------------------------------------
    def receive(self, limit: Optional[int] = None, now: Optional[float] = None) -> List[Message]:
        """Unread mail in delivery order. Does NOT consume: call ack() after acting on it,
        so a crash in between means redelivery, never loss."""
        now = time.time() if now is None else now
        try:
            names = sorted(e.name for e in os.scandir(self.new) if e.name.endswith(".yaml"))
        except FileNotFoundError:
            return []
        out: List[Message] = []
        seen: Set[str] = set()
        # A copy already moved to cur/ (or shown under another id) is not news. This
        # closes the loop for duplicates that slipped past the sender-side check.
        # Only cur/ is seeded: adding new/ here would quarantine every letter as a
        # duplicate of itself before any of them could be read.
        try:
            old_names = sorted(e.name for e in os.scandir(self.cur) if e.name.endswith(".yaml"))
        except OSError:
            old_names = []
        for old_name in old_names:
            try:
                old_env = parse_envelope((self.cur / old_name).read_bytes())
                if now - parse_iso(old_env.sent) <= DEDUP_WINDOW_S:
                    seen.add(_envelope_signature(old_env))
            except Exception:
                continue
        for name in names:
            if limit is not None and len(out) >= limit:
                break
            try:
                raw = (self.new / name).read_bytes()
            except OSError:
                continue                          # consumed by a sweep, or busy for a moment: next poll
            try:
                ts = int(name.split("-", 1)[0])
                env = parse_envelope(raw)
            except (ValueError, InvalidMail) as e:
                self._quarantine(name, str(e))
                continue
            if ts / 1e9 + env.ttl < now:
                _unlink(self.new / name)
                continue
            sig = _envelope_signature(env)
            if sig in seen:
                self._quarantine(name, "duplicate content: exact copy already delivered")
                continue
            seen.add(sig)
            out.append(Message(name=name, env=env))
        return out

    def _quarantine(self, name: str, why: str) -> None:
        try:
            replace_file(self.new / name, self.bad / name)
            _annotate(self.bad / name, f"set aside: {why}")
        except FileNotFoundError:
            pass

    def ack(self, items: "Iterable[Message | str]") -> int:
        """Mark messages read by moving them to inbox/cur. Returns how many this call moved."""
        moved = 0
        for it in items:
            name = it.name if isinstance(it, Message) else it
            try:
                os.rename(self.new / name, self.cur / name)
                moved += 1
            except FileNotFoundError:
                pass
        return moved

    def _mail_state(self) -> Dict[str, Any]:
        try:
            data = load_yaml((self.dir / "mail.yaml").read_text("utf-8", errors="replace")) or {}
        except (OSError, InvalidMail):
            return {}
        return data if isinstance(data, dict) else {}

    def _reply_debt(self) -> Dict[str, Dict[str, Any]]:
        answered = self._answered_message_ids()
        debt: Dict[str, Dict[str, Any]] = {}
        for folder in (self.new, self.cur):
            try:
                names = sorted(e.name for e in os.scandir(folder) if e.name.endswith(".yaml"))
            except OSError:
                continue
            for name in names:
                try:
                    env = parse_envelope((folder / name).read_bytes())
                except Exception:
                    continue
                if getattr(env, "needs", "none") != "reply" or env.id in answered:
                    continue
                debt[env.id] = {"id": env.id, "from": env.frm, "kind": env.kind,
                                "summary": str(env.summary)[:160], "folder": folder.name}
        return debt

    def _answered_message_ids(self) -> Set[str]:
        answered: Set[str] = set()
        try:
            for p in _files(self.outbox / "sent"):
                if not p.name.endswith(".yaml"):
                    continue
                try:
                    d = parse_draft(p.read_bytes())
                except Exception:
                    continue
                if d.kind in ("reply", "ack", "nack") and d.re:
                    answered.add(str(d.re))
                if str(getattr(d, "summary", "") or "").upper().startswith("RESOLVED:") and d.re:
                    answered.add(str(d.re))
        except OSError:
            pass
        for folder in (self.new, self.cur):
            try:
                names = sorted(e.name for e in os.scandir(folder) if e.name.endswith(".yaml"))
            except OSError:
                continue
            for name in names:
                try:
                    env = parse_envelope((folder / name).read_bytes())
                except Exception:
                    continue
                if str(getattr(env, "summary", "") or "").upper().startswith("RESOLVED:") and getattr(env, "re", None):
                    answered.add(str(env.re))
        return answered

    def _reconcile_awaiting(self) -> Dict[str, Any]:
        state = self._mail_state()
        awaiting = state.get("awaiting") if isinstance(state.get("awaiting"), dict) else {}
        if not awaiting:
            return awaiting
        answered: Set[str] = set()
        for folder in (self.new, self.cur):
            try:
                names = sorted(e.name for e in os.scandir(folder) if e.name.endswith(".yaml"))
            except OSError:
                continue
            for name in names:
                try:
                    env = parse_envelope((folder / name).read_bytes())
                except Exception:
                    continue
                if closes_ask(env):
                    answered.add(str(getattr(env, "re", "") or ""))
        changed = False
        for mid in list(awaiting.keys()):
            if mid in answered:
                awaiting.pop(mid, None)
                changed = True
        if changed:
            if awaiting:
                state["awaiting"] = awaiting
            else:
                state.pop("awaiting", None)
            try:
                atomic_write(self.dir / "mail.yaml", dump_yaml(state))
            except Exception:
                pass
        return awaiting

    def digest(
        self,
        *,
        limit: int = MAIL_DIGEST_LIMIT,
        inline_chars: int = MAIL_DIGEST_INLINE_CHARS,
        round_start: bool = True,
        working: Optional[Callable[[], Iterable[str]]] = None,
    ) -> Optional[Digest]:
        """A compact YAML block for the next model request, or None when there is nothing to say.

        Nothing to say means zero tokens: a lone session pays no overhead for this feature. Mail is
        shown as soon as it arrives. The *board* (who else runs, and what each is doing) is shown

        * the first time, and whenever a session joined or left (at a round start),
        * at a round start once every BOARD_REFRESH_ROUNDS rounds, so what the others do stays current,
        * as a few lines of ``news`` when something changed in a file this session works with: another
          session took it, changed it or let go of it (at any request, so the model hears it in time).

        ``working`` returns the files this session is busy with; without it only the first two apply.
        The model sees a digest in the one request that carries it (it is not kept in the history), which
        is why every digest that can lead to an action ends with the short how-to (``use``).
        """
        msgs = self.receive()
        # Dedup by message id - duplicate deliveries must never bloat context.
        seen_ids: Set[str] = set()
        deduped = []
        for m in msgs:
            env = getattr(m, "env", None)
            mid = str(getattr(env, "id", "") or getattr(m, "id", "") or "").strip()
            if mid and mid in seen_ids:
                continue
            if mid:
                seen_ids.add(mid)
            deduped.append(m)
        msgs = deduped
        peers = self.office.peers(exclude=self.sid)
        awaiting = self._reconcile_awaiting()
        reply_debt = self._reply_debt()
        state = self._mail_state()
        prev = state.get("known") if isinstance(state.get("known"), dict) else None
        if not msgs and not peers and not prev and not awaiting and not reply_debt:
            return None
        card = self.card()
        rnd = _safe_int(card.get("round") or 0)
        mine: Set[str] = set()
        if peers and working is not None:
            try:
                mine = {str(x) for x in working()}
            except (OSError, ValueError, MailError):
                mine = set()                      # the board is a courtesy: no working set, no relevance
        now = _snapshot(peers, mine)
        left = sorted(set(prev) - set(now)) if prev is not None else []
        joined = sorted(set(now) - set(prev)) if prev is not None else []
        last_board = state.get("board_round")
        due = round_start and bool(peers or left) and (
            prev is None or bool(joined) or bool(left) or not isinstance(last_board, int)
            or rnd - last_board >= BOARD_REFRESH_ROUNDS)
        news = [] if (due or prev is None) else _news(prev, now)
        if news:
            _seen_news = set()
            _dedup_news = []
            for n in news:
                k = " ".join(str(n).split())
                if k in _seen_news:
                    continue
                _seen_news.add(k)
                _dedup_news.append(n)
            news = _dedup_news
        if not msgs and not due and not news and not awaiting and not reply_debt:
            return None
        msgs.sort(key=lambda m: (m.env.needs == "none", m.name))
        unread: List[Dict[str, Any]] = []
        auto_ack: List[str] = []
        shown: List[str] = []
        for m in msgs[:limit]:
            e = m.env
            item: Dict[str, Any] = {"id": e.id, "from": e.frm, "kind": e.kind}
            if e.needs != "none":
                item["needs"] = e.needs
            item["summary"] = e.summary
            if e.body not in (None, "", {}, []):
                if len(dump_yaml(e.body)) <= inline_chars:
                    item["body"] = e.body
                else:
                    # a message that asks nothing is filed under cur/ as soon as it has been shown
                    folder = "cur" if e.needs == "none" else "new"
                    item["file"] = self.office.path("sessions", self.sid, "inbox", folder, m.name)
            if e.refs:
                # The checksum and the size are for the runtime that verifies a patch, not for the reader.
                item["refs"] = [r.model_dump(exclude_none=True, exclude_defaults=True, exclude={"sha256", "size"})
                                for r in e.refs]
            unread.append(item)
            shown.append(m.name)
            if e.needs == "none":
                auto_ack.append(m.name)
        block: Dict[str, Any] = {"you": self.sid}
        intro = not state.get("intro")
        if intro:
            block["how"] = prompts.MAIL_INTRO
        if reply_debt:
            block["reply_needed"] = list(reply_debt.values())[:5]
            block["reply_note"] = prompts.MAIL_REPLY_NOTE
        if awaiting:
            items = []
            for k,v in list(awaiting.items())[:5]:
                if isinstance(v, dict):
                    items.append({"id": v.get("id", k), "to": v.get("to", []), "summary": v.get("summary", ""), "sent": v.get("sent"), "reminders": v.get("reminders", 0)})
            if items:
                block["awaiting_reply"] = items
                block["awaiting_note"] = prompts.MAIL_AWAITING_NOTE.format(cmd=self.office.cmd)
        known: Optional[Dict[str, Any]] = None        # what to remember as shown once the model has seen this
        if due:
            room = card.get("room") or self.sid
            in_room = lambda p: (p.get("room") or p["id"]) == room          # noqa: E731
            def hot(p: Dict[str, Any]) -> bool:
                snapshot = now.get(p["id"]) or {}
                return bool(snapshot.get("h") or snapshot.get("t"))
            order = sorted(peers, key=lambda p: (not in_room(p), not hot(p), p["id"]))
            named = order[:MAX_BOARD]
            up = str(card.get("parent") or "")
            team = {p["id"]: peer_line(p, mine, self.sid, up) for p in named if in_room(p)}
            others = {p["id"]: peer_line(p, mine, self.sid, up) for p in named if not in_room(p)}
            if team:
                block["team"] = team
            if others or not peers:
                block["others"] = others or "none"
            if len(order) > len(named):
                block["more"] = len(order) - len(named)
            if left:
                block["gone"] = [self._gone_line(s) for s in left[:MAX_BOARD]]
            known = now
        elif news:
            block["news"] = news[:MAX_BOARD]
            # Only what was said is now known: a session that joined or left meanwhile is still to be announced.
            known = {**prev, **{s: v for s, v in now.items() if prev and s in prev}}
        if unread:
            block["note"] = prompts.MAIL_UNREAD_NOTE
            block["unread"] = unread
            if len(msgs) > limit:
                block["more_unread"] = len(msgs) - limit
        if due or news or intro or reply_debt or any(m.env.needs != "none" for m in msgs[:limit]):
            block["use"] = prompts.MAIL_USE.format(outbox=self.office.path("sessions", self.sid, "outbox"),
                                      limit=MAX_SUMMARY, cmd=self.office.cmd)
        return Digest(text=dump_yaml({"mail": block}), auto_ack=auto_ack, shown=shown,
                      unread=len(msgs), peers=len(peers), intro=intro, known=known,
                      board_round=rnd if due else None)

    def _gone_line(self, sid: str) -> str:
        """'s7f3a finished; changed a.py, b.py': one line for a session that has left the board.

        What it left behind matters more to the others than what it was thinking: the files of its
        latest rounds, newest first. The rest is one ``--peek`` away.
        """
        c = self.office.card(sid)
        if not c:
            return prompts.MAIL_GONE_SESSION.format(session=sid, state=prompts.MAIL_STATE_GONE, changed="")
        state = closed_word(c) if c.get("state") == "done" else prompts.MAIL_STATE_STOPPED
        newest_first = sorted(reversed(list(touched_of(c).items())), key=lambda kv: -kv[1])
        files = _names([f for f, _ in newest_first])
        changed = prompts.MAIL_GONE_CHANGED.format(files=files) if files else ""
        return prompts.MAIL_GONE_SESSION.format(session=sid, state=state, changed=changed)

    def commit_digest(self, d: Digest) -> None:
        """Call once the digest has been put in front of the model.

        Mail that asked for nothing is filed as read. Mail that asked for a reply stays unread
        until it is answered, but is repeated at most MAX_SHOWN times: a message nobody answers
        must not cost tokens in every request for the rest of the session.
        """
        self.ack(d.auto_ack)
        pending = [n for n in d.shown if n not in d.auto_ack]
        state = self._mail_state()
        counts = {n: int(c) for n, c in (state.get("shown") or {}).items() if n in pending}
        expired = []
        for n in pending:
            counts[n] = counts.get(n, 0) + 1
            if counts[n] >= MAX_SHOWN:
                expired.append(n)
                counts.pop(n)
        new: Dict[str, Any] = {"shown": counts, "intro": bool(state.get("intro")) or d.intro}
        if state.get("awaiting"):
            new["awaiting"] = state["awaiting"]
        # What the board looked like when the model last saw it, and when (see digest()).
        known = d.known if d.known is not None else state.get("known")
        board_round = d.board_round if d.board_round is not None else state.get("board_round")
        if known is not None:
            new["known"] = known
        if board_round is not None:
            new["board_round"] = board_round
        old = {"shown": dict(state.get("shown") or {}), "intro": bool(state.get("intro"))}
        if state.get("awaiting"):
            old["awaiting"] = state["awaiting"]
        for k in ("known", "board_round"):
            if state.get(k) is not None:
                old[k] = state[k]
        if state.get("pending"):                  # not this method's: the drafts flush_outbox has under way
            new["pending"] = old["pending"] = state["pending"]
        if new != old:
            atomic_write(self.dir / "mail.yaml", dump_yaml(new))      # only when it changed
        self.ack(expired)

    # -- coordination claims --------------------------------------------------------
    @staticmethod
    def _claim_key(path: str) -> str:
        slug = re.sub(r"[^a-z0-9_-]+", "_", path.rsplit("/", 1)[-1].lower())[:24].strip("_") or "f"
        return f"{slug}-{hashlib.sha1(path.casefold().encode()).hexdigest()[:12]}"

    @staticmethod
    def _top_claim(d: Path) -> Optional[Tuple[int, Dict[str, Any]]]:
        """The latest generation of a coordination claim."""
        try:
            names = sorted(e.name for e in os.scandir(d) if _CLAIM_FILE_RE.match(e.name))
        except FileNotFoundError:
            return None
        while names:
            name = names.pop()
            try:
                data = load_yaml((d / name).read_text("utf-8", errors="replace"))
            except FileNotFoundError:
                continue                      # pruned between listing and reading
            except InvalidMail:
                data = None
            if isinstance(data, dict):
                return int(name[:8]), data
            return int(name[:8]), {"state": "released", "owner": "?"}
        return None

    def claim(self, path: str) -> ClaimResult:
        """Acquire a short-lived coordination claim without blocking.

        Each claim uses an immutable generation file created with an exclusive link, so
        simultaneous callers cannot both acquire the same generation. Claims coordinate
        queue and handoff updates only; editor file access is never gated by them.
        """
        p = check_relpath(path)
        d = self.office.claims_dir / self._claim_key(p)
        for _ in range(100):
            d.mkdir(parents=True, exist_ok=True)
            top = self._top_claim(d)
            nxt = 1
            if top:
                gen, data = top
                if data.get("state") == "held":
                    if data.get("owner") == self.sid:
                        self._remember_hold(p, gen)
                        return ClaimResult(True, p, gen)
                    if self.office.alive(str(data.get("owner"))):
                        c = self.office.card(str(data.get("owner")))
                        return ClaimResult(False, p, gen, holder=str(data.get("owner")),
                                           task=c.get("task"), since=data.get("at"))
                nxt = gen + 1
            body = dump_yaml({"jinx": PROTOCOL, "path": p, "gen": nxt, "owner": self.sid,
                              "state": "held", "at": utc_iso()}).encode()
            tmp = d / _tmp_name()
            try:
                _write_new(tmp, body, self.office.fsync)
            except FileNotFoundError:
                continue                      # directory pruned under us; recreate it
            try:
                won = link_new(tmp, d / f"{nxt:08d}.yaml")
            except FileNotFoundError:
                continue                      # directory pruned under us; recreate it
            finally:
                _unlink(tmp)
            if not won:
                continue                      # somebody else took this generation; look again
            after = self._top_claim(d)
            if after and after[0] == nxt and after[1].get("owner") == self.sid:
                self._prune(d, nxt)
                self._remember_hold(p, nxt)
                return ClaimResult(True, p, nxt)
            _unlink(d / f"{nxt:08d}.yaml")    # a higher generation exists: ours is void
        raise MailError(prompts.MAIL_CLAIM_CONTENTION.format(path=p))

    @staticmethod
    def _prune(d: Path, below: int) -> None:
        try:
            for e in os.scandir(d):
                if _CLAIM_FILE_RE.match(e.name) and int(e.name[:8]) < below:
                    _unlink(Path(e.path))
        except FileNotFoundError:
            pass

    def _remember_hold(self, path: str, gen: int) -> None:
        c = self.card()
        holds = dict(c.get("holds") or {})
        if holds.get(path) != gen:
            holds[path] = gen
            self.beat(holds=holds)

    def release(self, path: str, record: Optional[Dict[str, Any]] = None) -> bool:
        """Release a coordination claim; optional metadata remains on its generation record."""
        p = check_relpath(path)
        d = self.office.claims_dir / self._claim_key(p)
        released = False
        top = self._top_claim(d)
        if top and top[1].get("state") == "held" and top[1].get("owner") == self.sid:
            nxt = top[0] + 1
            body = dump_yaml({"jinx": PROTOCOL, "path": p, "gen": nxt, "owner": self.sid,
                              "state": "released", "at": utc_iso(), **(record or {})}).encode()
            tmp = d / _tmp_name()
            _write_new(tmp, body, self.office.fsync)
            try:
                released = link_new(tmp, d / f"{nxt:08d}.yaml")
            finally:
                _unlink(tmp)
            if released:
                self._prune(d, nxt)
        c = self.card()
        holds = dict(c.get("holds") or {})
        if p in holds:
            holds.pop(p)
            self.beat(holds=holds)
        return released

    def release_all(self, records: Optional[Dict[str, Dict[str, Any]]] = None) -> List[str]:
        out = []
        for p in list((self.card().get("holds") or {}).keys()):
            if self.release(p, (records or {}).get(p)):
                out.append(p)
        return out


def _messages_with_id(d: Path, msg_id: str) -> List[Envelope]:
    """Read existing copies of one message id from an inbox folder."""
    suffix = f"-{msg_id}.yaml"
    try:
        entries = list(os.scandir(d))
    except FileNotFoundError:
        return []
    found: List[Envelope] = []
    for entry in entries:
        if not entry.name.endswith(suffix):
            continue
        path = d / entry.name
        if is_link_or_reparse_point(path):
            raise InvalidMail(f"message id {msg_id!r} points to an unsafe inbox entry")
        try:
            env = parse_envelope(path.read_bytes())
        except Exception as exc:
            raise InvalidMail(f"existing message id {msg_id!r} cannot be verified: {exc}") from None
        if env.id != msg_id:
            raise InvalidMail(f"existing inbox entry does not match message id {msg_id!r}")
        found.append(env)
    return found


# --------------------------------------------------------------------------- git helpers
def _git(repo: "str | Path", *args: str, env: Optional[Dict[str, str]] = None,
         check: bool = True, input: Optional[bytes] = None) -> subprocess.CompletedProcess:
    # core.autocrlf=false: the bytes of a diff are those of the files, whatever the checkout settings of the platform.
    # GIT_DIFF_OPTS (a person's `-u0` in their shell profile, say) is dropped for the same reason as diff.* settings
    # are overridden in round_diff: what a round records must not depend on whose machine it ran on.
    merged_env = {k: v for k, v in {**os.environ, **(env or {})}.items() if k != "GIT_DIFF_OPTS"}
    r = subprocess.run(["git", "-C", str(repo), "-c", "core.autocrlf=false", *args],
                       capture_output=True, env=merged_env, input=input)
    if check and r.returncode != 0:
        raise MailError(prompts.MAIL_GIT_COMMAND_FAILED.format(
            command=" ".join(args[:3]), error=r.stderr.decode(errors="replace").strip()[:300]
        ))
    return r



# --------------------------------------------------------------------------- round files: .mbox + .yaml
# A round that changed files leaves two files in the session's rounds/ folder, written together when the round
# closes. NNNN.mbox is the change, as one mail message in the layout `git format-patch` makes: `git am` applies it
# and makes a commit of it (subject: what the round tried; trailers: the session, the round and the flags below).
# NNNN.yaml is its record: where the change starts and ends (tree ids), the commit the project was at when the round
# began, a checksum of the .mbox, the files, and what the model said about the round. Beyond the summary, which both
# name, they do not repeat each other. A round that changed files but could not be written leaves a .yaml with
# ``failed`` and no .mbox (``write_failed_round``), so that the export can name it.
# Several of them concatenated are one mbox, which is what `jinx.py --export` makes (export.py).
FLAGS = ("shell_unattributed", "includes_unrecorded", "shell_unrecorded")   # see Round
_AUTHOR = "JINX"
# `git am` takes off a leading "Re:" and any leading [bracket] of a subject, and a leading colon or space:
_SUBJECT_UNSAFE = re.compile(r"^(?:\s|:|\[|re:)", re.I)


def checksum(data: bytes) -> str:
    """sha256 of a file's content with every line ending made ``\\n``.

    A round file that was opened and saved again by something that converts line endings (a Windows editor,
    a mail client) is still the round its record describes; one whose text changed is not. What is stored is
    never converted: the patch of a file with CRLF line endings has to keep them to apply to it.
    """
    return sha256_hex(data.replace(b"\r\n", b"\n").replace(b"\r", b"\n"))


# The format of a round's diff is fixed here, not left to the settings of whoever runs JINX: `diff.noprefix` would
# drop the a/ and b/ that `git apply` strips, `diff.context=0` would leave nothing for a 3-way merge to hold on to,
# and a textconv filter of .gitattributes would put the converted text of a file into the patch instead of the file.
_STAT_FORMAT = ("--no-color", "--no-ext-diff", "--no-textconv", "-M")       # (-U<n> would make --stat print the patch too)
_DIFF_FORMAT = (*_STAT_FORMAT, "--src-prefix=a/", "--dst-prefix=b/", "-U3")


def round_diff(repo: "str | Path", t0: str, t1: str) -> Tuple[bytes, bytes, List[str]]:
    """The git diff from tree ``t0`` to tree ``t1``, a diffstat of it, and the paths it touches (both sides of a rename)."""
    diff = _git(repo, "diff", "--binary", *_DIFF_FORMAT, t0, t1).stdout
    stat = _git(repo, "diff", "--stat=72,72", *_STAT_FORMAT, t0, t1).stdout
    names = _git(repo, "diff", "--name-only", "--no-renames", "-z", t0, t1).stdout
    return diff, stat, [n.decode("utf-8", "replace") for n in names.split(b"\0") if n]


_SURROGATES = re.compile("[\ud800-\udfff]")
_CONTROL = re.compile("[\x00-\x1f\x7f]")


def clean_text(value: Any) -> Any:
    """``value`` with every lone surrogate made U+FFFD, inside strings, lists and dicts.

    What a model writes can hold one (an escaped Unicode sequence such as "\\ud83d" with no second half decodes to it), and it
    cannot be written as UTF-8: a round whose summary had one would not be recorded at all.
    """
    if isinstance(value, str):
        return _SURROGATES.sub("\ufffd", value)
    if isinstance(value, (list, tuple)):
        return [clean_text(v) for v in value]
    if isinstance(value, dict):
        return {clean_text(k): clean_text(v) for k, v in value.items()}
    return value


def _flag_text(value: Any) -> str:
    items = value if isinstance(value, (list, tuple)) else [value]
    return " ".join(", ".join(str(x) for x in items).split())


def make_round_mbox(sid: str, n: int, summary: str, closed: float, tree: str, diff: bytes, stat: bytes,
                    flags: Optional[Dict[str, Any]] = None) -> bytes:
    """One round as a mail message that `git am` applies: subject, trailers, diffstat, then the diff itself."""
    subject = _CONTROL.sub("", " ".join(clean_text(summary).split()))[:MAX_SUMMARY]
    if not subject or _SUBJECT_UNSAFE.match(subject):
        subject = f"JINX session {sid}, round {n}" + (f": {subject}" if subject else "")
    trailers = [("Jinx-Session", sid), ("Jinx-Round", str(n))]
    for key in FLAGS:
        if (flags or {}).get(key):
            trailers.append(("Jinx-" + "-".join(w.capitalize() for w in key.split("_")), _flag_text(flags[key])))
    date = email.utils.format_datetime(datetime.fromtimestamp(closed, timezone.utc))
    head = (f"From {tree} Mon Sep 17 00:00:00 2001\n"          # the line format-patch starts a message with
            f"From: {_AUTHOR} <{sid}@jinx.invalid>\n"
            f"Date: {date}\n"
            f"Subject: [PATCH] {subject}\n"
            "MIME-Version: 1.0\n"
            "Content-Type: text/plain; charset=UTF-8\n"
            "Content-Transfer-Encoding: 8bit\n"
            "\n"
            + "".join(f"{k}: {v}\n" for k, v in trailers)
            + "---\n")
    return clean_text(head).encode("utf-8") + stat + b"\n" + diff


def split_mbox(data: bytes) -> Tuple[Dict[str, str], bytes]:
    """(header fields, git diff) of a round's .mbox. The diff is the exact bytes of the file, b'' if it holds none."""
    end = data.find(b"\n\n")
    fields: Dict[str, str] = {}
    for line in (data if end < 0 else data[:end]).decode("utf-8", "replace").splitlines():
        key, sep, value = line.partition(":")
        if sep and not line.startswith(("From ", " ", "\t")):
            fields.setdefault(key.strip().lower(), value.strip())
    pos = 0 if data.startswith(b"diff --git ") else data.find(b"\ndiff --git ")
    return fields, (b"" if pos < 0 else data[pos + 1 if pos else 0:])


def read_record(path: "str | Path") -> Dict[str, Any]:
    """The .yaml record of a round; {} when it is missing or cannot be read."""
    try:
        data = load_yaml(Path(path).read_bytes(), limit=1_000_000)
    except (OSError, InvalidMail):
        return {}
    return data if isinstance(data, dict) else {}


def head_commit(repo: "str | Path") -> Optional[str]:
    """The commit HEAD points at, None when there is none (a repository without a commit yet)."""
    r = _git(repo, "rev-parse", "--verify", "-q", "HEAD", check=False)
    out = r.stdout.decode().strip() if r.returncode == 0 else ""
    return out or None


def write_round(session: "Session", repo: "str | Path", n: int, summary: str, t0: str, t1: str,
                flags: Optional[Dict[str, Any]] = None, evidence: Optional[Dict[str, Any]] = None,
                head: Optional[str] = None) -> Path:
    """Write rounds/NNNN.mbox and rounds/NNNN.yaml for the change from tree ``t0`` to tree ``t1``; returns the .mbox.

    ``head`` is the commit the project was at when the round began (a round can commit; HEAD as it is now would
    then already hold the change), "" when there was none; None means "not known", and the commit HEAD is at now is
    taken. The .mbox goes first and the .yaml last: a record is only there once the file it describes is.
    """
    diff, stat, touches = round_diff(repo, t0, t1)
    closed = time.time()
    summary = clean_text(summary)
    mbox = make_round_mbox(session.sid, n, summary, closed, t1, diff, stat, flags)
    record: Dict[str, Any] = {
        "jinx": PROTOCOL, "kind": "round", "session": session.sid, "round": n, "closed": round(closed, 3),
        "summary": " ".join(summary.split())[:MAX_SUMMARY], "patch": f"{n:04d}.mbox",
        "sha256": checksum(mbox), "size": len(mbox), "base": t0, "tree": t1, "touches": touches[:MAX_RECORDED_TOUCHES]}
    head = head_commit(repo) if head is None else head
    if head:
        record["head"] = head                                 # the commit the round began at: a checkout to apply it on
    record.update({k: v for k, v in (flags or {}).items() if v})
    if evidence:
        record["evidence"] = evidence
    out = session.rounds / f"{n:04d}.mbox"
    atomic_write(out, mbox)
    atomic_write(out.with_suffix(".yaml"), dump_yaml(clean_text(record)))
    return out


def write_failed_round(session: "Session", n: int, why: Any, touches: Iterable[str] = ()) -> None:
    """Leave a note that round ``n`` changed files but could not be recorded: a .yaml with no .mbox.

    ``jinx.py --export`` reports such a round as left out, with the reason, instead of silently passing over
    the work. Best effort: the failure being reported may be one that stops this from being written too.
    """
    try:
        if (session.rounds / f"{n:04d}.mbox").exists():
            return                                   # the change itself was written: it is the round that counts
        record = {"jinx": PROTOCOL, "kind": "round", "session": session.sid, "round": n,
                  "closed": round(time.time(), 3), "failed": " ".join(str(why).split())[:300],
                  "touches": sorted(touches)[:MAX_RECORDED_TOUCHES]}
        atomic_write(session.rounds / f"{n:04d}.yaml", dump_yaml(clean_text(record)))
    except (OSError, ValueError, MailError):
        pass


# --------------------------------------------------------------------------- rounds: observational snapshots
def _file_mode(p: Path) -> str:
    return "100755" if os.access(p, os.X_OK) else "100644"


def _blob_id(data: bytes) -> str:
    """The id git gives a file with this content (``git hash-object --no-filters``), computed without git."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def blob_entry(repo: "str | Path", rel: str, *, store: bool = True) -> Optional[Tuple[str, str]]:
    """(mode, blob id) of a working-tree file; None if absent.

    ``store=True`` also writes the blob into git's object database, which a patch needs later,
    when the file will have changed. A plain observational read passes ``store=False``:
    the id is computed without git and nothing is added to the repository.

    A symbolic link is recorded the way git records it: mode 120000, the blob being the path the
    link holds. The link is never followed (``hash-object -- rel`` would hash what it points to), and
    one treated as absent was dropped from a round's patch, or showed as deleted when it was
    only re-pointed.
    """
    full = Path(repo) / rel
    if full.is_symlink():
        try:
            target = os.fsencode(os.readlink(full))
        except OSError:
            return None
        if not store:
            return "120000", _blob_id(target)
        blob = _git(repo, "hash-object", "-w", "--no-filters", "--stdin", input=target).stdout.decode().strip()
        return "120000", blob
    if not full.is_file():
        return None
    if not store:
        try:
            return _file_mode(full), _blob_id(full.read_bytes())
        except OSError:
            return None
    blob = _git(repo, "hash-object", "-w", "--no-filters", "--", rel).stdout.decode().strip()
    return _file_mode(full), blob


def blob_bytes(repo: "str | Path", blob_id: str, limit: int = MAIL_BLOB_MAX_BYTES) -> Optional[bytes]:
    """The content of a stored blob; None when it is missing or larger than ``limit`` bytes."""
    size = _git(repo, "cat-file", "-s", blob_id, check=False)
    if size.returncode != 0 or not size.stdout.strip().isdigit() or int(size.stdout) > limit:
        return None
    r = _git(repo, "cat-file", "blob", blob_id, check=False)
    return r.stdout if r.returncode == 0 else None


def is_git_root(repo: "str | Path") -> bool:
    """True when ``repo`` is itself the top of a git working tree, so file paths and tree paths agree."""
    try:
        r = _git(repo, "rev-parse", "--show-toplevel", check=False)
        return r.returncode == 0 and Path(r.stdout.decode().strip()).resolve() == Path(repo).resolve()
    except (OSError, MailError):
        return False


Entry = Optional[Tuple[str, str]]          # (mode, blob id) of a file; None when it does not exist


def head_entry(repo: "str | Path", rel: str) -> Entry:
    """(mode, blob id) of a file as committed in HEAD; None if it is not tracked there (or there is no HEAD)."""
    r = _git(repo, "ls-tree", "-z", "HEAD", "--", rel, check=False)
    if r.returncode != 0 or not r.stdout:
        return None
    meta, _, _name = r.stdout.decode("utf-8", "replace").partition("\t")
    parts = meta.split()
    return (parts[0], parts[2]) if len(parts) == 3 and parts[1] == "blob" else None


def dirty_files(repo: "str | Path", skip: Sequence[str] = (), *, store: bool = True) -> Dict[str, Entry]:
    """Every file that differs from HEAD (modified, added, deleted, or new and not ignored), with its state.

    A deleted file maps to None. ``skip`` lists path prefixes that belong to JINX itself and are never
    reported. With ``store`` the blobs are also written into git's object database, so that a patch can
    later name the state of a file that has since changed.
    """
    r = _git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--no-renames", check=False)
    if r.returncode != 0:
        raise MailError(prompts.MAIL_GIT_STATUS_FAILED.format(error=r.stderr.decode(errors="replace").strip()[:200]))
    out: Dict[str, Entry] = {}
    for rec in r.stdout.split(b"\0"):
        if len(rec) < 4:
            continue
        rel = rec[3:].decode("utf-8", "replace")
        if any(rel == s.rstrip("/") or rel.startswith(s) for s in skip):
            continue
        out[rel] = blob_entry(repo, rel, store=store)
    return out


def tree_from_entries(repo: "str | Path", tmp_dir: "str | Path",
                      entries: Dict[str, Optional[Tuple[str, str]]]) -> str:
    """A git tree holding exactly these files (absent ones are simply left out)."""
    tmp_index = Path(tmp_dir) / f"index.{os.getpid()}.{secrets.token_hex(3)}"
    env = {**os.environ, "GIT_INDEX_FILE": str(tmp_index)}
    records = b"".join(f"{e[0]} {e[1]}\t{path}\0".encode("utf-8") for path, e in sorted(entries.items()) if e)
    try:
        r = subprocess.run(["git", "-C", str(repo), "update-index", "-z", "--index-info"], input=records,
                           env=env, capture_output=True)
        if r.returncode != 0:
            raise MailError(prompts.MAIL_GIT_UPDATE_INDEX_FAILED.format(error=r.stderr.decode(errors="replace").strip()[:300]))
        return _git(repo, "write-tree", env=env).stdout.decode().strip()
    finally:
        _unlink(tmp_index)


_NO_HEAD = object()             # Round.adopt(): "start from the state before the command", not from the committed one


class Round:
    """One round of code work, recorded as a .mbox patch and a .yaml summary.

    Before/after snapshots attribute changes to the current round on a best-effort basis.
    Concurrent edits can make a patch ambiguous, but this bookkeeping never locks a
    project file or controls whether an editor operation is allowed.
    """

    SEEN_CAP = MAIL_SEEN_CAP       # paths remembered across rounds; oldest are forgotten first

    def __init__(self, session: Session, repo: "str | Path", tmp_dir: "str | Path"):
        self.s, self.repo, self.tmp = session, Path(repo), Path(tmp_dir)
        self.file = session.dir / "round.yaml"
        data: Dict[str, Any] = {}
        if self.file.exists():
            try:
                data = load_yaml(self.file.read_text("utf-8", errors="replace")) or {}
            except (OSError, InvalidMail):
                data = {}
        self.base: Dict[str, Optional[List[str]]] = dict(data.get("base") or {})
        self.seen: Dict[str, Optional[str]] = dict(data.get("seen") or {})   # path -> blob id the model last read
        self.notes: Dict[str, Any] = dict(data.get("notes") or {})          # the flags of this round's files (see FLAGS)
        self.watch: bool = bool(data.get("watch", True))                    # attribute shell changes (see sessions.py)
        raw_shell_generation = data.get("shell_write_generation", 0)
        self.shell_write_generation: int = (
            raw_shell_generation
            if isinstance(raw_shell_generation, int)
            and not isinstance(raw_shell_generation, bool)
            and raw_shell_generation >= 0
            else 0
        )
        # While a batch with a shell command is out with the editor: when it began, what the tree looked like,
        # and the script (sessions.before_batch). Private to this session; the others only see ``shell`` on its card.
        self.shell: Optional[Dict[str, Any]] = data["shell"] if isinstance(data.get("shell"), dict) else None
        self.started: str = data.get("started") or utc_iso()
        # The commit the project was at when this round began (see begin): what a round's files say it applies to.
        # None: not noted yet; "": noted, and there was no commit yet.
        self.head: Optional[str] = data["head"] if isinstance(data.get("head"), str) else None
        # Round patches need the project root to be a git repository. Without it,
        # snapshots are skipped and no .mbox is produced.
        self.git: bool = is_git_root(self.repo)
        self.last_touched: List[str] = []        # the files the round closed last changed (set by close())

    def _save(self) -> None:
        data: Dict[str, Any] = {"started": self.started, "base": self.base, "seen": self.seen,
                                "notes": self.notes, "watch": self.watch,
                                "shell_write_generation": self.shell_write_generation}
        if self.head is not None:
            data["head"] = self.head
        if self.shell:
            data["shell"] = self.shell
        atomic_write(self.file, dump_yaml(data))

    def begin(self) -> None:
        """Note the commit the project is at, if this round has not yet: call before the round first touches the tree.

        A round can commit (the editor runs ``git commit``): HEAD when the round closes would then already hold the
        round's own change, and the series would look as if it had been applied. Calling it again does nothing until
        ``close`` has ended the round.
        """
        if self.git and self.head is None and not self.base:
            self.head = head_commit(self.repo) or ""

    def _see(self, p: str, blob: Optional[str]) -> None:
        self.seen.pop(p, None)                     # re-insert at the end: the dict is ordered by recency
        self.seen[p] = blob
        while len(self.seen) > self.SEEN_CAP:
            self.seen.pop(next(iter(self.seen)))

    def note_read(self, path: str) -> None:
        """Call when the model's file_read of a path is dispatched: this is the version it will see."""
        p = check_relpath(path)
        e = blob_entry(self.repo, p, store=False)
        self._see(p, e[1] if e else None)
        self._save()

    def _note_unrecorded(self, p: str) -> None:
        lst = list(self.notes.get("includes_unrecorded") or [])
        if p not in lst:
            self.notes["includes_unrecorded"] = sorted(lst + [p])[:20]

    def adopt(self, path: str, before: Entry, head: Any = _NO_HEAD) -> str:
        """Record a file changed by a completed shell command; this never controls file access.

        ``before`` is the observed pre-command state. During overlapping shell activity,
        ``head`` can provide a conservative baseline so another worker's unrecorded edits
        are not silently attributed to this round. Ambiguity affects patch attribution only.
        """
        p = check_relpath(path)
        self.begin()
        pre = before
        baseline = before
        known = head is not _NO_HEAD and self.git
        if known:
            baseline = tuple(head) if head else None
            if (tuple(pre) if pre else None) != baseline:
                self._note_unrecorded(p)
        e = blob_entry(self.repo, p, store=False)
        if p not in self.base and (tuple(baseline) if baseline else None) == (tuple(e) if e else None):
            return "same"
        if p not in self.base:
            self.base[p] = list(baseline) if baseline else None
        self._see(p, e[1] if e else None)
        self._save()
        return "adopted"

    def close(self, n: int, summary: str = "", evidence: Optional[Dict[str, Any]] = None) -> Optional[Path]:
        """Write the round patch and summary, then clear the local snapshots.

        ``evidence`` is what the model said about the round. Failure leaves a note for
        ``jinx.py --export``; no project-file locks need releasing.
        """
        after: Dict[str, Entry] = {}
        out: Optional[Path] = None
        try:
            after = {p: blob_entry(self.repo, p, store=self.git) for p in self.base}
            self.last_touched = sorted(p for p, e in self.base.items() if (tuple(e) if e else None) != after[p])
            if self.git and self.base:
                before = {p: (tuple(e) if e else None) for p, e in self.base.items()}
                t0 = tree_from_entries(self.repo, self.tmp, before)
                t1 = tree_from_entries(self.repo, self.tmp, after)
                if t0 != t1:
                    flags = dict(self.notes)
                    out = write_round(self.s, self.repo, n, summary, t0, t1, flags, evidence, head=self.head)
        except (OSError, ValueError, MailError) as e:
            write_failed_round(self.s, n, e, self.last_touched or self.base)
            raise
        finally:
            self.base, self.notes, self.head = {}, {}, None
            self._save()
        return out


def patch_ref(office: Office, mbox_file: Path) -> Dict[str, Any]:
    """The refs entry that points at a round's .mbox inside the office, with its checksum."""
    data = mbox_file.read_bytes()
    record = read_record(mbox_file.with_suffix(".yaml"))
    return {"patch": str(mbox_file.relative_to(office.root)).replace(os.sep, "/"), "sha256": checksum(data),
            "size": len(data), "round": record.get("round"),
            "touches": [str(t) for t in (record.get("touches") or [])][:MAX_RECORDED_TOUCHES]}
