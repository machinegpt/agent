# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""mail - a daemonless local post office for AI agents, built from files only.

Several JINX sessions can run in one project at the same time. This module is what
keeps them from overwriting or ignoring each other: they exchange short messages,
announce who is working on what, and coordinate short-lived task operations.

Everything stored on disk is one of two formats:

    *.yaml    messages, presence cards, coordination claims, the record of a round
    *.mbox    the code of one round, as a mail message `git am` can apply (see "round files" below)

There is no database and no server process. The file system is the broker, and
four rules make it safe for any number of agents on one machine:

  1. ONE WRITER PER FILE. Mail is published as immutable, uniquely named files,
     mutable session metadata is updated by a read/modify/write under a
     cross-process OS lock (`card.yaml` and `mail.yaml` have separate locks).
  2. PUBLISH BY LINK. A file is written completely under a hidden temporary name
     and only then given its final name in a single atomic step, so a reader can
     never see half a message.
  3. CONSUME BY RENAME. The reader moves new/X to cur/X. If two readers race,
     exactly one rename succeeds.
  4. UNIQUE NAMES. time + sender + a session-wide reserved sequence. A
     cross-process sequence lock reserves disjoint blocks, so multiple editor
     processes sharing one session cannot allocate the same message id.

Layout under the office root (JINX uses .agent/ipc/):

    sessions/<sid>/card.yaml          presence: task, room, round, what it is doing, recently changed
                                      files, heartbeat, Vedic focus summary, editor fingerprint
    sessions/<sid>/.card.lock         serialises read/modify/write updates to the presence card
    sessions/<sid>/.mail-state.lock   serialises updates to awaiting/receipt progress in mail.yaml
    sessions/<sid>/.mail-ids/         immutable send journal: retry identity, audience, timestamp and TTL
    sessions/<sid>/.mail-sequence.lock reserves disjoint message-id sequence blocks across processes
    sessions/<sid>/.inbox-consume.lock serialises runtime/CLI consume and receipt creation
    sessions/<sid>/mail.yaml          what the session has been shown and outstanding response contracts
    sessions/<sid>/round.yaml         the round in progress: first-observed file snapshots for patch attribution
    sessions/<sid>/inbox/{new,cur,bad}/   mail for <sid>: many writers, one reader
    sessions/<sid>/outbox/            drafts the agent writes. The runner delivers
    sessions/.<sid>.mail-send.lock    serialises message-id preflight and publication for a sender
    sessions/<sid>/rounds/NNNN.mbox   the change of one round, as one mail message (`git am` applies it)
    sessions/<sid>/rounds/NNNN.yaml   its record: tree ids, checksum, files, flags, what the model said
    claims/<key>/<generation>.yaml    short-lived coordination claims

Dependencies: the standard library, pyyaml, pydantic and filelock (JINX already needs them).
"""
from __future__ import annotations

import email.utils
import hashlib
import logging
import math
import os
import re
import secrets
import shlex
import shutil
import stat
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from . import errors, prompts
from .config import (
    AGENT_DIR, PROTOCOL, MAX_YAML_BYTES, MAX_SUMMARY, MAX_UNREAD, TMP_MAX_AGE_S,
    DEFAULT_LEASE_S, DEFAULT_TTL_S, SEQ_BLOCK, MAX_SHOWN, DEDUP_WINDOW_S,
    BOARD_REFRESH_ROUNDS, MAX_BOARD, DOING_CHARS,
    MAX_RECORDED_TOUCHES, MAIL_SEEN_CAP, MAIL_FORCE_PURE_YAML,
    DEFAULT_FILE_LOCK_TIMEOUT_S, MAIL_NAMES_PREVIEW_LIMIT, MAIL_BLOB_MAX_BYTES,
    MAIL_SWEEP_CURRENT_AGE_S, MAIL_SWEEP_ARCHIVE_AGE_S,
    MAIL_DIGEST_LIMIT, MAIL_DIGEST_INLINE_CHARS, MAIL_INBOX_SCAN_LIMIT,
    MAIL_RECEIPT_RECOVERY_LIMIT, MAIL_SEND_LOCK_TIMEOUT_S,
    MAIL_SEQUENCE_LOCK_TIMEOUT_S, MAIL_INBOX_ENUMERATION_LIMIT,
    MAIL_ROUND_MBOX_MAX_BYTES,
    GIT_COMMAND_TIMEOUT_S,
)
from .locking import process_lock
from .fileops import read_bytes, replace_file
from .pathutil import is_link_or_reparse_point
from .timeutil import utc_timestamp_iso


















from pydantic import BaseModel, ValidationError
# --------------------------------------------------------------------------- mail_protocol (inlined)
# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.










import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from . import errors, prompts
from .config import (
    DEFAULT_TTL_S, MAIL_FORCE_PURE_YAML, MAX_SUMMARY, MAX_YAML_BYTES, PROTOCOL,
)
from .timeutil import utc_timestamp_iso
from .yamlutil import load_yaml_document, reject_duplicate_mapping_keys

# --------------------------------------------------------------------------- errors
class MailError(Exception):
    """Base class for everything this module raises on purpose."""


class UnknownSession(MailError):
    pass


class InvalidMail(MailError):
    """The YAML or its schema is wrong. The message is written for the agent that must fix it."""


KINDS = ("tell", "ask", "reply", "patch", "conflict", "ack", "nack")

_SID_RE = re.compile(r"^[a-z][a-z0-9]{2,31}$")
_MSGID_RE = re.compile(r"^[a-z][a-z0-9]{2,31}-[0-9]{1,9}$")
def utc_iso(t: Optional[float] = None) -> str:
    return utc_timestamp_iso(time.time() if t is None else t, timespec="seconds")


def parse_iso(s: str) -> float:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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
    """Always emit block sequences, compact flow lists violate the project YAML contract."""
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
    return ", ".join(out)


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
            raise ValueError(errors.ERROR_MESSAGES['mail.summary_must_be_a_string'])
        return " ".join(v.split()) if v is not None else v

    @field_validator("re", "thread")
    @classmethod
    def _msg_id(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not _MSGID_RE.match(v):
            raise ValueError(prompts.MAIL_MESSAGE_ID_INVALID.format(message_id=v))
        return v


class Envelope(BaseModel):
    """The stored form. Reading is lenient (unknown keys ignored) so a newer sender cannot
    make an older reader quarantine its mail, writing is strict (see Draft)."""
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
            raise ValueError(errors.ERROR_MESSAGES['mail.stored_message_recipients_must_be_unique'])
        return v

    @field_validator("summary")
    @classmethod
    def _summary_ok(cls, v: str) -> str:
        if not v.strip():
            raise ValueError(errors.ERROR_MESSAGES['mail.summary_must_not_be_empty'])
        return v

    @field_validator("sent")
    @classmethod
    def _sent_valid(cls, v: str) -> str:
        try:
            parse_iso(v)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(errors.ERROR_MESSAGES['mail.sent_must_be_a_utc_timestamp_in_yyyy_mm_ddthh_mm_ssz_forma']) from None
        return v

    @model_validator(mode="after")
    def _sender_stamp_matches(self) -> "Envelope":
        if not self.id.startswith(self.frm + "-"):
            raise ValueError(errors.ERROR_MESSAGES['mail.message_id_must_be_stamped_with_the_sender_session_id'])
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
    name: str            # inbox file basename (new/ or cur/)
    env: Envelope
    folder: str = "new"  # inbox/new or inbox/cur, used by CLI wait without re-parsing paths

    @property
    def id(self) -> str:
        return self.env.id


@dataclass
class Receipt:
    id: str
    targets: List[str] = field(default_factory=list)
    delivered: List[str] = field(default_factory=list)
    full: List[str] = field(default_factory=list)    # only when an operator explicitly configures an inbox cap
    stale: List[str] = field(default_factory=list)   # delivered, but that session's heartbeat has expired
    sent: Optional[str] = None                      # immutable timestamp shared by every retry
    ttl: Optional[int] = None                        # immutable lifetime shared by every retry


# Generic ask closure: a reply is a full answer, an ack or a nack a short one, and a tell
# resolves only when its summary starts with ``RESOLVED:``. ``needs: reply`` uses the
# stricter ``closes_work_ask`` contract below, so transport receipts never satisfy work.
CLOSING_KINDS = frozenset({"reply", "ack", "nack"})


def closes_ask(env: Any) -> bool:
    """Whether a message answers the ask it names in ``re`` (see :data:`CLOSING_KINDS`)."""
    if not str(getattr(env, "re", "") or ""):
        return False
    if str(getattr(env, "kind", "") or "") in CLOSING_KINDS:
        return True
    return str(getattr(env, "summary", "") or "").upper().startswith("RESOLVED:")


def closes_work_ask(env: Any) -> bool:
    """Whether a message fulfills a ``needs: reply`` work contract.

    A transport ``ack``/``nack`` proves receipt, not completion of the requested
    work. Only a substantive ``reply`` or an explicit ``RESOLVED:`` tell can close it.
    """
    if not str(getattr(env, "re", "") or ""):
        return False
    kind = str(getattr(env, "kind", "") or "")
    summary = str(getattr(env, "summary", "") or "")
    return kind == "reply" or (kind == "tell" and summary.upper().startswith("RESOLVED:"))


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
    receipts: List[Message] = field(default_factory=list)  # needs: ack messages to receipt after presentation

# --------------------------------------------------------------------------- mail_fs (inlined)
# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.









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

# --------------------------------------------------------------------------- mail_rounds (inlined)
# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.









import email.utils
import hashlib
import os
import re
import secrets
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from . import errors, prompts
from .config import (
    GIT_COMMAND_TIMEOUT_S, MAIL_BLOB_MAX_BYTES, MAIL_ROUND_MBOX_MAX_BYTES,
    MAIL_SEEN_CAP, MAX_RECORDED_TOUCHES, MAX_SUMMARY, PROTOCOL,
)
from .fileops import read_bytes


from .pathutil import is_link_or_reparse_point

Entry = Optional[Tuple[str, str]]  # (mode, blob id) of a file; None means absent.

# --------------------------------------------------------------------------- git helpers
def _git(repo: "str | Path", *args: str, env: Optional[Dict[str, str]] = None,
         check: bool = True, input: Optional[bytes] = None) -> subprocess.CompletedProcess:
    # core.autocrlf=false: the bytes of a diff are those of the files, whatever the checkout settings of the platform.
    # GIT_DIFF_OPTS (a person's `-u0` in their shell profile, say) is dropped for the same reason as diff.* settings
    # are overridden in round_diff: what a round records must not depend on whose machine it ran on.
    merged_env = {k: v for k, v in {**os.environ, **(env or {})}.items() if k != "GIT_DIFF_OPTS"}
    try:
        r = subprocess.run(["git", "-C", str(repo), "-c", "core.autocrlf=false", *args],
                           capture_output=True, env=merged_env, input=input,
                           timeout=GIT_COMMAND_TIMEOUT_S)
    except subprocess.TimeoutExpired as exc:
        raise MailError(errors.ERROR_MESSAGES['mail.git_command_timed_out_after_timeout_s_command'].format(timeout=GIT_COMMAND_TIMEOUT_S, command=' '.join(args[:3]))) from exc
    if check and r.returncode != 0:
        raise MailError(prompts.MAIL_GIT_COMMAND_FAILED.format(
            command=" ".join(args[:3]), error=r.stderr.decode(errors="replace").strip()[:300]
        ))
    return r



# --------------------------------------------------------------------------- round files: .mbox + .yaml
# A round that changed files leaves two files in the session's rounds/ folder, written together when the round
# closes. NNNN.mbox is the change, as one mail message in the layout `git format-patch` makes: `git am` applies it
# and makes a commit of it (subject: what the round tried, trailers: the session, the round and the flags below).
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
    a mail client) is still the round its record describes. One whose text changed is not. What is stored is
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
    """The .yaml record of a round, or {} when it is missing or cannot be read."""
    try:
        target = Path(path)
        if is_link_or_reparse_point(target) or not _is_regular_file(target):
            return {}
        data = load_yaml(read_bytes(target, 1_000_000), limit=1_000_000)
    except (OSError, ValueError, InvalidMail):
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
    """Write rounds/NNNN.mbox and rounds/NNNN.yaml for the change from tree ``t0`` to tree ``t1``. Returns the .mbox.

    ``head`` is the commit the project was at when the round began (a round can commit. HEAD as it is now would
    then already hold the change), "" when there was none. None means "not known", and the commit HEAD is at now is
    taken. The .mbox goes first and the .yaml last: a record is only there once the file it describes is.
    """
    diff, stat, touches = round_diff(repo, t0, t1)
    closed = time.time()
    summary = clean_text(summary)
    mbox = make_round_mbox(session.sid, n, summary, closed, t1, diff, stat, flags)
    if len(mbox) > MAIL_ROUND_MBOX_MAX_BYTES:
        raise MailError(errors.ERROR_MESSAGES['mail.round_mbox_exceeds_max_bytes'].format(
            size=len(mbox), limit=MAIL_ROUND_MBOX_MAX_BYTES,
        ))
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
    """(mode, blob id) of a working-tree file. None if absent.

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
            data = read_bytes(full, MAIL_BLOB_MAX_BYTES)
            return _file_mode(full), _blob_id(data)
        except (OSError, ValueError):
            return None
    blob = _git(repo, "hash-object", "-w", "--no-filters", "--", rel).stdout.decode().strip()
    return _file_mode(full), blob


def blob_bytes(repo: "str | Path", blob_id: str, limit: int = MAIL_BLOB_MAX_BYTES) -> Optional[bytes]:
    """The content of a stored blob. None when it is missing or larger than ``limit`` bytes."""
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


Entry = Optional[Tuple[str, str]]          # (mode, blob id) of a file. None when it does not exist


def head_entry(repo: "str | Path", rel: str) -> Entry:
    """(mode, blob id) of a file as committed in HEAD. None if it is not tracked there (or there is no HEAD)."""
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
        try:
            r = subprocess.run(["git", "-C", str(repo), "update-index", "-z", "--index-info"], input=records,
                               env=env, capture_output=True, timeout=GIT_COMMAND_TIMEOUT_S)
        except subprocess.TimeoutExpired as exc:
            raise MailError(errors.ERROR_MESSAGES['mail.git_update_index_timed_out_after_timeout_s'].format(timeout=GIT_COMMAND_TIMEOUT_S)) from exc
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

    SEEN_CAP = MAIL_SEEN_CAP       # paths remembered across rounds, oldest are forgotten first

    def __init__(self, session: Session, repo: "str | Path", tmp_dir: "str | Path"):
        self.s, self.repo, self.tmp = session, Path(repo), Path(tmp_dir)
        self.file = session.dir / "round.yaml"
        data: Dict[str, Any] = {}
        if self.file.exists():
            try:
                data = load_yaml(_read_mail_bytes(self.file)) or {}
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
        # and the script (sessions.before_batch). Private to this session. The others only see ``shell`` on its card.
        self.shell: Optional[Dict[str, Any]] = data["shell"] if isinstance(data.get("shell"), dict) else None
        self.started: str = data.get("started") or utc_iso()
        # The commit the project was at when this round began (see begin): what a round's files say it applies to.
        # None means not noted yet, while "" means noted with no commit yet.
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
        """Record a file changed by a completed shell command. This never controls file access.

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
        ``jinx.py --export``. No project-file locks need releasing.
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
    if is_link_or_reparse_point(mbox_file):
        raise MailError(errors.ERROR_MESSAGES['mail.round_patch_path_is_unsafe'])
    data = read_bytes(mbox_file, MAIL_BLOB_MAX_BYTES)
    record = read_record(mbox_file.with_suffix(".yaml"))
    return {"patch": str(mbox_file.relative_to(office.root)).replace(os.sep, "/"), "sha256": checksum(data),
            "size": len(data), "round": record.get("round"),
            "touches": [str(t) for t in (record.get("touches") or [])][:MAX_RECORDED_TOUCHES]}


logger = logging.getLogger("jinx.mail")

# Mail defaults are code-owned in config.py.
# Model-facing mail wording is owned by the built-in prompt catalog in prompts.py.


def _safe_int(value: Any, default: int = 0) -> int:
    """Parse optional on-disk integer metadata without leaking conversion errors."""
    if isinstance(value, bool):
        return default
    try:
        if isinstance(value, float) and not value.is_integer():
            return default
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
_INBOX_NAME_RE = re.compile(
    r"^(?P<stamp>[0-9]{19})-(?P<sender>[a-z][a-z0-9]{2,31})-"
    r"(?P<seq>[0-9]{1,9})\.yaml$"
)
_CLAIM_FILE_RE = re.compile(r"^[0-9]{8}\.yaml$")
_TMP_FILE_RE = re.compile(r"^\..*\.tmp$")
SESSION_STEP_LOCK_NAME = ".step.lock"  # legacy path retained for session layout validation
SESSION_SEQUENCE_LOCK_NAME = ".mail-sequence.lock"
SESSION_INBOX_LOCK_NAME = ".inbox-consume.lock"


def _inbox_name_identity(name: str) -> Optional[Tuple[int, str]]:
    """Return the ordered delivery stamp and message id encoded by an inbox filename."""
    match = _INBOX_NAME_RE.fullmatch(name) if isinstance(name, str) else None
    if match is None:
        return None
    return int(match.group("stamp")), f"{match.group('sender')}-{match.group('seq')}"


def session_step_lock_path(sessions_dir: Path, sid: str) -> Path:
    """A stable per-session lock outside the directory that archival renames.

    Keeping the lock beside the session directories is required on Windows: an
    open lock file inside a directory prevents that directory from being renamed.
    """
    if not isinstance(sid, str) or not _SID_RE.fullmatch(sid):
        raise ValueError(errors.ERROR_MESSAGES['mail.invalid_session_id'])
    return Path(sessions_dir) / f".{sid}.step.lock"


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
    """Fingerprint one draft for immutable message-id retry validation.

    This is not a cross-message deduplicator: independent sends with different
    ids remain distinct even when their text is identical. Volatile fields
    (``id``, ``sent``, ``ttl``) are excluded, recipients, content and refs remain.
    """
    raw = _signature_parts(to=draft.to, kind=draft.kind, summary=draft.summary, needs=draft.needs,
                           re=draft.re, thread=draft.thread, body=draft.body, refs=draft.refs)
    return sha256_hex(raw.encode("utf-8", "replace"))


def _envelope_signature(env: "Envelope") -> str:
    """Delivery-time signature, including the sender identity.

    Identical content from two sessions remains two independent messages. This
    helper is retained for diagnostics and legacy tooling, inbox uniqueness is
    enforced by immutable message ids, not content equality.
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


# --------------------------------------------------------------------------- the office
_COMMAND_OK = re.compile(r'[^"\x00-\x1f\x7f]+')      # it is printed inside resume="..." on a single line


def _host_shell() -> str:
    """Return the shell selected by the installed skill, with a safe platform fallback."""
    selected = os.environ.get("JINX_SHELL", "").strip().lower()
    if selected in ("bash", "powershell"):
        return selected
    if os.name == "nt":
        return "bash" if ("bash" in os.environ.get("SHELL", "").lower() or os.environ.get("MSYSTEM")) else "powershell"
    return "bash"


def _interpreter() -> str:
    """Quote this exact interpreter for the selected host shell. Never search PATH."""
    executable = os.path.abspath(sys.executable)
    shell = _host_shell()
    if shell == "powershell":
        return "& '" + executable.replace("'", "''") + "'"
    if os.name == "nt":
        drive, tail = os.path.splitdrive(executable)
        if drive:
            executable = f"/{drive[0].lower()}{tail.replace(chr(92), '/')}"
    return shlex.quote(executable)


def jinx_command(agent: str = ".agent") -> str:
    """The command the model is told to run JINX with, in every line and digest it reads.

    An editor that has JINX as a command of its own (Claude Code: the ``/jinx`` skill that ``jinx install`` writes)
    starts ``jinx.py`` with ``--via /jinx``, which sets ``JINX_CMD=/jinx`` for the process: the editor is then given
    its own command to resume a session, to look at another one (``--peek``) or to collect the rounds (``--export``).
    A run started directly names this exact CPython executable, rather than an arbitrary ``python`` found on PATH,
    so a resume cannot jump into a different environment. A ``JINX_CMD`` that cannot sit in such a line is ignored.
    """
    cmd = (os.environ.get("JINX_CMD") or "").strip()
    if cmd and _COMMAND_OK.fullmatch(cmd):
        return cmd
    # A worktree may not contain the install-generated `.agent/jinx.py` launcher.
    # Resolve it while the parent runtime is still in its installed project tree
    # and preserve that absolute path in host handoffs and resumed commands.
    agent_dir = Path(agent).expanduser()
    if not agent_dir.is_absolute():
        project_root = Path(os.environ.get("JINX_PROJECT_ROOT") or AGENT_DIR.parent).expanduser().resolve()
        agent_dir = project_root / agent_dir
    launcher = (agent_dir / "jinx.py").resolve(strict=False)
    launcher_text = str(launcher)
    shell = _host_shell()
    if shell == "powershell":
        quoted_launcher = "'" + launcher_text.replace("'", "''") + "'"
    else:
        if os.name == "nt":
            drive, tail = os.path.splitdrive(launcher_text)
            if drive:
                launcher_text = f"/{drive[0].lower()}{tail.replace(chr(92), '/')}"
        quoted_launcher = shlex.quote(launcher_text)
    return f"{_interpreter()} {quoted_launcher} --host-shell {_host_shell()}"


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
            raise MailError(errors.ERROR_MESSAGES['mail.ipc_office_root_must_not_be_a_symlink_or_reparse_point'])
        self.root.mkdir(parents=True, exist_ok=True)
        if is_link_or_reparse_point(self.root):
            raise MailError(errors.ERROR_MESSAGES['mail.ipc_office_root_must_be_a_real_directory'])
        self.sessions_dir.mkdir(exist_ok=True)
        self.claims_dir.mkdir(exist_ok=True)
        if (is_link_or_reparse_point(self.sessions_dir) or not self.sessions_dir.is_dir()
                or is_link_or_reparse_point(self.claims_dir) or not self.claims_dir.is_dir()):
            raise MailError(errors.ERROR_MESSAGES['mail.ipc_sessions_and_claims_directories_must_be_real_directori'])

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
                or is_link_or_reparse_point(self.claims_dir)
                or not self.root.is_dir()
                or not self.sessions_dir.is_dir()
                or not self.claims_dir.is_dir()
            ):
                return None
            if is_link_or_reparse_point(directory) or not directory.is_dir():
                return None
            directory.resolve(strict=True).relative_to(self.sessions_dir.resolve(strict=True))
            # The stable lock lives beside session directories and must not be
            # redirected independently of the session it protects.
            if (is_link_or_reparse_point(session_step_lock_path(self.sessions_dir, sid))
                    or is_link_or_reparse_point(self.sessions_dir / f".{sid}.mail-send.lock")):
                return None
            # Session operations use these fixed children for reads, atomic writes,
            # locks and mail delivery. A symlink in any of them can redirect an
            # otherwise valid session outside the IPC tree.
            children = (
                "inbox", "inbox/new", "inbox/cur", "inbox/bad", "inbox/tmp",
                "outbox", "outbox/sent", "outbox/rejected", "outbox/duplicates", "outbox/.tmp",
                "rounds", ".mail-ids",
                "card.yaml", "mail.yaml", "round.yaml", "JINX.yaml", "gate.yaml", "jinx_gate.token",
                "supervisor-control.yaml", "jinx_request.yaml", "jinx_response.yaml", "jinx_run_state.yaml",
                ".card.lock", ".mail-state.lock", ".outbox.lock", SESSION_STEP_LOCK_NAME,
                SESSION_SEQUENCE_LOCK_NAME, SESSION_INBOX_LOCK_NAME,
            )
            if any(is_link_or_reparse_point(directory / child) for child in children):
                return None
            directory_children = {
                "inbox", "inbox/new", "inbox/cur", "inbox/bad", "inbox/tmp",
                "outbox", "outbox/sent", "outbox/rejected", "outbox/duplicates", "outbox/.tmp",
                "rounds", ".mail-ids",
            }
            file_children = {
                "card.yaml", "mail.yaml", "round.yaml", "JINX.yaml", "gate.yaml", "jinx_gate.token",
                "supervisor-control.yaml", "jinx_request.yaml", "jinx_response.yaml", "jinx_run_state.yaml",
                ".card.lock", ".mail-state.lock", ".outbox.lock", SESSION_STEP_LOCK_NAME,
                SESSION_SEQUENCE_LOCK_NAME, SESSION_INBOX_LOCK_NAME,
            }
            if any((directory / child).exists() and not (directory / child).is_dir()
                   for child in directory_children):
                return None
            if any((directory / child).exists() and not (directory / child).is_file()
                   for child in file_children):
                return None
        except (OSError, RuntimeError, ValueError):
            return None
        return directory

    def new_session(self, task: str = "", *, sid: Optional[str] = None, editor: str = "",
                    lease_s: int = DEFAULT_LEASE_S, room: Optional[str] = None,
                    who: Optional[Sequence[str]] = None, extra: Optional[Dict[str, Any]] = None) -> "Session":
        """Create a session. ``room`` joins it to the team of another session (default: a room of its own),
        ``who`` is the fingerprint of the editor that starts it (see identity.py). ``extra`` are more fields of
        its first card (the lineage of a run that was started inside another one, see scope.py): they are there
        from the first moment the session exists, never added later."""
        if extra is not None and not isinstance(extra, dict):
            raise TypeError(errors.ERROR_MESSAGES['mail.extra_session_fields_must_be_a_mapping'])
        extra = dict(extra or {})
        if any(not isinstance(key, str) or not key or len(key) > 80 for key in extra):
            raise ValueError(errors.ERROR_MESSAGES['mail.extra_session_field_names_must_be_non_empty_strings_of_at'])
        if room is not None and (not isinstance(room, str) or not room.strip() or len(room) > 80):
            raise ValueError(errors.ERROR_MESSAGES['mail.room_must_be_a_non_empty_string_of_at_most_80_characters'])
        if who is not None and (isinstance(who, (str, bytes)) or not isinstance(who, Sequence)):
            raise ValueError(errors.ERROR_MESSAGES['mail.who_must_be_a_sequence_of_editor_fingerprint_tokens'])
        who_values = list(who or [])
        if any(not isinstance(item, str) or len(item) > 256 for item in who_values):
            raise ValueError(errors.ERROR_MESSAGES['mail.editor_fingerprint_tokens_must_be_strings_of_at_most_256_c'])
        reserved = {"id", "hb", "state", "round", "holds", "seq", "pid", "started", "room", "who", "who_n"}
        overlap = reserved.intersection(extra)
        if overlap:
            raise ValueError(errors.ERROR_MESSAGES['mail.extra_session_fields_cannot_override_reserved_fields'].format(fields=', '.join(sorted(overlap))))
        if isinstance(lease_s, bool) or not isinstance(lease_s, int) or lease_s <= 0:
            raise ValueError(errors.ERROR_MESSAGES['mail.lease_s_must_be_a_positive_integer'])
        if (
            is_link_or_reparse_point(self.root)
            or is_link_or_reparse_point(self.sessions_dir)
            or is_link_or_reparse_point(self.claims_dir)
            or not self.root.is_dir()
            or not self.sessions_dir.is_dir()
            or not self.claims_dir.is_dir()
        ):
            raise MailError(errors.ERROR_MESSAGES['mail.ipc_root_sessions_and_claims_directories_must_be_real_dire'])
        while True:
            cand = sid or "s" + secrets.token_hex(12)  # 96 random bits, starts with a letter and remains YAML-safe
            if not _SID_RE.match(cand):
                raise ValueError(prompts.MAIL_BAD_SESSION_ID.format(session_id=cand))
            try:
                os.mkdir(self.sessions_dir / cand)      # atomic: exactly one creator wins
            except FileExistsError:
                if sid:
                    raise MailError(prompts.MAIL_SESSION_EXISTS.format(session_id=sid)) from None
                continue
            s = Session(self, cand)
            try:
                s._make_dirs()
                s.beat(task=" ".join(str(task).split()), editor=str(editor)[:160], lease_s=lease_s, state="working",
                       round=0, holds={}, seq=0, pid=os.getpid(), started=utc_iso(), room=room or cand,
                       who=who_values[:32], who_n=1 if who_values else 0, **extra)
                return s
            except BaseException:
                shutil.rmtree(self.sessions_dir / cand, ignore_errors=True)
                raise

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
        except OSError:
            return []

    def _read_card(self, sid: str) -> Dict[str, Any]:
        directory = self._session_dir(sid)
        if directory is None:
            return {}
        path = directory / "card.yaml"
        if not path.exists():
            return {}
        try:
            data = load_yaml(_read_mail_bytes(path))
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
        if not isinstance(sid, str) or not _SID_RE.fullmatch(sid) or self._session_dir(sid) is None:
            return False
        c = card if card is not None else self.card(sid)
        if not c:
            # No card at all means no such session. A card that exists but could not be read (a
            # transient error) must not make a live session look dead and lose its claims.
            return (self.sessions_dir / sid / "card.yaml").exists()
        if c.get("state") in ("done", "fenced", "revoked"):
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
            for d in (base, base / "outbox", base / "outbox" / "rejected", base / "inbox" / "bad",
                      base / ".mail-ids"):
                sweep_tmp(d, True)                # an atomic_write killed between write and replace
            try:
                stats["expired"] += Session(self, sid).purge_expired(now=now)
            except (OSError, InvalidMail, ValueError):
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
            source = it if cap is None else islice(it, max(0, cap) * 4 + 1)
            count = 0
            for entry in source:
                if entry.is_file(follow_symlinks=False) and _INBOX_NAME_RE.fullmatch(entry.name):
                    count += 1
                    if cap is not None and count >= cap:
                        break
            return count
    except FileNotFoundError:
        return 0


# --------------------------------------------------------------------------- the board: who runs, doing what
def _short(text: Any, n: int) -> str:
    """One line of at most ``n`` characters. An ellipsis marks a cut."""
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
    return ", ".join(bits)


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
            out.append(f"{sid} " + ", ".join(bits))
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
        self._seq_lock = threading.RLock()
        self._last_ts = 0
        self._alive_cache: Dict[str, Tuple[float, bool]] = {}

    def _make_dirs(self) -> None:
        for d in (self.new, self.cur, self.bad, self.dir / "inbox" / "tmp", self.outbox,
                  self.outbox / "sent", self.outbox / "rejected", self.outbox / "duplicates",
                  self.outbox / ".tmp", self.rounds, self.dir / ".mail-ids"):
            d.mkdir(parents=True, exist_ok=True)
            if is_link_or_reparse_point(d) or not d.is_dir():
                raise MailError(errors.ERROR_MESSAGES['mail.session_directory_is_unsafe_path'].format(path=d))

    # -- presence -----------------------------------------------------------------
    def card(self) -> Dict[str, Any]:
        return self.office.card(self.sid)

    def beat(self, **fields: Any) -> Dict[str, Any]:
        """Refresh this session card without losing concurrent updates from another process.

        Most card writes come from the session's own step, but handoff and recovery
        paths can update a peer's card from a different process. Serialize the entire
        read/merge/write transaction. An atomic replace alone only prevents torn YAML.
        A field given as None is removed.
        """
        if self.office._session_dir(self.sid) is None:
            raise UnknownSession(prompts.MAIL_SESSION_UNKNOWN.format(session_id=self.sid))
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
        try:
            self.release_all()
        except (OSError, MailError, TimeoutError) as exc:
            logger.warning(errors.LOG_MESSAGES['mail.close_claims_release_failed'], self.sid, exc)
        self.beat(state="done", **fields)

    # -- sending ------------------------------------------------------------------
    def _next_seq(self) -> int:
        """Return a session-unique sequence, even when two editor processes send at once.

        The card's ``seq`` is a persisted high-water mark. Reserving a block under a
        separate process lock means one process can allocate several IDs cheaply while
        another editor cannot reserve the same block. A crash only wastes unused values.
        """
        with self._seq_lock:
            if self._seq >= self._seq_reserved:
                lock_path = self.dir / SESSION_SEQUENCE_LOCK_NAME
                with process_lock(lock_path, MAIL_SEQUENCE_LOCK_TIMEOUT_S, create_parent=False) as held:
                    if not held:
                        raise TimeoutError(prompts.MAIL_SEQUENCE_LOCK_TIMEOUT)
                    # Re-read after acquiring the inter-process lock: another process may
                    # have reserved a newer block since this Session object was created.
                    card_seq = _safe_int(self.card().get("seq", 0))
                    base = max(0, card_seq, self._seq, self._seq_reserved)
                    if base >= 999_999_999:
                        raise MailError(prompts.MAIL_SEQUENCE_EXHAUSTED)
                    reserved = min(999_999_999, base + max(1, SEQ_BLOCK))
                    if reserved <= base:
                        raise MailError(prompts.MAIL_SEQUENCE_RESERVATION_STALLED)
                    self.beat(seq=reserved)
                    self._seq = base
                    self._seq_reserved = reserved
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
        self._register_awaiting(receipt, draft)
        return receipt

    def _register_awaiting(self, receipt: Receipt, draft: Draft) -> bool:
        """Persist the response contract for a fully delivered ask/receipt request.

        ``needs: reply`` is satisfied by the first valid response from an intended
        recipient. ``needs: ack`` is a transport-level barrier and remains pending
        until every intended recipient has committed the message to its editor request.
        Existing progress survives idempotent outbox retries.
        """
        if draft.needs not in ("ack", "reply") or receipt.full or not receipt.targets:
            return False
        targets = list(receipt.targets)
        sent = receipt.sent or utc_iso()

        def update(state: Dict[str, Any]) -> bool:
            awaiting = state.get("awaiting") if isinstance(state.get("awaiting"), dict) else {}
            old = awaiting.get(receipt.id)
            received: Dict[str, Any] = {}
            reminders = 0
            last_nudge = None
            if isinstance(old, dict) and old.get("to") == targets and old.get("expects", "reply") == draft.needs:
                raw_received = old.get("received")
                if isinstance(raw_received, dict):
                    received = {sid: value for sid, value in raw_received.items() if sid in targets}
                reminders = max(0, _safe_int(old.get("reminders"), 0))
                last_nudge = old.get("last_nudge")
            info: Dict[str, Any] = {
                "id": receipt.id, "to": targets, "expects": draft.needs,
                "summary": str(draft.summary or "")[:160], "sent": sent,
                "reminders": reminders,
            }
            if received:
                info["received"] = received
            if isinstance(last_nudge, str):
                info["last_nudge"] = last_nudge
            if old == info:
                return False
            awaiting[receipt.id] = info
            state["awaiting"] = awaiting
            return True

        try:
            if not self.update_mail_state(update):
                logger.warning(errors.LOG_MESSAGES['mail.state_lock_acquire_failed'], self.sid)
                return False
            return True
        except (OSError, InvalidMail, TimeoutError) as exc:
            logger.warning(errors.LOG_MESSAGES['mail.not_update_awaiting_mail'], exc)
            return False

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
                    new_dir is None or is_link_or_reparse_point(inbox_dir)
                    or is_link_or_reparse_point(new_dir) or not new_dir.is_dir()
                ):
                    known = ", ".join(s for s in self.office.session_ids() if s != self.sid) or "none"
                    raise UnknownSession(errors.ERROR_MESSAGES["sessions.no_session"].format(session=x, known=known))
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
        if self.office._session_dir(self.sid) is None:
            raise InvalidMail(errors.ERROR_MESSAGES['mail.cannot_send_mail_from_an_unsafe_session_directory'])
        lock_path = self.office.sessions_dir / f".{self.sid}.mail-send.lock"
        with process_lock(lock_path, MAIL_SEND_LOCK_TIMEOUT_S) as held:
            if not held:
                # A temporary lock timeout must leave an outbox draft retryable.
                raise TimeoutError(prompts.MAIL_SEND_LOCK_TIMEOUT)
            return self._deliver_locked(draft, id=id, retry=retry)

    def _message_id_record_path(self, msg_id: str) -> Path:
        if (not isinstance(msg_id, str) or not _MSGID_RE.fullmatch(msg_id)
                or not msg_id.startswith(self.sid + "-")):
            raise InvalidMail(prompts.MAIL_BAD_MESSAGE_ID.format(message_id=msg_id))
        records = self.dir / ".mail-ids"
        try:
            records.mkdir(exist_ok=True)
        except OSError as exc:
            raise InvalidMail(prompts.MAIL_ID_RECORD_DIR_FAILED.format(error=exc)) from None
        if is_link_or_reparse_point(records) or not records.is_dir():
            raise InvalidMail(prompts.MAIL_ID_RECORD_DIR_UNSAFE)
        path = records / f"{msg_id}.yaml"
        if is_link_or_reparse_point(path):
            raise InvalidMail(prompts.MAIL_ID_RECORD_PATH_UNSAFE.format(message_id=msg_id))
        return path

    def _existing_message_copies(self, msg_id: str) -> List[Envelope]:
        """Find legacy copies across the office when a pre-journal send is retried."""
        found: List[Envelope] = []
        for recipient in self.office.session_ids():
            inbox = self.office.sessions_dir / recipient / "inbox"
            found.extend(_messages_with_id(inbox / "new", msg_id))
            found.extend(_messages_with_id(inbox / "cur", msg_id))
        return found

    def _load_message_id_record(self, path: Path, msg_id: str, draft: Draft) -> Optional[Dict[str, Any]]:
        try:
            raw = read_bytes(path, 16384)
        except FileNotFoundError:
            return None
        except ValueError as exc:
            raise InvalidMail(prompts.MAIL_ID_RECORD_INVALID.format(message_id=msg_id, error=exc)) from None
        try:
            record = load_yaml(raw)
        except Exception as exc:
            raise InvalidMail(prompts.MAIL_ID_RECORD_INVALID.format(message_id=msg_id, error=exc)) from None
        signature = _message_payload_signature(draft)
        if (not isinstance(record, dict) or record.get("id") != msg_id
                or record.get("signature") != signature):
            raise InvalidMail(prompts.MAIL_ID_CONTENT_MISMATCH.format(message_id=msg_id))
        return record

    def _reserve_message_id(
        self, path: Path, msg_id: str, draft: Draft, targets: Sequence[str], sent: str,
    ) -> Dict[str, Any]:
        """Persist immutable audience and expiry before the first copy becomes visible.

        The old record held only a content signature. That was enough to detect id reuse,
        but not enough to make retries deterministic: a retry could renew TTL or expand a
        dynamic ``room``/``*`` audience. New records pin both values for the lifetime of
        this message. The loader below migrates old signature-only records on first retry.
        """
        record = {
            "version": 1,
            "id": msg_id,
            "signature": _message_payload_signature(draft),
            "targets": list(targets),
            "sent": sent,
            "ttl": int(draft.ttl),
        }
        try:
            _write_new(path, dump_yaml(record).encode("utf-8"), self.office.fsync)
        except FileExistsError:
            loaded = self._load_message_id_record(path, msg_id, draft)
            if loaded is None:
                raise InvalidMail(prompts.MAIL_ID_RECORD_GONE.format(message_id=msg_id))
            return loaded
        except OSError as exc:
            raise InvalidMail(prompts.MAIL_ID_RESERVATION_FAILED.format(message_id=msg_id, error=exc)) from None
        return record

    def _legacy_delivery_record(
        self, msg_id: str, draft: Draft, record: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Upgrade a signature-only record, using an already-published envelope if present."""
        dynamic = any(target in ("room", "*") for target in draft.to)
        expected = _message_payload_signature(draft, () if dynamic else draft.to)
        copies = self._existing_message_copies(msg_id)
        if copies:
            first = copies[0]
            if any(
                _message_payload_signature(env, () if dynamic else env.to) != expected
                or env.to != first.to or env.sent != first.sent or env.ttl != first.ttl
                for env in copies
            ):
                raise InvalidMail(prompts.MAIL_ID_LEGACY_CONFLICT.format(message_id=msg_id))
            targets, sent, ttl = list(first.to), first.sent, first.ttl
        else:
            targets, sent, ttl = self._resolve(draft.to), utc_iso(), draft.ttl
        upgraded = {
            "version": 1, "id": msg_id, "signature": record["signature"],
            "targets": targets, "sent": sent, "ttl": int(ttl),
        }
        atomic_write(self._message_id_record_path(msg_id), dump_yaml(upgraded), self.office.fsync)
        return upgraded

    def _deliver_locked(self, draft: Draft, id: Optional[str] = None,
                        retry: Optional[bool] = None) -> Receipt:
        retry = (id is not None) if retry is None else bool(retry)
        msg_id = id if id is not None else f"{self.sid}-{self._next_seq()}"
        path = self._message_id_record_path(msg_id)
        record = self._load_message_id_record(path, msg_id, draft)

        if record is not None and not retry:
            raise InvalidMail(prompts.MAIL_ID_ALREADY_EXISTS.format(message_id=msg_id))

        if record is None:
            # Recover a message sent by an older runtime before creating a new journal.
            dynamic = any(target in ("room", "*") for target in draft.to)
            expected = _message_payload_signature(draft, () if dynamic else draft.to)
            copies = self._existing_message_copies(msg_id) if id is not None else []
            if copies:
                first = copies[0]
                if any(
                    _message_payload_signature(env, () if dynamic else env.to) != expected
                    or env.to != first.to or env.sent != first.sent or env.ttl != first.ttl
                    for env in copies
                ):
                    raise InvalidMail(prompts.MAIL_ID_COPY_CONFLICT.format(message_id=msg_id))
                targets, sent, ttl = list(first.to), first.sent, first.ttl
            else:
                targets, sent, ttl = self._resolve(draft.to), utc_iso(), draft.ttl
            record = self._reserve_message_id(path, msg_id, draft, targets, sent)
        elif record.get("version") != 1:
            record = self._legacy_delivery_record(msg_id, draft, record)

        targets = record.get("targets")
        sent = record.get("sent")
        ttl = record.get("ttl")
        if (not isinstance(targets, list) or any(not isinstance(s, str) or not _SID_RE.fullmatch(s) for s in targets)
                or len(set(targets)) != len(targets) or not isinstance(sent, str)
                or isinstance(ttl, bool) or not isinstance(ttl, int) or ttl < 10 or ttl > 7 * 86400):
            raise InvalidMail(prompts.MAIL_ID_RECORD_INVALID.format(
                message_id=msg_id, error=prompts.MAIL_ID_RECORD_FIELDS_INVALID))
        try:
            expires_at = parse_iso(sent) + ttl
        except (TypeError, ValueError, OverflowError):
            raise InvalidMail(prompts.MAIL_ID_RECORD_INVALID.format(
                message_id=msg_id, error=prompts.MAIL_ID_SEND_TIMESTAMP_INVALID)) from None
        if expires_at <= time.time():
            raise InvalidMail(prompts.MAIL_RETRY_EXPIRED.format(message_id=msg_id, expires=utc_iso(expires_at)))

        # Do not rebuild the envelope on retries: every recipient receives exactly the
        # same immutable message, and the TTL can never be renewed by an outbox replay.
        if not targets:
            return Receipt(id=msg_id, targets=[], sent=sent, ttl=ttl)
        env = Envelope(id=msg_id, frm=self.sid, to=targets, kind=draft.kind, needs=draft.needs, re=draft.re,
                       thread=draft.thread, sent=sent, ttl=ttl, summary=draft.summary,
                       body=draft.body, refs=draft.refs)
        data = env.to_yaml().encode("utf-8")
        if len(data) > MAX_YAML_BYTES:
            raise InvalidMail(prompts.MAIL_MESSAGE_TOO_LARGE.format(size=len(data), limit=MAX_YAML_BYTES))

        retry_targets: Set[str] = set()
        # Preflight every copy before publishing anything. The inbox file name is
        # an index. The envelope id and payload remain the authoritative identity.
        for recipient in targets:
            inbox = self.office.sessions_dir / recipient / "inbox"
            existing = _messages_with_id(inbox / "new", msg_id) + _messages_with_id(inbox / "cur", msg_id)
            if not existing:
                continue
            if not retry:
                raise InvalidMail(prompts.MAIL_ID_ALREADY_EXISTS.format(message_id=msg_id))
            if any(
                existing_env.to != targets
                or _message_payload_signature(existing_env, () if any(x in ("room", "*") for x in draft.to)
                                               else existing_env.to)
                   != _message_payload_signature(draft, () if any(x in ("room", "*") for x in draft.to)
                                                 else targets)
                or existing_env.sent != sent or existing_env.ttl != ttl
                for existing_env in existing
            ):
                raise InvalidMail(prompts.MAIL_ID_CONTENT_MISMATCH.format(message_id=msg_id))
            retry_targets.add(recipient)

        receipt = Receipt(id=msg_id, targets=list(targets), sent=sent, ttl=ttl)
        staging = self.outbox / ".tmp" / _tmp_name()
        _write_new(staging, data, self.office.fsync)
        try:
            for recipient in targets:
                recipient_dir = self.office._session_dir(recipient)
                if recipient_dir is None:
                    raise UnknownSession(errors.ERROR_MESSAGES["sessions.no_session"].format(session=recipient, known="none"))
                inbox = recipient_dir / "inbox"
                new_dir = inbox / "new"
                if (is_link_or_reparse_point(inbox) or is_link_or_reparse_point(new_dir)
                        or not inbox.is_dir() or not new_dir.is_dir()):
                    raise UnknownSession(errors.ERROR_MESSAGES["sessions.no_session"].format(session=recipient, known="none"))
                if recipient in retry_targets:
                    receipt.delivered.append(recipient)
                    continue
                if self.office.max_unread is not None and _count_capped(
                    inbox / "new", self.office.max_unread
                ) >= self.office.max_unread:
                    receipt.full.append(recipient)
                    continue
                name = f"{self._stamp():019d}-{msg_id}.yaml"
                linked = link_new(staging, new_dir / name, exclusive=False)
                if not linked:
                    raced = _messages_with_id(new_dir, msg_id) + _messages_with_id(inbox / "cur", msg_id)
                    if (not retry or not raced or any(
                        existing_env.to != targets or existing_env.sent != sent or existing_env.ttl != ttl
                        or _message_payload_signature(existing_env, () if any(x in ("room", "*") for x in draft.to)
                                                       else existing_env.to)
                           != _message_payload_signature(draft, () if any(x in ("room", "*") for x in draft.to)
                                                         else targets)
                        for existing_env in raced
                    )):
                        raise InvalidMail(prompts.MAIL_ID_RACE_CONFLICT.format(message_id=msg_id))
                receipt.delivered.append(recipient)
                if not self._recipient_alive(recipient):
                    receipt.stale.append(recipient)
        finally:
            _unlink(staging)
        return receipt

    def flush_outbox(self) -> List[Tuple[str, bool, str]]:
        """Serialize and deliver every draft in this session's outbox."""
        if self.office._session_dir(self.sid) is None:
            logger.warning(errors.LOG_MESSAGES['mail.unsafe_outbox_flush_refused'], self.sid)
            return []
        lock_path = self.dir / ".outbox.lock"
        with process_lock(lock_path, DEFAULT_FILE_LOCK_TIMEOUT_S, create_parent=False) as held:
            if not held:
                logger.warning(errors.LOG_MESSAGES['mail.outbox_lock_acquire_failed'], self.sid)
                return []
            return self._flush_outbox_locked()

    def _flush_outbox_locked(self) -> List[Tuple[str, bool, str]]:
        """Deliver every draft the agent wrote into its outbox. Report each outcome.

        The agent only needs file_write to send mail. A draft that fails validation is moved
        to outbox/rejected/ with the reason, so the agent gets an exact error to fix.
        """
        # A crash can occur after inbox/new -> inbox/cur and before the automatic
        # receipt draft is created. Recover those drafts before enumerating outbox.
        self._recover_ack_receipts()
        results: List[Tuple[str, bool, str]] = []
        drafts = [p for p in _files(self.outbox) if p.name.endswith(".yaml")]
        def draft_order(path: Path) -> Tuple[int, str]:
            try:
                info = path.stat(follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode):
                    return (2**63 - 1, path.name)
                return (info.st_mtime_ns, path.name)
            except OSError:
                return (2**63 - 1, path.name)
        drafts.sort(key=draft_order)
        # A draft that stays in the outbox (a full inbox, a failing disk) is tried again, and must go out
        # under the id of its first attempt: with a new one, everybody who already has the message would
        # get it again. The id is kept in the mail state, which survives the process, and is saved before
        # the first copy goes out. A draft is identified by its name and content, so one that the agent
        # has rewritten meanwhile is a new message.
        pending_raw = self._mail_state().get("pending")
        stored: Dict[str, str] = {}
        if isinstance(pending_raw, dict):
            for key, value in pending_raw.items():
                if (isinstance(key, str) and len(key) <= 512 and isinstance(value, str)
                        and _MSGID_RE.fullmatch(value)):
                    stored[key] = value
        contents: Dict[Path, Tuple[str, bytes]] = {}
        for p in drafts:
            try:
                raw = _read_mail_bytes(p)
            except OSError:
                continue
            except InvalidMail as exc:
                rejected = self.outbox / "rejected" / p.name
                try:
                    if not is_link_or_reparse_point(p) and not is_link_or_reparse_point(rejected):
                        replace_file(p, rejected)
                        _annotate(rejected, errors.RUNTIME_NOTICES["mail.rejected_annotation"].format(error=exc))
                except OSError:
                    pass
                results.append((p.name, False, str(exc)))
                continue
            contents[p] = (f"{p.name}:{sha256_hex(raw)[:12]}", raw)
        # Only what is still in the outbox, exactly as it was written, can be a retry.
        pending = {k: v for k, v in stored.items() if k in {key for key, _ in contents.values()}}
        updates: List[Tuple[Receipt, Draft]] = []
        for p in drafts:
            if p not in contents:
                continue
            key, raw = contents[p]
            try:
                draft = parse_draft(raw)
                draft_re = draft.re
                # Distinct outbox files are distinct messages, even when their text
                # is identical. Retries are deduplicated by the durable message id,
                # never by content: repeated status lines can be meaningful events.
                again = key in pending
                if not again:
                    pending[key] = f"{self.sid}-{self._next_seq()}"
                    self._save_pending(pending)
                receipt = self.deliver(draft, id=pending[key], retry=again)
            except OSError as e:                  # disk full, permissions: keep the draft and try again later
                results.append((p.name, False, errors.RUNTIME_NOTICES["mail.delivery_failed"].format(
                    error=e.strerror or e)))
                continue
            except (InvalidMail, UnknownSession) as e:
                pending.pop(key, None)
                replace_file(p, self.outbox / "rejected" / p.name)
                _annotate(self.outbox / "rejected" / p.name,
                          errors.RUNTIME_NOTICES["mail.rejected_annotation"].format(error=e))
                results.append((p.name, False, str(e)))
                continue
            if receipt.full:
                results.append((p.name, False, errors.RUNTIME_NOTICES["mail.inbox_full"].format(
                    targets=", ".join(receipt.full))))
                continue
            pending.pop(key, None)
            dest = self._sent_dest(p.name)
            replace_file(p, dest)
            updates.append((receipt, draft))
            results.append((p.name, True, errors.RUNTIME_NOTICES["mail.delivery_success"].format(
                message_id=receipt.id, recipients=", ".join(receipt.delivered) or "nobody")))
            summary = " ".join(str(getattr(draft, "summary", "") or "").split())
            if draft_re and (draft.kind in ("reply", "ack", "nack") or summary.upper().startswith("RESOLVED:")):
                self._ack_by_id(draft_re)            # answering/resolving closes the thread for this session
        if pending != stored:
            self._save_pending(pending)
        # Register only completed deliveries. A partially full group stays in the
        # outbox, so its awaiting contract is created only after every target has a copy.
        for receipt, draft in updates:
            self._register_awaiting(receipt, draft)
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
        """Remember tried outbox draft ids without clobbering concurrent awaiting updates."""
        def update(state: Dict[str, Any]) -> bool:
            if pending:
                if state.get("pending") == pending:
                    return False
                state["pending"] = dict(pending)
                return True
            return state.pop("pending", None) is not None

        if not self.update_mail_state(update):
            raise TimeoutError(errors.ERROR_MESSAGES['mail.could_not_acquire_mail_state_lock_while_saving_pending_dra'])

    def _ack_by_id(self, msg_id: str) -> None:
        suffix = f"-{msg_id}.yaml"
        try:
            names = [e.name for e in os.scandir(self.new) if e.name.endswith(suffix)]
        except FileNotFoundError:
            return
        self.ack(names)

    # -- receiving ----------------------------------------------------------------
    def _read_inbox_entry(self, folder: str, name: str, now: float) -> Optional[Message]:
        """Read and validate one inbox entry, invalid files are quarantined in place."""
        identity = _inbox_name_identity(name)
        if identity is None:
            return None
        directory = self.new if folder == "new" else self.cur
        path = directory / name
        if is_link_or_reparse_point(path):
            _unlink(path)
            return None
        if not _is_regular_file(path):
            return None
        try:
            env = parse_envelope(_read_mail_bytes(path))
        except OSError:
            return None                         # another process may have consumed it
        except InvalidMail as exc:
            self._quarantine(name, str(exc), folder=folder)
            return None
        _stamp, filename_id = identity
        if filename_id != env.id or not env.id.startswith(env.frm + "-"):
            self._quarantine(name, prompts.MAIL_MESSAGE_FILENAME_MISMATCH.format(
                filename_id=filename_id, message_id=env.id), folder=folder)
            return None
        try:
            expired = env.expires_at <= now
        except (TypeError, ValueError, OverflowError):
            self._quarantine(name, prompts.MAIL_EXPIRY_TIMESTAMP_INVALID, folder=folder)
            return None
        if expired:
            _unlink(path)
            return None
        return Message(name=name, env=env, folder=folder)

    def _scan_inbox(
        self, *, folders: Sequence[str] = ("new", "cur"), now: Optional[float] = None,
        limit: Optional[int] = None,
    ) -> List[Message]:
        """Canonical bounded scanner shared by runtime, CLI wait and housekeeping.

        ``cur`` is indexed before ``new`` so an already-consumed copy wins when a
        duplicate id is found. Content equality is deliberately not deduplication:
        independent messages may carry the same status text and still be distinct.
        """
        if self.office._session_dir(self.sid) is None:
            raise InvalidMail(prompts.MAIL_INBOX_SESSION_UNSAFE)
        timestamp = time.time() if now is None else _finite_float(now, float("nan"))
        if not math.isfinite(timestamp):
            raise ValueError(prompts.MAIL_SCAN_TIMESTAMP_INVALID)
        selected = list(dict.fromkeys(folders))
        if any(folder not in ("new", "cur") for folder in selected):
            raise ValueError(prompts.MAIL_SCAN_FOLDERS_INVALID)
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
            raise ValueError(errors.ERROR_MESSAGES["fileops.limit_must_be_a_non_negative_integer_or_none"])

        # Always index current mail first, even if the caller only requests unread
        # messages. Otherwise a stale duplicate in new/ could be exposed again.
        scan_order = ["cur", "new"] if "new" in selected else ["cur"]
        seen: Dict[str, Envelope] = {}
        found: List[Tuple[int, Message]] = []
        for folder in scan_order:
            directory = self.cur if folder == "cur" else self.new
            try:
                # Bound directory enumeration separately from the number of files
                # opened and parsed. Sorting is limited to this bounded candidate set.
                with os.scandir(directory) as entries:
                    names = sorted(
                        entry.name for entry in islice(entries, MAIL_INBOX_ENUMERATION_LIMIT)
                        if _INBOX_NAME_RE.fullmatch(entry.name)
                    )
            except OSError:
                continue
            # Keep the oldest unread mail, but for read mail retain the newest
            # identities among the bounded sample: only recent cur/ copies can
            # suppress a still-live retry.
            if len(names) > MAIL_INBOX_SCAN_LIMIT:
                names = names[:MAIL_INBOX_SCAN_LIMIT] if folder == "new" else names[-MAIL_INBOX_SCAN_LIMIT:]
            for name in names:
                message = self._read_inbox_entry(folder, name, timestamp)
                if message is None:
                    continue
                previous = seen.get(message.env.id)
                if previous is not None:
                    why = (
                        prompts.MAIL_MESSAGE_ID_CONFLICT.format(message_id=message.env.id)
                        if (previous.sent != message.env.sent
                            or _message_payload_signature(previous, previous.to)
                               != _message_payload_signature(message.env, message.env.to))
                        else prompts.MAIL_DUPLICATE_MESSAGE_ID.format(message_id=message.env.id)
                    )
                    self._quarantine(name, why, folder=folder)
                    continue
                seen[message.env.id] = message.env
                if folder in selected:
                    stamp, _msg_id = _inbox_name_identity(name) or (0, "")
                    found.append((stamp, message))
        found.sort(key=lambda pair: (pair[0], pair[1].env.id))
        messages = [message for _stamp, message in found]
        if limit is not None:
            messages = messages[:limit]
        return messages

    def scan_inbox(
        self, *, folders: Sequence[str] = ("new", "cur"), now: Optional[float] = None,
        limit: Optional[int] = None,
    ) -> List[Message]:
        """Return validated, unexpired mail from the requested folders in delivery order."""
        return self._scan_inbox(folders=folders, now=now, limit=limit)

    def purge_expired(self, now: Optional[float] = None) -> int:
        """Remove expired new/cur mail using the same timestamp rule as every reader."""
        timestamp = time.time() if now is None else _finite_float(now, float("nan"))
        if not math.isfinite(timestamp):
            raise ValueError(prompts.MAIL_SCAN_TIMESTAMP_INVALID)
        removed = 0
        for folder in ("new", "cur"):
            directory = self.new if folder == "new" else self.cur
            try:
                with os.scandir(directory) as entries:
                    names = sorted(
                        entry.name for entry in islice(entries, MAIL_INBOX_ENUMERATION_LIMIT)
                        if _INBOX_NAME_RE.fullmatch(entry.name)
                    )
            except OSError:
                continue
            for name in names[:MAIL_INBOX_SCAN_LIMIT]:
                identity = _inbox_name_identity(name)
                if identity is None:
                    continue
                path = directory / name
                if is_link_or_reparse_point(path) or not _is_regular_file(path):
                    continue
                try:
                    env = parse_envelope(_read_mail_bytes(path))
                    if identity[1] != env.id:
                        continue
                    expired = env.expires_at <= timestamp
                except (OSError, InvalidMail, TypeError, ValueError, OverflowError):
                    continue
                if expired:
                    _unlink(path)
                    removed += 1
        return removed

    def receive(self, limit: Optional[int] = None, now: Optional[float] = None) -> List[Message]:
        """Return unread mail. Reading does not consume, call ack after acting on it."""
        messages = self.scan_inbox(folders=("cur", "new"), now=now)
        unread = [message for message in messages if message.folder == "new"]
        if limit is None:
            return unread
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(errors.ERROR_MESSAGES["fileops.limit_must_be_a_non_negative_integer_or_none"])
        return unread[:max(0, limit)]

    def _quarantine(self, name: str, why: str, folder: str = "new") -> None:
        if folder not in ("new", "cur") or not isinstance(name, str) or not _INBOX_NAME_RE.fullmatch(name):
            return
        try:
            source_dir = self.new if folder == "new" else self.cur
            if (is_link_or_reparse_point(source_dir) or is_link_or_reparse_point(self.bad)
                    or not source_dir.is_dir() or not self.bad.is_dir()):
                return
            source = source_dir / name
            destination = self.bad / name
            if is_link_or_reparse_point(source) or is_link_or_reparse_point(destination):
                return
            replace_file(source, destination)
            _annotate(destination, f"set aside: {why}")
        except OSError:
            pass

    def _receipt_draft_path(self, message_id: str) -> Path:
        token = hashlib.sha256(message_id.encode("utf-8", "replace")).hexdigest()[:24]
        return self.outbox / f"receipt-{token}.yaml"

    def _queue_receipt(self, message: Message) -> bool:
        """Create one durable outbox draft for a needs: ack message, idempotently."""
        env = message.env
        if env.needs != "ack":
            return False
        path = self._receipt_draft_path(env.id)
        for folder in (self.outbox, self.outbox / "sent", self.outbox / "duplicates",
                      self.outbox / "rejected"):
            candidate = folder / path.name
            if is_link_or_reparse_point(candidate):
                raise InvalidMail(prompts.MAIL_RECEIPT_PATH_UNSAFE.format(name=candidate.name))
            if candidate.exists():
                try:
                    draft = parse_draft(_read_mail_bytes(candidate))
                except Exception as exc:
                    raise InvalidMail(prompts.MAIL_RECEIPT_VERIFY_FAILED.format(name=candidate.name, error=exc)) from None
                if draft.kind != "ack" or draft.re != env.id or draft.to != [env.frm]:
                    raise InvalidMail(prompts.MAIL_RECEIPT_NAME_COLLISION.format(message_id=env.id))
                return False
        draft = Draft(
            to=[env.frm], kind="ack",
            summary=prompts.MAIL_RECEIPT_SUMMARY.format(message_id=env.id, recipient=self.sid),
            re=env.id,
            body={"receipt": "read", "recipient": self.sid, "message_id": env.id},
        )
        data = dump_yaml(draft.model_dump(exclude_none=True, exclude_defaults=True)).encode("utf-8")
        try:
            _write_new(path, data, self.office.fsync)
            return True
        except FileExistsError:
            # Another editor may have acknowledged the same message at the same time.
            return self._queue_receipt(message)

    def _recover_ack_receipts(self) -> int:
        """Repair the crash window between moving mail to cur/ and queuing its receipt."""
        recovered = 0
        # Scan a bounded window, but apply the recovery quota to newly recreated
        # receipts, not to already-completed entries. Otherwise the same first N
        # messages (whose receipts are already in sent/) would starve later gaps.
        messages = self.scan_inbox(folders=("cur",), limit=MAIL_INBOX_SCAN_LIMIT)
        for message in messages:
            try:
                if self._queue_receipt(message):
                    recovered += 1
                    if recovered >= MAIL_RECEIPT_RECOVERY_LIMIT:
                        break
            except (OSError, InvalidMail) as exc:
                logger.warning(errors.LOG_MESSAGES['mail.receipt_recovery_failed'], self.sid, message.env.id, exc)
        return recovered

    def ack(
        self, items: "Iterable[Message | str]", *, receipt_errors: Optional[List[str]] = None,
        receipt_status: Optional[Dict[str, int]] = None,
    ) -> int:
        """Commit inbox entries and durably queue any requested transport receipts.

        Competing editor/CLI consumers serialize the rename. Each file is re-read
        under that lock, so stale CLI snapshots cannot manufacture a receipt for a
        changed or replaced inbox entry. Receipt drafts are idempotent and recoverable.
        """
        moved = 0
        try:
            lock = process_lock(self.dir / SESSION_INBOX_LOCK_NAME,
                                DEFAULT_FILE_LOCK_TIMEOUT_S, create_parent=False)
            with lock as held:
                if not held:
                    return 0
                for item in items:
                    name = item.name if isinstance(item, Message) else item
                    if not isinstance(name, str) or not _INBOX_NAME_RE.fullmatch(name):
                        continue
                    source = self.new / name
                    destination = self.cur / name
                    if is_link_or_reparse_point(source) or is_link_or_reparse_point(destination):
                        continue
                    if source.exists():
                        read_path, folder = source, "new"
                    elif destination.exists():
                        read_path, folder = destination, "cur"
                    else:
                        continue
                    try:
                        env = parse_envelope(_read_mail_bytes(read_path))
                    except (OSError, InvalidMail):
                        continue
                    identity = _inbox_name_identity(name)
                    if identity is None or identity[1] != env.id:
                        self._quarantine(name, prompts.MAIL_MESSAGE_FILENAME_MISMATCH.format(
                            filename_id=identity[1] if identity else "invalid",
                            message_id=env.id), folder=folder)
                        continue
                    if isinstance(item, Message) and item.env.id != env.id:
                        self._quarantine(name, prompts.MAIL_MESSAGE_ID_CONFLICT.format(
                            message_id=env.id), folder=folder)
                        continue
                    message = Message(name=name, env=env, folder=folder)
                    if folder == "new":
                        try:
                            os.rename(source, destination)
                            moved += 1
                            if receipt_status is not None:
                                receipt_status["moved"] = receipt_status.get("moved", 0) + 1
                            message.folder = "cur"
                        except FileNotFoundError:
                            # Another supported reader completed the same consume.
                            if not destination.exists():
                                continue
                            try:
                                current = parse_envelope(_read_mail_bytes(destination))
                            except (OSError, InvalidMail):
                                continue
                            if current.id != env.id:
                                continue
                            message = Message(name=name, env=current, folder="cur")
                        except OSError:
                            continue
                    if message.env.needs == "ack":
                        try:
                            queued = self._queue_receipt(message)
                            if receipt_status is not None:
                                key = "queued" if queued else "already_present"
                                receipt_status[key] = receipt_status.get(key, 0) + 1
                        except InvalidMail as exc:
                            if receipt_errors is None and receipt_status is None:
                                raise
                            if receipt_errors is not None:
                                receipt_errors.append(str(exc))
                            if receipt_status is not None:
                                receipt_status["failed"] = receipt_status.get("failed", 0) + 1
        except (OSError, TimeoutError):
            logger.warning(errors.LOG_MESSAGES['mail.inbox_consume_lock_failed'], self.sid)
        return moved

    def _mail_state(self) -> Dict[str, Any]:
        try:
            path = self.dir / "mail.yaml"
            if self.office._session_dir(self.sid) is None or is_link_or_reparse_point(path):
                return {}
            if path.exists() and not _is_regular_file(path):
                return {}
            data = load_yaml(_read_mail_bytes(path)) or {}
        except (OSError, InvalidMail):
            return {}
        if not isinstance(data, dict):
            return {}
        awaiting = data.get("awaiting")
        if isinstance(awaiting, dict):
            data["awaiting"] = {key: value for key, value in awaiting.items()
                                if isinstance(key, str) and _MSGID_RE.fullmatch(key)
                                and isinstance(value, dict)}
        else:
            data.pop("awaiting", None)
        pending = data.get("pending")
        if isinstance(pending, dict):
            data["pending"] = {key: value for key, value in pending.items()
                               if isinstance(key, str) and len(key) <= 512
                               and isinstance(value, str) and _MSGID_RE.fullmatch(value)}
        else:
            data.pop("pending", None)
        return data

    def update_mail_state(self, mutate: Callable[[Dict[str, Any]], bool]) -> bool:
        """Serialize a mail.yaml read/modify/write across threads and processes.

        Atomic replacement alone prevents torn YAML but not lost updates when
        two independent send/wait paths modify ``awaiting`` or ``pending``.
        The persistent lock is kept in the session directory and is validated
        by the office layout check before it is used.
        """
        if self.office._session_dir(self.sid) is None:
            raise InvalidMail(errors.ERROR_MESSAGES['mail.cannot_update_mail_state_in_an_unsafe_session_directory'])
        lock_path = self.dir / ".mail-state.lock"
        if is_link_or_reparse_point(lock_path):
            raise InvalidMail(errors.ERROR_MESSAGES['mail.session_mail_state_lock_path_is_unsafe'])
        with process_lock(lock_path, DEFAULT_FILE_LOCK_TIMEOUT_S, create_parent=False) as held:
            if not held:
                return False
            path = self.dir / "mail.yaml"
            if self.office._session_dir(self.sid) is None or is_link_or_reparse_point(path):
                raise InvalidMail(errors.ERROR_MESSAGES['mail.session_mail_state_path_is_unsafe'])
            try:
                state = load_yaml(_read_mail_bytes(path)) or {}
            except FileNotFoundError:
                state = {}
            if not isinstance(state, dict):
                raise InvalidMail(errors.ERROR_MESSAGES['mail.session_mail_state_must_be_a_yaml_mapping'])
            repaired = False
            for key in ("awaiting", "pending"):
                if key in state and not isinstance(state[key], dict):
                    state.pop(key, None)
                    repaired = True
            changed = bool(mutate(state)) or repaired
            if changed:
                atomic_write(path, dump_yaml(state), self.office.fsync)
            return True

    def _reply_debt(self) -> Dict[str, Dict[str, Any]]:
        """Asks still requiring agent work, including ones already filed under inbox/cur."""
        answered = self._answered_message_ids()
        debt: Dict[str, Dict[str, Any]] = {}
        for message in self.scan_inbox(folders=("cur", "new")):
            env = message.env
            if env.needs != "reply" or env.id in answered:
                continue
            debt[env.id] = {
                "id": env.id, "from": env.frm, "kind": env.kind,
                "summary": str(env.summary)[:160], "folder": message.folder,
            }
        return debt

    def _answered_message_ids(self) -> Set[str]:
        answered: Set[str] = set()
        try:
            for path in _files(self.outbox / "sent"):
                if not path.name.endswith(".yaml"):
                    continue
                try:
                    draft = parse_draft(_read_mail_bytes(path))
                except Exception:
                    continue
                if draft.kind == "reply" and draft.re:
                    answered.add(str(draft.re))
                if draft.kind == "tell" and str(draft.summary or "").upper().startswith("RESOLVED:") and draft.re:
                    answered.add(str(draft.re))
        except OSError:
            pass
        for message in self.scan_inbox(folders=("cur", "new")):
            env = message.env
            if env.kind == "tell" and str(env.summary or "").upper().startswith("RESOLVED:") and env.re:
                answered.add(str(env.re))
        return answered

    @staticmethod
    def _awaiting_targets(info: Dict[str, Any]) -> List[str]:
        raw = info.get("to") if isinstance(info.get("to"), list) else []
        return list(dict.fromkeys(
            target for target in raw if isinstance(target, str) and _SID_RE.fullmatch(target)
        ))

    @staticmethod
    def _transport_receipt_for(env: Envelope, message_id: str) -> bool:
        """A needs:ack receipt must identify both the source message and the recipient."""
        if env.re != message_id or env.kind not in ("ack", "nack"):
            return False
        if env.kind == "nack":
            return True
        body = env.body if isinstance(env.body, dict) else {}
        return (body.get("receipt") == "read" and body.get("message_id") == message_id
                and body.get("recipient") == env.frm)

    def _reconcile_awaiting(self) -> Dict[str, Any]:
        """Merge valid responses into mail.yaml without losing concurrent receipt progress.

        A work-reply ask closes on the first substantive response from an intended recipient.
        A transport-ack ask records each recipient independently and closes only when
        the complete immutable target set has acknowledged (or explicitly nacked).
        """
        messages = self.scan_inbox(folders=("cur", "new"), limit=MAIL_INBOX_SCAN_LIMIT)
        responses: Dict[str, List[Envelope]] = {}
        for message in messages:
            env = message.env
            if env.re and closes_ask(env):
                responses.setdefault(str(env.re), []).append(env)

        def reconcile(state: Dict[str, Any]) -> bool:
            awaiting = state.get("awaiting")
            if not isinstance(awaiting, dict) or not awaiting:
                return False
            changed = False
            for message_id, raw_info in list(awaiting.items()):
                if not isinstance(raw_info, dict):
                    awaiting.pop(message_id, None)
                    changed = True
                    continue
                info = dict(raw_info)
                targets = self._awaiting_targets(info)
                expects = info.get("expects", "reply")
                candidates = responses.get(message_id, [])
                if expects == "ack":
                    received_raw = info.get("received")
                    received = dict(received_raw) if isinstance(received_raw, dict) else {}
                    received = {sid: value for sid, value in received.items() if sid in targets}
                    before = dict(received)
                    for env in candidates:
                        if env.frm not in targets or not self._transport_receipt_for(env, message_id):
                            continue
                        received[env.frm] = {"kind": env.kind, "id": env.id, "sent": env.sent}
                    if received != before:
                        info["received"] = received
                        awaiting[message_id] = info
                        changed = True
                    if targets and all(target in received for target in targets):
                        awaiting.pop(message_id, None)
                        changed = True
                else:
                    if any(env.frm in targets and closes_work_ask(env) for env in candidates):
                        awaiting.pop(message_id, None)
                        changed = True
            if changed and not awaiting:
                state.pop("awaiting", None)
            return changed

        try:
            self.update_mail_state(reconcile)
        except (OSError, InvalidMail, TimeoutError):
            pass
        latest = self._mail_state().get("awaiting")
        return latest if isinstance(latest, dict) else {}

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

        ``working`` returns the files this session is busy with, without it only the first two apply.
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
        receipts: List[Message] = []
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
                    folder = "cur" if e.needs in ("none", "ack") else "new"
                    item["file"] = self.office.path("sessions", self.sid, "inbox", folder, m.name)
            if e.refs:
                # The checksum and the size are for the runtime that verifies a patch, not for the reader.
                item["refs"] = [r.model_dump(exclude_none=True, exclude_defaults=True, exclude={"sha256", "size"})
                                for r in e.refs]
            unread.append(item)
            shown.append(m.name)
            if e.needs == "none":
                auto_ack.append(m.name)
            elif e.needs == "ack":
                receipts.append(m)
        block: Dict[str, Any] = {"you": self.sid}
        intro = not state.get("intro")
        if intro:
            block["how"] = prompts.MAIL_INTRO
        if reply_debt:
            block["reply_needed"] = list(reply_debt.values())[:5]
            block["reply_note"] = prompts.MAIL_REPLY_NOTE
        if awaiting:
            reply_items: List[Dict[str, Any]] = []
            ack_items: List[Dict[str, Any]] = []
            for message_id, value in list(awaiting.items())[:10]:
                if not isinstance(value, dict):
                    continue
                targets = self._awaiting_targets(value)
                item = {
                    "id": value.get("id", message_id), "to": targets,
                    "summary": value.get("summary", ""), "sent": value.get("sent"),
                }
                if value.get("expects", "reply") == "ack":
                    received = value.get("received") if isinstance(value.get("received"), dict) else {}
                    item["received"] = sorted(sid for sid in received if sid in targets)
                    item["pending"] = [sid for sid in targets if sid not in received]
                    ack_items.append(item)
                else:
                    item["reminders"] = value.get("reminders", 0)
                    reply_items.append(item)
            if reply_items:
                block["awaiting_reply"] = reply_items[:5]
                block["awaiting_note"] = prompts.MAIL_AWAITING_NOTE.format(cmd=self.office.cmd)
            if ack_items:
                block["awaiting_ack"] = ack_items[:5]
                block["awaiting_ack_note"] = prompts.MAIL_AWAITING_ACK_NOTE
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
        if due or news or intro or reply_debt or awaiting or any(m.env.needs != "none" for m in msgs[:limit]):
            block["use"] = prompts.MAIL_USE.format(outbox=self.office.path("sessions", self.sid, "outbox"),
                                      limit=MAX_SUMMARY, cmd=self.office.cmd)
        return Digest(text=dump_yaml({"mail": block}), auto_ack=auto_ack, shown=shown,
                      unread=len(msgs), peers=len(peers), intro=intro, known=known,
                      board_round=rnd if due else None, receipts=receipts)

    def _gone_line(self, sid: str) -> str:
        """'s7f3a finished. Changed a.py, b.py': one line for a session that has left the board.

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
        """Commit what the model saw without clobbering concurrent mail-state updates."""
        self.ack([*d.auto_ack, *d.receipts])
        pending_names = {n for n in d.shown if n not in d.auto_ack and isinstance(n, str)}
        expired: List[str] = []

        def commit(state: Dict[str, Any]) -> bool:
            nonlocal expired
            raw_shown = state.get("shown")
            shown = raw_shown if isinstance(raw_shown, dict) else {}
            counts: Dict[str, int] = {}
            for name, count in shown.items():
                if not isinstance(name, str) or not isinstance(count, int) or isinstance(count, bool):
                    continue
                if 0 <= count < MAX_SHOWN:
                    counts[name] = count
            expired = []
            for name in pending_names:
                counts[name] = counts.get(name, 0) + 1
                if counts[name] >= MAX_SHOWN:
                    expired.append(name)
                    counts.pop(name, None)
            old_shown = state.get("shown")
            intro = bool(state.get("intro")) or d.intro
            changed = not isinstance(old_shown, dict) or old_shown != counts or state.get("intro") != intro
            state["shown"] = counts
            state["intro"] = intro
            if d.known is not None and state.get("known") != d.known:
                state["known"] = d.known
                changed = True
            if d.board_round is not None and state.get("board_round") != d.board_round:
                state["board_round"] = d.board_round
                changed = True
            return changed

        try:
            if not self.update_mail_state(commit):
                logger.warning(errors.LOG_MESSAGES['mail.digest_state_commit_failed'], self.sid)
        except (OSError, InvalidMail, TimeoutError) as exc:
            logger.warning(errors.LOG_MESSAGES['mail.digest_state_commit_exception'], self.sid, exc)
        self.ack(expired)

    # -- coordination claims --------------------------------------------------------
    @staticmethod
    def _claim_key(path: str) -> str:
        slug = re.sub(r"[^a-z0-9_-]+", "_", path.rsplit("/", 1)[-1].lower())[:24].strip("_") or "f"
        return f"{slug}-{hashlib.sha1(path.casefold().encode()).hexdigest()[:12]}"

    @staticmethod
    def _top_claim(d: Path) -> Optional[Tuple[int, Dict[str, Any]]]:
        """The latest generation of a coordination claim."""
        if is_link_or_reparse_point(d) or not d.is_dir():
            return None
        try:
            names = sorted(e.name for e in os.scandir(d) if _CLAIM_FILE_RE.match(e.name))
        except OSError:
            return None
        while names:
            name = names.pop()
            path = d / name
            if is_link_or_reparse_point(path) or not _is_regular_file(path):
                continue
            try:
                data = load_yaml(_read_mail_bytes(path))
            except FileNotFoundError:
                continue                      # pruned between listing and reading
            except (InvalidMail, OSError):
                data = None
            if isinstance(data, dict):
                return int(name[:8]), data
            return int(name[:8]), {"state": "released", "owner": "?"}
        return None

    def claim(self, path: str) -> ClaimResult:
        """Acquire a short-lived coordination claim without blocking.

        Each claim uses an immutable generation file created with an exclusive link, so
        simultaneous callers cannot both acquire the same generation. Claims coordinate
        queue and handoff updates only. Editor file access is never gated by them.
        """
        p = check_relpath(path)
        d = self.office.claims_dir / self._claim_key(p)
        for _ in range(100):
            d.mkdir(parents=True, exist_ok=True)
            if is_link_or_reparse_point(d) or not d.is_dir():
                raise MailError(errors.ERROR_MESSAGES['mail.claim_directory_is_unsafe'])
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
                continue                      # directory pruned under us. Recreate it
            try:
                won = link_new(tmp, d / f"{nxt:08d}.yaml")
            except FileNotFoundError:
                continue                      # directory pruned under us. Recreate it
            finally:
                _unlink(tmp)
            if not won:
                continue                      # somebody else took this generation, look again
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
        raw_holds = c.get("holds")
        holds = dict(raw_holds) if isinstance(raw_holds, dict) else {}
        if holds.get(path) != gen:
            holds[path] = gen
            self.beat(holds=holds)

    def release(self, path: str, record: Optional[Dict[str, Any]] = None) -> bool:
        """Release a coordination claim, optional metadata remains on its generation record."""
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
        raw_holds = c.get("holds")
        holds = dict(raw_holds) if isinstance(raw_holds, dict) else {}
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
        if is_link_or_reparse_point(path) or not _is_regular_file(path):
            raise InvalidMail(errors.ERROR_MESSAGES['mail.message_id_msg_id_r_points_to_an_unsafe_inbox_entry'].format(msg_id=msg_id))
        try:
            env = parse_envelope(_read_mail_bytes(path))
        except Exception as exc:
            raise InvalidMail(errors.ERROR_MESSAGES['mail.existing_message_id_msg_id_r_cannot_be_verified_error'].format(msg_id=msg_id, error=exc)) from None
        if env.id != msg_id:
            raise InvalidMail(errors.ERROR_MESSAGES['mail.existing_inbox_entry_does_not_match_message_id_msg_id_r'].format(msg_id=msg_id))
        found.append(env)
    return found
