# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Mail wire protocol: validation, YAML codec and message schemas.

This module is deliberately independent of inbox/outbox storage, locking and
Git round publication. :mod:`jinx.mail` re-exports these names for compatibility
and owns the filesystem-backed post office.
"""

from __future__ import annotations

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
