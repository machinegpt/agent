# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Validated knowledge records and their Pydantic schema contracts.

This module contains only record-level value normalization and schemas. It does
not read the project store or acquire locks; persistence and lifecycle operations
remain in :mod:`jinx.knowledge`.
"""

from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

from pydantic import BaseModel, Field, field_validator, model_validator

from . import errors, prompts
from .config import KNOWLEDGE_MAX_RELATIONS as MAX_RELATIONS, KNOWLEDGE_MAX_TAGS as MAX_TAGS
from .knowledge_text import _slug
from .timeutil import format_utc_iso, utc_now_iso

VALID_STATUSES: Tuple[str, ...] = (
    "active", "disputed", "superseded", "retracted", "archived",
)
DEFAULT_STATUSES: Tuple[str, ...] = ("active", "disputed")
SYMMETRIC_PREDICATES = frozenset(("contradicts", "related_to", "confirms"))
STALE_PREDICATES = frozenset(("depends_on", "derived_from", "refines", "used_in"))
# Search deliberately has no language-specific stopword list. Every query token
# is retained, corpus statistics decide how informative it is.

def _clip(value: Any, limit: int) -> str:
    text = " ".join(("" if value is None else str(value)).split())
    if limit > 0 and len(text) > limit:
        return text[: limit - 1].rstrip() + "…"
    return text

def _iso_or_now(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return utc_now_iso("microseconds")
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return format_utc_iso(parsed, timespec="microseconds")
    except (TypeError, ValueError):
        return utc_now_iso("microseconds")

class KnowledgeError(RuntimeError):
    """A store problem the caller should report rather than silently accept."""

class KnowledgeBusy(KnowledgeError):
    """Another session held the store lock for the whole timeout."""

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

class Relation(BaseModel):
    """One directed edge from a record to another id (or an external entity)."""

    predicate: str = "related_to"
    target: str
    note: str = ""

    @field_validator("predicate", mode="before")
    @classmethod
    def _valid_predicate(cls, value: Any) -> str:
        slug = _slug(value, 32) or "related_to"
        return slug

    @field_validator("target", mode="before")
    @classmethod
    def _valid_target(cls, value: Any) -> str:
        text = _clip(value, 120)
        if not text:
            raise ValueError(prompts.KNOWLEDGE_RELATION_TARGET_EMPTY)
        return text

    @field_validator("note", mode="before")
    @classmethod
    def _valid_note(cls, value: Any) -> str:
        return _clip(value, 240)

class Provenance(BaseModel):
    """Where a record came from and who last touched it."""

    created_by: str = "jinx"
    session: str = ""
    source: str = ""
    evidence: str = ""
    created_at: str = Field(default_factory=lambda: utc_now_iso("microseconds"))
    updated_at: str = Field(default_factory=lambda: utc_now_iso("microseconds"))

    @field_validator("created_by", "session", "source", mode="before")
    @classmethod
    def _short_text(cls, value: Any) -> str:
        return _clip(value, 160)

    @field_validator("evidence", mode="before")
    @classmethod
    def _evidence(cls, value: Any) -> str:
        return _clip(value, 600)

    @field_validator("created_at", "updated_at", mode="before")
    @classmethod
    def _timestamp(cls, value: Any) -> str:
        return _iso_or_now(value)

class KnowledgeState(BaseModel):
    """Lifecycle and trust of a record. A record is never silently overwritten."""

    status: str = "active"
    confidence: float = 0.6
    confirmations: int = 0
    validators: List[str] = Field(default_factory=list)
    stale: bool = False
    stale_reason: str = ""

    @field_validator("status", mode="before")
    @classmethod
    def _status(cls, value: Any) -> str:
        name = str(value or "active").strip().lower()
        if name not in VALID_STATUSES:
            raise ValueError(prompts.KNOWLEDGE_STATUS_INVALID.format(statuses=", ".join(VALID_STATUSES)))
        return name

    @field_validator("stale", mode="before")
    @classmethod
    def _stale(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError(errors.ERROR_MESSAGES['knowledge.stale_must_be_a_boolean'])
        return value

    @field_validator("confidence", mode="before")
    @classmethod
    def _confidence(cls, value: Any) -> float:
        if value is None or value == "":
            return 0.6
        if isinstance(value, bool):
            raise ValueError(errors.ERROR_MESSAGES['knowledge.confidence_must_be_a_finite_number'])
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(errors.ERROR_MESSAGES['knowledge.confidence_must_be_a_finite_number']) from exc
        if not math.isfinite(number):
            raise ValueError(errors.ERROR_MESSAGES['knowledge.confidence_must_be_a_finite_number'])
        return max(0.0, min(1.0, number))

    @field_validator("confirmations", mode="before")
    @classmethod
    def _confirmations(cls, value: Any) -> int:
        if value is None or value == "":
            return 0
        if isinstance(value, bool):
            raise ValueError(errors.ERROR_MESSAGES['knowledge.confirmations_must_be_a_non_negative_integer'])
        try:
            if isinstance(value, float) and not value.is_integer():
                raise ValueError(errors.ERROR_MESSAGES['knowledge.fractional_confirmations'])
            result = int(value)
            if result < 0:
                raise ValueError(errors.ERROR_MESSAGES['knowledge.negative_confirmations'])
            return result
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(errors.ERROR_MESSAGES['knowledge.confirmations_must_be_a_non_negative_integer']) from exc

    @field_validator("validators", mode="before")
    @classmethod
    def _validators(cls, value: Any) -> List[str]:
        if value is None or value == "":
            return []
        items = sorted(value, key=lambda item: str(item)) if isinstance(value, set) else (
            value if isinstance(value, (list, tuple)) else [value]
        )
        return list(dict.fromkeys(_clip(x, 160) for x in items if _clip(x, 160)))[:32]

    @field_validator("stale_reason", mode="before")
    @classmethod
    def _stale_reason(cls, value: Any) -> str:
        return _clip(value, 300)

class KnowledgeRecord(BaseModel):
    """One durable piece of project knowledge.

    ``subject relation object`` is the compact triple (``database uses
    PostgreSQL``), ``body`` carries longer prose when a triple is not enough.
    ``context`` distinguishes otherwise identical statements in different
    projects/components. ``provenance`` and ``state`` make trust explicit.
    """

    id: str = ""
    type: str = "note"
    subject: str = ""
    relation: str = ""
    object: str = ""
    body: str = ""
    context: Dict[str, str] = Field(default_factory=dict)
    tags: List[str] = Field(default_factory=list)
    provenance: Provenance = Field(default_factory=Provenance)
    state: KnowledgeState = Field(default_factory=KnowledgeState)
    relations: List[Relation] = Field(default_factory=list)
    superseded_by: str = ""
    revision_of: str = ""
    schema_version: int = 1

    @field_validator("schema_version", mode="before")
    @classmethod
    def _record_schema_version(cls, value: Any) -> int:
        if isinstance(value, bool):
            raise ValueError(errors.ERROR_MESSAGES['knowledge.unsupported_knowledge_record_schema_version'])
        try:
            version = int(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(errors.ERROR_MESSAGES['knowledge.unsupported_knowledge_record_schema_version']) from exc
        if isinstance(value, float) and not value.is_integer():
            raise ValueError(errors.ERROR_MESSAGES['knowledge.unsupported_knowledge_record_schema_version'])
        if version != 1:
            raise ValueError(errors.ERROR_MESSAGES['knowledge.unsupported_knowledge_record_schema_version_value'] % value)
        return version

    @model_validator(mode="before")
    @classmethod
    def _accept_flat_fields(cls, data: Any) -> Any:
        """Accept the documented nested shape and a forgiving flat variant.

        The model may write ``state: {status, confidence}`` (the documented
        example) or put ``status``/``confidence`` at the top. It may nest
        provenance or write ``source``/``evidence`` beside the record. Both are
        the same operation. Rejecting one for shape alone would teach the model
        the wrong lesson.
        """
        if not isinstance(data, dict):
            return data
        value = dict(data)

        state = value.get("state")
        flat_status = value.pop("status", None)
        flat_confidence = value.pop("confidence", None)
        flat_confirmations = value.pop("confirmations", None)
        if isinstance(state, str):
            state = {"status": state}
        if not isinstance(state, dict):
            state = {}
        else:
            state = dict(state)
        if flat_status is not None:
            state.setdefault("status", flat_status)
        if flat_confidence is not None:
            state.setdefault("confidence", flat_confidence)
        if flat_confirmations is not None:
            state.setdefault("confirmations", flat_confirmations)
        if state:
            value["state"] = state

        provenance = value.get("provenance")
        if not isinstance(provenance, dict):
            provenance = {}
        else:
            provenance = dict(provenance)
        for key in ("created_by", "session", "source", "evidence", "created_at", "updated_at"):
            if key in value:
                provenance.setdefault(key, value.pop(key))
        if provenance:
            value["provenance"] = provenance

        context = value.get("context")
        if not isinstance(context, dict):
            context = {}
        else:
            context = dict(context)
        for key in ("project", "component", "scope"):
            if key in value and key not in context:
                context[key] = value.pop(key)
        if context:
            value["context"] = context

        tags = value.get("tags")
        if isinstance(tags, str):
            value["tags"] = [tags]
        relations = value.get("relations")
        if isinstance(relations, dict):
            value["relations"] = [relations]
        return value

    @field_validator("type", mode="before")
    @classmethod
    def _type(cls, value: Any) -> str:
        return _slug(value, 32) or "note"

    @field_validator("subject", "object", mode="before")
    @classmethod
    def _subject_object(cls, value: Any) -> str:
        return _clip(value, 200)

    @field_validator("relation", mode="before")
    @classmethod
    def _relation(cls, value: Any) -> str:
        return _slug(value, 40)

    @field_validator("body", mode="before")
    @classmethod
    def _body(cls, value: Any) -> str:
        return _clip(value, 2400)

    @field_validator("context", mode="before")
    @classmethod
    def _context(cls, value: Any) -> Dict[str, str]:
        if not isinstance(value, dict):
            return {}
        cleaned: Dict[str, str] = {}
        for key, item in value.items():
            name = _slug(key, 40)
            if name and item not in (None, ""):
                cleaned[name] = _clip(item, 160)
        return cleaned

    @field_validator("tags", mode="before")
    @classmethod
    def _tags(cls, value: Any) -> List[str]:
        if value is None or value == "":
            return []
        items = sorted(value, key=lambda item: str(item)) if isinstance(value, set) else (
            value if isinstance(value, (list, tuple)) else [value]
        )
        cleaned = [(_clip(x, 48)) for x in items if _clip(x, 48)]
        return list(dict.fromkeys(cleaned))[:MAX_TAGS]

    @field_validator("relations", mode="before")
    @classmethod
    def _relations(cls, value: Any) -> List[Any]:
        if value is None or value == "":
            return []
        items = sorted(value, key=lambda item: repr(item)) if isinstance(value, set) else (
            value if isinstance(value, (list, tuple)) else [value]
        )
        return list(items)[:MAX_RELATIONS]

    @field_validator("superseded_by", "revision_of", mode="before")
    @classmethod
    def _reference(cls, value: Any) -> str:
        return _clip(value, 120)

    @model_validator(mode="after")
    def _finish(self) -> "KnowledgeRecord":
        if not self.id:
            self.id = _make_id(self)
        else:
            self.id = _clean_id(self.id)
            if not self.id:
                self.id = _make_id(self)
        if not (self.subject or self.body):
            raise ValueError(prompts.KNOWLEDGE_RECORD_CONTENT_REQUIRED)
        if self.subject and self.relation and not self.object:
            raise ValueError(prompts.KNOWLEDGE_RELATION_OBJECT_REQUIRED)
        # Deduplicate edges by (predicate, target). Keep the first note.
        seen: set = set()
        edges: List[Relation] = []
        for edge in self.relations:
            key = (edge.predicate, edge.target)
            if key in seen:
                continue
            seen.add(key)
            edges.append(edge)
        self.relations = edges[:MAX_RELATIONS]
        return self

    @property
    def statement(self) -> str:
        parts = [part for part in (self.subject, self.relation, self.object) if part]
        return " ".join(parts) if parts else (self.body or self.id)

class StoreData(BaseModel):
    schema_version: int = 1
    records: List[KnowledgeRecord] = Field(default_factory=list)
    history: List[Dict[str, Any]] = Field(default_factory=list)
    updated_at: str = Field(default_factory=lambda: utc_now_iso("microseconds"))

    @field_validator("schema_version", mode="before")
    @classmethod
    def _store_schema_version(cls, value: Any) -> int:
        if isinstance(value, bool):
            raise ValueError(errors.ERROR_MESSAGES['knowledge.unsupported_knowledge_store_schema_version'])
        try:
            version = int(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(errors.ERROR_MESSAGES['knowledge.unsupported_knowledge_store_schema_version']) from exc
        if isinstance(value, float) and not value.is_integer():
            raise ValueError(errors.ERROR_MESSAGES['knowledge.unsupported_knowledge_store_schema_version'])
        if version != 1:
            raise ValueError(errors.ERROR_MESSAGES['knowledge.unsupported_knowledge_store_schema_version_value'] % value)
        return version

def _clean_id(value: Any) -> str:
    text = re.sub(r"[^A-Za-z0-9_.:-]+", "_", str(value or "").strip()).strip("_")
    return text[:120] or ""

def _make_id(record: KnowledgeRecord) -> str:
    material = "|".join((
        record.type, record.subject, record.relation, record.object,
        record.context.get("project", ""), record.context.get("component", ""),
    ))
    # A triple identifies the fact: a later upsert that only refines the body has
    # to merge into it, not create a twin. A body-only note has no triple, so its
    # body is the identity.
    if not (record.subject or record.relation or record.object):
        material += "|" + record.body
    return "k_" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:12]
