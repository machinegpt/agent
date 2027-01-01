# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""State management and file-system serialization layer for JINX."""

import hashlib
import json
import logging
import os
import re
from pathlib import Path, PurePosixPath
from datetime import date, datetime
from urllib.parse import urlsplit
from typing import Any, Dict, List, Literal, Optional
import yaml

from .yamlutil import canonical_yaml_bytes, dump_yaml_document, load_yaml_document
from .fileops import durable_atomic_write_bytes
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from . import errors, prompts
from .config import (
    AGENT_DIR, FACTS_CAP, TEXT_ITEM_CHARS,
    STATE_REASON_MAX_FIELDS as REASON_MAX_FIELDS,
    STATE_REASON_INPUT_CHARS as REASON_INPUT_CHARS,
    STATE_MAX_TASK_PHASES,
)

logger = logging.getLogger("jinx.state")


def normalize_evidence_path(value: Any) -> str:
    """Normalize path separators and dot segments without stripping dotfiles."""
    if not isinstance(value, str) or not value.strip():
        return ""
    return PurePosixPath(value.strip().replace("\\", "/")).as_posix()


def _safe_approach_text(value: Any, default: str = "unspecified") -> str:
    """Coerce LLM-produced values to a short, safe string for state summaries."""
    if value is None:
        return default
    text = value if isinstance(value, str) else str(value)
    text = text.strip()
    if not text:
        return default
    return text[:80]


def _resolve_jinx_path() -> Path:
    """Resolves the JINX.yaml path dynamically."""
    env_path = os.environ.get("JINX_PATH")
    if env_path:
        return Path(env_path).resolve()

    dev_jinx_path = AGENT_DIR / "JINX.yaml"
    if dev_jinx_path.exists() and dev_jinx_path.is_file():
        return dev_jinx_path

    curr = Path.cwd().resolve()
    for parent in [curr] + list(curr.parents):
        candidate = parent / ".agent" / "JINX.yaml"
        if candidate.exists() and candidate.is_file():
            return candidate

    return Path.cwd() / ".agent" / "JINX.yaml"



def atomic_write_yaml(path: Path, data: Any, width: int = 100) -> None:
    """Atomically writes data to a YAML file via a temporary staging file.

    Used for state, knowledge, and lesson documents.
    YAML formatting is shared through ``yamlutil``. The runner supplies its
    specialized safe dumper for model-facing string formatting.

    The write goes to ``<path>.tmp`` and is then atomically replaced into place,
    so a reader never observes a half-written document.
    """
    try:
        clean_yaml = dump_yaml_document(data, width=width)
        durable_atomic_write_bytes(path, clean_yaml.encode("utf-8"), keep_backup=True)
    except Exception as e:
        logger.error(errors.LOG_MESSAGES['runner.atomic_write_s_s'], path, e, exc_info=True)
        raise OSError(prompts.RUNNER_ATOMIC_WRITE_FAILED.format(name=path.name, error=e)) from e


class GraphNode(BaseModel):
    """A node in the strategy approach graph."""
    id: str
    type: str


class GraphEdge(BaseModel):
    """A semantic relationship edge in the strategy approach graph."""
    source: str
    target: str
    relation: str


class ApproachGraph(BaseModel):
    """Knowledge graph representing the agent's strategy approach."""
    nodes: List[GraphNode] = Field(default_factory=list)
    edges: List[GraphEdge] = Field(default_factory=list)


class ScoreEntry(BaseModel):
    """Evaluation metrics and requirements score entry for a single strategy round.

    Accepts two formats:
    - Full:    {round, approach, requirements: {name: bool}, pass_count, all_pass}
    - Simplified: {round, verdict: "pass"|"fail", detail: <string>}

    The simplified format is auto-normalized to the full format on load.
    """
    # Score rounds are protocol counters, not coercible labels: bool and numeric
    # strings can otherwise masquerade as real prior rounds in check_exit().
    round: int = Field(default=0, ge=0, strict=True)
    approach: str = "unspecified"
    prior_failure: Optional[str] = None
    requirements: Dict[str, bool] = Field(default_factory=dict)

    @field_validator("requirements", mode="before")
    @classmethod
    def _requirements_literal_bools(cls, value: Any) -> Any:
        """Keep score evidence literal, bool coercion would turn 1/"yes" into a pass."""
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise ValueError(errors.ERROR_MESSAGES['state.requirement_names_must_be_strings'])
            if any(type(result) is not bool for result in value.values()):
                raise ValueError(errors.ERROR_MESSAGES['state.requirement_results_must_be_literal_booleans'])
        return value

    pass_count: int = 0
    # This flag participates directly in the exit gate. Pydantic's normal bool
    # coercion would accept 1 and "yes" as a successful verdict.
    all_pass: bool = Field(default=False, strict=True)
    approach_graph: Optional[ApproachGraph] = None
    # Optional reasoning fields. The state keeps only pass/fail per requirement,
    # so a wrong belief and a wrong implementation look identical after the fact.
    # These make the round's reasoning checkable: what it predicted, whether the
    # prediction held, which class of failure it hit, and the plan it ran. All
    # optional, so a state file written before they existed still validates.
    hypothesis: Optional[str] = None
    prediction_check: Optional[str] = None
    cause: Optional[str] = None
    plan: Optional[str] = None
    abridged: Optional[bool] = None
    # Simplified format fields (optional, auto-converted)
    verdict: Optional[str] = None
    detail: Optional[str] = None

    def model_post_init(self, __context: Any) -> None:
        """Normalize simplified verdict format to full format."""
        if self.verdict is not None and not self.requirements:
            is_pass = str(self.verdict).lower().strip() in ("pass", "passed", "ok", "true", "1")
            self.all_pass = is_pass
            self.pass_count = 1 if is_pass else 0
            self.requirements = {"task_complete": is_pass}
            if self.approach == "unspecified":
                self.approach = _safe_approach_text(self.detail)


class QualityReview(BaseModel):
    """A bounded, evidence-backed quality plateau review for the current task."""

    model_config = ConfigDict(extra="forbid")

    # These linkage fields are runtime-owned. Defaults keep the model-facing
    # payload small, merge_state replaces them with trusted execution metadata.
    iteration: int = Field(default=1, ge=1, le=10000, strict=True)
    basis_round: int = Field(default=1, ge=1, strict=True)
    reviewed_round: int = Field(default=1, ge=1, strict=True)
    verdict: Literal["improved", "no_material_gap"]
    dimensions: List[Literal[
        "correctness", "completeness", "usability", "robustness", "security",
        "performance", "maintainability", "accessibility", "integration", "clarity",
        "compatibility", "operability",
    ]] = Field(min_length=1, max_length=8)
    findings: List[str] = Field(default_factory=list, max_length=8)
    improvements: List[str] = Field(default_factory=list, max_length=8)
    deferred: List[str] = Field(default_factory=list, max_length=8)
    evidence: List[str] = Field(min_length=1, max_length=10)
    # Every scored acceptance requirement must point to concrete evidence.
    # Legacy reviews remain readable. The new runtime gate requires this map
    # for every preflight-governed task.
    requirement_evidence: Dict[str, List[str]] = Field(default_factory=dict, max_length=12)
    rationale: str = Field(min_length=20, max_length=700)

    @field_validator("findings", "improvements", "deferred", "evidence")
    @classmethod
    def normalize_review_items(cls, value: List[str]) -> List[str]:
        normalized: List[str] = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError(errors.ERROR_MESSAGES["state.quality_review_items_invalid"])
            item = item.strip()
            if not item or len(item) > 320:
                raise ValueError(errors.ERROR_MESSAGES["state.quality_review_items_invalid"])
            normalized.append(item)
        if len({item.casefold() for item in normalized}) != len(normalized):
            raise ValueError(errors.ERROR_MESSAGES["state.quality_review_items_duplicate"])
        return normalized

    @field_validator("requirement_evidence", mode="before")
    @classmethod
    def normalize_requirement_evidence(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            raise ValueError(errors.ERROR_MESSAGES["state.quality_review_requirement_evidence_invalid"])
        normalized: Dict[str, List[str]] = {}
        for criterion, references in value.items():
            if (not isinstance(criterion, str) or not criterion.strip() or len(criterion.strip()) > 500
                    or not isinstance(references, list) or not references or len(references) > 10):
                raise ValueError(errors.ERROR_MESSAGES["state.quality_review_requirement_evidence_invalid"])
            refs: List[str] = []
            for reference in references:
                if not isinstance(reference, str):
                    raise ValueError(errors.ERROR_MESSAGES["state.quality_review_requirement_evidence_invalid"])
                reference = reference.strip()
                if not reference or len(reference) > 128:
                    raise ValueError(errors.ERROR_MESSAGES["state.quality_review_requirement_evidence_invalid"])
                refs.append(reference)
            if len(set(refs)) != len(refs) or criterion.strip() in normalized:
                raise ValueError(errors.ERROR_MESSAGES["state.quality_review_requirement_evidence_invalid"])
            normalized[criterion.strip()] = refs
        return normalized

    @field_validator("dimensions")
    @classmethod
    def unique_review_dimensions(cls, value: List[str]) -> List[str]:
        if len(set(value)) != len(value):
            raise ValueError(errors.ERROR_MESSAGES["state.quality_review_dimensions_duplicate"])
        return value

    @field_validator("rationale")
    @classmethod
    def normalize_review_rationale(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 20:
            raise ValueError(errors.ERROR_MESSAGES["state.quality_review_rationale_too_short"])
        return value

    @model_validator(mode="after")
    def validate_review_verdict(self) -> "QualityReview":
        if self.verdict == "improved" and (not self.findings or not self.improvements):
            raise ValueError(errors.ERROR_MESSAGES["state.quality_review_improvement_requires_findings"])
        if self.verdict == "no_material_gap" and self.improvements:
            raise ValueError(errors.ERROR_MESSAGES["state.quality_review_plateau_cannot_list_unimplemented_improvements"])
        return self


class TaskPhase(BaseModel):
    """One verifiable phase in a single-session task plan.

    This is deliberately part of the existing run state, rather than a second
    filesystem queue. The editor/runner still drives one session. The model
    advances at most one phase at a time and records direct evidence on closure.
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=32, pattern=r"^[a-z][a-z0-9_-]*$")
    title: str = Field(min_length=1, max_length=180)
    acceptance: List[str] = Field(min_length=1, max_length=5)
    depends_on: List[str] = Field(default_factory=list, max_length=STATE_MAX_TASK_PHASES - 1)
    milestone_ids: List[str] = Field(default_factory=list, max_length=20)
    status: Literal["pending", "in_progress", "completed", "blocked", "cancelled"] = "pending"
    evidence: str = Field(default="", max_length=1000)

    @field_validator("title")
    @classmethod
    def nonblank_title(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError(errors.ERROR_MESSAGES["state.phase_title_blank"])
        return value

    @field_validator("acceptance")
    @classmethod
    def valid_acceptance(cls, value: List[str]) -> List[str]:
        normalized = []
        for item in value:
            if not isinstance(item, str) or not item.strip() or len(item) > 240:
                raise ValueError(errors.ERROR_MESSAGES["state.phase_acceptance_invalid"])
            normalized.append(item.strip())
        if len({item.casefold() for item in normalized}) != len(normalized):
            raise ValueError(errors.ERROR_MESSAGES["state.phase_acceptance_duplicate"])
        return normalized

    @field_validator("depends_on")
    @classmethod
    def valid_dependencies(cls, value: List[str]) -> List[str]:
        if any(not isinstance(item, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", item) for item in value):
            raise ValueError(errors.ERROR_MESSAGES["state.phase_dependencies_invalid"])
        if len(set(value)) != len(value):
            raise ValueError(errors.ERROR_MESSAGES["state.phase_dependencies_duplicate"])
        return value

    @field_validator("milestone_ids")
    @classmethod
    def valid_milestone_ids(cls, value: List[str]) -> List[str]:
        if any(not isinstance(item, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", item) for item in value):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.phase_milestone_ids_must_contain_normalized_milestone_identifiers'])
        if len(set(value)) != len(value):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.phase_milestone_ids_must_not_contain_duplicates'])
        return value

    @field_validator("evidence")
    @classmethod
    def normalize_evidence(cls, value: str) -> str:
        return value.strip()


class PreflightSource(BaseModel):
    """A bounded external source used to justify a pre-implementation decision."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=180)
    url: str = Field(min_length=8, max_length=2048)
    publisher: str = Field(default="unknown", max_length=120)
    published_at: Optional[str] = Field(default=None, max_length=48)
    updated_at: Optional[str] = Field(default=None, max_length=48)
    event_date: Optional[str] = Field(default=None, max_length=48)
    accessed_at: str = Field(min_length=1, max_length=48)
    finding: str = Field(min_length=1, max_length=700)
    tool_call_id: Optional[str] = Field(default=None, max_length=128)

    @field_validator("title", "publisher", "published_at", "updated_at", "event_date", "accessed_at", "finding", "tool_call_id")
    @classmethod
    def normalize_source_text(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.preflight_source_text_must_not_be_blank'])
        return value

    @field_validator("published_at", "updated_at", "event_date", "accessed_at", mode="before")
    @classmethod
    def normalize_yaml_dates(cls, value: Any) -> Any:
        # PyYAML resolves an unquoted ISO date into ``datetime.date`` before
        # Pydantic sees it. Normalize that safe scalar instead of rejecting a
        # valid date solely because the model omitted YAML quotes.
        if isinstance(value, datetime):
            return value.date().isoformat()
        if isinstance(value, date):
            return value.isoformat()
        return value

    @field_validator("url")
    @classmethod
    def validate_source_url(cls, value: str) -> str:
        value = value.strip()
        parsed = urlsplit(value)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.preflight_source_url_must_be_an_absolute_https_url'])
        if parsed.username or parsed.password:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.preflight_source_url_must_not_embed_credentials'])
        return value

    @field_validator("published_at", "updated_at", "event_date", "accessed_at")
    @classmethod
    def validate_source_dates(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        try:
            date.fromisoformat(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.source_dates_must_be_iso_8601_calendar_dates']) from exc
        return value


class PreflightAlternative(BaseModel):
    """One considered implementation/product/workflow alternative."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=120)
    summary: str = Field(min_length=1, max_length=500)
    benefits: List[str] = Field(default_factory=list, max_length=5)
    tradeoffs: List[str] = Field(default_factory=list, max_length=5)
    risks: List[str] = Field(default_factory=list, max_length=5)

    @field_validator("name", "summary")
    @classmethod
    def normalize_alternative_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.preflight_alternative_text_must_not_be_blank'])
        return value

    @field_validator("benefits", "tradeoffs", "risks")
    @classmethod
    def normalize_alternative_lists(cls, value: List[str]) -> List[str]:
        normalized = [item.strip() for item in value if isinstance(item, str) and item.strip()]
        if len(normalized) != len(value) or any(len(item) > 240 for item in normalized):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.preflight_alternative_lists_must_contain_short_nonblank_strings'])
        if len({item.casefold() for item in normalized}) != len(normalized):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.preflight_alternative_lists_must_not_contain_duplicates'])
        return normalized

    @model_validator(mode="after")
    def contains_comparison_evidence(self) -> "PreflightAlternative":
        if not self.benefits or not self.tradeoffs:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.each_compared_alternative_requires_at_least_one_benefit_and_trade_off'])
        return self


class PreflightDecisionCriterion(BaseModel):
    """A weighted, evidence-backed criterion scored against every alternative."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=32, pattern=r"^[a-z][a-z0-9_-]{0,31}$")
    name: str = Field(min_length=1, max_length=180)
    weight: StrictInt = Field(ge=1, le=5)
    scores: Dict[str, StrictInt] = Field(min_length=2, max_length=5)
    rationale: Dict[str, str] = Field(min_length=2, max_length=5)

    @field_validator("name")
    @classmethod
    def normalize_criterion_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.decision_criterion_name_must_not_be_blank'])
        return value

    @field_validator("weight", mode="before")
    @classmethod
    def strict_criterion_weight(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.decision_criterion_weight_must_be_an_integer_from_1_to_5'])
        return value

    @field_validator("scores")
    @classmethod
    def strict_criterion_scores(cls, value: Dict[str, int]) -> Dict[str, int]:
        for alternative, score in value.items():
            if not isinstance(alternative, str) or not alternative.strip():
                raise ValueError(errors.ERROR_MESSAGES['state.validation.decision_criterion_score_keys_must_be_alternative_names'])
            if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 5:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.decision_criterion_scores_must_be_integers_from_1_to_5'])
        if len({key.casefold() for key in value}) != len(value):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.decision_criterion_alternative_score_keys_must_be_unique'])
        return value

    @field_validator("rationale")
    @classmethod
    def strict_criterion_rationale(cls, value: Dict[str, str]) -> Dict[str, str]:
        normalized: Dict[str, str] = {}
        for alternative, reason in value.items():
            if not isinstance(alternative, str) or not alternative.strip():
                raise ValueError(errors.ERROR_MESSAGES['state.validation.decision_criterion_rationale_keys_must_be_alternative_names'])
            if not isinstance(reason, str) or not reason.strip() or len(reason) > 500:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.each_alternative_score_requires_a_bounded_evidence_rationale'])
            normalized[alternative.strip()] = reason.strip()
        if len({key.casefold() for key in normalized}) != len(normalized):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.decision_criterion_rationale_keys_must_be_unique'])
        return normalized


class PreflightEstimate(BaseModel):
    """A range estimate, not a promise or a fabricated wall-clock guarantee."""

    model_config = ConfigDict(extra="forbid")

    optimistic_hours: float = Field(ge=0, le=100000)
    likely_hours: float = Field(ge=0, le=100000)
    conservative_hours: float = Field(ge=0, le=100000)
    optimistic_elapsed_hours: Optional[float] = Field(default=None, ge=0, le=100000)
    likely_elapsed_hours: Optional[float] = Field(default=None, ge=0, le=100000)
    conservative_elapsed_hours: Optional[float] = Field(default=None, ge=0, le=100000)
    confidence: Literal["low", "medium", "high"] = "low"
    basis: str = Field(min_length=1, max_length=700)

    @field_validator("optimistic_hours", "likely_hours", "conservative_hours", mode="before")
    @classmethod
    def reject_non_numeric_estimates(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.estimate_must_be_a_numeric_hour_value'])
        return value

    @field_validator("basis")
    @classmethod
    def normalize_estimate_basis(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.estimate_basis_must_not_be_blank'])
        return value

    @model_validator(mode="after")
    def ordered_range(self) -> "PreflightEstimate":
        if not self.optimistic_hours <= self.likely_hours <= self.conservative_hours:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.preflight_estimate_must_satisfy_optimistic_likely_conservative'])
        elapsed = (self.optimistic_elapsed_hours, self.likely_elapsed_hours, self.conservative_elapsed_hours)
        if any(value is not None for value in elapsed):
            if any(value is None for value in elapsed):
                raise ValueError(errors.ERROR_MESSAGES['state.validation.elapsed_time_estimates_must_provide_all_three_range_values'])
            if not elapsed[0] <= elapsed[1] <= elapsed[2]:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.elapsed_time_estimate_must_satisfy_optimistic_likely_conservative'])
        return self


EXECUTION_APPROVAL_THRESHOLD_HOURS = 8.0  # one conventional working day


class PreflightExecutionApproval(BaseModel):
    """A native, host-confirmed approval for a substantial execution estimate."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1, max_length=128)
    approved_hours: float = Field(ge=0, le=100000)
    approved_elapsed_hours: float = Field(ge=0, le=100000)
    note: str = Field(default="", max_length=500)

    @field_validator("request_id")
    @classmethod
    def normalize_approval_request_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.execution_approval_requires_a_native_host_tool_call_id'])
        return value

    @field_validator("note")
    @classmethod
    def normalize_approval_note(cls, value: str) -> str:
        return value.strip()

    @field_validator("approved_hours", "approved_elapsed_hours", mode="before")
    @classmethod
    def strict_approval_hours(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.native_approval_amounts_must_be_numeric_hour_values'])
        return value

    @model_validator(mode="after")
    def validate_positive_approval(self) -> "PreflightExecutionApproval":
        if not self.request_id:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.execution_approval_requires_a_native_host_tool_call_id'])
        return self


class PreflightSearch(BaseModel):
    """One real host search operation recorded for research provenance."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["web_search", "asset_search", "integration_search"]
    query: str = Field(min_length=1, max_length=500)
    purpose: str = Field(min_length=1, max_length=500)
    source_urls: List[str] = Field(default_factory=list, max_length=30)
    tool_call_ids: List[str] = Field(min_length=1, max_length=5)

    @field_validator("query", "purpose")
    @classmethod
    def normalize_search_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.research_search_query_and_purpose_must_not_be_blank'])
        return value

    @field_validator("tool_call_ids")
    @classmethod
    def valid_search_call_ids(cls, value: List[str]) -> List[str]:
        if any(not isinstance(item, str) or not item.strip() or len(item) > 128 for item in value):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.research_search_tool_call_ids_must_be_bounded_nonblank_strings'])
        if len(set(value)) != len(value):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.research_search_tool_call_ids_must_be_unique'])
        return value

    @field_validator("source_urls")
    @classmethod
    def valid_search_urls(cls, value: List[str]) -> List[str]:
        normalized = []
        for item in value:
            parsed = urlsplit(item.strip()) if isinstance(item, str) else None
            if parsed is None or parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.username or parsed.password:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.research_search_source_urls_must_be_absolute_credential_free_https_urls'])
            normalized.append(item.strip())
        if len({item.casefold() for item in normalized}) != len(normalized):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.research_search_source_urls_must_be_unique'])
        return normalized


class PreflightRepositoryFinding(BaseModel):
    """Repository observation tied to a verified file_read result."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1, max_length=1024)
    finding: str = Field(min_length=1, max_length=700)
    tool_call_id: str = Field(min_length=1, max_length=128)
    # Accepted only to read pre-v2 saved preflight records. New prompts do not request it.
    content_sha256: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @field_validator("path", "finding", "tool_call_id")
    @classmethod
    def normalize_repository_finding(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.repository_finding_fields_must_not_be_blank'])
        return value


class PreflightMilestoneEstimate(BaseModel):
    """Optional estimate for a single milestone, in effort and elapsed hours."""

    model_config = ConfigDict(extra="forbid")

    optimistic_hours: float = Field(ge=0, le=100000)
    likely_hours: float = Field(ge=0, le=100000)
    conservative_hours: float = Field(ge=0, le=100000)
    optimistic_elapsed_hours: float = Field(ge=0, le=100000)
    likely_elapsed_hours: float = Field(ge=0, le=100000)
    conservative_elapsed_hours: float = Field(ge=0, le=100000)
    confidence: Literal["low", "medium", "high"] = "low"
    basis: str = Field(min_length=1, max_length=500)

    @field_validator(
        "optimistic_hours", "likely_hours", "conservative_hours",
        "optimistic_elapsed_hours", "likely_elapsed_hours", "conservative_elapsed_hours",
        mode="before",
    )
    @classmethod
    def strict_milestone_estimate_values(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.milestone_estimates_must_be_numeric_hour_values'])
        return value

    @model_validator(mode="after")
    def ordered_milestone_ranges(self) -> "PreflightMilestoneEstimate":
        if not self.optimistic_hours <= self.likely_hours <= self.conservative_hours:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.milestone_person_hour_estimate_must_be_ordered_optimistic_likely_conservative'])
        if not self.optimistic_elapsed_hours <= self.likely_elapsed_hours <= self.conservative_elapsed_hours:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.milestone_elapsed_time_estimate_must_be_ordered_optimistic_likely_conservative'])
        if not self.basis.strip():
            raise ValueError(errors.ERROR_MESSAGES['state.validation.milestone_estimate_basis_must_not_be_blank'])
        return self


class PreflightMilestone(BaseModel):
    """A strategic deliverable mapped to exactly one existing execution node."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=32, pattern=r"^[a-z][a-z0-9_-]*$")
    title: str = Field(min_length=1, max_length=180)
    acceptance: List[str] = Field(min_length=1, max_length=8)
    depends_on: List[str] = Field(default_factory=list, max_length=20)
    owner_id: str = Field(min_length=1, max_length=32, pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")
    estimate: Optional[PreflightMilestoneEstimate] = None

    @field_validator("title")
    @classmethod
    def normalize_milestone_title(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.milestone_title_must_not_be_blank'])
        return value

    @field_validator("acceptance")
    @classmethod
    def normalize_milestone_acceptance(cls, value: List[str]) -> List[str]:
        normalized = [item.strip() for item in value if isinstance(item, str) and item.strip()]
        if len(normalized) != len(value) or any(len(item) > 240 for item in normalized):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.milestone_acceptance_criteria_must_be_bounded_nonblank_strings'])
        if len(set(normalized)) != len(normalized):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.milestone_acceptance_criteria_must_be_unique'])
        return normalized

    @field_validator("depends_on")
    @classmethod
    def normalize_milestone_dependencies(cls, value: List[str]) -> List[str]:
        if any(not isinstance(item, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", item) for item in value):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.milestone_dependencies_must_be_normalized_identifiers'])
        if len(set(value)) != len(value):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.milestone_dependencies_must_be_unique'])
        return value


class PreflightResource(BaseModel):
    """External asset or integration with a separately bound human approval."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["asset", "integration"]
    name: str = Field(min_length=1, max_length=160)
    url: str = Field(min_length=8, max_length=2048)
    status: Literal["planned", "existing", "approved"] = "planned"
    destination: Optional[str] = Field(default=None, max_length=1024)
    licence: Optional[str] = Field(default=None, max_length=160)
    version: Optional[str] = Field(default=None, max_length=120)
    scope: Optional[Literal["project", "user", "editor"]] = None
    approval_request_id: Optional[str] = Field(default=None, max_length=128)

    @field_validator("name", "url", "destination", "licence", "version", "approval_request_id")
    @classmethod
    def normalize_resource_values(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.resource_fields_must_not_be_blank_when_provided'])
        return value

    @field_validator("url")
    @classmethod
    def validate_resource_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.username or parsed.password:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.resource_url_must_be_absolute_https_without_embedded_credentials'])
        return value

    @model_validator(mode="after")
    def validate_resource_approval(self) -> "PreflightResource":
        if self.status == "approved":
            if not self.approval_request_id:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.approved_resources_require_a_native_approval_request_id'])
            if self.kind == "asset" and (not self.destination or not self.licence):
                raise ValueError(errors.ERROR_MESSAGES['state.validation.approved_assets_require_destination_and_verified_licence'])
            if self.kind == "integration" and (not self.version or not self.scope):
                raise ValueError(errors.ERROR_MESSAGES['state.validation.approved_integrations_require_exact_version_and_installation_scope'])
        return self


class PreflightDeliverable(BaseModel):
    """A promised output that must be durably written and read back before exit."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=32, pattern=r"^[a-z][a-z0-9_-]{0,31}$")
    kind: Literal["source", "patch", "report", "asset", "build", "other"] = "other"
    path: str = Field(min_length=1, max_length=1024)
    purpose: str = Field(min_length=1, max_length=500)
    verification_command: Optional[str] = Field(default=None, max_length=6000)
    required: bool = True
    status: Literal["planned", "verified"] = "planned"
    # Legacy compatibility: runtime verification no longer depends on a model-supplied hash.
    sha256: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    verification_tool_call_id: Optional[str] = Field(default=None, max_length=128)
    recovery_artifact_id: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{32}$")

    @field_validator("path", "purpose", "verification_tool_call_id")
    @classmethod
    def normalize_deliverable_text(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.deliverable_path_purpose_and_optional_receipt_ids_must_be_nonblank'])
        return normalized

    @field_validator("verification_command")
    @classmethod
    def normalize_verification_command(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.verification_command_must_be_nonblank_when_provided'])
        return normalized

    @field_validator("path")
    @classmethod
    def validate_deliverable_path(cls, value: str) -> str:
        normalized = value.strip().replace("\\", "/")
        if normalized.startswith("/") or any(part in ("", ".", "..") for part in normalized.split("/")):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.deliverable_paths_must_be_normalized_project_relative_paths_without_traversal'])
        return normalized

    @field_validator("required", mode="before")
    @classmethod
    def strict_required(cls, value: Any) -> Any:
        if type(value) is not bool:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.deliverable_required_must_be_a_literal_boolean'])
        return value

    @model_validator(mode="after")
    def validate_receipt(self) -> "PreflightDeliverable":
        if self.status == "verified" and not all((self.verification_tool_call_id, self.recovery_artifact_id)):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.verified_deliverables_require_read_back_tool_call_and_recovery_artifact_ids'])
        if self.status == "verified" and self.required and not self.verification_command:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.required_deliverable_verification_command_missing'])
        if self.status == "planned" and any((self.verification_tool_call_id, self.recovery_artifact_id)):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.planned_deliverables_cannot_claim_a_verification_receipt'])
        return self


class TaskPreflight(BaseModel):
    """Durable research/design gate for the current task.

    This lives in the existing state block so it survives CLI process restarts
    and is validated by the same state merge and exit invariants as task phases.
    """

    model_config = ConfigDict(extra="forbid")

    # 1 is the original accepted V1 contract. V2/V3 are explicit opt-ins,
    # missing schema_version must keep legacy state readable as V1.
    schema_version: Literal[1, 2, 3] = 1
    depth: Literal["light", "standard", "deep"] = "standard"
    stage: Literal["intake", "discovery", "research", "design", "ready"] = "intake"
    objective: str = Field(default="", max_length=1200)
    scope: List[str] = Field(default_factory=list, max_length=12)
    constraints: List[str] = Field(default_factory=list, max_length=12)
    acceptance: List[str] = Field(default_factory=list, max_length=12)
    discoveries: List[str] = Field(default_factory=list, max_length=16)
    host_capabilities: List[str] = Field(default_factory=list, max_length=12)
    research_required: bool = True
    research_status: Literal["not_started", "in_progress", "complete", "not_needed", "unavailable"] = "not_started"
    research_reason: str = Field(default="", max_length=700)
    research_questions: List[str] = Field(default_factory=list, max_length=10)
    sources: List[PreflightSource] = Field(default_factory=list, max_length=20)
    research_searches: List[PreflightSearch] = Field(default_factory=list, max_length=20)
    repository_findings: List[PreflightRepositoryFinding] = Field(default_factory=list, max_length=30)
    research_limitations: List[str] = Field(default_factory=list, max_length=10)
    alternatives: List[PreflightAlternative] = Field(default_factory=list, max_length=5)
    decision_criteria: List[PreflightDecisionCriterion] = Field(default_factory=list, max_length=10)
    selected_approach: str = Field(default="", max_length=1200)
    architecture: str = Field(default="", max_length=2400)
    work_plan: List[str] = Field(default_factory=list, max_length=20)
    estimate: Optional[PreflightEstimate] = None
    execution_approval: Optional[PreflightExecutionApproval] = None
    risks: List[str] = Field(default_factory=list, max_length=12)
    milestones: List[PreflightMilestone] = Field(default_factory=list, max_length=30)
    resources: List[PreflightResource] = Field(default_factory=list, max_length=20)
    parent_contract_digest: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    # The default preserves V1/V2 compatibility. V3 requires the model to set it explicitly.
    output_mode: Literal["answer", "artifact", "mixed"] = "answer"
    deliverables: List[PreflightDeliverable] = Field(default_factory=list, max_length=20)
    readiness_note: str = Field(default="", max_length=700)
    reopen_reason: str = Field(default="", max_length=700)

    @field_validator(
        "objective", "research_reason", "selected_approach", "architecture", "readiness_note", "reopen_reason"
    )
    @classmethod
    def normalize_preflight_text(cls, value: str) -> str:
        return value.strip()

    @field_validator(
        "scope", "constraints", "acceptance", "discoveries", "host_capabilities",
        "research_questions", "research_limitations", "work_plan", "risks",
    )
    @classmethod
    def normalize_preflight_lists(cls, value: List[str]) -> List[str]:
        normalized = [item.strip() for item in value if isinstance(item, str) and item.strip()]
        if len(normalized) != len(value) or any(len(item) > 500 for item in normalized):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.preflight_lists_must_contain_bounded_nonblank_strings'])
        if len({item.casefold() for item in normalized}) != len(normalized):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.preflight_lists_must_not_contain_duplicates'])
        return normalized

    @field_validator("research_required", mode="before")
    @classmethod
    def strict_research_required(cls, value: Any) -> Any:
        if type(value) is not bool:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.research_required_must_be_a_literal_boolean'])
        return value

    @model_validator(mode="after")
    def validate_readiness_contract(self) -> "TaskPreflight":
        # V3 must explicitly classify the expected end state. The runtime does
        # not infer semantic intent from verbs, keywords or regular expressions.
        if self.schema_version >= 3 and "output_mode" not in self.model_fields_set:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.schema_v3_requires_an_explicit_output_mode_decision'])
        # A stage is a persisted checkpoint, not a label that can be skipped
        # while the model fills every field in the final `ready` update. Require
        # the artefacts that belong to the current stage before allowing the
        # runner to accept that checkpoint.
        if self.stage == "intake":
            if not self.objective or not self.acceptance:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.intake_requires_an_objective_and_observable_acceptance_criteria'])
        if self.stage in ("discovery", "research", "design", "ready"):
            if not self.discoveries or not self.host_capabilities:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.discovery_and_later_stages_require_repository_findings_and_observed_host_capabilities'])
        if self.stage == "research":
            if not self.research_required:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.research_stage_cannot_be_entered_when_research_required_false'])
            if self.research_status not in ("in_progress", "complete", "unavailable"):
                raise ValueError(errors.ERROR_MESSAGES['state.validation.research_stage_requires_in_progress_complete_or_unavailable_status'])
            if not self.research_questions:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.research_stage_requires_at_least_one_decision_critical_research_question'])
        if self.stage != "ready" and self.readiness_note:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.readiness_note_is_reserved_for_the_ready_checkpoint_clear_it_when_reopening_design'])
        if self.research_status == "not_needed":
            if self.research_required:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.not_needed_research_status_requires_research_required_false'])
            if not self.research_reason:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.not_needed_research_status_requires_a_concrete_research_reason'])
        if self.research_status == "unavailable":
            if not self.research_required:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.unavailable_research_status_requires_research_required_true'])
            if not self.research_limitations:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.unavailable_research_must_explain_its_limitations'])
        if self.research_status == "complete":
            if not self.sources:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.completed_external_research_must_include_at_least_one_source'])
            if self.depth == "deep" and self.research_required and len(self.sources) < 2:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.deep_completed_research_must_cross_check_at_least_two_sources'])
        if self.stage in ("design", "ready"):
            if not self.work_plan:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.design_requires_a_concrete_dependency_aware_work_plan'])
            if not self.selected_approach:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.design_requires_a_selected_approach'])
            if self.research_required and self.research_status not in ("complete", "unavailable"):
                raise ValueError(errors.ERROR_MESSAGES['state.validation.design_cannot_begin_before_required_research_is_complete_or_explicitly_unavailable'])
            if not self.research_required and self.research_status != "not_needed":
                raise ValueError(errors.ERROR_MESSAGES['state.validation.design_without_external_research_requires_a_reasoned_not_needed_status'])
            if self.depth in ("standard", "deep"):
                if not self.architecture or not self.alternatives:
                    raise ValueError(errors.ERROR_MESSAGES['state.validation.standard_deep_design_requires_architecture_and_compared_alternatives'])
            if self.depth == "deep" and (len(self.alternatives) < 2 or self.estimate is None):
                raise ValueError(errors.ERROR_MESSAGES['state.validation.deep_design_requires_at_least_two_alternatives_and_an_effort_estimate'])
            if self.depth == "deep" and self.schema_version >= 3 and len(self.decision_criteria) < 3:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.deep_schema_v3_design_requires_at_least_three_weighted_decision_criteria'])
        if self.schema_version >= 3:
            if self.stage in ("discovery", "research", "design", "ready") and not self.repository_findings:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.schema_v3_discovery_requires_repository_findings_tied_to_verified_file_reads'])
            if self.stage in ("design", "ready"):
                if not self.milestones:
                    raise ValueError(errors.ERROR_MESSAGES['state.validation.schema_v3_design_requires_a_strategic_milestone_roadmap'])
                if self.depth == "deep" and len(self.milestones) < 2:
                    raise ValueError(errors.ERROR_MESSAGES['state.validation.deep_schema_v3_design_requires_at_least_two_strategic_milestones'])
                if self.estimate is None or any(value is None for value in (
                    self.estimate.optimistic_elapsed_hours, self.estimate.likely_elapsed_hours,
                    self.estimate.conservative_elapsed_hours,
                )):
                    raise ValueError(errors.ERROR_MESSAGES['state.validation.schema_v3_requires_both_person_hour_and_elapsed_time_estimate_ranges'])
                approval_required = bool(
                    self.estimate and (
                        self.estimate.likely_hours >= EXECUTION_APPROVAL_THRESHOLD_HOURS
                        or (self.estimate.likely_elapsed_hours or 0) >= EXECUTION_APPROVAL_THRESHOLD_HOURS
                    )
                )
                if self.stage == "ready" and approval_required and self.execution_approval is None:
                    raise ValueError(
                        errors.ERROR_MESSAGES['state.validation.schema_v3_estimates_of_one_working_day_or_more_require_native_user_approval_before_ready']
                    )
                if self.execution_approval is not None and self.estimate is not None:
                    if (self.execution_approval.approved_hours < self.estimate.likely_hours
                            or self.execution_approval.approved_elapsed_hours < (self.estimate.likely_elapsed_hours or 0)):
                        raise ValueError(errors.ERROR_MESSAGES['state.validation.native_execution_approval_must_cover_the_likely_person_hour_and_elapsed_time_estimates'])
                if self.output_mode in ("artifact", "mixed") and not any(item.required for item in self.deliverables):
                    raise ValueError(errors.ERROR_MESSAGES['state.validation.artifact_mixed_output_requires_at_least_one_required_planned_deliverable'])
                if self.stage == "ready" and any(
                    item.required and not item.verification_command
                    for item in self.deliverables
                ):
                    raise ValueError(errors.ERROR_MESSAGES['state.validation.required_deliverable_verification_command_missing'])
                if len({item.id for item in self.deliverables}) != len(self.deliverables):
                    raise ValueError(errors.ERROR_MESSAGES['state.validation.deliverable_ids_must_be_unique'])
                if len({item.path.casefold() for item in self.deliverables}) != len(self.deliverables):
                    raise ValueError(errors.ERROR_MESSAGES['state.validation.deliverable_paths_must_be_unique'])
                if self.research_required and self.research_status == "complete":
                    minimum = 2 if self.depth == "deep" else 1
                    if len({(item.kind, item.query.casefold()) for item in self.research_searches}) < minimum:
                        raise ValueError(errors.ERROR_MESSAGES['state.validation.schema_v3_completed_research_requires_distinct_executed_searches'])
                if self.parent_contract_digest is not None and not re.fullmatch(r"[0-9a-f]{64}", self.parent_contract_digest):
                    raise ValueError(errors.ERROR_MESSAGES['state.validation.parent_contract_digest_must_be_lowercase_sha256'])
        if self.stage == "ready":
            if not self.readiness_note:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.ready_preflight_requires_a_concise_readiness_note'])
        if len({source.url.casefold() for source in self.sources}) != len(self.sources):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.preflight_sources_must_not_contain_duplicate_urls'])
        alternative_names = [alternative.name for alternative in self.alternatives]
        if len({name.casefold() for name in alternative_names}) != len(alternative_names):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.preflight_alternatives_must_have_unique_names'])
        if len({criterion.id for criterion in self.decision_criteria}) != len(self.decision_criteria):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.decision_criterion_ids_must_be_unique'])
        if len({criterion.name.casefold() for criterion in self.decision_criteria}) != len(self.decision_criteria):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.decision_criterion_names_must_be_unique'])
        expected_alternatives = set(alternative_names)
        for criterion in self.decision_criteria:
            if set(criterion.scores) != expected_alternatives or set(criterion.rationale) != expected_alternatives:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.each_decision_criterion_must_score_and_explain_every_compared_alternative_exactly_once'])
        return self


def score_matches_preflight_acceptance(score: Any, preflight: Any) -> bool:
    """Whether a score uses the exact acceptance contract of a ready V3 preflight."""
    if isinstance(preflight, dict):
        schema_version = preflight.get("schema_version")
        stage = preflight.get("stage")
        acceptance = preflight.get("acceptance")
    else:
        schema_version = getattr(preflight, "schema_version", None)
        stage = getattr(preflight, "stage", None)
        acceptance = getattr(preflight, "acceptance", None)
    if schema_version != 3 or stage != "ready":
        return True

    requirements = score.get("requirements") if isinstance(score, dict) else getattr(score, "requirements", None)
    if not isinstance(requirements, dict) or not isinstance(acceptance, list) or not acceptance:
        return False
    if any(not isinstance(key, str) or not key.strip() for key in requirements):
        return False
    if any(not isinstance(item, str) or not item.strip() for item in acceptance):
        return False
    return len(requirements) == len(acceptance) and set(requirements) == set(acceptance)


def verification_command_digest(command: str) -> str:
    """Stable digest for an exact preflight-declared shell command."""
    return hashlib.sha256(command.strip().encode("utf-8", "surrogatepass")).hexdigest()


def verified_command_receipt_matches(record: Any, command: str) -> bool:
    """Whether an executed evidence record proves this exact successful command."""
    if not isinstance(record, dict) or not isinstance(command, str) or not command.strip():
        return False
    params = record.get("params") if isinstance(record.get("params"), dict) else {}
    script = params.get("script")
    execution = record.get("execution") if isinstance(record.get("execution"), dict) else {}
    return (
        record.get("name") == "bash_exec"
        and record.get("executed") is True
        and isinstance(script, str)
        and script.strip() == command.strip()
        and execution.get("executed") is True
        and type(execution.get("exit_code")) is int
        and execution.get("exit_code") == 0
    )


def _validate_current_score_acceptance(
    scores: List[ScoreEntry], preflight: Optional[TaskPreflight], execution_round: Optional[int],
) -> None:
    """Reject a current V3 score that renames, drops, or adds acceptance criteria."""
    if preflight is None or execution_round is None:
        return
    current = next((score for score in reversed(scores) if score.round == execution_round), None)
    if current is not None and not score_matches_preflight_acceptance(current, preflight):
        raise ValueError(errors.ERROR_MESSAGES["state.score_requirements_must_match_preflight_acceptance"])


def _validate_preflight_progression(existing: Any, proposed: TaskPreflight) -> None:
    """Keep the research/design lifecycle monotonic and explicitly reopenable."""
    if existing is None:
        if proposed.stage != "intake":
            raise ValueError(errors.ERROR_MESSAGES['state.validation.every_task_preflight_must_begin_at_intake'])
        return
    try:
        previous = TaskPreflight.model_validate(existing)
    except Exception as exc:
        raise ValueError(errors.ERROR_MESSAGES['state.validation.persisted_task_preflight_is_malformed_inspect_and_repair_it']) from exc

    if previous.depth == "deep" and proposed.depth != "deep":
        raise ValueError(errors.ERROR_MESSAGES['state.validation.preflight_depth_cannot_be_reduced_after_deep_research_begins'])
    if previous.depth == "standard" and proposed.depth == "light":
        raise ValueError(errors.ERROR_MESSAGES['state.validation.preflight_depth_cannot_be_reduced_after_standard_planning_begins'])

    order = {"intake": 0, "discovery": 1, "research": 2, "design": 3, "ready": 4}
    if previous.stage == "ready":
        if proposed.stage != "ready":
            if proposed.stage != "design" or not proposed.reopen_reason:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.a_ready_preflight_can_reopen_only_to_design_with_a_concrete_reopen_reason'])
        elif proposed.model_dump() != previous.model_dump():
            # Evidence may be appended after readiness, but an already-ready
            # report must never use a stale reopen_reason as a permanent bypass
            # for changing its accepted scope, architecture or work plan.
            old = previous.model_dump()
            new = proposed.model_dump()
            append_only_fields = (
                "sources", "discoveries", "risks", "research_limitations",
                "research_searches", "repository_findings",
            )
            for key in append_only_fields:
                if key == "sources":
                    old_sources = {item["url"]: item for item in old[key]}
                    new_sources = {item["url"]: item for item in new[key]}
                    retained = all(new_sources.get(url) == item for url, item in old_sources.items())
                else:
                    retained = all(item in new[key] for item in old[key])
                if not retained:
                    raise ValueError(errors.ERROR_MESSAGES['state.validation.ready_preflight_evidence_is_append_only_existing_records_cannot_be_changed_or_removed'])
                old.pop(key, None)
                new.pop(key, None)
            old_deliverables = {item["id"]: item for item in old.get("deliverables", [])}
            new_deliverables = {item["id"]: item for item in new.get("deliverables", [])}
            if not set(old_deliverables).issubset(new_deliverables):
                raise ValueError(errors.ERROR_MESSAGES['state.validation.ready_deliverables_cannot_be_removed'])
            for deliverable_id, previous_item in old_deliverables.items():
                current_item = new_deliverables[deliverable_id]
                previous_status = previous_item.get("status", "planned")
                current_status = current_item.get("status", "planned")
                immutable_keys = ("id", "kind", "path", "purpose", "verification_command", "required")
                if any(previous_item.get(key) != current_item.get(key) for key in immutable_keys):
                    raise ValueError(errors.ERROR_MESSAGES['state.validation.ready_deliverable_identity_and_destination_are_immutable'])
                if previous_status == "verified" and previous_item != current_item:
                    raise ValueError(errors.ERROR_MESSAGES['state.validation.a_verified_deliverable_receipt_is_immutable'])
                if previous_status == "planned" and current_status not in ("planned", "verified"):
                    raise ValueError(errors.ERROR_MESSAGES['state.validation.deliverables_may_advance_only_from_planned_to_verified'])
            old.pop("deliverables", None)
            new.pop("deliverables", None)
            if old != new:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.changing_a_ready_design_requires_reopening_to_design_with_a_reason'])
        return

    if previous.research_required and not proposed.research_required:
        raise ValueError(errors.ERROR_MESSAGES['state.validation.a_research_requirement_recorded_at_intake_discovery_cannot_be_downgraded'])
    if previous.stage == "design" and proposed.research_required != previous.research_required:
        raise ValueError(errors.ERROR_MESSAGES['state.validation.research_scope_is_frozen_once_design_begins_reopen_the_task_with_new_evidence'])
    if proposed.stage == previous.stage:
        return
    if order[proposed.stage] < order[previous.stage]:
        raise ValueError(errors.ERROR_MESSAGES['state.validation.preflight_stages_cannot_move_backwards'])
    if previous.stage == "research" and previous.research_required:
        if proposed.research_status not in ("complete", "unavailable"):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.mandatory_research_must_be_completed_or_recorded_unavailable_before_design'])
    expected = {
        "intake": {"discovery"},
        "discovery": {"research" if proposed.research_required else "design"},
        "research": {"design"},
        "design": {"ready"},
    }.get(previous.stage, set())
    if proposed.stage not in expected:
        raise ValueError(errors.ERROR_MESSAGES['state.validation.preflight_stage_transition_is_out_of_order'])
    if previous.stage == "design" and proposed.stage == "ready":
        # The ready checkpoint may add its readiness explanation, but it must
        # not quietly introduce a new architecture, alternative, scope or plan
        # that was never persisted for inspection during the design stage.
        frozen_design_fields = (
            "objective", "scope", "constraints", "acceptance", "discoveries",
            "host_capabilities", "research_required", "research_status",
            "research_reason", "research_questions", "sources",
            "research_limitations", "alternatives", "decision_criteria", "selected_approach",
            "architecture", "work_plan", "estimate", "execution_approval", "risks", "milestones", "resources",
            "output_mode", "deliverables", "parent_contract_digest",
        )
        previous_data = previous.model_dump()
        proposed_data = proposed.model_dump()
        changed = [
            key for key in frozen_design_fields
            if previous_data.get(key) != proposed_data.get(key)
        ]
        if changed:
            raise ValueError(
                errors.ERROR_MESSAGES['state.validation.ready_must_confirm_the_persisted_design_unchanged_update_design_first_value'].format(value=', '.join(changed))
            )


class StateBlock(BaseModel):
    """The structured state data preserved across agent cognitive rounds."""
    task: Optional[str] = None
    # Ordered, bounded work plan for a single agent. Swarm work uses the shared
    # protocol.split DAG instead, so one task is never represented in two queues.
    preflight: Optional[TaskPreflight] = None
    quality_review: Optional[QualityReview] = None
    phases: List[TaskPhase] = Field(
        default_factory=list, min_length=2, max_length=STATE_MAX_TASK_PHASES
    )
    facts: List[str] = Field(default_factory=list)
    scores: List[ScoreEntry] = Field(default_factory=list)
    debt: List[str] = Field(default_factory=list)
    open: List[str] = Field(default_factory=list)
    # Durable, cross-run rules. Unlike facts/debt/open these are ADDITIVE and are
    # written to a separate ledger, so a new session does not erase them.
    lessons: List[Any] = Field(default_factory=list)
    exit_ready: bool = False
    deadlock: bool = False

    @field_validator("exit_ready", "deadlock", mode="before")
    @classmethod
    def strict_control_flag(cls, value: Any) -> Any:
        """Reject quoted or numeric flags instead of coercing them to True.

        Pydantic's bool coercion accepts ``"yes"``, ``"on"`` and ``1``, so a typo
        in a hand-written terminal block could mark a run ready to exit while the
        rest of the block looked valid. These two flags alone decide termination,
        an ambiguous value must invalidate the whole block and surface a diagnostic.
        """
        if value is None or isinstance(value, bool):
            return value
        raise ValueError(
            errors.ERROR_MESSAGES["state.control_flag_must_be_bool"]
        )

    @model_validator(mode="after")
    def validate_phase_graph(self) -> "StateBlock":
        phases = self.phases
        if not phases:
            return self
        by_id = {phase.id: phase for phase in phases}
        if len(by_id) != len(phases):
            raise ValueError(errors.ERROR_MESSAGES["state.phase_ids_duplicate"])
        dependents: Dict[str, List[str]] = {phase.id: [] for phase in phases}
        indegree = {phase.id: len(phase.depends_on) for phase in phases}
        for phase in phases:
            for dependency in phase.depends_on:
                if dependency not in by_id:
                    raise ValueError(
                        errors.ERROR_MESSAGES["state.phase_dependency_missing"].format(
                            phase_id=phase.id, dependency=dependency
                        )
                    )
                if dependency == phase.id:
                    raise ValueError(errors.ERROR_MESSAGES["state.phase_dependency_self"].format(phase_id=phase.id))
                dependents[dependency].append(phase.id)
        ready = [phase.id for phase in phases if indegree[phase.id] == 0]
        visited = 0
        while ready:
            current = ready.pop()
            visited += 1
            for child in dependents[current]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
        if visited != len(phases):
            raise ValueError(errors.ERROR_MESSAGES["state.phase_dependency_cycle"])

        active = [phase for phase in phases if phase.status == "in_progress"]
        if len(active) > 1:
            raise ValueError(errors.ERROR_MESSAGES["state.phase_concurrent_active"])
        for phase in phases:
            dependency_states = [by_id[dep].status for dep in phase.depends_on]
            if phase.status in ("in_progress", "completed") and any(
                status != "completed" for status in dependency_states
            ):
                raise ValueError(
                    errors.ERROR_MESSAGES["state.phase_dependency_incomplete"].format(
                        phase_id=phase.id
                    )
                )
            if phase.status in ("completed", "blocked", "cancelled") and not phase.evidence:
                raise ValueError(
                    errors.ERROR_MESSAGES["state.phase_evidence_required"].format(
                        status=phase.status, phase_id=phase.id
                    )
                )
        return self


class StateManager:
    """State management service with atomic disk persistence."""

    @classmethod
    def load_state(cls) -> Dict[str, Any]:
        """Loads and parses the master JINX.yaml configuration state."""
        jinx_path = _resolve_jinx_path()
        if not jinx_path.exists():
            return {}
        try:
            with open(jinx_path, "r", encoding="utf-8") as f:
                data = load_yaml_document(f, allow_flow=True)
                return data if isinstance(data, dict) else {}
        except (yaml.YAMLError, OSError, ValueError) as e:      # ValueError: not UTF-8, or a date that cannot exist
            logger.error(errors.LOG_MESSAGES['state.read_jinx_yaml_at'], jinx_path, e)
            return {}

    @classmethod
    def persist_state(cls, data: Dict[str, Any]) -> None:
        """Persists the master state to JINX.yaml atomically."""
        atomic_write_yaml(_resolve_jinx_path(), data)


def _normalize_score_entry(entry: Any) -> Dict[str, Any]:
    """Normalizes a single score entry to the full ScoreEntry format.

    Handles both:
    - Full format:    {round, approach, requirements: {name: bool}, pass_count, all_pass}
    - Simplified:     {round, verdict: "pass"|"fail", detail: <string>}
    """
    if not isinstance(entry, dict):
        return entry
    entry = dict(entry)
    # Already in full format with requirements. Keep pass_count/all_pass truthful
    # before validation: an entry that claims all requirements passed while one of
    # them is false used to be stored verbatim, leaving contradictory state on disk
    # even though ``check_exit`` would refuse to terminate on it. Recomputing the
    # count and forcing ``all_pass`` down for a failed requirement makes the stored
    # entry match the requirement map without ever upgrading a ``False`` to a pass
    # (a model may still mark the round failed for work outside the named map).
    if entry.get("requirements") and isinstance(entry["requirements"], dict):
        requirements = entry["requirements"]
        passed = sum(value is True for value in requirements.values())
        entry["pass_count"] = passed
        if passed != len(requirements):
            entry["all_pass"] = False
        return entry

    # Simplified verdict format
    verdict = entry.get("verdict")
    if verdict is not None:
        is_pass = str(entry.get("verdict") or "").strip().casefold() in (
            "pass", "passed", "ok", "true", "1",
        )
        detail_value = entry.get("detail")
        approach_value = entry.get("approach")
        normalized = {
            "round": entry.get("round", 0),
            "approach": _safe_approach_text(detail_value if detail_value is not None else approach_value),
            "requirements": {"task_complete": is_pass},
            "pass_count": 1 if is_pass else 0,
            "all_pass": is_pass,
        }
        if entry.get("prior_failure"):
            normalized["prior_failure"] = entry["prior_failure"]
        if entry.get("approach_graph"):
            normalized["approach_graph"] = entry["approach_graph"]
        for field in ("hypothesis", "prediction_check", "cause", "plan"):
            value = entry.get(field)
            if value is not None and str(value).strip():
                normalized[field] = value
        return normalized

    return entry


def _normalize_state_update(update: Dict[str, Any]) -> Dict[str, Any]:
    """Normalizes the entire state update block before validation.

    Ensures all score entries are in the full ScoreEntry format so
    pydantic model_validate does not reject them.

    None-valued fields are ignored intentionally so partial updates can
    preserve existing state while still allowing explicit boolean flags like
    ``deadlock`` or ``exit_ready`` to be applied.
    """
    clean_update = {k: v for k, v in update.items() if v is not None}
    if "scores" in clean_update and isinstance(clean_update["scores"], list):
        clean_update["scores"] = [_normalize_score_entry(e) for e in clean_update["scores"]]
    return clean_update


def merge_scores(
    existing: List[Dict[str, Any]], incoming: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Merge score entries by round number instead of replacing the whole list.

    The model is asked to re-send its full score history, but it is no longer
    required to: any entry whose ``round`` already exists replaces that stored
    entry, and rounds missing from ``incoming`` are preserved. That makes a
    delta-only reply safe and removes the silent-data-loss mode where omitting a
    round permanently deleted it from disk.

    Abridged entries in the incoming model echo are read-only and never promoted
    into stored history. Entries lacking an integer ``round`` are keyed
    positionally so they survive round-trips without colliding with numbered
    entries. Unnumbered entries are emitted BEFORE the numbered history:
    ``check_exit`` reads ``scores[-1]`` as the current round, so a legacy entry
    sitting last would be mistaken for it.
    """
    merged: Dict[Any, Dict[str, Any]] = {}
    anon = 0
    for is_incoming, entries in ((False, existing or []), (True, incoming or [])):
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            if is_incoming and entry.get("abridged"):
                continue
            rnd = entry.get("round")
            if isinstance(rnd, int) and not isinstance(rnd, bool):
                key: Any = rnd
            else:
                key = ("anon", anon)
                anon += 1
            entry = dict(entry)
            entry.pop("abridged", None)
            merged[key] = entry

    numbered = sorted((k, v) for k, v in merged.items() if isinstance(k, int))
    unnumbered = [v for k, v in merged.items() if not isinstance(k, int)]
    return unnumbered + [v for _, v in numbered]


def normalize_text_list(items: List[str], cap: int = 0, item_chars: Optional[int] = None) -> List[str]:
    """Deduplicate a prose list, preserving order, then apply an optional cap.

    ``facts``, ``debt`` and ``open`` are curated working memory: the model sends
    the list it wants to keep, so they are replaced rather than accumulated,
    otherwise a wrong belief could never be retracted. What this fixes is the
    growth problem, not the ownership problem: near-duplicate entries collapse to
    one, and ``facts`` (re-sent every round, so the dominant per-round cost in a
    long task) is capped, oldest dropped first.

    Duplicate detection ignores case, punctuation and whitespace, so
    "Doesn't work." and "doesnt work" collapse into a single entry.
    """
    out: List[str] = []
    seen = set()
    for raw in items or []:
        if not isinstance(raw, str):
            raw = str(raw)
        text = raw.strip()
        if not text:
            continue
        norm = _normalize_fact(text)
        if norm in seen:
            continue
        limit = TEXT_ITEM_CHARS if item_chars is None else item_chars
        if limit > 0 and len(text) > limit:
            cut = len(text) - limit
            text = text[:limit] + prompts.TEXT_ITEM_TRUNCATED % cut
        seen.add(norm)
        out.append(text)
    if cap and len(out) > cap:
        logger.debug(errors.LOG_MESSAGES['state.text_list_cap_d'], cap, len(out) - cap)
        out = out[-cap:]
    return out


def _normalize_fact(text: str) -> str:
    """Normalizes a fact for near-duplicate detection.

    Case, punctuation and whitespace are ignored, so "Doesn't work." and
    "doesnt work" collapse to one entry.
    """
    lowered = text.lower()
    stripped = "".join(ch for ch in lowered if ch.isalnum() or ch.isspace())
    return " ".join(stripped.split())


def read_jinx() -> Dict[str, Any]:
    """Reads and parses the JINX state manifest file."""
    return StateManager.load_state()


def write_jinx(data: Dict[str, Any]) -> None:
    """Serializes the configuration dictionary to JINX.yaml on disk.

    Raises OSError if persistence fails.
    """
    StateManager.persist_state(data)


# A rejection reason names at most this many failing fields and quotes at most
# this many characters of each received value, so one bad block cannot make the
# diagnostic larger than the state it is about.
def _error_path(loc: Any, prefix: str = "") -> str:
    """Renders a pydantic location the way the model wrote it: state.scores[0].all_pass."""
    path = prefix
    for part in loc or ():
        if isinstance(part, int):
            path += "[%d]" % part
        else:
            path += ("." if path else "") + str(part)
    return path or "state"


def _describe_validation_error(exc: Exception, prefix: str = "") -> str:
    """Names the failing fields of a rejected block, for the model.

    ``str(exc)`` of a pydantic error is a multi-line report whose first line is
    only a count ("2 validation errors for StateBlock"). Reporting that line told
    the model its block was wrong but never where, so the next attempt could only
    guess. This names up to ``REASON_MAX_FIELDS`` fields with what was wrong and a
    clipped quote of what was received. Anything that is not a pydantic error
    falls back to the exception's first line.
    """
    try:
        errors = exc.errors()  # type: ignore[attr-defined]
    except Exception:
        errors = []
    if not errors:
        lines = str(exc).strip().splitlines()
        return (lines[0] if lines else prompts.STATE_REASON_UNKNOWN)[:200]

    parts: List[str] = []
    for err in errors[:REASON_MAX_FIELDS]:
        got = repr(err.get("input"))
        if len(got) > REASON_INPUT_CHARS:
            got = got[:REASON_INPUT_CHARS] + "..."
        parts.append(
            prompts.STATE_FIELD_ERROR
            % (_error_path(err.get("loc"), prefix), err.get("msg") or "invalid", got)
        )
    if len(errors) > REASON_MAX_FIELDS:
        parts.append(prompts.STATE_FIELD_ERRORS_MORE % (len(errors) - REASON_MAX_FIELDS))
    return ", ".join(parts)


# Keys the runner keeps inside ``protocol.loop`` next to the model's own ``min``.
# ``agent_set`` marks a ``min`` that came from the model, not from a person, and
# ``config_min`` remembers the configured value that sizing replaced. They are
# written only by ``_apply_protocol``. A block that names them is not believed.
AGENT_SET_KEY: str = "agent_set"
CONFIG_MIN_KEY: str = "config_min"


def is_count(value: Any) -> bool:
    """True for a plain integer. ``bool`` is an ``int`` in Python and is not a count."""
    return isinstance(value, int) and not isinstance(value, bool)


def _apply_protocol(jinx: Dict[str, Any], update: Dict[str, Any]) -> None:
    """Merge protocol settings while keeping the round floor user/runtime-owned.

    Model-authored ``protocol.loop.min`` used to ratchet the runner's minimum
    cycles upward and distract the agent from the task. The key is ignored from
    agent updates, and legacy configured values are ignored by the runner. The
    CLI keeps accepting ``--min`` only as a compatibility option. It has no effect.
    """
    protocol = jinx.get("protocol")
    if not isinstance(protocol, dict):
        protocol = {}
        jinx["protocol"] = protocol
    for key, value in update.items():
        if key != "loop":
            protocol[key] = value
            continue
        if not isinstance(value, dict):
            continue
        loop = protocol.get("loop")
        if not isinstance(loop, dict):
            loop = {}
            protocol["loop"] = loop
        # Ignore both internal marker keys and the model-controlled minimum.
        other = {
            key: item for key, item in value.items()
            if key not in (AGENT_SET_KEY, CONFIG_MIN_KEY, "min")
        }
        loop.update(other)


def _validate_phase_progression(existing: Any, proposed: List[TaskPhase]) -> None:
    """Validate state transitions for the durable, append-only single-agent plan.

    A phase is a small work contract, not free-form progress prose. Once a plan
    exists every phase remains represented until the run ends, obsolete work is
    explicitly cancelled with a reason instead of disappearing from history.
    The acceptance contract becomes immutable when work starts.
    """
    if existing is None or existing == []:
        return
    if not isinstance(existing, list):
        raise ValueError(errors.ERROR_MESSAGES["state.phase_plan_malformed"])
    try:
        previous_block = StateBlock.model_validate({"phases": existing})
    except Exception as exc:
        raise ValueError(errors.ERROR_MESSAGES["state.phase_plan_malformed"]) from exc
    previous: Dict[str, Dict[str, Any]] = {
        phase.id: phase.model_dump() for phase in previous_block.phases
    }
    current = {phase.id: phase for phase in proposed}
    if set(previous) - set(current):
        missing = sorted(set(previous) - set(current))
        raise ValueError(
            errors.ERROR_MESSAGES["state.phase_plan_remove_forbidden"].format(
                phase_ids=", ".join(missing)
            )
        )

    terminal = {"completed", "cancelled"}
    for phase_id, old in previous.items():
        new = current[phase_id]
        old_status = old.get("status", "pending")
        old_contract = (old.get("title"), old.get("acceptance"), old.get("depends_on", []), old.get("milestone_ids", []))
        new_contract = (new.title, new.acceptance, new.depends_on, new.milestone_ids)

        if old_status in terminal:
            if new.status != old_status or new_contract != old_contract or new.evidence != old.get("evidence", ""):
                raise ValueError(errors.ERROR_MESSAGES["state.phase_terminal_immutable"].format(phase_id=phase_id))
            continue

        if old_status == "in_progress" and new.status == "pending":
            raise ValueError(errors.ERROR_MESSAGES["state.phase_started_reset"].format(phase_id=phase_id))
        if old_status == "pending" and new.status == "completed":
            raise ValueError(errors.ERROR_MESSAGES["state.phase_pending_complete"].format(phase_id=phase_id))
        if old_status == "blocked" and new.status == "pending":
            raise ValueError(errors.ERROR_MESSAGES["state.phase_blocked_reset"].format(phase_id=phase_id))
        if old_status == "blocked" and new.status == "completed":
            raise ValueError(errors.ERROR_MESSAGES["state.phase_blocked_complete"].format(phase_id=phase_id))

        if old_status in ("in_progress", "blocked") and new_contract != old_contract:
            raise ValueError(errors.ERROR_MESSAGES["state.phase_contract_immutable"].format(phase_id=phase_id))

    for phase in proposed:
        if phase.id not in previous and phase.status != "pending":
            raise ValueError(errors.ERROR_MESSAGES["state.phase_new_not_pending"].format(phase_id=phase.id))


def _canonical_url(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    parsed = urlsplit(value.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.username or parsed.password:
        return None
    return value.strip().rstrip("/")


def _validate_v3_execution_map(
    preflight: TaskPreflight, phases: Any, split_plan: Any, *, require_swarm: bool = False,
) -> None:
    """Require every strategic milestone to map to one real DAG node."""
    if preflight.schema_version < 3 or preflight.stage not in ("design", "ready"):
        return
    if require_swarm and (phases or not split_plan):
        raise ValueError(errors.ERROR_MESSAGES['state.validation.root_session_requires_protocol_split'])
    if bool(phases) == bool(split_plan):
        raise ValueError(errors.ERROR_MESSAGES['state.validation.schema_v3_ready_requires_exactly_one_execution_dag_phases_or_protocol_split'])

    nodes: Dict[str, Dict[str, Any]] = {}
    if phases:
        if not isinstance(phases, list):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.schema_v3_phases_must_be_a_list'])
        for phase in phases:
            if not isinstance(phase, dict):
                raise ValueError(errors.ERROR_MESSAGES['state.validation.schema_v3_phase_entries_must_be_mappings'])
            node_id = phase.get("id")
            nodes[node_id] = {
                "acceptance": phase.get("acceptance") or [],
                "milestone_ids": phase.get("milestone_ids") or [],
                "depends_on": phase.get("depends_on") or [],
            }
    else:
        if not isinstance(split_plan, dict):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.schema_v3_protocol_split_must_contain_an_execution_dag'])
        from . import split as split_module
        try:
            split_plan = (
                split_module.validate_required_swarm_plan(split_plan)
                if require_swarm else split_module.validate_plan(split_plan)
            )
        except Exception as exc:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.schema_v3_protocol_split_is_not_a_valid_execution_dag_value'].format(value=str(exc))) from exc
        tasks = split_plan.get("tasks")
        if not isinstance(tasks, list) or not tasks:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.schema_v3_protocol_split_must_contain_an_execution_dag'])
        for task in tasks:
            if not isinstance(task, dict):
                raise ValueError(errors.ERROR_MESSAGES['state.validation.schema_v3_split_task_entries_must_be_mappings'])
            node_id = task.get("id")
            nodes[node_id] = {
                "acceptance": task.get("acceptance") or [],
                "milestone_ids": task.get("milestone_ids") or [],
                "depends_on": task.get("depends_on") or [],
            }

    if len(nodes) != (len(phases) if phases else len(split_plan.get("tasks") or [])):
        raise ValueError(errors.ERROR_MESSAGES['state.validation.schema_v3_execution_dag_contains_duplicate_node_ids'])

    by_milestone = {item.id: item for item in preflight.milestones}
    if len(by_milestone) != len(preflight.milestones):
        raise ValueError(errors.ERROR_MESSAGES['state.validation.schema_v3_milestone_ids_must_be_unique'])
    owner_count: Dict[str, int] = {mid: 0 for mid in by_milestone}
    owner_by_milestone: Dict[str, str] = {}
    for node_id, node in nodes.items():
        if not isinstance(node_id, str) or not node_id:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.schema_v3_execution_node_id_is_missing'])
        milestone_ids = node["milestone_ids"]
        if not isinstance(milestone_ids, list) or len(set(milestone_ids)) != len(milestone_ids):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.schema_v3_execution_node_milestone_ids_must_be_a_unique_list'])
        acceptance = node["acceptance"]
        if not isinstance(acceptance, list):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.schema_v3_execution_node_acceptance_must_be_a_list'])
        for milestone_id in milestone_ids:
            milestone = by_milestone.get(milestone_id)
            if milestone is None:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.execution_node_references_an_unknown_strategic_milestone'])
            owner_count[milestone_id] += 1
            owner_by_milestone[milestone_id] = node_id
            if milestone.owner_id != node_id:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.strategic_milestone_owner_id_does_not_match_its_execution_node'])
            if not set(milestone.acceptance).issubset(set(acceptance)):
                raise ValueError(errors.ERROR_MESSAGES['state.validation.execution_node_acceptance_must_preserve_every_milestone_criterion_verbatim'])
    if any(count != 1 for count in owner_count.values()):
        raise ValueError(errors.ERROR_MESSAGES['state.validation.every_strategic_milestone_must_have_exactly_one_execution_owner'])

    # Verify that milestone dependencies are reflected by a path in the actual DAG.
    ancestors: Dict[str, set[str]] = {}
    for node_id, node in nodes.items():
        seen: set[str] = set()
        pending = list(node["depends_on"])
        while pending:
            dependency = pending.pop()
            if dependency in seen:
                continue
            if dependency not in nodes:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.execution_dag_contains_a_dependency_on_an_unknown_node'])
            seen.add(dependency)
            pending.extend(nodes[dependency]["depends_on"] or [])
        ancestors[node_id] = seen
    for milestone in preflight.milestones:
        for dependency_id in milestone.depends_on:
            dependency = by_milestone.get(dependency_id)
            if dependency is None:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.strategic_milestone_depends_on_an_unknown_milestone'])
            prerequisite_owner = owner_by_milestone[dependency_id]
            dependent_owner = owner_by_milestone[milestone.id]
            if prerequisite_owner == dependent_owner or prerequisite_owner not in ancestors[dependent_owner]:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.execution_dag_does_not_preserve_a_strategic_milestone_dependency'])


def _validate_v3_evidence(
    preflight: TaskPreflight, *, evidence_ledger: Any,
    host_capabilities: Any, host_capabilities_confirmed: bool,
    parent_contract: Any = None, assigned_milestone_ids: Any = None,
    recovery_ledger: Any = None,
) -> None:
    """Bind model-authored research and resource claims to successful host calls."""
    if preflight.schema_version < 3:
        return
    if preflight.stage in ("discovery", "research", "design", "ready"):
        if not host_capabilities_confirmed or not isinstance(host_capabilities, list):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.schema_v3_cannot_complete_discovery_before_the_host_capability_handshake_is_confirmed'])
        expected_capabilities = host_capabilities if host_capabilities else ["none"]
        if preflight.host_capabilities != expected_capabilities:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.preflight_host_capabilities_must_exactly_match_the_host_handshake_use_none_for_an_empty_set'])

    entries = evidence_ledger if isinstance(evidence_ledger, list) else []
    by_id = {entry.get("tool_call_id"): entry for entry in entries if isinstance(entry, dict) and isinstance(entry.get("tool_call_id"), str)}
    inherited_ids = set()
    inherited_evidence = parent_contract.get("evidence") if isinstance(parent_contract, dict) else []
    for inherited in inherited_evidence if isinstance(inherited_evidence, list) else []:
        if not isinstance(inherited, dict) or not isinstance(inherited.get("tool_call_id"), str):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.parent_preflight_contract_contains_malformed_inherited_evidence'])
        inherited_id = inherited["tool_call_id"]
        existing = by_id.get(inherited_id)
        if existing is not None and existing != inherited:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.parent_and_worker_host_tool_ids_collide_with_different_evidence'])
        by_id[inherited_id] = inherited
        inherited_ids.add(inherited_id)

    for finding in preflight.repository_findings:
        entry = by_id.get(finding.tool_call_id)
        if not entry or entry.get("name") != "file_read" or entry.get("executed") is not True:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.repository_findings_must_cite_a_successful_host_file_read_call'])
        structured = entry.get("structured_content") if isinstance(entry.get("structured_content"), dict) else {}
        file_record = structured.get("file") if isinstance(structured.get("file"), dict) else {}
        params = entry.get("params") if isinstance(entry.get("params"), dict) else {}
        verified_file = entry.get("verified_file") if isinstance(entry.get("verified_file"), dict) else {}
        requested_path = normalize_evidence_path(params.get("path"))
        returned_path = normalize_evidence_path(file_record.get("path") or verified_file.get("path"))
        # Older run-state records stripped leading dots from this compact summary
        # path. The structured host path and original request remain authoritative.
        if (file_record.get("read_success") is not True or requested_path != returned_path
                or returned_path != normalize_evidence_path(finding.path)
                or (verified_file.get("byte_length") is None and not verified_file.get("sha256"))):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.repository_finding_file_read_path_does_not_match_the_host_result'])

    for search in preflight.research_searches:
        if host_capabilities_confirmed and search.kind not in (host_capabilities or []):
            if not all(call_id in inherited_ids for call_id in search.tool_call_ids):
                raise ValueError(errors.ERROR_MESSAGES['state.validation.research_search_kind_is_not_declared_by_the_negotiated_host_capabilities'])
        returned_urls = set()
        for call_id in search.tool_call_ids:
            entry = by_id.get(call_id)
            if not entry or entry.get("name") != search.kind or entry.get("executed") is not True:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.research_searches_must_cite_a_successful_matching_host_search_call'])
            params = entry.get("params") if isinstance(entry.get("params"), dict) else {}
            if params.get("query") != search.query:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.research_search_query_must_match_the_exact_host_request'])
            structured = entry.get("structured_content") if isinstance(entry.get("structured_content"), dict) else {}
            raw_records = structured.get("source_records") or structured.get("results") or []
            if not isinstance(raw_records, list):
                raise ValueError(errors.ERROR_MESSAGES['state.validation.host_search_results_must_be_a_structured_list'])
            for item in raw_records:
                if isinstance(item, dict):
                    url = _canonical_url(item.get("canonical_url") or item.get("url"))
                    if url:
                        returned_urls.add(url.casefold())
        if not search.source_urls or not set(url.casefold() for url in search.source_urls).issubset(returned_urls):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.research_search_source_urls_must_originate_in_its_exact_structured_host_result'])

    if preflight.research_required and preflight.research_status == "complete":
        minimum = 2 if preflight.depth == "deep" else 1
        distinct_queries = {(item.kind, item.query.casefold()) for item in preflight.research_searches}
        if len(distinct_queries) < minimum:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.completed_schema_v3_research_does_not_meet_its_distinct_search_minimum'])
        searched_urls = {url.casefold() for item in preflight.research_searches for url in item.source_urls}
        for source in preflight.sources:
            if _canonical_url(source.url).casefold() not in searched_urls:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.consulted_source_url_must_originate_in_a_recorded_search_result'])
            entry = by_id.get(source.tool_call_id) if source.tool_call_id else None
            if not entry or entry.get("name") != "web_fetch" or entry.get("executed") is not True:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.every_consulted_source_must_cite_a_successful_web_fetch_call'])
            structured = entry.get("structured_content") if isinstance(entry.get("structured_content"), dict) else {}
            record = structured.get("source") or structured.get("result")
            record = record if isinstance(record, dict) else {}
            if _canonical_url(record.get("canonical_url") or record.get("url")) != _canonical_url(source.url):
                raise ValueError(errors.ERROR_MESSAGES['state.validation.preflight_source_url_does_not_match_the_fetched_host_source'])
            for field, source_field in (
                ("title", "title"), ("publisher", "publisher"),
                ("published_at", "published_at"), ("updated_at", "updated_at"),
            ):
                observed = record.get(field)
                declared = getattr(source, source_field)
                if observed is not None and declared is not None and str(observed).strip() != str(declared).strip():
                    raise ValueError(errors.ERROR_MESSAGES['state.validation.preflight_source_metadata_does_not_match_the_host_fetch_result'])

    recovery_records = recovery_ledger if isinstance(recovery_ledger, list) else []
    recovery_by_id = {
        item.get("artifact_id"): item for item in recovery_records
        if isinstance(item, dict) and isinstance(item.get("artifact_id"), str)
    }
    for deliverable in preflight.deliverables:
        if deliverable.status != "verified":
            continue
        readback = by_id.get(deliverable.verification_tool_call_id)
        if not readback or readback.get("name") != "file_read" or readback.get("executed") is not True:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.verified_deliverables_must_cite_a_successful_file_read_read_back'])
        structured = readback.get("structured_content") if isinstance(readback.get("structured_content"), dict) else {}
        file_record = structured.get("file") if isinstance(structured.get("file"), dict) else {}
        params = readback.get("params") if isinstance(readback.get("params"), dict) else {}
        verified_file = readback.get("verified_file") if isinstance(readback.get("verified_file"), dict) else {}
        expected_path = normalize_evidence_path(deliverable.path)
        requested_path = normalize_evidence_path(params.get("path"))
        returned_path = normalize_evidence_path(file_record.get("path") or verified_file.get("path"))
        if (file_record.get("read_success") is not True or requested_path != expected_path
                or returned_path != expected_path
                or (verified_file.get("byte_length") is None and not verified_file.get("sha256"))):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.deliverable_read_back_path_does_not_match_its_declared_receipt'])
        if deliverable.required:
            if not deliverable.verification_command:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.required_deliverable_verification_command_missing'])
            matching_check = any(
                verified_command_receipt_matches(record, deliverable.verification_command)
                for record in by_id.values()
            )
            if not matching_check:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.required_deliverable_verification_receipt_missing'])
        recovery_item = recovery_by_id.get(deliverable.recovery_artifact_id)
        if (not recovery_item or recovery_item.get("status") != "verified"
                or recovery_item.get("target_path") != expected_path
                or recovery_item.get("verification_tool_call_id") != deliverable.verification_tool_call_id):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.verified_deliverable_must_reference_the_matching_durable_recovery_vault_receipt'])

    estimate = preflight.estimate
    approval_required = bool(
        preflight.stage == "ready" and estimate is not None and (
            estimate.likely_hours >= EXECUTION_APPROVAL_THRESHOLD_HOURS
            or (estimate.likely_elapsed_hours or 0) >= EXECUTION_APPROVAL_THRESHOLD_HOURS
        )
    )
    execution_approval = preflight.execution_approval
    if approval_required and execution_approval is None:
        raise ValueError(errors.ERROR_MESSAGES['state.validation.large_v3_execution_estimate_requires_a_native_approval_record'])
    if execution_approval is not None:
        if estimate is None:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.execution_approval_cannot_exist_without_a_persisted_estimate'])
        approval_id = execution_approval.request_id
        is_inherited_approval = approval_id in inherited_ids
        inherited_capabilities = parent_contract.get("host_capabilities", []) if isinstance(parent_contract, dict) else []
        approval_capabilities = set(host_capabilities or []) | set(inherited_capabilities or [])
        if "user_approval" not in approval_capabilities:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.execution_estimate_approval_requires_the_negotiated_user_approval_host_capability'])
        approval_entry = by_id.get(approval_id)
        if (not approval_entry or approval_entry.get("name") != "user_approval"
                or approval_entry.get("executed") is not True):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.execution_estimate_approval_must_cite_an_actually_executed_native_user_approval_call'])
        approval_params = approval_entry.get("params") if isinstance(approval_entry.get("params"), dict) else {}
        approval_result = approval_entry.get("structured_content") if isinstance(approval_entry.get("structured_content"), dict) else {}
        decision = approval_result.get("approval") if isinstance(approval_result.get("approval"), dict) else {}
        if approval_params.get("approval_type") != "execution_estimate":
            raise ValueError(errors.ERROR_MESSAGES['state.validation.execution_approval_call_must_use_approval_type_execution_estimate'])

        # A worker may inherit the root user's approval from the immutable,
        # digest-bound parent contract. In that case compare the native request
        # with the root estimate, then ensure the worker's estimate fits inside
        # the approved budget instead of asking the user to approve the same
        # project repeatedly in every worker session.
        approval_estimate = estimate
        if is_inherited_approval:
            parent_report = parent_contract.get("preflight") if isinstance(parent_contract, dict) else None
            parent_approval = parent_report.get("execution_approval") if isinstance(parent_report, dict) else None
            parent_estimate = parent_report.get("estimate") if isinstance(parent_report, dict) else None
            if (not isinstance(parent_approval, dict) or parent_approval.get("request_id") != approval_id
                    or not isinstance(parent_estimate, dict)):
                raise ValueError(errors.ERROR_MESSAGES['state.validation.inherited_execution_approval_is_not_present_in_the_immutable_parent_preflight'])
            if (parent_approval.get("approved_hours") != execution_approval.approved_hours
                    or parent_approval.get("approved_elapsed_hours") != execution_approval.approved_elapsed_hours):
                raise ValueError(errors.ERROR_MESSAGES['state.validation.worker_execution_approval_amounts_differ_from_the_root_user_s_approved_budget'])
            approval_estimate = PreflightEstimate.model_validate(parent_estimate)
            if (estimate.likely_hours > execution_approval.approved_hours
                    or (estimate.likely_elapsed_hours or 0) > execution_approval.approved_elapsed_hours):
                raise ValueError(errors.ERROR_MESSAGES['state.validation.worker_estimate_exceeds_the_inherited_root_execution_approval_budget'])

        if (approval_params.get("estimated_hours") != approval_estimate.likely_hours
                or approval_params.get("estimated_elapsed_hours") != approval_estimate.likely_elapsed_hours):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.native_approval_request_must_show_the_exact_likely_person_hour_and_elapsed_time_estimates'])
        if decision.get("decision") != "approve":
            raise ValueError(errors.ERROR_MESSAGES['state.validation.native_execution_approval_was_not_approved_by_the_user'])
        try:
            returned_hours = float(decision.get("approved_hours"))
            returned_elapsed = float(decision.get("approved_elapsed_hours"))
        except (TypeError, ValueError):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.native_execution_approval_must_return_approved_hours_and_approved_elapsed_hours'])
        if (abs(returned_hours - execution_approval.approved_hours) > 1e-6
                or abs(returned_elapsed - execution_approval.approved_elapsed_hours) > 1e-6
                or returned_hours < approval_estimate.likely_hours
                or returned_elapsed < (approval_estimate.likely_elapsed_hours or 0)):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.execution_approval_amounts_do_not_match_the_human_decision_or_do_not_cover_the_approved_estimate'])

    for resource in preflight.resources:
        if resource.status != "approved":
            continue
        approval = by_id.get(resource.approval_request_id)
        if not approval or approval.get("name") != "user_approval" or approval.get("executed") is not True:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.approved_resource_must_cite_an_executed_native_user_approval_call'])
        structured = approval.get("structured_content") if isinstance(approval.get("structured_content"), dict) else {}
        decision = structured.get("approval") if isinstance(structured.get("approval"), dict) else {}
        params = approval.get("params") if isinstance(approval.get("params"), dict) else {}
        if decision.get("decision") != "approve":
            raise ValueError(errors.ERROR_MESSAGES['state.validation.resource_approval_result_does_not_contain_a_human_approve_decision'])
        if params.get("approval_type") != "resource":
            raise ValueError(errors.ERROR_MESSAGES['state.validation.resource_approval_call_must_use_approval_type_resource'])
        expected = {
            "resource_kind": resource.kind, "resource_name": resource.name, "resource_url": resource.url,
            "destination": resource.destination, "licence": resource.licence,
            "version": resource.version, "scope": resource.scope,
        }
        if any(value is not None and params.get(key) != value for key, value in expected.items()):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.resource_approval_request_does_not_match_the_exact_approved_resource'])
        source_entries = [entry for entry in entries if entry.get("name") in ("asset_search", "integration_search", "web_fetch") and entry.get("executed") is True]
        source_match = False
        for entry in source_entries:
            structured_result = entry.get("structured_content") if isinstance(entry.get("structured_content"), dict) else {}
            records = structured_result.get("source_records") or structured_result.get("results") or []
            if isinstance(records, list):
                for record in records:
                    if isinstance(record, dict) and _canonical_url(record.get("canonical_url") or record.get("url")) == _canonical_url(resource.url):
                        expected_fact = record.get("licence") if resource.kind == "asset" else record.get("version")
                        declared_fact = resource.licence if resource.kind == "asset" else resource.version
                        if expected_fact is not None and expected_fact == declared_fact:
                            source_match = True
            source = structured_result.get("source") or structured_result.get("result")
            if isinstance(source, dict) and _canonical_url(source.get("canonical_url") or source.get("url")) == _canonical_url(resource.url):
                expected_fact = source.get("licence") if resource.kind == "asset" else source.get("version")
                declared_fact = resource.licence if resource.kind == "asset" else resource.version
                if expected_fact is not None and expected_fact == declared_fact:
                    source_match = True
        if not source_match:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.approved_resource_licence_version_must_be_confirmed_by_a_structured_host_source_result'])

    if parent_contract is None or parent_contract == {}:
        if preflight.parent_contract_digest is not None:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.root_preflight_cannot_claim_a_parent_contract_digest_without_an_inherited_contract'])
    else:
        digest = parent_contract.get("digest") if isinstance(parent_contract, dict) else None
        payload = parent_contract.get("preflight") if isinstance(parent_contract, dict) else None
        evidence = parent_contract.get("evidence") if isinstance(parent_contract, dict) else None
        capabilities = parent_contract.get("host_capabilities") if isinstance(parent_contract, dict) else None
        canonical_value = {"preflight": payload, "evidence": evidence, "host_capabilities": capabilities}
        valid_contract_shape = isinstance(payload, dict) and isinstance(evidence, list) and isinstance(capabilities, list)
        actual = hashlib.sha256(canonical_yaml_bytes(canonical_value)).hexdigest() if valid_contract_shape else ""
        legacy = (
            hashlib.sha256(json.dumps(
                canonical_value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            ).encode("utf-8")).hexdigest()
            if valid_contract_shape else ""
        )
        if not digest or digest not in (actual, legacy) or preflight.parent_contract_digest != digest:
            raise ValueError(errors.ERROR_MESSAGES['state.validation.worker_preflight_does_not_match_the_immutable_parent_contract_digest'])
        if preflight.stage == "ready":
            assigned = set(assigned_milestone_ids or [])
            worker_milestones = {item.id for item in preflight.milestones}
            if not assigned or worker_milestones != assigned:
                raise ValueError(errors.ERROR_MESSAGES['state.validation.worker_preflight_milestones_must_exactly_match_its_assigned_milestone_scope'])



def _quality_score_passes(entry: Any) -> bool:
    """Return true only for a structurally complete, literal passing score."""
    if not isinstance(entry, dict):
        return False
    requirements = entry.get("requirements")
    if not isinstance(requirements, dict) or not requirements:
        return False
    if any(not isinstance(key, str) or not key.strip() for key in requirements):
        return False
    if any(type(value) is not bool for value in requirements.values()):
        return False
    return (
        all(requirements.values())
        and entry.get("all_pass") is True
        and type(entry.get("pass_count")) is int
        and entry.get("pass_count") == len(requirements)
    )


def _validate_quality_review_progression(
    existing: Any, proposed: QualityReview, merged_scores: List[Dict[str, Any]],
    preflight: Optional[TaskPreflight] = None,
) -> None:
    """Tie each quality review to the current passing score and a prior passing baseline."""
    if isinstance(existing, dict):
        try:
            previous = QualityReview.model_validate(existing)
        except Exception as exc:
            raise ValueError(errors.ERROR_MESSAGES["state.quality_review_history_invalid"]) from exc
        if proposed.model_dump() == previous.model_dump():
            # Re-echoing the prior review is harmless. The runtime round gate will
            # still reject it when it is stale for the current round.
            return
        expected_iteration = previous.iteration + 1
        if proposed.iteration != expected_iteration:
            raise ValueError(errors.ERROR_MESSAGES["state.quality_review_iteration_invalid"].format(
                expected=expected_iteration,
            ))
        if proposed.reviewed_round <= previous.reviewed_round:
            raise ValueError(errors.ERROR_MESSAGES["state.quality_review_round_not_advanced"])
    elif proposed.iteration != 1:
        raise ValueError(errors.ERROR_MESSAGES["state.quality_review_first_iteration_invalid"])

    numbered = [
        entry for entry in merged_scores
        if isinstance(entry, dict) and type(entry.get("round")) is int and entry.get("round") > 0
    ]
    numbered.sort(key=lambda entry: entry["round"])
    current = next((entry for entry in reversed(numbered)
                    if entry.get("round") == proposed.reviewed_round), None)
    if current is None or not _quality_score_passes(current):
        raise ValueError(errors.ERROR_MESSAGES["state.quality_review_requires_current_passing_score"])
    if not score_matches_preflight_acceptance(current, preflight):
        raise ValueError(errors.ERROR_MESSAGES["state.score_requirements_must_match_preflight_acceptance"])
    previous_passing = [
        entry for entry in numbered
        if entry.get("round", 0) < proposed.reviewed_round
        and _quality_score_passes(entry)
        and score_matches_preflight_acceptance(entry, preflight)
    ]
    if not previous_passing:
        raise ValueError(errors.ERROR_MESSAGES["state.quality_review_requires_prior_passing_baseline"])
    expected_basis = previous_passing[-1]["round"]
    if proposed.basis_round != expected_basis:
        raise ValueError(errors.ERROR_MESSAGES["state.quality_review_basis_round_mismatch"].format(
            expected=expected_basis,
        ))

def _validate_quality_review_evidence(
    review: QualityReview, merged_scores: List[Dict[str, Any]], preflight: TaskPreflight,
    *, evidence_ledger: Any, parent_contract: Any = None,
) -> None:
    """Bind each current acceptance criterion to an executed, retained evidence record."""
    if preflight.schema_version < 3:
        return

    current = next((entry for entry in reversed(merged_scores)
                    if isinstance(entry, dict)
                    and type(entry.get("round")) is int
                    and entry.get("round") == review.reviewed_round), None)
    requirements = current.get("requirements") if isinstance(current, dict) else None
    if not isinstance(requirements, dict) or not requirements:
        raise ValueError(errors.ERROR_MESSAGES["state.quality_review_requirement_evidence_score_missing"])
    mapping = review.requirement_evidence
    if set(mapping) != set(requirements):
        raise ValueError(errors.ERROR_MESSAGES["state.quality_review_requirement_evidence_keys_mismatch"])

    records = evidence_ledger if isinstance(evidence_ledger, list) else []
    inherited = parent_contract.get("evidence") if isinstance(parent_contract, dict) else []
    if isinstance(inherited, list):
        records = records + [item for item in inherited if isinstance(item, dict)]
    by_id = {
        item.get("tool_call_id"): item for item in records
        if isinstance(item, dict) and isinstance(item.get("tool_call_id"), str)
    }
    referenced = {reference for references in mapping.values() for reference in references}
    output_mode = preflight.output_mode
    if output_mode == "answer":
        referenced.discard("final_response")
    if any(reference not in by_id for reference in referenced):
        raise ValueError(errors.ERROR_MESSAGES["state.quality_review_requirement_evidence_unknown_reference"])
    if any(by_id[reference].get("executed") is not True for reference in referenced):
        raise ValueError(errors.ERROR_MESSAGES["state.quality_review_requirement_evidence_not_executed"])
    if output_mode == "answer":
        if any(not refs for refs in mapping.values()):
            raise ValueError(errors.ERROR_MESSAGES["state.quality_review_requirement_evidence_invalid"])
        return

    required_deliverables = [item for item in preflight.deliverables if item.required]
    required_readbacks = {item.verification_tool_call_id for item in required_deliverables}
    if None in required_readbacks or not required_readbacks.issubset(referenced):
        raise ValueError(errors.ERROR_MESSAGES["state.quality_review_evidence_must_cover_every_required_deliverable"])

    for deliverable in required_deliverables:
        if not deliverable.verification_command:
            raise ValueError(errors.ERROR_MESSAGES["state.validation.required_deliverable_verification_command_missing"])
        if not any(
            reference in referenced
            and verified_command_receipt_matches(by_id.get(reference), deliverable.verification_command)
            for reference in referenced
        ):
            raise ValueError(errors.ERROR_MESSAGES["state.quality_review_requires_each_declared_verification_command"])


def _attach_runtime_score_links(
    update: Dict[str, Any], existing_state: Dict[str, Any], execution_round: int,
) -> Dict[str, Any]:
    """Attach machine-owned score/review links before model data is validated.

    The model sees score history in chronological order but never needs to plan
    around its numeric execution identifiers. The current score is the final
    item in the model's `scores` delta, durable prior history is merged from disk.
    """
    normalized = dict(update)
    raw_scores = normalized.get("scores")
    incoming_scores: List[Dict[str, Any]] = []
    if isinstance(raw_scores, list):
        candidates = [_normalize_score_entry(item) for item in raw_scores if isinstance(item, dict)]
        if candidates:
            current = dict(candidates[-1])
            current["round"] = execution_round
            incoming_scores = [current]
            normalized["scores"] = incoming_scores
        elif raw_scores:
            normalized["scores"] = []

    raw_review = normalized.get("quality_review")
    if isinstance(raw_review, dict):
        review = dict(raw_review)
        previous_review = existing_state.get("quality_review")
        try:
            previous_iteration = QualityReview.model_validate(previous_review).iteration if isinstance(previous_review, dict) else 0
        except Exception:
            previous_iteration = 0
        review["iteration"] = previous_iteration + 1 if previous_iteration else 1
        review["reviewed_round"] = execution_round

        prior_scores = merge_scores(
            existing_state.get("scores") if isinstance(existing_state.get("scores"), list) else [],
            incoming_scores,
        )
        prior_passing = [
            entry for entry in prior_scores
            if type(entry.get("round")) is int
            and entry.get("round", 0) < execution_round
            and _quality_score_passes(entry)
        ]
        if prior_passing:
            review["basis_round"] = max(entry["round"] for entry in prior_passing)
        normalized["quality_review"] = review
    return normalized


def merge_state(
    jinx: Dict[str, Any], update: Dict[str, Any],
    diagnostics: Optional[List[str]] = None,
    outcome: Optional[Dict[str, Any]] = None,
    *, evidence_ledger: Any = None, host_capabilities: Any = None,
    host_capabilities_confirmed: bool = False, parent_contract: Any = None,
    assigned_milestone_ids: Any = None, recovery_ledger: Any = None,
    execution_round: Optional[int] = None, require_swarm: bool = False,
) -> Dict[str, Any]:
    """Merges a parsed update block back into the JINX manifest state.

    Automatically normalizes simplified score formats (verdict/detail)
    to the full ScoreEntry format before validation.

    Scores are merged by runtime-assigned execution identity and prose lists are
    deduplicated, so the model only needs to return the current score delta, prior
    history remains durable. When validation fails the previous state is kept AND the reason is appended to
    ``diagnostics`` so the caller can tell the model why its block was dropped,
    previously the rejection was logged and then invisible.

    ``outcome``, when supplied, receives ``{"applied": bool}``. Callers that act
    on ``exit_ready``/``deadlock`` MUST consult it: those flags are only
    trustworthy once the whole block has passed validation, and honouring them
    from a rejected block would let a malformed response terminate the loop or
    claim success on stale state.
    """
    path_prefix = ""
    protocol_update: Optional[Dict[str, Any]] = None
    if "state" in update and isinstance(update["state"], dict):
        path_prefix = "state"
        # The protocol section is merged only AFTER the state block is validated.
        # Runtime-owned execution controls are filtered by _apply_protocol. Model
        # state must never change the runner's safety or completion policy.
        if isinstance(update.get("protocol"), dict):
            protocol_update = update["protocol"]
        update = update["state"]

    # Normalize before validation: handles verdict/detail -> all_pass/requirements.
    # Numeric score/review links are attached by the runtime, not copied by the
    # model from a visible counter in its prompt.
    update = _normalize_state_update(update)
    if type(execution_round) is int and execution_round > 0:
        existing_for_links = jinx.get("state") if isinstance(jinx.get("state"), dict) else {}
        update = _attach_runtime_score_links(update, existing_for_links, execution_round)

    if outcome is not None:
        outcome.pop("phase_gate_blocked", None)
        outcome.pop("phase_state_invalid", None)
        outcome.pop("preflight_gate_blocked", None)
        outcome.pop("applied", None)
        outcome.pop("error", None)

    try:
        validated_block = StateBlock.model_validate(update)
        existing_state = jinx.get("state") if isinstance(jinx.get("state"), dict) else {}
        if (
            "task" in update
            and isinstance(existing_state.get("task"), str)
            and existing_state["task"]
            and validated_block.task != existing_state["task"]
        ):
            raise ValueError(errors.ERROR_MESSAGES["state.task_immutable"])
        effective_preflight = validated_block.preflight
        if effective_preflight is None and isinstance(existing_state.get("preflight"), dict):
            effective_preflight = TaskPreflight.model_validate(existing_state["preflight"])
        if "quality_review" in update and validated_block.quality_review is not None:
            incoming_scores = [entry.model_dump(exclude_none=True) for entry in validated_block.scores]
            merged_quality_scores = merge_scores(existing_state.get("scores") or [], incoming_scores)
            _validate_quality_review_progression(
                existing_state.get("quality_review"), validated_block.quality_review,
                merged_quality_scores, effective_preflight,
            )
        stored_protocol = jinx.get("protocol") if isinstance(jinx.get("protocol"), dict) else {}
        effective_split = (
            protocol_update.get("split")
            if isinstance(protocol_update, dict) and "split" in protocol_update
            else stored_protocol.get("split")
        )
        effective_phases = update.get("phases", existing_state.get("phases"))
        if effective_split is not None and effective_phases:
            raise ValueError(errors.ERROR_MESSAGES["state.phase_split_conflict"])
        if "phases" in update:
            _validate_phase_progression(existing_state.get("phases"), validated_block.phases)
        if "preflight" in update and validated_block.preflight is not None:
            _validate_preflight_progression(existing_state.get("preflight"), validated_block.preflight)
            _validate_v3_evidence(
                validated_block.preflight, evidence_ledger=evidence_ledger,
                host_capabilities=host_capabilities,
                host_capabilities_confirmed=host_capabilities_confirmed,
                parent_contract=parent_contract, assigned_milestone_ids=assigned_milestone_ids,
                recovery_ledger=recovery_ledger,
            )
            effective_split = (
                protocol_update.get("split")
                if isinstance(protocol_update, dict) and "split" in protocol_update
                else stored_protocol.get("split")
            )
            _validate_v3_execution_map(
                validated_block.preflight, effective_phases, effective_split,
                require_swarm=require_swarm,
            )
        _validate_current_score_acceptance(
            validated_block.scores, effective_preflight, execution_round,
        )
        if ("quality_review" in update and validated_block.quality_review is not None
                and effective_preflight is not None and effective_preflight.schema_version >= 3):
            review_scores = merge_scores(
                existing_state.get("scores") if isinstance(existing_state.get("scores"), list) else [],
                [entry.model_dump(exclude_none=True) for entry in validated_block.scores],
            )
            _validate_quality_review_evidence(
                validated_block.quality_review, review_scores, effective_preflight,
                evidence_ledger=evidence_ledger, parent_contract=parent_contract,
            )
        if (
            effective_preflight is not None
            and effective_preflight.schema_version >= 3
            and effective_preflight.output_mode in ("artifact", "mixed")
            and validated_block.exit_ready
            and any(item.required and item.status != "verified" for item in effective_preflight.deliverables)
        ):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.exit_ready_is_blocked_until_every_required_deliverable_has_a_verified_durable_read_back_receipt'])
        validated_dict = validated_block.model_dump(exclude_none=True)
    except Exception as e:
        logger.error(errors.LOG_MESSAGES['state.state_validation_s_rejecting'], e)
        if diagnostics is not None:
            diagnostics.append(
                prompts.STATE_BLOCK_REJECTED
                % (type(e).__name__, _describe_validation_error(e, path_prefix))
            )
        if outcome is not None:
            outcome["applied"] = False
            outcome["error"] = str(e)
        return jinx

    if outcome is not None:
        outcome["applied"] = True

    if protocol_update:
        _apply_protocol(jinx, protocol_update)

    # A parsed manifest may contain a non-mapping state value. The incoming
    # block is now fully validated, so recover the state container before
    # applying it instead of letting setdefault return the malformed value.
    s = jinx.get("state")
    if not isinstance(s, dict):
        s = {}
        jinx["state"] = s

    # Lessons are durable and cross-run, so they are deliberately NOT written
    # into the state block: ``_init_new_session`` resets this dict when a new
    # task starts, and re-sending them here would cost tokens every round for
    # no reason. They are handed to the caller to persist in the ledger.
    if "lessons" in update:
        if outcome is not None:
            outcome["lessons"] = update.get("lessons")
        else:
            update = {k: v for k, v in update.items() if k != "lessons"}

    for key in ("task",):
        if key in update and key in validated_dict:
            s[key] = validated_dict[key]

    if "scores" in update and "scores" in validated_dict:
        merged = merge_scores(s.get("scores") or [], validated_dict["scores"])
        s["scores"] = merged
        if diagnostics is not None:
            stored = len(s.get("scores") or [])
            sent = len(validated_dict["scores"] or [])
            if stored > sent:
                diagnostics.append(prompts.STATE_SCORES_MERGED)

    if "phases" in update and "phases" in validated_dict:
        s["phases"] = validated_dict["phases"]
    if "preflight" in update and "preflight" in validated_dict:
        s["preflight"] = validated_dict["preflight"]
    if "quality_review" in update and "quality_review" in validated_dict:
        s["quality_review"] = validated_dict["quality_review"]

    # facts/debt/open are curated working memory: the model's list wins, but
    # duplicates collapse and facts are capped so the per-round cost stays flat.
    for key, cap in (("facts", FACTS_CAP), ("debt", 0), ("open", 0)):
        if key in update and key in validated_dict:
            s[key] = normalize_text_list(validated_dict[key] or [], cap=cap)

    if "scores" in s and isinstance(s["scores"], list) and len(s["scores"]) > 5:
        for entry in s["scores"][:-5]:
            if isinstance(entry, dict):
                entry.pop("prior_failure", None)
                entry.pop("hypothesis", None)
                entry.pop("plan", None)

    if "exit_ready" in update:
        s["exit_ready"] = validated_block.exit_ready
    if "deadlock" in update:
        s["deadlock"] = validated_block.deadlock

    # An explicit phase plan is also an exit invariant. Enforce it after the
    # model's flags are merged so no caller can accept exit_ready while required
    # phases remain pending, active or blocked. Swarm runs use protocol.split
    # and do not duplicate that queue in this state field.
    if "phases" in s:
        effective_phases = s.get("phases")
        if not isinstance(effective_phases, list):
            s["exit_ready"] = False
            if diagnostics is not None:
                diagnostics.append(prompts.PHASES_STATE_INVALID)
            if outcome is not None:
                outcome["phase_state_invalid"] = True
        elif effective_phases:
            try:
                checked_phases = StateBlock.model_validate({"phases": effective_phases}).phases
            except Exception:
                s["exit_ready"] = False
                if diagnostics is not None:
                    diagnostics.append(prompts.PHASES_STATE_INVALID)
                if outcome is not None:
                    outcome["phase_state_invalid"] = True
            else:
                unfinished = [
                    phase.id for phase in checked_phases
                    if phase.status not in ("completed", "cancelled")
                ]
                if unfinished:
                    s["exit_ready"] = False
                    if diagnostics is not None:
                        diagnostics.append(
                            prompts.PHASES_NOT_FINISHED % ", ".join(unfinished[:8])
                        )
                    if outcome is not None:
                        outcome["phase_gate_blocked"] = True
    if jinx.get("preflight_required") is True:
        try:
            preflight = TaskPreflight.model_validate(s.get("preflight") or {})
            preflight_ready = preflight.stage == "ready"
        except Exception:
            preflight_ready = False
        if not preflight_ready:
            s["exit_ready"] = False
            if diagnostics is not None:
                diagnostics.append(errors.RUNTIME_NOTICES["preflight.exit_held"])
            if outcome is not None:
                outcome["preflight_gate_blocked"] = True
    return jinx
