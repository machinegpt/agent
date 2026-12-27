# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Pydantic schemas for the durable JINX task and cognitive state.

The models are deliberately separated from persistence and merge orchestration.
This module owns shape-level validation only; state.py owns loading, migration,
progression rules, and durable publication.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from urllib.parse import urlsplit
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from . import errors
from .config import STATE_MAX_TASK_PHASES


def _safe_approach_text(value: Any, default: str = "unspecified") -> str:
    """Coerce LLM-produced values to a short, safe string for state summaries."""
    if value is None:
        return default
    text = value if isinstance(value, str) else str(value)
    text = text.strip()
    if not text:
        return default
    return text[:80]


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
            if (not isinstance(criterion, str) or not criterion.strip() or len(criterion.strip()) > 120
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
    # Accepted only to read pre-v2 saved preflight records; new prompts do not request it.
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
