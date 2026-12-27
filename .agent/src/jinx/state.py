# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""State management and file-system serialization layer for JINX."""

import logging
import os
import re
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional
import yaml

from .yamlutil import load_yaml_document
from .fileops import durable_atomic_write_bytes, replace_file, staging_path

from . import errors, prompts
from .state_models import (
    ApproachGraph, GraphEdge, GraphNode, PreflightAlternative,
    PreflightDecisionCriterion, PreflightDeliverable,
    PreflightExecutionApproval, PreflightMilestone, PreflightMilestoneEstimate,
    PreflightRepositoryFinding, PreflightResource, PreflightSearch, PreflightSource,
    QualityReview, ScoreEntry, StateBlock, TaskPhase, TaskPreflight,
    _safe_approach_text,
)
from .config import (
    AGENT_DIR, FACTS_CAP, TEXT_ITEM_CHARS,
    STATE_REASON_MAX_FIELDS as REASON_MAX_FIELDS,
    STATE_REASON_INPUT_CHARS as REASON_INPUT_CHARS,
)
from .state_validation import (
    _validate_preflight_progression, _validate_phase_progression, _canonical_url,
    _validate_v3_execution_map, _validate_v3_evidence, _quality_score_passes,
    _validate_quality_review_progression, _validate_quality_review_evidence,
)

logger = logging.getLogger("jinx.state")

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

def atomic_write_yaml(path: Path, data: Any, width: int = sys.maxsize) -> None:
    """Atomically writes data to a YAML file via a temporary staging file.

    Used for state, knowledge, and lesson documents.
    The runner keeps its specialized Dumper for model-facing IPC formatting, but
    shares the same low-level Windows-safe replace operation through ``fileops``.

    The write goes to ``<path>.tmp`` and is then atomically replaced into place,
    so a reader never observes a half-written document.
    """
    try:
        import io
        # safe_dump, like the runner's own dumper: the plain ``yaml.dump`` writes a tuple or a set the model's
        # protocol update carried in as ``!!python/tuple`` & co., which ``safe_load`` refuses.
        buf = io.StringIO()
        yaml.safe_dump(
            data, buf, allow_unicode=True,
            default_flow_style=False, sort_keys=False, width=width,
        )
        clean_yaml = buf.getvalue()
        if clean_yaml and not clean_yaml.endswith('\n'):
            clean_yaml += '\n'
        durable_atomic_write_bytes(path, clean_yaml.encode("utf-8"), keep_backup=True)
    except Exception as e:
        logger.error(errors.LOG_MESSAGES['runner.atomic_write_s_s'], path, e, exc_info=True)
        raise OSError(prompts.RUNNER_ATOMIC_WRITE_FAILED.format(name=path.name, error=e)) from e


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
        if "quality_review" in update and validated_block.quality_review is not None:
            incoming_scores = [entry.model_dump(exclude_none=True) for entry in validated_block.scores]
            merged_quality_scores = merge_scores(existing_state.get("scores") or [], incoming_scores)
            _validate_quality_review_progression(
                existing_state.get("quality_review"), validated_block.quality_review,
                merged_quality_scores,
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
        effective_preflight = validated_block.preflight
        if effective_preflight is None and isinstance(existing_state.get("preflight"), dict):
            effective_preflight = TaskPreflight.model_validate(existing_state["preflight"])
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
