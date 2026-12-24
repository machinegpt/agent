# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Compile an evidence-grounded cognitive view from JINX's canonical task state.

This module owns data selection and bounded state interpretation only. Runtime
limits come from :mod:`jinx.config`, while every model-facing instruction and
rendering template comes from :mod:`jinx.prompts`. The editable session-local
``config.yaml`` and ``prompts.yaml`` remain task profiles and are not engine
configuration or built-in prompt sources.

The compiler is read-only: it does not create another memory store, goal queue,
world-state authority or completion gate.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Dict, List, Optional

from .config import (
    COGNITIVE_CONTEXT_CHARS,
    COGNITIVE_DEBT_ITEMS_LIMIT,
    COGNITIVE_DEPENDENCY_PREVIEW_LIMIT,
    COGNITIVE_ITEM_CHARS,
    COGNITIVE_MAX_ITEMS,
    COGNITIVE_OPEN_ITEMS_LIMIT,
    COGNITIVE_PHASE_ACCEPTANCE_LIMIT,
    COGNITIVE_PHASE_BLOCKER_LIMIT,
    COGNITIVE_PHASE_EVIDENCE_CHARS,
    COGNITIVE_PHASE_ID_CHARS,
    COGNITIVE_PHASE_TITLE_CHARS,
    COGNITIVE_SCORE_WINDOW,
    COGNITIVE_TASK_CHARS,
    COGNITIVE_TOOL_LIMIT,
)
from .yamlutil import load_yaml_document
from .attention import rank_attention

_HIT = frozenset(("hit", "hits", "confirmed", "correct", "true", "yes", "pass", "passed", "ok"))
_MISS = frozenset(("miss", "missed", "refuted", "wrong", "false", "no", "fail", "failed", "incorrect"))
_PARTIAL = frozenset(("partial", "partly", "partially", "mixed", "half", "inconclusive"))
_CAUSES = frozenset((
    "wrong_target", "wrong_mechanism", "wrong_hypothesis", "incomplete_test",
    "env_issue", "scope_misread", "prompt_wording", "unknown",
))


def _prompt(name: str, **values: Any) -> str:
    """Render a string owned by the canonical built-in prompt catalog."""
    from . import prompts

    template = getattr(prompts, name)
    return template.format(**values) if values else template


def _clip(value: Any, limit: int = COGNITIVE_ITEM_CHARS) -> str:
    """Return bounded, whitespace-normalized text suitable for a prompt summary."""
    if value is None or limit <= 0:
        return ""
    text = " ".join(str(value).split())
    if len(text) > limit:
        return text[: max(0, limit - 1)].rstrip() + "…"
    return text


def _items(value: Any, *, limit: int = COGNITIVE_MAX_ITEMS) -> List[str]:
    """Normalize a state list without treating non-string entries as evidence."""
    if not isinstance(value, list) or limit <= 0:
        return []
    output: List[str] = []
    seen = set()
    for item in value:
        if not isinstance(item, str):
            continue
        text = _clip(item)
        key = text.casefold()
        if text and key not in seen:
            output.append(text)
            seen.add(key)
        if len(output) >= limit:
            break
    return output


def _state_from_dump(state_dump: Any) -> Dict[str, Any]:
    """Load a serialized or already-parsed state block without mutating its owner."""
    if isinstance(state_dump, Mapping):
        value = dict(state_dump)
    elif isinstance(state_dump, (str, bytes)) and state_dump.strip():
        try:
            value = load_yaml_document(state_dump)
        except Exception:
            return {}
    else:
        return {}
    if isinstance(value, Mapping) and isinstance(value.get("state"), Mapping):
        value = dict(value["state"])
    return dict(value) if isinstance(value, Mapping) else {}


def _phase_data(state: Dict[str, Any]) -> tuple[Optional[List[Any]], str]:
    """Validate the complete persisted phase DAG using the runtime's authority.

    Cognitive summaries must never "repair" malformed plans by filtering entries,
    truncating an over-limit list, or accepting duplicate IDs. StateBlock is the
    canonical schema and graph validator used when JINX applies state updates.
    ``None`` means no plan was supplied. An empty list is a valid no-plan state.
    """
    if "phases" not in state:
        return None, ""
    raw_phases = state.get("phases")
    if raw_phases == []:
        return [], ""
    try:
        from .state import StateBlock

        return list(StateBlock.model_validate({"phases": raw_phases}).phases), ""
    except Exception as exc:
        reason = "invalid phase schema or dependency graph"
        try:
            errors = exc.errors(include_url=False)
            if errors:
                location = ".".join(str(item) for item in errors[0].get("loc", ()))
                message = str(errors[0].get("msg") or "invalid value")
                reason = (location + ": " if location else "") + message
        except Exception:
            pass
        return None, _clip(reason, min(COGNITIVE_PHASE_EVIDENCE_CHARS, 180))


def _phase_view(state: Dict[str, Any]) -> str:
    """Summarize only a phase DAG accepted by StateBlock. Never infer completion."""
    task = _clip(state.get("task"), COGNITIVE_TASK_CHARS) or _prompt("COGNITIVE_GOAL_UNSPECIFIED_TASK")
    phases, invalid_reason = _phase_data(state)
    if invalid_reason:
        return _prompt(
            "COGNITIVE_GOAL_INVALID_PHASE_TEMPLATE",
            task=task,
            reason=invalid_reason,
        )
    if not phases:
        return _prompt("COGNITIVE_GOAL_NO_PHASE_TEMPLATE", task=task)

    by_id = {phase.id: phase for phase in phases}
    active = [phase for phase in phases if phase.status == "in_progress"]
    ready = [
        phase for phase in phases
        if phase.status == "pending"
        and all(by_id[dependency].status == "completed" for dependency in phase.depends_on)
    ]

    completed = sum(1 for phase in phases if phase.status == "completed")
    cancelled = sum(1 for phase in phases if phase.status == "cancelled")
    blocked = sum(1 for phase in phases if phase.status == "blocked")
    pending = sum(1 for phase in phases if phase.status == "pending")

    selected_phase: Optional[Any] = None
    if active:
        selected_phase = active[0]
        selection = _prompt(
            "COGNITIVE_GOAL_ACTIVE_TEMPLATE",
            phase_id=_clip(selected_phase.id, COGNITIVE_PHASE_ID_CHARS),
            title=_clip(selected_phase.title, COGNITIVE_PHASE_TITLE_CHARS),
        )
    elif ready:
        selected_phase = ready[0]
        selection = _prompt(
            "COGNITIVE_GOAL_READY_TEMPLATE",
            phase_id=_clip(selected_phase.id, COGNITIVE_PHASE_ID_CHARS),
            title=_clip(selected_phase.title, COGNITIVE_PHASE_TITLE_CHARS),
        )
    else:
        selection = ""

    acceptance_items = _items(
        selected_phase.acceptance if selected_phase is not None else None,
        limit=min(COGNITIVE_PHASE_ACCEPTANCE_LIMIT, COGNITIVE_MAX_ITEMS),
    )
    acceptance = (
        _prompt("COGNITIVE_GOAL_ACCEPTANCE_TEMPLATE", acceptance="\n".join(f"- {item}" for item in acceptance_items))
        if acceptance_items else ""
    )

    if selected_phase is not None:
        next_phase = ""
    elif pending:
        next_phase = _prompt("COGNITIVE_GOAL_NOT_READY")
    elif blocked:
        next_phase = _prompt("COGNITIVE_GOAL_BLOCKED_ONLY", blocked=blocked)
    elif cancelled:
        next_phase = _prompt("COGNITIVE_GOAL_CANCELLED_ONLY", cancelled=cancelled)
    else:
        # Every phase is completed. This is phase-plan completion, not proof of
        # the task's overall acceptance criteria. The protocol keeps that check.
        next_phase = _prompt("COGNITIVE_GOAL_COMPLETE")

    blocker_limit = min(COGNITIVE_PHASE_BLOCKER_LIMIT, COGNITIVE_MAX_ITEMS)
    blocked_notes: List[str] = []
    for phase in phases:
        if phase.status == "blocked":
            evidence = _clip(phase.evidence, COGNITIVE_PHASE_EVIDENCE_CHARS)
            note = _prompt(
                "COGNITIVE_GOAL_BLOCKED_PHASE_TEMPLATE",
                phase_id=_clip(phase.id, COGNITIVE_PHASE_ID_CHARS),
                evidence=evidence,
            )
            blocked_notes.append(note.rstrip(": "))
        elif phase.status == "pending":
            unresolved = [
                dependency for dependency in phase.depends_on
                if by_id[dependency].status != "completed"
            ]
            if unresolved:
                blocked_notes.append(_prompt(
                    "COGNITIVE_GOAL_WAITING_PHASE_TEMPLATE",
                    phase_id=_clip(phase.id, COGNITIVE_PHASE_ID_CHARS),
                    dependencies="\n".join(
                        f"  - {_clip(dependency, COGNITIVE_PHASE_ID_CHARS)}"
                        for dependency in unresolved[:COGNITIVE_DEPENDENCY_PREVIEW_LIMIT]
                    ),
                ))
        if len(blocked_notes) >= blocker_limit:
            break
    dependency_notes = (
        _prompt("COGNITIVE_GOAL_DEPENDENCY_TEMPLATE", notes="\n".join(f"- {note}" for note in blocked_notes))
        if blocked_notes else ""
    )

    rendered = _prompt(
        "COGNITIVE_GOAL_TEMPLATE",
        task=task,
        completed=completed,
        total=len(phases),
        pending=pending,
        blocked=blocked,
        cancelled=cancelled,
        selection=selection,
        acceptance=acceptance,
        next_phase=next_phase,
        dependency_notes=dependency_notes,
    )
    return "\n".join(line for line in rendered.splitlines() if line.strip())


def _compact_goal_view(state: Dict[str, Any], task_chars: int) -> str:
    """Render a compact goal summary while keeping invalid/incomplete status visible."""
    task = _clip(state.get("task"), max(1, task_chars)) or _prompt("COGNITIVE_GOAL_UNSPECIFIED_TASK")
    phases, invalid_reason = _phase_data(state)
    if invalid_reason:
        return _prompt("COGNITIVE_GOAL_COMPACT_INVALID_TEMPLATE", task=task)
    if not phases:
        return _prompt("COGNITIVE_GOAL_COMPACT_NO_PHASE_TEMPLATE", task=task)

    by_id = {phase.id: phase for phase in phases}
    active = next((phase for phase in phases if phase.status == "in_progress"), None)
    ready = next((
        phase for phase in phases
        if phase.status == "pending"
        and all(by_id[dependency].status == "completed" for dependency in phase.depends_on)
    ), None)
    completed = sum(phase.status == "completed" for phase in phases)
    pending = sum(phase.status == "pending" for phase in phases)
    blocked = sum(phase.status == "blocked" for phase in phases)
    cancelled = sum(phase.status == "cancelled" for phase in phases)

    if active is not None:
        status = _prompt(
            "COGNITIVE_GOAL_COMPACT_ACTIVE_TEMPLATE",
            phase_id=_clip(active.id, min(COGNITIVE_PHASE_ID_CHARS, 24)),
            title=_clip(active.title, 48),
        )
    elif ready is not None:
        status = _prompt(
            "COGNITIVE_GOAL_COMPACT_READY_TEMPLATE",
            phase_id=_clip(ready.id, min(COGNITIVE_PHASE_ID_CHARS, 24)),
            title=_clip(ready.title, 48),
        )
    elif pending:
        status = _prompt("COGNITIVE_GOAL_COMPACT_NOT_READY")
    elif blocked:
        status = _prompt("COGNITIVE_GOAL_COMPACT_BLOCKED", blocked=blocked)
    elif cancelled:
        status = _prompt("COGNITIVE_GOAL_COMPACT_CANCELLED", cancelled=cancelled)
    else:
        status = _prompt("COGNITIVE_GOAL_COMPACT_COMPLETE")
    return _prompt(
        "COGNITIVE_GOAL_COMPACT_TEMPLATE",
        task=task,
        completed=completed,
        total=len(phases),
        pending=pending,
        blocked=blocked,
        cancelled=cancelled,
        status=status,
    )

def instant_sweep(state: Dict[str, Any]) -> Dict[str, Any]:
    """Compose numeric Vedic output with JINX's semantic attention policy."""
    from .vedic import _compute_instant_sweep

    signal = _compute_instant_sweep(state)
    record_labels = signal.pop("record_labels")
    signal["focus"] = rank_attention(state, signal["weights"], record_labels)
    return signal


def _vedic_signal(state: Dict[str, Any]) -> Dict[str, Any]:
    """Internal alias used by model-facing cognitive prompt renderers."""
    return instant_sweep(state)


def render_vedic_state(state: Dict[str, Any]) -> str:
    """Render the full advisory Vedic hint using the canonical prompt catalog."""
    signal = _vedic_signal(state)
    focus = ", ".join(
        f"{label}({reason})" for label, reason, _ in signal.get("focus", [])
    ) or "none"
    return _prompt(
        "VEDIC_FULL_TEMPLATE",
        geometry=f"{signal['shape'][0]}x{signal['shape'][1]}",
        focus=focus,
    )


def render_vedic_state_brief(state: Dict[str, Any]) -> str:
    """Render the short advisory hint for the compact cognitive view."""
    signal = _vedic_signal(state)
    focus = ", ".join(
        f"{label}({reason})" for label, reason, _ in signal.get("focus", [])[:2]
    ) or "none"
    return _prompt("VEDIC_BRIEF_TEMPLATE", focus=focus)

def _world_view(state: Dict[str, Any], *, preflight_required: bool = False) -> str:
    """Expose task-local evidence and uncertainty without upgrading claims to facts."""
    empty = _prompt("COGNITIVE_EMPTY_STATE_VALUE")
    facts = _items(state.get("facts"))
    open_items = _items(state.get("open"), limit=min(COGNITIVE_OPEN_ITEMS_LIMIT, COGNITIVE_MAX_ITEMS))
    debt = _items(state.get("debt"), limit=min(COGNITIVE_DEBT_ITEMS_LIMIT, COGNITIVE_MAX_ITEMS))
    rendered = _prompt(
        "COGNITIVE_WORLD_TEMPLATE",
        facts="\n".join(f"- {item}" for item in facts) if facts else empty,
        open_items="\n".join(f"- {item}" for item in open_items) if open_items else empty,
        debt="\n".join(f"- {item}" for item in debt) if debt else empty,
    )
    if preflight_required:
        try:
            from .state import TaskPreflight
            report = TaskPreflight.model_validate(state.get("preflight") or {})
            status = "%s/%s, research=%s" % (
                report.stage, report.depth, report.research_status,
            )
            detail = _clip(report.objective, 220) or "objective not yet recorded"
        except Exception:
            status = "not recorded or invalid"
            detail = "complete the intake and persist a valid state.preflight report"
        rendered += "\n" + _prompt(
            "COGNITIVE_PREFLIGHT_TEMPLATE", status=status, detail=detail,
        )
    # The Vedic kernel is a deterministic mathematical view of the current
    # canonical state. It is advisory only, exact state and source evidence
    # remain authoritative. Keep prompt rendering failure-safe.
    try:
        rendered += "\n" + render_vedic_state(state)
    except Exception:
        pass
    return rendered


def _tool_names(*, preflight_locked: bool = False) -> List[str]:
    """Read capability names from the single canonical host tool declaration."""
    try:
        from .tools import tool_schema

        names = [
            str(tool.get("name")) for tool in tool_schema(include_file_write=not preflight_locked)
            if isinstance(tool, dict) and isinstance(tool.get("name"), str)
        ]
        return names[:COGNITIVE_TOOL_LIMIT]
    except Exception:
        return []


def _self_view(*, preflight_locked: bool = False) -> str:
    """Describe observable runtime interfaces and boundaries, not model internals."""
    names = _tool_names(preflight_locked=preflight_locked)
    actions = ", ".join(names) if names else _prompt("COGNITIVE_SELF_NO_ACTIONS")
    return _prompt("COGNITIVE_SELF_TEMPLATE", actions=actions)


def _self_compact_view(action_chars: int, *, preflight_locked: bool = False) -> str:
    """Keep the host boundary intact when the overall cognitive context is small."""
    names = _tool_names(preflight_locked=preflight_locked)
    actions = ", ".join(names) if names else _prompt("COGNITIVE_SELF_NO_ACTIONS")
    if action_chars <= 0:
        actions = _prompt("COGNITIVE_SELF_ACTIONS_OMITTED")
    else:
        actions = _clip(actions, action_chars)
    return _prompt("COGNITIVE_SELF_COMPACT_TEMPLATE", actions=actions)


def _world_compact_view(state: Dict[str, Any], limit: int, *, preflight_required: bool = False) -> str:
    """Return the most useful world-state reminder within a small character budget."""
    empty = _prompt("COGNITIVE_EMPTY_STATE_VALUE")
    facts = _items(state.get("facts"), limit=1)
    open_items = _items(state.get("open"), limit=1)
    debt = _items(state.get("debt"), limit=1)
    rendered = _prompt(
        "COGNITIVE_WORLD_COMPACT_TEMPLATE",
        facts=facts[0] if facts else empty,
        open_items=open_items[0] if open_items else empty,
        debt=debt[0] if debt else empty,
    )
    if preflight_required:
        try:
            from .state import TaskPreflight
            report = TaskPreflight.model_validate(state.get("preflight") or {})
            status = "%s/%s, research=%s" % (report.stage, report.depth, report.research_status)
            detail = _clip(report.objective, 100) or "objective pending"
        except Exception:
            status, detail = "not recorded", "complete task preflight"
        rendered += " PREFLIGHT: %s (%s)." % (status, detail)
    try:
        # Keep the complete compact advisory hint and its caveat intact.
        rendered += "\n" + render_vedic_state_brief(state)
    except Exception:
        pass
    return _clip(rendered, limit) if limit > 0 else ""


def _tiny_goal_view(state: Dict[str, Any], budget: int) -> str:
    """Keep the phase verdict visible when only a small goal section remains.

    In this final compaction tier, status and dependency state take precedence
    over the task's prose description. The task is appended last and clipped to
    the exact remaining allowance, so a long task cannot erase an invalid-DAG,
    blocked, cancelled, or unfinished-plan warning.
    """
    from . import prompts

    phases, invalid_reason = _phase_data(state)
    task = _clip(state.get("task"), COGNITIVE_TASK_CHARS) or _prompt("COGNITIVE_GOAL_UNSPECIFIED_TASK")
    if invalid_reason:
        template = prompts.COGNITIVE_GOAL_TINY_INVALID_TEMPLATE
        base = template.format(task="")
    elif not phases:
        template = prompts.COGNITIVE_GOAL_TINY_NO_PHASE_TEMPLATE
        base = template.format(task="")
    else:
        by_id = {phase.id: phase for phase in phases}
        active = next((phase for phase in phases if phase.status == "in_progress"), None)
        ready = next((
            phase for phase in phases
            if phase.status == "pending"
            and all(by_id[dependency].status == "completed" for dependency in phase.depends_on)
        ), None)
        completed = sum(phase.status == "completed" for phase in phases)
        pending = sum(phase.status == "pending" for phase in phases)
        blocked = sum(phase.status == "blocked" for phase in phases)
        cancelled = sum(phase.status == "cancelled" for phase in phases)
        if active is not None:
            status = _prompt("COGNITIVE_GOAL_TINY_ACTIVE", phase_id=_clip(active.id, 24))
        elif ready is not None:
            status = _prompt("COGNITIVE_GOAL_TINY_READY", phase_id=_clip(ready.id, 24))
        elif pending:
            status = _prompt("COGNITIVE_GOAL_TINY_NOT_READY")
        elif blocked:
            status = _prompt("COGNITIVE_GOAL_TINY_BLOCKED")
        elif cancelled:
            status = _prompt("COGNITIVE_GOAL_TINY_CANCELLED")
        else:
            status = _prompt("COGNITIVE_GOAL_TINY_COMPLETE")
        template = prompts.COGNITIVE_GOAL_TINY_TEMPLATE
        base = template.format(
            completed=completed, total=len(phases), pending=pending,
            blocked=blocked, cancelled=cancelled, status=status, task="",
        )
    available = max(0, budget - len(base))
    task_suffix = _clip(task, available)
    return template.format(task=task_suffix) if invalid_reason or not phases else template.format(
        completed=completed, total=len(phases), pending=pending,
        blocked=blocked, cancelled=cancelled, status=status, task=task_suffix,
    )


def _render_compact_context(state: Dict[str, Any], budget: int, *, preflight_required: bool = False) -> str:
    """Fit a compact context without cutting off the goal or host-permission rules."""
    from . import prompts

    # The self-model's permission and capability boundaries are fixed. Reduce
    # optional evidence and task detail before shortening the tool-name preview.
    variants = (
        (144, 64, 112, True),
        (112, 48, 88, False),
        (88, 40, 72, False),
        (64, 24, 56, False),
        (48, 0, 40, False),
    )
    for task_chars, action_chars, world_chars, include_calibration in variants:
        goals = _compact_goal_view(state, task_chars)
        world = _world_compact_view(state, world_chars, preflight_required=preflight_required)
        self_model = _self_compact_view(
            action_chars, preflight_locked=preflight_required and not _preflight_ready(state)
        )
        calibration = (
            prompts.COGNITIVE_CALIBRATION_COMPACT if include_calibration else ""
        )
        rendered = prompts.COGNITIVE_CONTEXT_TEMPLATE.format(
            goals=goals,
            world=world,
            self_model=self_model,
            calibration=calibration,
        )
        if len(rendered) <= budget:
            return rendered

    # At the configured minimum this fallback remains complete: fixed host
    # boundaries and section labels are kept, while task/tool detail is reduced.
    self_model = _self_compact_view(
        0, preflight_locked=preflight_required and not _preflight_ready(state)
    )
    empty_layout = prompts.COGNITIVE_CONTEXT_TEMPLATE.format(
        goals="", world="", self_model=self_model, calibration=""
    )
    goal_budget = max(1, budget - len(empty_layout))
    goals = _tiny_goal_view(state, goal_budget)
    rendered = prompts.COGNITIVE_CONTEXT_TEMPLATE.format(
        goals=goals,
        world="",
        self_model=self_model,
        calibration="",
    )
    if len(rendered) <= budget:
        return rendered
    # Only caller-specified budgets below the fixed schema can reach this path.
    return rendered[: max(0, budget - 1)].rstrip() + "…"


def _prediction_label(value: Any) -> str:
    """Normalize a model-written prediction verdict to the supported categories."""
    if not isinstance(value, str) or not value.strip():
        return ""
    # YAML block scalars commonly put the evidence on a following line. Split on
    # all whitespace so a valid first-line verdict is not lost in that format.
    head = re.sub(r"[^a-z]", "", value.strip().lower().split(None, 1)[0])
    if head in _HIT:
        return "hit"
    if head in _MISS:
        return "miss"
    if head in _PARTIAL:
        return "partial"
    return ""


def _cause_label(value: Any) -> str:
    """Normalize supported failure classes from model-authored score records."""
    if not isinstance(value, str):
        return ""
    normalized = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    for label in _CAUSES:
        if normalized == label or normalized.startswith(label + "_"):
            return label
    return ""


def _calibration_view(state: Dict[str, Any]) -> str:
    """Render recent prediction calibration as model-reported, bounded telemetry."""
    raw_scores = state.get("scores")
    scores = [item for item in raw_scores if isinstance(item, dict)] if isinstance(raw_scores, list) else []
    recent = scores[-COGNITIVE_SCORE_WINDOW:]
    predictions = [_prediction_label(item.get("prediction_check")) for item in recent]
    predictions = [label for label in predictions if label]
    if predictions:
        counts = {label: predictions.count(label) for label in ("hit", "miss", "partial")}
        prediction_summary = _prompt(
            "COGNITIVE_CALIBRATION_COUNTS_TEMPLATE",
            hit=counts["hit"],
            miss=counts["miss"],
            partial=counts["partial"],
            total=len(predictions),
        )
    else:
        prediction_summary = _prompt("COGNITIVE_CALIBRATION_EMPTY")

    cause_trail: List[str] = []
    for item in reversed(recent):
        label = _cause_label(item.get("cause"))
        if not label:
            break
        if cause_trail and label != cause_trail[-1]:
            break
        cause_trail.append(label)
    repeated_failure = (
        _prompt(
            "COGNITIVE_CALIBRATION_REPEAT_TEMPLATE",
            cause=cause_trail[0],
            count=len(cause_trail),
        )
        if len(cause_trail) >= 2 else ""
    )
    return _prompt(
        "COGNITIVE_CALIBRATION_TEMPLATE",
        prediction_summary=prediction_summary,
        repeated_failure=repeated_failure,
    )


def _preflight_ready(state: Dict[str, Any]) -> bool:
    """Validate, rather than infer, the persisted preflight completion flag."""
    try:
        from .state import TaskPreflight
        return TaskPreflight.model_validate(state.get("preflight") or {}).stage == "ready"
    except Exception:
        return False


def render_cognitive_context(
    state_dump: Any, *, max_chars: Optional[int] = None, preflight_required: bool = False
) -> str:
    """Render the unified goal/world/self snapshot for each model round.

    Parsing, formatting and tool discovery are failure-safe. The output cap and
    component limits come from the canonical engine configuration. When detailed
    state exceeds the cap, a compact layout preserves goal status and the complete
    host-permission boundary instead of slicing those sections off mid-sentence.
    """
    try:
        from . import prompts

        state: Dict[str, Any] = {}
        sections = [
            prompts.COGNITIVE_FALLBACK_GOALS,
            prompts.COGNITIVE_FALLBACK_WORLD,
            prompts.COGNITIVE_FALLBACK_SELF,
            prompts.COGNITIVE_FALLBACK_CALIBRATION,
        ]
        try:
            state = _state_from_dump(state_dump)
            sections = [
                _phase_view(state),
                _world_view(state, preflight_required=preflight_required),
                _self_view(
                    preflight_locked=preflight_required and not _preflight_ready(state)
                ),
                _calibration_view(state),
            ]
        except Exception:
            # The cognitive summary is advisory. Keep the fallback snapshot.
            state = {}
        rendered = prompts.COGNITIVE_CONTEXT_TEMPLATE.format(
            goals=sections[0],
            world=sections[1],
            self_model=sections[2],
            calibration=sections[3],
        )
    except Exception:
        return ""

    try:
        budget = COGNITIVE_CONTEXT_CHARS if max_chars is None else int(max_chars)
    except (TypeError, ValueError, OverflowError):
        budget = COGNITIVE_CONTEXT_CHARS
    budget = max(1, min(budget, COGNITIVE_CONTEXT_CHARS))
    if len(rendered) <= budget:
        return rendered
    return _render_compact_context(state, budget, preflight_required=preflight_required)
