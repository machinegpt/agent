# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# Use of this software is governed by the JINX End User License Agreement.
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
    STATE_MAX_TASK_PHASES,
)
from .yamlutil import load_yaml_document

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


def _phase_view(state: Dict[str, Any]) -> str:
    """Summarize the persisted goal DAG without inventing or reordering work."""
    task = _clip(state.get("task"), COGNITIVE_TASK_CHARS) or _prompt("COGNITIVE_GOAL_UNSPECIFIED_TASK")
    raw_phases = state.get("phases")
    phases = [phase for phase in raw_phases if isinstance(phase, dict)] if isinstance(raw_phases, list) else []
    phases = phases[:STATE_MAX_TASK_PHASES]
    if not phases:
        return _prompt("COGNITIVE_GOAL_NO_PHASE_TEMPLATE", task=task)

    by_id = {
        str(phase.get("id")): phase
        for phase in phases if isinstance(phase.get("id"), str) and phase.get("id")
    }
    active = [phase for phase in phases if phase.get("status") == "in_progress"]
    ready: List[Dict[str, Any]] = []
    for phase in phases:
        if phase.get("status") != "pending":
            continue
        dependencies = phase.get("depends_on")
        dependencies = dependencies if isinstance(dependencies, list) else []
        if all(
            isinstance(dependency, str)
            and dependency in by_id
            and by_id[dependency].get("status") == "completed"
            for dependency in dependencies
        ):
            ready.append(phase)

    completed = sum(1 for phase in phases if phase.get("status") == "completed")
    cancelled = sum(1 for phase in phases if phase.get("status") == "cancelled")
    blocked = sum(1 for phase in phases if phase.get("status") == "blocked")
    pending = sum(1 for phase in phases if phase.get("status") == "pending")

    selected_phase: Optional[Dict[str, Any]] = None
    if active:
        selected_phase = active[0]
        selection = _prompt(
            "COGNITIVE_GOAL_ACTIVE_TEMPLATE",
            phase_id=_clip(selected_phase.get("id"), COGNITIVE_PHASE_ID_CHARS),
            title=_clip(selected_phase.get("title"), COGNITIVE_PHASE_TITLE_CHARS),
        )
    elif ready:
        selected_phase = ready[0]
        selection = _prompt(
            "COGNITIVE_GOAL_READY_TEMPLATE",
            phase_id=_clip(selected_phase.get("id"), COGNITIVE_PHASE_ID_CHARS),
            title=_clip(selected_phase.get("title"), COGNITIVE_PHASE_TITLE_CHARS),
        )
    else:
        selection = ""

    acceptance_items = _items(
        selected_phase.get("acceptance") if selected_phase is not None else None,
        limit=min(COGNITIVE_PHASE_ACCEPTANCE_LIMIT, COGNITIVE_MAX_ITEMS),
    )
    acceptance = (
        _prompt("COGNITIVE_GOAL_ACCEPTANCE_TEMPLATE", acceptance="; ".join(acceptance_items))
        if acceptance_items else ""
    )

    if selected_phase is None and pending:
        next_phase = _prompt("COGNITIVE_GOAL_NOT_READY")
    elif selected_phase is None:
        next_phase = _prompt("COGNITIVE_GOAL_COMPLETE")
    else:
        next_phase = ""

    blocker_limit = min(COGNITIVE_PHASE_BLOCKER_LIMIT, COGNITIVE_MAX_ITEMS)
    blocked_notes: List[str] = []
    for phase in phases:
        if phase.get("status") == "blocked":
            evidence = _clip(phase.get("evidence"), COGNITIVE_PHASE_EVIDENCE_CHARS)
            note = _prompt(
                "COGNITIVE_GOAL_BLOCKED_PHASE_TEMPLATE",
                phase_id=_clip(phase.get("id"), COGNITIVE_PHASE_ID_CHARS),
                evidence=evidence,
            )
            blocked_notes.append(note.rstrip(": "))
        elif phase.get("status") == "pending":
            dependencies = phase.get("depends_on")
            dependencies = dependencies if isinstance(dependencies, list) else []
            unresolved = [
                dependency for dependency in dependencies
                if not isinstance(dependency, str)
                or dependency not in by_id
                or by_id[dependency].get("status") != "completed"
            ]
            if unresolved:
                blocked_notes.append(_prompt(
                    "COGNITIVE_GOAL_WAITING_PHASE_TEMPLATE",
                    phase_id=_clip(phase.get("id"), COGNITIVE_PHASE_ID_CHARS),
                    dependencies=", ".join(
                        _clip(dependency, COGNITIVE_PHASE_ID_CHARS)
                        for dependency in unresolved[:COGNITIVE_DEPENDENCY_PREVIEW_LIMIT]
                    ),
                ))
        if len(blocked_notes) >= blocker_limit:
            break
    dependency_notes = (
        _prompt("COGNITIVE_GOAL_DEPENDENCY_TEMPLATE", notes="; ".join(blocked_notes))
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


def _world_view(state: Dict[str, Any]) -> str:
    """Expose task-local evidence and uncertainty without upgrading claims to facts."""
    empty = _prompt("COGNITIVE_EMPTY_STATE_VALUE")
    facts = _items(state.get("facts"))
    open_items = _items(state.get("open"), limit=min(COGNITIVE_OPEN_ITEMS_LIMIT, COGNITIVE_MAX_ITEMS))
    debt = _items(state.get("debt"), limit=min(COGNITIVE_DEBT_ITEMS_LIMIT, COGNITIVE_MAX_ITEMS))
    return _prompt(
        "COGNITIVE_WORLD_TEMPLATE",
        facts="; ".join(facts) if facts else empty,
        open_items="; ".join(open_items) if open_items else empty,
        debt="; ".join(debt) if debt else empty,
    )


def _tool_names() -> List[str]:
    """Read capability names from the single canonical host tool declaration."""
    try:
        from .tools import tool_schema

        names = [
            str(tool.get("name")) for tool in tool_schema()
            if isinstance(tool, dict) and isinstance(tool.get("name"), str)
        ]
        return names[:COGNITIVE_TOOL_LIMIT]
    except Exception:
        return []


def _self_view() -> str:
    """Describe observable runtime interfaces and boundaries, not model internals."""
    names = _tool_names()
    actions = ", ".join(names) if names else _prompt("COGNITIVE_SELF_NO_ACTIONS")
    return _prompt("COGNITIVE_SELF_TEMPLATE", actions=actions)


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


def render_cognitive_context(state_dump: Any, *, max_chars: Optional[int] = None) -> str:
    """Render the unified goal/world/self snapshot for each model round.

    Parsing, formatting and tool discovery are failure-safe. The output cap and
    component limits come from the canonical engine configuration. When the
    state cannot be parsed, a small fallback snapshot is still useful and the
    authoritative round prompt continues unchanged.
    """
    try:
        from . import prompts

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
                _world_view(state),
                _self_view(),
                _calibration_view(state),
            ]
        except Exception:
            # The cognitive summary is advisory; keep the fallback snapshot.
            pass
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

    # Preserve the goal and self-boundaries first; trim the most verbose carry-over
    # information before losing the safety/evidence rules in the fixed template.
    while len(rendered) > budget and sections[1]:
        previous_world = sections[1]
        target = max(0, len(previous_world) - 160)
        sections[1] = _clip(previous_world, target) if target else ""
        if sections[1] == previous_world:
            sections[1] = ""
        rendered = prompts.COGNITIVE_CONTEXT_TEMPLATE.format(
            goals=sections[0],
            world=sections[1],
            self_model=sections[2],
            calibration=sections[3],
        )
    if len(rendered) > budget:
        return rendered[: budget - 1].rstrip() + "…"
    return rendered
