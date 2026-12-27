# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Pure validation rules for durable task state and evidence contracts.

State persistence and merge orchestration live in :mod:`jinx.state`; this module
contains progression, DAG/evidence and quality-review invariants.
"""

from __future__ import annotations

import hashlib
import json
from urllib.parse import urlsplit
from typing import Any, Dict, List, Optional

from . import errors
from .state_models import (
    EXECUTION_APPROVAL_THRESHOLD_HOURS, PreflightEstimate, QualityReview,
    StateBlock, TaskPhase, TaskPreflight,
)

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
                    retained = set(old[key]).issubset(set(new[key]))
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
                immutable_keys = ("id", "kind", "path", "purpose", "required")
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
        requested_path = str(params.get("path") or "").replace("\\", "/").lstrip("./")
        returned_path = str(file_record.get("path") or verified_file.get("path") or "").replace("\\", "/").lstrip("./")
        verified_path = str(verified_file.get("path") or returned_path).replace("\\", "/").lstrip("./")
        if (file_record.get("read_success") is not True or requested_path != returned_path
                or returned_path != finding.path.replace("\\", "/").lstrip("./")
                or verified_path != returned_path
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
        expected_path = deliverable.path.replace("\\", "/").lstrip("./")
        requested_path = str(params.get("path") or "").replace("\\", "/").lstrip("./")
        returned_path = str(file_record.get("path") or verified_file.get("path") or "").replace("\\", "/").lstrip("./")
        verified_path = str(verified_file.get("path") or returned_path).replace("\\", "/").lstrip("./")
        if (file_record.get("read_success") is not True or requested_path != expected_path
                or returned_path != expected_path or verified_path != expected_path
                or (verified_file.get("byte_length") is None and not verified_file.get("sha256"))):
            raise ValueError(errors.ERROR_MESSAGES['state.validation.deliverable_read_back_path_does_not_match_its_declared_receipt'])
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
        canonical = json.dumps(canonical_value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8") if isinstance(payload, dict) and isinstance(evidence, list) and isinstance(capabilities, list) else b""
        actual = hashlib.sha256(canonical).hexdigest() if canonical else ""
        if not digest or digest != actual or preflight.parent_contract_digest != digest:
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
    previous_passing = [
        entry for entry in numbered
        if entry.get("round", 0) < proposed.reviewed_round and _quality_score_passes(entry)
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

    code_kinds = {"source", "patch", "build"}
    requires_shell = any(item.kind in code_kinds for item in required_deliverables)
    if requires_shell:
        valid_shell_refs = set()
        for reference in referenced:
            record = by_id.get(reference, {})
            if record.get("name") != "bash_exec":
                continue
            execution = record.get("execution") if isinstance(record.get("execution"), dict) else {}
            params = record.get("params") if isinstance(record.get("params"), dict) else {}
            script = params.get("script")
            if (execution.get("executed") is True and type(execution.get("exit_code")) is int
                    and execution.get("exit_code") == 0):
                valid_shell_refs.add(reference)
        if not valid_shell_refs:
            raise ValueError(errors.ERROR_MESSAGES["state.quality_review_code_requires_verified_shell_evidence"])
