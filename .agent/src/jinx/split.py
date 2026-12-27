# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Validated, durable task plans for root-owned JINX worker sessions.

The editor remains responsible for driving model calls. This module owns the
shared DAG and atomic work claims. Only direct worker sessions admitted by the
root coordinator may claim assignments; joined room peers and the root itself
are not workers.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import unicodedata
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

import yaml

from .yamlutil import load_yaml_document
from .pathutil import is_link_or_reparse_point

from . import errors, mail, prompts
from .split_validation import (
    PROTOCOL_VERSION, SUPPORTED_PROTOCOL_VERSIONS, _ID, _TERMINAL, _PROFILES, _OBSERVER_KINDS,
    SplitError, _session_id, _text, _path, _path_key, _paths_overlap, _path_list,
    _valid_timestamp, _queue_time, validate_plan, validate_required_swarm_plan,
    plan_diagnostics, ready_tasks, _attempt_budget, _attempt_count, _mark_failed,
    _report_covers_acceptance, _normalize_review_evidence, _review_covers_acceptance,
    _normalize_report, _validate_queue_state, _workspace_root,
)
from .config import (
    SPLIT_DEFAULT_MAX_ATTEMPTS as DEFAULT_MAX_ATTEMPTS,
    SPLIT_MAX_ATTEMPTS as MAX_ATTEMPTS,
    SPLIT_MAX_FILES_PER_TASK as MAX_FILES_PER_TASK,
    SPLIT_MAX_PLAN_BYTES as MAX_PLAN_BYTES,
    SPLIT_MAX_QUEUE_BYTES as MAX_QUEUE_BYTES,
    SPLIT_MAX_CRITERIA as MAX_CRITERIA,
    SPLIT_MAX_TEXT_CHARS as MAX_TEXT,
    SPLIT_DEFAULT_ESTIMATED_SECONDS,
    SPLIT_MAX_ESTIMATED_SECONDS,
    SPLIT_MAX_MODEL_HINT_CHARS,
    SPLIT_MAX_REPORT_FILES,
    SPLIT_DEPENDENCY_RESULTS_LIMIT,
    SPLIT_DEPENDENCY_RESULT_CHARS,
    SPLIT_REPORT_SUMMARY_CHARS,
    SPLIT_REPORT_ITEM_CHARS,
    SPLIT_REPORT_BRANCH_CHARS,
    SPLIT_REPORT_EVIDENCE_PER_CRITERION,
    SPLIT_STATUS_DETAIL_CHARS,
    SPLIT_REVIEW_REASON_CHARS,
    SPLIT_PLAN_WARNING_TASK_COUNT,
    SPLIT_PLAN_WARNING_DEPENDENCY_COUNT,
    SPLIT_PLAN_DIAGNOSTICS_LIMIT,
    SPLIT_DEPENDENCY_PATH_LIMIT,
    SPLIT_DEPENDENCY_PATH_CHARS,
    SPLIT_DEPENDENCY_NOTE_LIMIT,
    SPLIT_DEPENDENCY_NOTE_CHARS,
    SPLIT_DEPENDENCY_EVIDENCE_LIMIT,
    SPLIT_WORKSPACE_ROOT_CHARS, SPLIT_UNKNOWN_FIELDS_LIMIT, SPLIT_ACCEPTANCE_ITEM_CHARS,
    SPLIT_TASK_ID_DISPLAY_CHARS,
    AGENT_DIR,
    SPLIT_LOCK_TIMEOUT_S, SPLIT_LOCK_POLL_MAX_S,
)

class SplitBusy(SplitError):
    """The shared plan lease is held by another live session."""

def _critical_first(plan: Mapping[str, Any], candidates: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Prioritize the weighted critical path, with stable author-order ties.

    ``estimated_seconds`` is a hint, not a promise. Existing plans receive a
    conservative one-minute default. Task duration telemetry is recorded for
    later tuning without allowing an untrusted estimate to bypass concurrency
    or acceptance checks.
    """
    tasks = list(plan.get("tasks") or [])
    dependents: Dict[str, List[str]] = {str(task["id"]): [] for task in tasks}
    for task in tasks:
        for dependency in task.get("depends_on") or []:
            if dependency in dependents:
                dependents[dependency].append(str(task["id"]))

    # Compute a topological order iteratively. A model may produce a long chain,
    # recursive memoization would fail at Python's recursion limit even though
    # the plan itself is valid.
    indegree = {str(task["id"]): len(task.get("depends_on") or []) for task in tasks}
    ready = deque(task_id for task_id, degree in indegree.items() if degree == 0)
    topological: List[str] = []
    while ready:
        current = ready.popleft()
        topological.append(current)
        for child in dependents[current]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)

    # The plan is validated before reaching the scheduler. Retain a deterministic
    # fallback for a damaged persisted plan rather than recursing or crashing.
    remaining: Dict[str, float] = {task_id: 60.0 for task_id in dependents}
    estimates = {
        str(task["id"]): float(task.get("estimated_seconds", 60.0))
        for task in tasks
    }
    if len(topological) == len(tasks):
        for task_id in reversed(topological):
            remaining[task_id] = estimates.get(task_id, 60.0) + max(
                (remaining[child] for child in dependents[task_id]), default=0.0
            )

    positions = {str(task["id"]): index for index, task in enumerate(tasks)}
    return sorted(
        candidates,
        key=lambda task: (-remaining.get(str(task["id"]), 60.0), positions.get(str(task["id"]), len(positions))),
    )

def _recover_lost_workers(office: mail.Office, state: Dict[str, Any]) -> bool:
    """Requeue abandoned workers, but never steal a task with outstanding IPC.

    An expired heartbeat alone is not proof that the editor-host cycle stopped:
    the host may still be waiting on a provider or a tool. A durable request or
    response therefore keeps the assignment parked for explicit host recovery.
    This trades automatic recovery of an ambiguous crash for avoiding duplicate
    writers in the shared working tree.
    """
    tasks = state.get("tasks")
    plan = state.get("plan")
    if not isinstance(tasks, dict) or not isinstance(plan, dict):
        raise SplitError(prompts.SPLIT_STATE_INCOMPLETE)
    max_attempts = _attempt_budget(plan)
    now = _queue_time(state)
    changed = False
    for task_id, item in tasks.items():
        if not isinstance(item, dict) or item.get("status") != "running":
            continue
        old_sid = str(item.get("worker") or "")
        card = office.card(old_sid) if old_sid else {}
        # A running task stays assigned to the session identity. It is reclaimed
        # only when that session ends or its heartbeat expires, moving a live
        # session between rooms does not transfer its durable task assignment.
        abandoned = not old_sid or card.get("state") == "done" or not office.alive(old_sid, card)
        if abandoned and old_sid and card.get("state") != "done":
            session_dir = office.sessions_dir / old_sid
            pending_ipc = any(
                (session_dir / name).exists()
                for name in ("jinx_request.yaml", "jinx_response.yaml")
            )
            # A host may have consumed the request file and still be executing
            # the shell batch. The session card records shell start/end markers,
            # an unclosed batch or a tool-call wait is ambiguous, not proof of
            # death. Never reassign its write set until the host explicitly
            # resumes/closes the session, even when the heartbeat lease expired.
            try:
                shell_started = float(card.get("shell") or 0.0)
                shell_ended = float(card.get("shell_ended") or 0.0)
            except (TypeError, ValueError, OverflowError):
                shell_started, shell_ended = 0.0, 0.0
            host_work_pending = (
                pending_ipc
                or card.get("waiting") == "tool_calls"
                or (shell_started > 0 and shell_ended < shell_started)
            )
            if host_work_pending:
                # team.stalled_rows exposes a safe-to-resume diagnostic. Keep
                # the task's write reservation until the host drives that session.
                try:
                    from .swarm_metrics import record
                    record(office, str(state.get("parent") or ""), "worker_recovery_deferred",
                           task_id=task_id, worker=old_sid)
                except Exception:
                    pass
                continue
        if abandoned:
            reason = prompts.SPLIT_WORKER_STOPPED.format(session=old_sid or prompts.SPLIT_UNKNOWN_SESSION)
            _mark_failed(item, reason, max_attempts, now)
            changed = True
            try:
                from .swarm_metrics import record
                record(office, str(state.get("parent") or ""), "worker_recovered",
                       task_id=task_id,
                       worker=old_sid)
            except Exception:
                pass
    return changed

def _queue_path(office: mail.Office, parent_sid: str) -> Path:
    sid = _session_id(parent_sid)
    sessions_root = office.sessions_dir.resolve()
    session_dir = office.sessions_dir / sid
    # A session directory is created by Mail.Office. Rejecting a symlink here
    # prevents a crafted queue path from redirecting reads outside the IPC tree.
    if session_dir.is_symlink():
        raise SplitError(prompts.SPLIT_STATE_PATH_UNSAFE)
    try:
        session_dir.resolve(strict=False).relative_to(sessions_root)
    except (OSError, RuntimeError, ValueError):
        raise SplitError(prompts.SPLIT_STATE_PATH_UNSAFE) from None
    return session_dir / "split.yaml"

def _lock_name(office: mail.Office, parent_sid: str) -> str:
    return office.path("sessions", _session_id(parent_sid), "split-plan")

@contextmanager
def _locked(office: mail.Office, parent_sid: str, owner: mail.Session,
            timeout: float = SPLIT_LOCK_TIMEOUT_S) -> Iterator[Path]:
    parent_sid = _session_id(parent_sid)
    lock_name = _lock_name(office, parent_sid)
    if not _valid_timestamp(timeout):
        raise SplitError(prompts.SPLIT_LOCK_TIMEOUT_INVALID)
    deadline = time.monotonic() + max(0.1, float(timeout))
    attempt = 0
    while True:
        claim = owner.claim(lock_name)
        if claim.ok:
            break
        if time.monotonic() >= deadline:
            raise SplitBusy(prompts.SPLIT_PLAN_BUSY.format(
                parent_sid=parent_sid, holder=claim.holder or "another session"
            ))
        # Many workers are started together by the editor host. A fixed 20 ms
        # retry makes every process hammer the same coordination claim in lockstep. A
        # bounded backoff gives the current writer room to publish the next
        # queue generation and still lets waiters react quickly under low load.
        delay = min(SPLIT_LOCK_POLL_MAX_S, 0.02 * (2 ** min(attempt // 4, 5)))
        time.sleep(delay)
        attempt += 1
    try:
        yield _queue_path(office, parent_sid)
    finally:
        owner.release(lock_name)

def _legacy_write_scope_markers(path: Path, plan_raw: Any) -> Dict[str, bool]:
    """Recover original ``writes`` declarations for pre-marker durable queues.

    The queue written by the previous release already contained normalized
    ``writes: []`` on every task. Only the original parent manifest can tell
    whether that empty list was explicit or synthesized during normalization.
    Missing/unreadable manifests retain legacy writable behavior.
    """
    if not isinstance(plan_raw, dict):
        return {}
    raw_tasks = plan_raw.get("tasks")
    if not isinstance(raw_tasks, list) or not any(
        isinstance(item, dict) and "_write_scope_declared" not in item for item in raw_tasks
    ):
        return {}
    manifest_path = path.parent / "JINX.yaml"
    try:
        if is_link_or_reparse_point(manifest_path) or not manifest_path.is_file():
            return {}
        with manifest_path.open("rb") as stream:
            payload = stream.read(mail.MAX_YAML_BYTES + 1)
        if len(payload) > mail.MAX_YAML_BYTES:
            return {}
        manifest = load_yaml_document(payload.decode("utf-8"), max_bytes=mail.MAX_YAML_BYTES)
        protocol = manifest.get("protocol") if isinstance(manifest, dict) else None
        declared_plan = protocol.get("split") if isinstance(protocol, dict) else None
        declared_tasks = declared_plan.get("tasks") if isinstance(declared_plan, dict) else None
        if not isinstance(declared_tasks, list):
            return {}
        markers: Dict[str, bool] = {}
        for item in declared_tasks:
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                markers[item["id"]] = "writes" in item
        return markers
    except (OSError, UnicodeError, ValueError, TypeError, yaml.YAMLError, RecursionError):
        return {}

def _load(path: Path, parent_sid: str) -> Dict[str, Any]:
    try:
        if is_link_or_reparse_point(path):
            raise SplitError(prompts.SPLIT_STATE_PATH_UNSAFE)
        with path.open("rb") as stream:
            payload = stream.read(MAX_QUEUE_BYTES + 1)
        if len(payload) > MAX_QUEUE_BYTES:
            raise SplitError(prompts.SPLIT_STATE_TOO_LARGE.format(
                actual=len(payload), maximum=MAX_QUEUE_BYTES
            ))
        data = load_yaml_document(payload.decode("utf-8"), max_bytes=MAX_QUEUE_BYTES)
    except FileNotFoundError:
        return {}
    except SplitError:
        raise
    except (OSError, UnicodeError, yaml.YAMLError, ValueError, RecursionError) as exc:
        raise SplitError(prompts.SPLIT_STATE_READ_FAILED.format(error=exc)) from None
    if (
        not isinstance(data, dict)
        or type(data.get("version")) is not int
        or data.get("version") not in SUPPORTED_PROTOCOL_VERSIONS
    ):
        raise SplitError(prompts.SPLIT_STATE_INVALID)
    sid = _session_id(parent_sid)
    legacy_markers = _legacy_write_scope_markers(path, data.get("plan"))
    contract = data.get("parent_preflight_contract", {})
    data["parent_preflight_contract"] = _validate_preflight_contract(contract)
    _validate_queue_state(data, sid, legacy_markers)
    return data

def _save(office: mail.Office, path: Path, state: Dict[str, Any]) -> None:
    parent_sid = _session_id(state.get("parent") if isinstance(state, dict) else None)
    canonical_path = _queue_path(office, parent_sid)
    if path != canonical_path or path.is_symlink():
        raise SplitError(prompts.SPLIT_STATE_PATH_UNSAFE)
    # Every mutation upgrades legacy v1 queues to the explicit v2 contract.
    # Older runtimes intentionally reject v2 rather than silently misread a
    # dynamic one-task/multi-task DAG as the legacy fixed-roster format.
    state["version"] = PROTOCOL_VERSION
    if isinstance(state.get("plan"), dict):
        state["plan"]["version"] = PROTOCOL_VERSION
    state["updated_at"] = _queue_time(state)
    _validate_queue_state(state, parent_sid)
    payload = mail.dump_yaml(state)
    size = len(payload.encode("utf-8"))
    if size > MAX_QUEUE_BYTES:
        raise SplitError(prompts.SPLIT_STATE_TOO_LARGE.format(
            actual=size, maximum=MAX_QUEUE_BYTES
        ))
    mail.atomic_write(path, payload, office.fsync)
    # A separate, digest-verified last-good copy lets observers restore a queue
    # damaged by an interrupted write or filesystem/IPC fault. Snapshot failure
    # must not roll back a successfully persisted live queue.
    try:
        from . import supervision
        supervision.persist_queue_snapshot(office, parent_sid, payload)
    except Exception as exc:
        import logging
        logging.getLogger("jinx.split").warning(
            errors.LOG_MESSAGES["split.queue_snapshot_write_failed"], parent_sid, exc
        )

def plans_equivalent(stored: Any, declared: Any) -> bool:
    """Compare a durable plan with a declaration, including legacy v1 queues.

    A v1 queue predating ``max_attempts`` is equivalent only when every other
    normalized field matches. Its missing field retains the historical
    one-attempt policy. It is never upgraded merely by being read or compared.
    """
    if not isinstance(stored, Mapping):
        return False
    try:
        # Published v1 plans may contain duplicate acceptance labels from older
        # releases. Normalize them only while comparing against a durable queue,
        # create_plan still applies strict validation before publishing new work.
        expected = validate_plan(declared, allow_legacy_duplicates=True)
    except SplitError:
        return False
    if dict(stored) == expected:
        return True
    if "max_attempts" not in stored and "max_attempts" not in declared:
        # Only an omitted field is a legacy-compatible declaration. An
        # explicit retry budget is a real semantic change and must not be
        # silently accepted for a one-shot v1 queue.
        expected.pop("max_attempts", None)
        return dict(stored) == expected
    return False

def _preflight_contract(
    preflight: Any, evidence_ledger: Any = None, host_capabilities: Any = None,
) -> Dict[str, Any]:
    """Bind the root design to every host result it actually relies upon."""
    if not isinstance(preflight, Mapping) or preflight.get("schema_version") != 3 or preflight.get("stage") != "ready":
        return {}
    referenced = set()
    for finding in preflight.get("repository_findings") or []:
        if isinstance(finding, Mapping) and isinstance(finding.get("tool_call_id"), str):
            referenced.add(finding["tool_call_id"])
    for search in preflight.get("research_searches") or []:
        if isinstance(search, Mapping):
            referenced.update(item for item in search.get("tool_call_ids", []) if isinstance(item, str))
    for source in preflight.get("sources") or []:
        if isinstance(source, Mapping) and isinstance(source.get("tool_call_id"), str):
            referenced.add(source["tool_call_id"])
    execution_approval = preflight.get("execution_approval")
    if isinstance(execution_approval, Mapping) and isinstance(execution_approval.get("request_id"), str):
        referenced.add(execution_approval["request_id"])
    for resource in preflight.get("resources") or []:
        if isinstance(resource, Mapping) and resource.get("status") == "approved":
            if isinstance(resource.get("approval_request_id"), str):
                referenced.add(resource["approval_request_id"])
    for deliverable in preflight.get("deliverables") or []:
        if isinstance(deliverable, Mapping) and isinstance(deliverable.get("verification_tool_call_id"), str):
            referenced.add(deliverable["verification_tool_call_id"])

    evidence_by_id = {
        item.get("tool_call_id"): dict(item)
        for item in (evidence_ledger if isinstance(evidence_ledger, list) else [])
        if isinstance(item, Mapping) and isinstance(item.get("tool_call_id"), str)
    }
    missing = sorted(referenced - set(evidence_by_id))
    if missing:
        raise SplitError(errors.ERROR_MESSAGES['split.validation.cannot_publish_swarm_plan_parent_host_evidence_is_missing_for_value'].format(value=', '.join(missing[:8])))
    evidence = [evidence_by_id[key] for key in sorted(referenced)]
    if any(item.get("executed") is not True for item in evidence):
        raise SplitError(errors.ERROR_MESSAGES['split.validation.cannot_publish_swarm_plan_parent_contract_contains_non_executed_evidence'])
    capabilities = list(host_capabilities) if isinstance(host_capabilities, list) else []
    canonical = {"preflight": dict(preflight), "evidence": evidence, "host_capabilities": capabilities}
    encoded = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {**canonical, "digest": hashlib.sha256(encoded).hexdigest()}

def _validate_preflight_contract(value: Any) -> Dict[str, Any]:
    if value in (None, {}):
        return {}
    if (not isinstance(value, Mapping) or not isinstance(value.get("preflight"), Mapping)
            or not isinstance(value.get("evidence"), list) or not isinstance(value.get("host_capabilities"), list)):
        raise SplitError(errors.ERROR_MESSAGES['split.validation.parent_preflight_contract_must_include_preflight_evidence_and_host_capabilities'])
    preflight = dict(value["preflight"])
    evidence = [dict(item) for item in value["evidence"] if isinstance(item, Mapping)]
    if len(evidence) != len(value["evidence"]):
        raise SplitError(errors.ERROR_MESSAGES['split.validation.parent_preflight_evidence_records_must_be_mappings'])
    if preflight.get("schema_version") != 3 or preflight.get("stage") != "ready":
        raise SplitError(errors.ERROR_MESSAGES['split.validation.parent_preflight_contract_must_be_an_accepted_schema_v3_ready_report'])
    canonical = {"preflight": preflight, "evidence": evidence, "host_capabilities": list(value["host_capabilities"])}
    encoded = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()
    if value.get("digest") != digest:
        raise SplitError(errors.ERROR_MESSAGES['split.validation.parent_preflight_contract_digest_mismatch'])
    expected_ids = set()
    for finding in preflight.get("repository_findings") or []:
        if isinstance(finding, Mapping): expected_ids.add(finding.get("tool_call_id"))
    for search in preflight.get("research_searches") or []:
        if isinstance(search, Mapping): expected_ids.update(search.get("tool_call_ids", []))
    for source in preflight.get("sources") or []:
        if isinstance(source, Mapping): expected_ids.add(source.get("tool_call_id"))
    execution_approval = preflight.get("execution_approval")
    if isinstance(execution_approval, Mapping): expected_ids.add(execution_approval.get("request_id"))
    for resource in preflight.get("resources") or []:
        if isinstance(resource, Mapping) and resource.get("status") == "approved": expected_ids.add(resource.get("approval_request_id"))
    for deliverable in preflight.get("deliverables") or []:
        if isinstance(deliverable, Mapping): expected_ids.add(deliverable.get("verification_tool_call_id"))
    expected_ids.discard(None)
    actual_ids = {item.get("tool_call_id") for item in evidence}
    if not expected_ids.issubset(actual_ids):
        raise SplitError(errors.ERROR_MESSAGES['split.validation.parent_preflight_contract_is_missing_evidence_referenced_by_its_report'])
    if any(item.get("executed") is not True for item in evidence):
        raise SplitError(errors.ERROR_MESSAGES['split.validation.parent_preflight_contract_contains_an_unexecuted_evidence_record'])
    return canonical | {"digest": digest}

def _plan_is_append_only(previous: Any, current: Mapping[str, Any]) -> bool:
    """Only allow a coordinator to extend a durable DAG. Never rewrite accepted work."""
    if not isinstance(previous, Mapping):
        return False
    old_tasks, new_tasks = previous.get("tasks"), current.get("tasks")
    if not isinstance(old_tasks, list) or not isinstance(new_tasks, list) or len(new_tasks) <= len(old_tasks):
        return False
    if previous.get("max_attempts", DEFAULT_MAX_ATTEMPTS) != current.get("max_attempts", DEFAULT_MAX_ATTEMPTS):
        return False
    if previous.get("workspace_mode", "shared") != current.get("workspace_mode", "shared"):
        return False
    return all(old == new for old, new in zip(old_tasks, new_tasks[:len(old_tasks)]))

def _require_root_coordinator(session: mail.Session, parent_sid: str) -> None:
    """Fail closed unless the mutating caller is the room's actual root session.

    Session ownership checks alone are insufficient: a worker could otherwise
    create a private DAG under its own session ID and become a second coordinator.
    This guard is repeated at the mutation boundary as defense in depth, even
    though the normal runner also refuses to process split declarations from workers.
    """
    if not isinstance(session, mail.Session) or session.sid != parent_sid:
        raise SplitError(errors.ERROR_MESSAGES["split.review_root_required"])
    try:
        card = session.card()
    except (OSError, ValueError, mail.MailError, TypeError):
        raise SplitError(errors.ERROR_MESSAGES["split.review_root_required"]) from None
    if (not isinstance(card, Mapping)
            or card.get("parent")
            or card.get("split_task")
            or card.get("split_team")
            or str(card.get("room") or session.sid) != session.sid):
        raise SplitError(errors.ERROR_MESSAGES["split.review_root_required"])

def create_plan(
    office: mail.Office, parent: mail.Session, raw: Any,
    *, parent_preflight: Any = None, parent_evidence_ledger: Any = None,
    parent_host_capabilities: Any = None,
) -> Dict[str, Any]:
    """Validate the entire root-owned plan, then atomically publish it."""
    _require_root_coordinator(parent, parent.sid)
    strict_error: Optional[SplitError] = None
    try:
        plan = validate_plan(raw)
    except SplitError as exc:
        # A coordinator may replay the declaration for an already-published v1
        # plan. Permit legacy normalization solely for an exact existing-plan
        # match. Never use the fallback to create a new queue.
        strict_error = exc
        plan = validate_plan(raw, allow_legacy_duplicates=True)
    with _locked(office, parent.sid, parent) as path:
        if path.is_symlink():
            raise SplitError(prompts.SPLIT_STATE_PATH_UNSAFE)
        existing = _load(path, parent.sid) if path.exists() else {}
        contract = _preflight_contract(parent_preflight, parent_evidence_ledger, parent_host_capabilities)
        if existing:
            previous = existing.get("plan")
            # Compare against the original declaration, not the normalized
            # internal representation. The latter includes private fields such
            # as _write_scope_declared, which public plan validation must reject.
            if plans_equivalent(previous, raw) and existing.get("parent_preflight_contract", {}) == contract:
                return existing
            if (strict_error is None and existing.get("parent_preflight_contract", {}) == contract
                    and _plan_is_append_only(previous, plan)):
                old_ids = {task["id"] for task in (previous.get("tasks") or [])}
                added = [task for task in plan["tasks"] if task["id"] not in old_ids]
                if not added or any(not task.get("_write_scope_declared", False) for task in added):
                    raise SplitError(errors.ERROR_MESSAGES["split.plan_extension_requires_declared_write_scopes"])
                for task in added:
                    existing.setdefault("tasks", {})[task["id"]] = {
                        "status": "pending", "worker": "", "attempts": 0,
                        "started_at": None, "finished_at": None, "result": "",
                        "generation": 0, "workspace_root": None, "last_workspace_root": None,
                        "recovery_count": 0, "next_retry_at": 0.0, "supervisor_signals": [],
                    }
                existing["plan"] = plan
                existing["status"] = "active"
                _refresh_status(existing)
                _save(office, path, existing)
                return existing
            raise SplitError(prompts.SPLIT_PARENT_PLAN_EXISTS)
        if strict_error is not None:
            raise strict_error
        if any(not task.get("_write_scope_declared", False) for task in plan["tasks"]):
            raise SplitError(errors.ERROR_MESSAGES["split.write_scope_required"])
        now = time.time()
        state = {
            "version": PROTOCOL_VERSION,
            "parent": parent.sid,
            "status": "active",
            "created_at": now,
            "updated_at": now,
            "root_workspace": _workspace_root(),
            "parent_preflight_contract": contract,
            "plan": plan,
            "tasks": {
                task["id"]: {
                    "status": "pending", "worker": "", "attempts": 0,
                    "started_at": None, "finished_at": None, "result": "",
                    "generation": 0,
                    "workspace_root": None,
                    "last_workspace_root": None,
                    "recovery_count": 0,
                    "next_retry_at": 0.0,
                    "supervisor_signals": [],
                }
                for task in plan["tasks"]
            },
        }
        _save(office, path, state)
        return state

def read_plan(office: mail.Office, parent_sid: str) -> Dict[str, Any]:
    """Read a validated durable plan and execution state for a parent session."""
    sid = _session_id(parent_sid)
    return _load(_queue_path(office, sid), sid)

def _refresh_status(state: Dict[str, Any], *, now: Optional[float] = None) -> float:
    """Refresh dependency-derived task states using one queue-monotonic timestamp."""
    now = _queue_time(state, now)
    tasks = state["tasks"]
    plan_tasks = state["plan"]["tasks"]
    dependents: Dict[str, List[str]] = {task["id"]: [] for task in plan_tasks}
    for task in plan_tasks:
        for dependency in task["depends_on"]:
            dependents[dependency].append(task["id"])

    # Propagate failure through the DAG once. The former repeated full scan was
    # quadratic for a long dependency chain and became a hidden scale ceiling.
    pending = [task_id for task_id, item in tasks.items()
               if item.get("status") in ("failed", "blocked")]
    seen = set(pending)
    failed_at = now
    while pending:
        failed_id = pending.pop()
        for child_id in dependents.get(failed_id, []):
            child = tasks[child_id]
            if child.get("status") != "pending":
                continue
            child["status"] = "blocked"
            child["finished_at"] = failed_at
            if child_id not in seen:
                seen.add(child_id)
                pending.append(child_id)
    if all(item["status"] in _TERMINAL for item in tasks.values()):
        state["status"] = (
            "failed" if any(item["status"] in ("failed", "blocked") for item in tasks.values())
            else "completed"
        )
    else:
        state["status"] = "active"
    state["updated_at"] = now
    return now

def _bounded_path_sample(value: Any, limit: int) -> tuple[List[str], int, int]:
    """Return complete, readable paths and counts without publishing clipped paths."""
    if not isinstance(value, list):
        return [], 0, 0
    readable = [
        item for item in value
        if isinstance(item, str) and len(item) <= SPLIT_DEPENDENCY_PATH_CHARS
    ]
    sample = readable[:max(0, limit)]
    return sample, len(value), max(0, len(value) - len(sample))

def _compact_dependency_report(report: Any) -> Dict[str, Any]:
    """Keep dependency handoffs useful without copying a worker transcript into every child."""
    if not isinstance(report, Mapping):
        return {}
    fields = ("summary", "git_branch", "git_commit", "files_changed", "artifacts", "decisions", "acceptance", "tests", "unresolved")
    out: Dict[str, Any] = {}
    for field in fields:
        value = report.get(field)
        if field in ("summary", "git_branch", "git_commit") and isinstance(value, str):
            out[field] = value[:SPLIT_REPORT_SUMMARY_CHARS if field == "summary" else SPLIT_REPORT_BRANCH_CHARS]
        elif field in ("files_changed", "artifacts") and isinstance(value, list):
            sample, total, omitted = _bounded_path_sample(value, SPLIT_DEPENDENCY_PATH_LIMIT)
            out[field] = sample
            out[field + "_total"] = total
            out[field + "_omitted"] = omitted
        elif field in ("decisions", "unresolved") and isinstance(value, list):
            out[field] = [str(item)[:SPLIT_DEPENDENCY_NOTE_CHARS] for item in value[:SPLIT_DEPENDENCY_NOTE_LIMIT]]
        elif field in ("acceptance", "tests") and isinstance(value, list):
            out[field] = value[:SPLIT_DEPENDENCY_EVIDENCE_LIMIT]
    return out

def dependency_handoff_text(results: Any, limit: int) -> tuple[str, bool]:
    """Serialize complete dependency records within a character budget.

    Optional report fields are dropped before a whole record is omitted. The
    YAML serialization is never cut mid-scalar or mid-record.
    """
    if not isinstance(results, list) or not results or isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        return "[]", bool(results)
    output: List[Dict[str, Any]] = []
    omitted = False

    def encoded(items: List[Dict[str, Any]]) -> str:
        return mail.dump_yaml(items)

    for source in results:
        if not isinstance(source, Mapping):
            omitted = True
            continue
        record = dict(source)
        candidate = output + [record]
        if len(encoded(candidate)) <= limit:
            output.append(record)
            continue
        omitted = True
        # Preserve the stable identity and outcome first, then add the most
        # useful compact fields as whole YAML values while they fit.
        minimal: Dict[str, Any] = {
            key: record[key] for key in ("task_id", "status") if key in record
        }
        summary = record.get("summary")
        if isinstance(summary, str) and summary:
            # Preserve complete scalar values. If the summary does not fit,
            # omit that field rather than cutting it mid-value.
            trial = dict(minimal)
            trial["summary"] = summary
            if len(encoded(output + [trial])) <= limit:
                minimal = trial
        for optional in ("report", "review"):
            value = record.get(optional)
            if value is not None:
                trial = dict(minimal)
                trial[optional] = value
                if len(encoded(output + [trial])) <= limit:
                    minimal = trial
        if len(encoded(output + [minimal])) <= limit:
            output.append(minimal)
    text = encoded(output)
    return (text, omitted or len(output) < len(results)) if len(text) <= limit else ("[]", True)

def _assignment(
    plan: Mapping[str, Any], task_id: str, item: Mapping[str, Any],
    task_states: Optional[Mapping[str, Any]] = None,
    parent_preflight_contract: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    task = next(task for task in plan["tasks"] if task["id"] == task_id)
    dependency_results = []
    states = task_states or {}
    dependencies = list(task["depends_on"])
    for dependency in dependencies[:SPLIT_DEPENDENCY_RESULTS_LIMIT]:
        dep_state = states.get(dependency) if isinstance(states, Mapping) else None
        if not isinstance(dep_state, Mapping):
            continue
        dependency_results.append({
            "task_id": dependency,
            "status": str(dep_state.get("status") or "unknown"),
            "summary": str(dep_state.get("result") or "")[:SPLIT_REPORT_SUMMARY_CHARS],
            "report": _compact_dependency_report(dep_state.get("report")),
            "review": dep_state.get("review") if isinstance(dep_state.get("review"), dict) else {},
        })
    assignment = {
        "id": task_id,
        "description": task["description"],
        "milestone_ids": list(task.get("milestone_ids") or []),
        "parent_preflight_contract": dict(parent_preflight_contract) if isinstance(parent_preflight_contract, Mapping) else {},
        "context": task.get("context", ""),
        "acceptance": list(task["acceptance"]),
        "depends_on": list(task["depends_on"]),
        "files": list(task["files"]),
        "reads": list(task.get("reads", task["files"])),
        "writes": list(task.get("writes") or []),
        "write_scope_declared": bool(task.get("_write_scope_declared", "writes" in task)),
        "artifacts": list(task.get("artifacts") or []),
        "profile": str(task.get("profile") or "general"),
        "observer_kind": str(task.get("observer_kind") or ""),
        "model_hint": str(task.get("model_hint") or ""),
        "estimated_seconds": float(task.get("estimated_seconds") or SPLIT_DEFAULT_ESTIMATED_SECONDS),
        "attempt": int(item.get("attempts", 0)),
        "generation": int(item.get("generation", 0)),
        "retry_context": str(item.get("last_error") or "")[:MAX_TEXT],
        "previous_report": item.get("last_report") if isinstance(item.get("last_report"), dict) else {},
        "previous_review": item.get("last_review") if isinstance(item.get("last_review"), dict) else {},
        "dependency_results": dependency_results,
        "dependency_results_omitted": max(0, len(dependencies) - len(dependency_results)),
        "profile_instructions": "\n\n".join((
            prompts.SPLIT_PROFILE_GUIDANCE.get(
                str(task.get("profile") or "general"), prompts.SPLIT_PROFILE_GUIDANCE["general"],
            ),
            # Preserve the legacy profile contract and add its code-owned
            # adversarial reasoning lens. The root protocol remains common.
            prompts.profile_directive(str(task.get("profile") or "general")),
        )),
        "workspace_mode": str(plan.get("workspace_mode") or "shared"),
        "workspace_root": item.get("workspace_root") or "",
        "previous_workspace_root": item.get("last_workspace_root") or "",
    }
    return assignment

def _card_assignment(assignment: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a bounded presence-card copy, full assignments are rebuilt from the queue."""
    card = {key: value for key, value in assignment.items()
            if key not in ("files", "reads", "writes", "artifacts", "acceptance", "dependency_results", "parent_preflight_contract")}
    parent_contract = assignment.get("parent_preflight_contract")
    if isinstance(parent_contract, Mapping) and isinstance(parent_contract.get("digest"), str):
        card["parent_preflight_digest"] = parent_contract["digest"]
    for field in ("files", "reads", "writes", "artifacts"):
        values = assignment.get(field) if isinstance(assignment.get(field), list) else []
        sample = [
            value for value in values[:SPLIT_DEPENDENCY_PATH_LIMIT]
            if isinstance(value, str) and len(value) <= SPLIT_DEPENDENCY_PATH_CHARS
        ]
        card[field] = sample
        card[field + "_total"] = len(values)
        card[field + "_omitted"] = max(0, len(values) - len(sample))
    acceptance = assignment.get("acceptance") if isinstance(assignment.get("acceptance"), list) else []
    card["acceptance"] = acceptance[:MAX_CRITERIA]
    dependencies = assignment.get("dependency_results")
    dependencies = dependencies if isinstance(dependencies, list) else []
    card["dependency_results"] = dependencies[:SPLIT_DEPENDENCY_RESULTS_LIMIT]
    card["dependency_results_omitted"] = int(assignment.get("dependency_results_omitted") or 0) + max(
        0, len(dependencies) - len(card["dependency_results"]),
    )
    return card

def _team_peers(office: mail.Office, parent_sid: str) -> List[Dict[str, Any]]:
    """Return a verified room roster. Never treat an IPC error as free capacity."""
    try:
        peers = office.teammates(parent_sid)
    except (OSError, ValueError, TypeError, mail.MailError) as exc:
        raise SplitError(prompts.SPLIT_TEAM_MEMBERS_UNAVAILABLE.format(error=exc)) from None
    if not isinstance(peers, list) or any(not isinstance(peer, dict) for peer in peers):
        raise SplitError(prompts.SPLIT_TEAM_MEMBERS_UNAVAILABLE.format(error="invalid room roster"))
    seen: set[str] = set()
    for peer in peers:
        sid = peer.get("id")
        if not isinstance(sid, str) or not mail._SID_RE.fullmatch(sid) or sid in seen:
            raise SplitError(prompts.SPLIT_TEAM_MEMBERS_UNAVAILABLE.format(error="invalid or duplicate session id"))
        seen.add(sid)
    return peers

def _require_root_split_worker(office: mail.Office, parent_sid: str, worker: mail.Session) -> None:
    """Allow queue claims only from a direct worker admitted by the root.

    A manually joined room member (and the root coordinator itself) is not a
    worker merely because it appears in the room roster. Native worker launch
    commands always carry an explicit ``--parent <root> --split-worker`` pair,
    recorded as ``via: flag`` by the admission path.
    """
    parent_sid = _session_id(parent_sid)
    try:
        coordinator = office.session(parent_sid)
        _require_root_coordinator(coordinator, parent_sid)
    except (OSError, ValueError, mail.MailError, SplitError) as exc:
        if isinstance(exc, SplitError):
            raise
        raise SplitError(errors.ERROR_MESSAGES["split.review_root_required"]) from None
    if not isinstance(worker, mail.Session) or worker.sid == parent_sid:
        raise SplitError(errors.ERROR_MESSAGES["split.worker_admission_required"])
    try:
        card = worker.card()
    except (OSError, ValueError, TypeError, mail.MailError):
        raise SplitError(errors.ERROR_MESSAGES["split.worker_admission_required"]) from None
    if (not isinstance(card, Mapping)
            or card.get("parent") != parent_sid
            or str(card.get("room") or "") != parent_sid
            or card.get("via") != "flag"
            or card.get("state") == "done"):
        raise SplitError(errors.ERROR_MESSAGES["split.worker_admission_required"])

def _running_worker_ids(state: Mapping[str, Any]) -> set[str]:
    """Return session IDs that still own durable running assignments."""
    tasks = state.get("tasks")
    if not isinstance(tasks, Mapping):
        return set()
    return {
        item["worker"]
        for item in tasks.values()
        if isinstance(item, Mapping)
        and item.get("status") == "running"
        and isinstance(item.get("worker"), str)
        and mail._SID_RE.fullmatch(item["worker"])
    }

def _dispatchable_worker_count(ready_count: int, native_capacity: int,
                               occupied_workers: int) -> int:
    """Count root-assigned jobs that fit verified free native child slots.

    This calculation deliberately does not consult JINX presentation settings,
    task-count compatibility metadata, or model-authored concurrency hints.
    The host's verified native capacity and the root-owned ready DAG are the
    only headcount inputs.
    """
    for label, value in (("ready task count", ready_count),
                         ("native host capacity", native_capacity),
                         ("occupied native worker count", occupied_workers)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise SplitError(f"{label} must be a non-negative integer")
    if native_capacity < 1:
        return 0
    return min(ready_count, max(0, native_capacity - occupied_workers))

def _active_task_conflicts(candidate: Mapping[str, Any], active: Mapping[str, Any]) -> bool:
    """True when two concurrently active tasks declare read/write overlap."""
    candidate_reads = list(candidate.get("reads", candidate.get("files", [])) or [])
    candidate_writes = list(candidate.get("writes", []) or [])
    active_reads = list(active.get("reads", active.get("files", [])) or [])
    active_writes = list(active.get("writes", []) or [])
    for left in candidate_writes:
        for right in active_writes + active_reads:
            if _paths_overlap(str(left), str(right)):
                return True
    for left in active_writes:
        for right in candidate_reads:
            if _paths_overlap(str(left), str(right)):
                return True
    return False

def claim_next(office: mail.Office, parent_sid: str, worker: mail.Session) -> Optional[Dict[str, Any]]:
    """Atomically claim a ready task for a root-admitted native worker only."""
    parent_sid = _session_id(parent_sid)
    _require_root_split_worker(office, parent_sid, worker)
    with _locked(office, parent_sid, worker) as path:
        state = _load(path, parent_sid)
        tasks = state.get("tasks")
        plan = state.get("plan")
        if not isinstance(tasks, dict) or not isinstance(plan, dict):
            raise SplitError(prompts.SPLIT_STATE_INCOMPLETE)
        if state.get("status") != "active":
            return None

        # Idempotent resume for a worker whose assignment was persisted before a restart.
        # Ownership is tied to the durable session id until that session ends/expires.
        for task_id, item in tasks.items():
            if item.get("status") == "running" and item.get("worker") == worker.sid:
                assignment = _assignment(plan, task_id, item, tasks, state.get("parent_preflight_contract"))
                workspace_root = _workspace_root()
                previous_root = item.get("workspace_root")
                if assignment["workspace_mode"] == "worktree":
                    if not isinstance(previous_root, str) or not previous_root:
                        raise SplitError(errors.ERROR_MESSAGES["split.worktree_root_missing"])
                    if os.path.normcase(os.path.realpath(previous_root)) != os.path.normcase(workspace_root):
                        raise SplitError(errors.ERROR_MESSAGES["split.worktree_resume_mismatch"].format(workspace=previous_root))
                    assignment["workspace_root"] = workspace_root
                worker.beat(task=assignment["description"], doing=assignment["description"],
                            split_team=parent_sid, split_task=task_id,
                            split_files=list(assignment["files"][:SPLIT_DEPENDENCY_PATH_LIMIT]),
                            split_reads=list(assignment["reads"][:SPLIT_DEPENDENCY_PATH_LIMIT]),
                            split_writes=list(assignment["writes"][:SPLIT_DEPENDENCY_PATH_LIMIT]),
                            split_generation=assignment["generation"],
                            split_profile=assignment["profile"], split_assignment=_card_assignment(assignment),
                            workspace_mode=assignment["workspace_mode"],
                            workspace_root=workspace_root)
                return assignment

        peers = _team_peers(office, parent_sid)
        peer_ids = {peer["id"] for peer in peers}
        if worker.sid not in peer_ids:
            return None

        # Reclaim dead assignments before calculating occupied capacity. A live
        # worker that has moved to another room still owns its task and continues
        # to consume a team slot until it closes or its heartbeat lease expires.
        _recover_lost_workers(office, state)
        running = [item for item in tasks.values() if item.get("status") == "running"]
        # The host handoff already caps native worker starts at verified host
        # capacity. This bounds claims by the number of actual assignment nodes
        # in the durable plan; it is not a configured headcount limit.
        worker_capacity = len(plan.get("tasks") or [])
        active_count = sum(1 for item in tasks.values() if item.get("status") in ("running", "submitted"))
        if active_count >= worker_capacity:
            _refresh_status(state)
            _save(office, path, state)
            return None

        pending_ready = [
            task for task in plan["tasks"]
            if tasks[task["id"]].get("status") == "pending"
            and float(tasks[task["id"]].get("next_retry_at") or 0.0) <= time.time()
            and all(tasks[dep].get("status") == "completed" for dep in task["depends_on"])
        ]
        plan_by_id = {entry["id"]: entry for entry in plan["tasks"]}
        active_assignments = [
            (task_id, plan_by_id[task_id])
            for task_id, state_item in tasks.items()
            if state_item.get("status") in ("running", "submitted") and task_id in plan_by_id
        ]
        active_plan_tasks = [task for _, task in active_assignments]
        for task in _critical_first(plan, pending_ready):
            item = tasks[task["id"]]
            if item.get("status") != "pending":
                continue
            if any(tasks[dep].get("status") != "completed" for dep in task["depends_on"]):
                continue
            conflict_owner = next((active["id"] for active in active_plan_tasks
                                   if _active_task_conflicts(task, active)), None)
            if conflict_owner:
                try:
                    from .swarm_metrics import record
                    record(office, parent_sid, "task_conflict_deferred",
                           task_id=task["id"], blocked_by=conflict_owner)
                except Exception:
                    pass
                continue
            previous_attempts = min(_attempt_count(item), max(0, _attempt_budget(plan) - 1))
            previous_generation = int(item.get("generation") or 0)
            previous_workspace_root = item.get("workspace_root")
            previous_review = item.get("review")
            if isinstance(previous_review, dict) and previous_review.get("decision") == "revise":
                item["last_review"] = previous_review
            transition_at = _queue_time(state)
            item.update(
                status="running", worker=worker.sid, attempts=previous_attempts + 1,
                started_at=transition_at, generation=previous_generation + 1,
                result="", report=None, review=None, supervisor_fenced=False, supervisor_reason="",
            )
            # Build the complete worker payload before committing the running
            # transition. A malformed legacy item must not consume an attempt.
            assignment = _assignment(plan, task["id"], item, tasks, state.get("parent_preflight_contract"))
            workspace_root = _workspace_root()
            if assignment["workspace_mode"] == "worktree":
                root_workspace = os.path.normcase(os.path.realpath(str(state.get("root_workspace") or "")))
                candidate_workspace = os.path.normcase(os.path.realpath(workspace_root))
                worktree_base = Path(str(state.get("root_workspace"))) / ".agent" / "worktrees"
                try:
                    Path(workspace_root).relative_to(worktree_base.resolve(strict=False))
                except (ValueError, OSError, RuntimeError):
                    raise SplitError(errors.ERROR_MESSAGES["split.worktree_outside_root"]) from None
                previous_root = item.get("last_workspace_root")
                if candidate_workspace == root_workspace or (
                    isinstance(previous_root, str) and previous_root
                    and candidate_workspace == os.path.normcase(os.path.realpath(previous_root))
                ):
                    raise SplitError(errors.ERROR_MESSAGES["split.worktree_generation_reuse"])
                occupied_roots = {
                    os.path.normcase(os.path.realpath(str(other.get("workspace_root"))))
                    for other in tasks.values()
                    if isinstance(other, dict) and other is not item
                    and other.get("status") in ("running", "submitted")
                    and isinstance(other.get("workspace_root"), str) and other.get("workspace_root")
                }
                if candidate_workspace in occupied_roots:
                    raise SplitError(errors.ERROR_MESSAGES["split.worktree_already_assigned"])
                item["workspace_root"] = workspace_root
                assignment["workspace_root"] = workspace_root
            _refresh_status(state, now=transition_at)
            _save(office, path, state)
            try:
                worker.beat(task=assignment["description"], doing=assignment["description"],
                            split_team=parent_sid, split_task=task["id"],
                            split_files=list(task["files"][:SPLIT_DEPENDENCY_PATH_LIMIT]),
                            split_reads=list(assignment["reads"][:SPLIT_DEPENDENCY_PATH_LIMIT]),
                            split_writes=list(assignment["writes"][:SPLIT_DEPENDENCY_PATH_LIMIT]),
                            split_generation=assignment["generation"], split_profile=assignment["profile"],
                            split_assignment=_card_assignment(assignment),
                            split_changed_files=[], split_scope_violations=[],
                            split_scope_violations_overflow=False,
                            workspace_mode=assignment["workspace_mode"],
                            workspace_root=workspace_root)
            except (OSError, mail.MailError) as exc:
                item.update(status="pending", worker="", attempts=previous_attempts, started_at=None,
                            generation=previous_generation, report=None, review=None,
                            workspace_root=previous_workspace_root)
                _refresh_status(state)
                _save(office, path, state)
                raise SplitError(prompts.SPLIT_ASSIGNMENT_SAVE_FAILED.format(error=exc)) from None
            try:
                from .swarm_metrics import record
                record(office, parent_sid, "task_claimed", task_id=task["id"], worker=worker.sid,
                       generation=assignment["generation"], profile=assignment["profile"],
                       writes=assignment["writes"])
            except Exception:
                pass
            return assignment

        _refresh_status(state)
        _save(office, path, state)
        return None

def requeue_fenced_task(
    office: mail.Office, parent_sid: str, coordinator: mail.Session, task_id: str,
    worker_sid: str, expected_generation: int, reason: str,
    *, isolated_workspace: bool, process_stopped: bool,
    signal_codes: Optional[Sequence[str]] = None,
) -> str:
    """Requeue a fenced task only after the old writer is stopped or isolated in its own worktree."""
    parent_sid = _session_id(parent_sid)
    _require_root_coordinator(coordinator, parent_sid)
    reason = _text(reason, "recovery reason", MAX_TEXT)
    with _locked(office, parent_sid, coordinator) as path:
        state = _load(path, parent_sid)
        tasks = state.get("tasks") or {}
        item = tasks.get(task_id)
        if not isinstance(item, dict) or item.get("status") != "running":
            return "not_running"
        if item.get("worker") != worker_sid or item.get("generation") != expected_generation:
            return "stale_assignment"
        if not (isolated_workspace or process_stopped):
            item["supervisor_fenced"] = True
            item["supervisor_reason"] = reason
            _save(office, path, state)
            return "quarantined"
        old_workspace = item.get("workspace_root")
        if isinstance(old_workspace, str) and old_workspace:
            item["last_workspace_root"] = old_workspace
        prior_report = item.get("report")
        if isinstance(prior_report, dict):
            item["last_report"] = prior_report
        recoveries = int(item.get("recovery_count") or 0) + 1
        normalized_signals = sorted({
            code for code in (signal_codes or [])
            if isinstance(code, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", code)
        })[:16]
        now = _queue_time(state)
        delay = min(300.0, 2.0 ** min(recoveries, 8))
        item.update(
            status="pending", worker="", attempts=max(0, _attempt_budget(state.get("plan") or {}) - 1),
            started_at=None, finished_at=None, result="", report=None, review=None,
            generation=int(expected_generation) + 1, workspace_root=None,
            recovery_count=recoveries, next_retry_at=now + delay,
            last_error=reason, supervisor_fenced=False, supervisor_reason="",
            supervisor_signals=normalized_signals,
        )
        item.setdefault("recovery_history", [])
        # The history is deliberately compact and bounded, full worker transcripts stay private.
        history = item["recovery_history"]
        if isinstance(history, list):
            history.append({"at": now, "worker": worker_sid, "generation": expected_generation,
                            "reason": reason[:800], "process_stopped": bool(process_stopped),
                            "isolated_workspace": bool(isolated_workspace)})
            item["recovery_history"] = history[-32:]
        _refresh_status(state, now=now)
        _save(office, path, state)
        return "requeued"

def complete_task(office: mail.Office, parent_sid: str, worker: mail.Session, task_id: str,
                  result: Any = "", *, failed: bool = False,
                  expected_generation: Optional[int] = None) -> str:
    """Submit a worker result. Only the parent coordinator may accept it.

    ``expected_generation`` fences off late completions from an older attempt.
    Success now enters ``submitted`` rather than ``completed`` so dependent
    work cannot start until the coordinator performs explicit review.
    """
    if not isinstance(task_id, str) or not _ID.fullmatch(task_id):
        raise SplitError(prompts.SPLIT_UNKNOWN_TASK.format(task_id=str(task_id)[:SPLIT_TASK_ID_DISPLAY_CHARS]))
    with _locked(office, parent_sid, worker) as path:
        state = _load(path, parent_sid)
        tasks = state.get("tasks")
        if not isinstance(tasks, dict) or task_id not in tasks:
            raise SplitError(prompts.SPLIT_UNKNOWN_TASK.format(task_id=task_id))
        item = tasks[task_id]
        task_spec = next((entry for entry in (state.get("plan", {}).get("tasks") or [])
                          if isinstance(entry, dict) and entry.get("id") == task_id), {})
        if task_spec.get("profile") == "observer":
            observer_kind = task_spec.get("observer_kind")
            unfinished_regular = any(
                spec.get("profile") != "observer"
                and (tasks.get(spec.get("id"), {}).get("status") not in _TERMINAL)
                for spec in (state.get("plan", {}).get("tasks") or []) if isinstance(spec, dict)
            )
            replacement = any(
                spec.get("profile") == "observer" and spec.get("observer_kind") == observer_kind
                and spec.get("id") != task_id
                and tasks.get(spec.get("id"), {}).get("status") == "running"
                and tasks.get(spec.get("id"), {}).get("worker") != worker.sid
                for spec in (state.get("plan", {}).get("tasks") or []) if isinstance(spec, dict)
            )
            if unfinished_regular and not replacement:
                raise SplitError(errors.ERROR_MESSAGES["split.observer_cannot_exit_without_replacement"])
        generation = item.get("generation", 0)
        if expected_generation is not None and expected_generation != generation:
            raise SplitError(errors.ERROR_MESSAGES["split.assignment_generation_stale"].format(task_id=task_id, expected=expected_generation, current=generation))
        if item.get("status") in ("failed", "submitted", "completed") and item.get("worker") == worker.sid:
            return str(item["status"])
        if item.get("status") != "running" or item.get("worker") != worker.sid:
            raise SplitError(prompts.SPLIT_NOT_TASK_OWNER.format(session_id=worker.sid, task_id=task_id))
        transition_at = _queue_time(state)
        if failed:
            plan = state.get("plan") if isinstance(state.get("plan"), dict) else {}
            max_attempts = _attempt_budget(plan)
            outcome = _mark_failed(item, str(result or ""), max_attempts, transition_at)
        else:
            report = _normalize_report(result)
            verified_result = report["summary"]
            try:
                started_at = float(item.get("started_at") or transition_at)
            except (TypeError, ValueError, OverflowError):
                started_at = transition_at
            item.update(
                status="submitted", result=verified_result, report=report,
                last_error="", finished_at=transition_at,
                duration_seconds=max(0.0, transition_at - started_at),
            )
            outcome = "submitted"
        _refresh_status(state, now=transition_at)
        _save(office, path, state)
        try:
            from .swarm_metrics import record
            record(office, parent_sid, "task_submitted" if not failed else "task_failed",
                   task_id=task_id, worker=worker.sid, generation=generation,
                   duration_seconds=item.get("duration_seconds"))
        except Exception:
            pass
        try:
            worker.beat(split_team=None, split_task=None, split_files=None, split_reads=None,
                        split_writes=None, split_generation=None, split_profile=None,
                        split_assignment=None, split_changed_files=None,
                        split_scope_violations=None, split_scope_violations_overflow=None,
                        workspace_mode=None, workspace_root=None)
        except (OSError, mail.MailError):
            pass
        return outcome

def review_task(
    office: mail.Office,
    parent_sid: str,
    coordinator: mail.Session,
    task_id: str,
    decision: str,
    reason: str,
    evidence: Sequence[Mapping[str, Any]],
    *,
    expected_generation: int,
) -> str:
    """Accept a submitted result or request a bounded revision/retry.

    Acceptance is deliberately parent-owned. Evidence is a human/model-visible
    reference to an actual check (test command, inspected diff, interface check),
    not a claim that a worker's self-reported status is independently true.
    """
    parent_sid = _session_id(parent_sid)
    _require_root_coordinator(coordinator, parent_sid)
    if not isinstance(task_id, str) or not _ID.fullmatch(task_id):
        raise SplitError(prompts.SPLIT_UNKNOWN_TASK.format(task_id=str(task_id)[:SPLIT_TASK_ID_DISPLAY_CHARS]))
    if decision not in ("accept", "revise"):
        raise SplitError(errors.ERROR_MESSAGES["split.review_decision_invalid"])
    reason = _text(reason, "review reason", MAX_TEXT)
    if isinstance(expected_generation, bool) or not isinstance(expected_generation, int) or expected_generation < 1:
        raise SplitError(errors.ERROR_MESSAGES["split.review_generation_invalid"])
    if not isinstance(evidence, Sequence) or isinstance(evidence, (str, bytes)):
        raise SplitError(errors.ERROR_MESSAGES["split.review_evidence_required"])

    with _locked(office, parent_sid, coordinator) as path:
        state = _load(path, parent_sid)
        tasks = state.get("tasks")
        plan = state.get("plan")
        if not isinstance(tasks, dict) or not isinstance(plan, dict) or task_id not in tasks:
            raise SplitError(prompts.SPLIT_UNKNOWN_TASK.format(task_id=task_id))
        item = tasks[task_id]
        task_spec = next(task for task in plan["tasks"] if task["id"] == task_id)
        checked_evidence = _normalize_review_evidence(task_spec, evidence)
        current_generation = item.get("generation", 0)
        review_identity = {
            "decision": decision, "reviewer": coordinator.sid, "reason": reason,
            "evidence": checked_evidence, "generation": expected_generation,
        }
        if decision == "revise":
            previous_reviews = list(item.get("review_history") or [])
            previous_reviews.extend((item.get("review"), item.get("last_review")))
            for previous in previous_reviews:
                if isinstance(previous, dict) and all(previous.get(key) == value for key, value in review_identity.items()):
                    # The same revision may be replayed after its queue write but
                    # before its manifest acknowledgement. A newer generation may
                    # already be pending, running, submitted, or terminal, replay
                    # only acknowledges the old decision and never mutates it.
                    if current_generation == expected_generation and item.get("status") in (
                        "pending", "failed", "cancelled"
                    ):
                        return str(item["status"])
                    if current_generation > expected_generation:
                        # The next attempt may already be running, submitted,
                        # accepted, or terminal. The old revision was applied,
                        # replay only acknowledges it and must never mutate the
                        # newer generation or leave the manifest request wedged.
                        return str(item.get("status") or "unknown")
        if decision == "accept" and item.get("status") == "completed":
            previous_reviews = list(item.get("review_history") or [])
            previous_reviews.extend((item.get("review"), item.get("last_review")))
            if any(isinstance(previous, dict) and all(previous.get(key) == value for key, value in review_identity.items())
                   for previous in previous_reviews):
                return "completed"
        if current_generation != expected_generation:
            raise SplitError(errors.ERROR_MESSAGES["split.review_generation_stale"].format(
                task_id=task_id, expected=expected_generation, current=current_generation,
            ))
        if item.get("status") != "submitted":
            raise SplitError(errors.ERROR_MESSAGES["split.review_not_pending"].format(task_id=task_id))
        if decision == "accept":
            report = item.get("report") if isinstance(item.get("report"), dict) else {}
            reported = report.get("acceptance") if isinstance(report.get("acceptance"), list) else []
            by_criterion = {entry.get("criterion"): entry for entry in reported if isinstance(entry, dict)}
            missing = [criterion for criterion in task_spec["acceptance"]
                       if not isinstance(by_criterion.get(criterion), dict)
                       or by_criterion[criterion].get("status") != "pass"
                       or not by_criterion[criterion].get("evidence")]
            failed_tests = [test for test in report.get("tests", [])
                            if isinstance(test, dict) and (test.get("status") == "failed" or test.get("exit_code") not in (None, 0))]
            if missing or not _report_covers_acceptance(task_spec, report):
                raise SplitError(errors.ERROR_MESSAGES["split.accept_missing_evidence"].format(
                    criteria=", ".join(missing[:SPLIT_DEPENDENCY_NOTE_LIMIT] or task_spec["acceptance"][:SPLIT_DEPENDENCY_NOTE_LIMIT]),
                ))
            if report.get("unresolved"):
                raise SplitError(errors.ERROR_MESSAGES["split.accept_unresolved_items"])
            if report.get("scope_violations"):
                raise SplitError(errors.ERROR_MESSAGES["split.accept_scope_violations"])
            if plan.get("workspace_mode") == "worktree" and (not report.get("git_branch") or not report.get("git_commit")):
                raise SplitError(errors.ERROR_MESSAGES["split.accept_worktree_commit_required"])
            if failed_tests:
                raise SplitError(errors.ERROR_MESSAGES["split.accept_failed_tests"])
            if not _review_covers_acceptance(task_spec, checked_evidence):
                raise SplitError(errors.ERROR_MESSAGES["split.review_evidence_incomplete"])
        transition_at = _queue_time(state)
        worker = str(item.get("worker") or "")
        review = {
            "decision": decision,
            "reviewer": coordinator.sid,
            "reviewed_at": transition_at,
            "reason": reason,
            "generation": expected_generation,
            "evidence": checked_evidence,
        }
        item["review"] = review
        history = item.setdefault("review_history", [])
        history.append(review)
        item["review_history"] = history[-MAX_ATTEMPTS:]
        if decision == "accept":
            item.update(status="completed", last_error="", finished_at=transition_at)
            outcome = "completed"
        else:
            item["last_report"] = item.get("report") if isinstance(item.get("report"), dict) else {}
            item["report"] = None
            max_attempts = _attempt_budget(plan)
            outcome = _mark_failed(item, reason, max_attempts, transition_at)
            # Preserve the decision in the audit record even when the attempt is
            # returned to pending, next assignment includes last_report.
            item["review"] = review
        _refresh_status(state, now=transition_at)
        _save(office, path, state)
        try:
            from .swarm_metrics import record
            record(office, parent_sid,
                   "task_accepted" if decision == "accept" else "task_revision_requested",
                   task_id=task_id, reviewer=coordinator.sid, worker=worker,
                   generation=item.get("generation"), evidence=checked_evidence)
        except Exception:
            pass
        return outcome

def cancel_task(
    office: mail.Office,
    parent_sid: str,
    coordinator: mail.Session,
    task_id: str,
    reason: str,
) -> List[str]:
    """Cancel a pending task and its dependent subtree atomically.

    Running work is never force-cancelled: its worker may still be executing.
    The coordinator must let that worker stop before retrying cancellation.
    Completed work is immutable.
    """
    parent_sid = _session_id(parent_sid)
    _require_root_coordinator(coordinator, parent_sid)
    if not isinstance(task_id, str) or not _ID.fullmatch(task_id):
        raise SplitError(prompts.SPLIT_UNKNOWN_TASK.format(task_id=str(task_id)[:SPLIT_TASK_ID_DISPLAY_CHARS]))
    reason = _text(reason, "cancellation reason", MAX_TEXT)

    with _locked(office, parent_sid, coordinator) as path:
        state = _load(path, parent_sid)
        tasks = state.get("tasks")
        plan = state.get("plan")
        if not isinstance(tasks, dict) or not isinstance(plan, dict) or task_id not in tasks:
            raise SplitError(prompts.SPLIT_UNKNOWN_TASK.format(task_id=task_id))

        # A worker may have exited after its last queue write. Reconcile its
        # durable lease under this queue lock before deciding that cancellation
        # is forbidden. A genuinely live worker remains running and protected.
        recovered = _recover_lost_workers(office, state)
        _refresh_status(state)

        dependents: Dict[str, List[str]] = {item["id"]: [] for item in plan["tasks"]}
        for item in plan["tasks"]:
            for dependency in item["depends_on"]:
                dependents[dependency].append(item["id"])

        branch: List[str] = []
        pending = [task_id]
        visited = set()
        while pending:
            current = pending.pop()
            if current in visited:
                continue
            visited.add(current)
            pending.extend(dependents.get(current, ()))
        # Return and mutate in the canonical plan order, not DFS stack order.
        branch = [item["id"] for item in plan["tasks"] if item["id"] in visited]

        statuses = {key: tasks[key]["status"] for key in branch}
        if any(value == "running" for value in statuses.values()):
            # Reconciliation is independent of the requested cancellation. If
            # another branch still has a live owner, persist any abandoned
            # workers recovered above before refusing this subtree operation.
            if recovered:
                _save(office, path, state)
            running_id = next(key for key, value in statuses.items() if value == "running")
            raise SplitError(prompts.SPLIT_CANCEL_RUNNING_TASK.format(task_id=running_id))
        if any(value == "completed" for value in statuses.values()):
            if recovered:
                _save(office, path, state)
            completed_id = next(key for key, value in statuses.items() if value == "completed")
            raise SplitError(prompts.SPLIT_CANCEL_COMPLETED_TASK.format(task_id=completed_id))

        now = _queue_time(state)
        for current in branch:
            item = tasks[current]
            if item["status"] == "cancelled":
                continue
            if item["status"] not in ("pending", "failed", "blocked"):
                raise SplitError(prompts.SPLIT_CANCEL_DESCENDANT_ACTIVE.format(task_id=current))
            item.update(
                status="cancelled",
                worker="",
                finished_at=now,
                result=(reason if current == task_id else
                        prompts.SPLIT_CANCELLED_BY_ANCESTOR.format(task_id=task_id, reason=reason))[:MAX_TEXT],
                last_error="",
            )
        _refresh_status(state, now=now)
        _save(office, path, state)
        return branch

def handoff_request(office: mail.Office, parent_sid: str, worker_command: str,
                    *, force: bool = False, native_capacity: Optional[int] = None,
                    native_spawn_tool: Optional[str] = None,
                    native_resume_tool: Optional[str] = None,
                    native_model_policy: Optional[Mapping[str, Any]] = None,
                    native_worker_spawn_policy: Optional[Mapping[str, Any]] = None,
                    native_coordinator_shell_policy: Optional[Mapping[str, Any]] = None,
                    native_session_lifecycle: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Build a host request from durable queue state, queue state remains authoritative.

    ``native_capacity`` and the native tool names are supplied by the parent's
    explicit host capability handshake. They cap live dispatch and give the host
    the exact native API to use without relying on conversational context.
    ``native_model_policy`` confirms that workers inherit the coordinator's
    effective model and generation settings without any downgrade.
    ``native_worker_spawn_policy`` confirms a host-enforced no-nesting boundary
    for every worker; ``native_coordinator_shell_policy`` ensures the root cannot
    bypass the native spawn API by launching a new JINX task/session from shell.
    Prompt-only instructions are not an enforcement mechanism.
    """
    import contextlib
    parent_sid = _session_id(parent_sid)
    # No host capacity means no native dispatch. Keep the durable queue untouched
    # so the coordinator can continue with the single-session fallback or resume
    # later after a capable host adapter is available.
    if native_capacity is None:
        return None
    # Use the same queue lock as claim_next so closed worker recovery and handoff counts
    # are published from one atomic view of the durable state.
    with contextlib.ExitStack() as stack:
        try:
            parent = office.session(parent_sid)
        except mail.MailError as exc:
            raise SplitError(prompts.SPLIT_PARENT_OPEN_FAILED.format(error=exc)) from None
        _require_root_coordinator(parent, parent_sid)
        owner = parent
        lock_name = _lock_name(office, parent_sid)
        claim = owner.claim(lock_name)
        if not claim.ok:
            raise SplitBusy(prompts.SPLIT_PLAN_BUSY.format(
                parent_sid=parent_sid, holder=claim.holder or "another session"
            ))
        stack.callback(owner.release, lock_name)

        parent_sid = _session_id(parent_sid)
        path = _queue_path(office, parent_sid)
        state = _load(path, parent_sid)
        if state.get("status") != "active":
            return None
        plan, tasks = state.get("plan"), state.get("tasks")
        if not isinstance(plan, dict) or not isinstance(tasks, dict):
            raise SplitError(prompts.SPLIT_STATE_INCOMPLETE)

        _recover_lost_workers(office, state)
        _refresh_status(state)
        _save(office, path, state)

        if state.get("status") != "active":
            return None
        completed = {task_id for task_id, item in tasks.items() if item.get("status") == "completed"}
        ready = [task for task in ready_tasks(plan, completed)
                 if tasks.get(task["id"], {}).get("status") == "pending"]
        running = [item for item in tasks.values() if item.get("status") == "running"]
        active_assignments = [item for item in tasks.values() if item.get("status") in ("running", "submitted")]
        active_plan = {task["id"]: task for task in plan["tasks"]}
        occupied_specs = [active_plan[task_id] for task_id, item in tasks.items()
                          if item.get("status") in ("running", "submitted") and task_id in active_plan]
        schedulable = [task for task in _critical_first(plan, ready)
                       if not any(_active_task_conflicts(task, active) for active in occupied_specs)]
        # Bound *concurrent* child sessions only by verified native host capacity
        # and JINX workers that currently own running DAG assignments. Manually
        # joined sessions and unrelated room peers are not native child slots.
        # JINX has no independent worker-count ceiling; pending tasks remain
        # durable and are dispatched in later waves.
        if native_capacity is not None:
            if (not isinstance(native_capacity, int) or isinstance(native_capacity, bool)
                    or native_capacity < 1):
                raise SplitError(
                    "native team capacity must be a verified integer of at least one worker"
                )
            if not isinstance(native_spawn_tool, str) or not native_spawn_tool.strip():
                raise SplitError("native team handoff is missing the verified native spawn tool name")
            from .tools import native_model_policy as validate_native_model_policy
            normalized_model_policy = validate_native_model_policy({"model_policy": native_model_policy})
            from .tools import native_worker_spawn_policy as validate_worker_spawn_policy
            normalized_worker_spawn_policy = validate_worker_spawn_policy({"worker_spawn_policy": native_worker_spawn_policy})
            from .tools import native_coordinator_shell_policy as validate_coordinator_shell_policy
            normalized_coordinator_shell_policy = validate_coordinator_shell_policy({
                "coordinator_shell_policy": native_coordinator_shell_policy,
            })
            if (normalized_model_policy is None or normalized_worker_spawn_policy is None
                    or normalized_coordinator_shell_policy is None):
                raise SplitError(
                    "native team handoff is missing a verified no-downgrade model policy, "
                    "worker spawn/re-entry/control-plane-write denial, or root-shell task-launch denial"
                )
        else:
            normalized_model_policy = None
            normalized_worker_spawn_policy = None
            normalized_coordinator_shell_policy = None
        # The initial plan's concurrency is legacy metadata, not a lifetime
        # throttle. Dispatch every independent ready assignment that fits the
        # verified free native slots. No JINX member-count setting is consulted.
        occupied_workers = _running_worker_ids(state)
        workers = _dispatchable_worker_count(
            len(schedulable), native_capacity, len(occupied_workers),
        )
        effective_concurrency = min(
            max(0, native_capacity or 0),
            len(schedulable) + len(active_assignments),
            max(0, native_capacity),
        )
        # A review-only queue needs a normal coordinator LLM turn, not an empty
        # `team` dispatch with zero workers. digest_message() carries the durable
        # submitted review packets through team.swarm_context(). The legacy
        # `force` flag cannot manufacture work when no worker needs starting/resuming.
        if not workers and not running:
            return None
        worker_workspaces: Dict[str, Dict[str, str]] = {}
        task_workspaces: List[Dict[str, str]] = []
        abandoned_workspaces: List[Dict[str, str]] = []
        if plan.get("workspace_mode") == "worktree":
            for task_id, task_item in tasks.items():
                root = task_item.get("workspace_root")
                sid = str(task_item.get("worker") or "")
                if isinstance(root, str) and root:
                    record = {"task_id": task_id, "worker": sid, "project_root": root,
                              "status": str(task_item.get("status") or "unknown")}
                    report = task_item.get("report") if isinstance(task_item.get("report"), dict) else {}
                    if report.get("git_branch"):
                        record["branch"] = str(report["git_branch"])
                    if report.get("git_commit"):
                        record["commit"] = str(report["git_commit"])
                    task_workspaces.append(record)
                    if sid and task_item.get("status") == "running":
                        worker_workspaces[sid] = {"project_root": root, "mode": "worktree"}
                previous_root = task_item.get("last_workspace_root")
                if isinstance(previous_root, str) and previous_root:
                    abandoned_workspaces.append({"task_id": task_id, "project_root": previous_root,
                                                 "status": "superseded"})
        return {
            "type": "team",
            "parent": parent_sid,
            "workers": workers,
            "worker_command": worker_command,
            "resume_sessions": sorted({str(item["worker"]) for item in running if item.get("worker")}),
            "plan": plan,
            "plan_diagnostics": plan_diagnostics(plan),
            "status": task_status(state),
            "max_concurrency": effective_concurrency,
            "workspace_mode": str(plan.get("workspace_mode") or "shared"),
            "worker_workspaces": worker_workspaces,
            "task_workspaces": task_workspaces,
            "abandoned_workspaces": abandoned_workspaces,
            "session_cleanup": {
                "scope": "direct_native_children_spawned_by_this_root",
                "trigger": "after_all_dag_tasks_accepted_commits_integrated_and_final_independent_verification_passes",
                "order": ["close_child", "delete_child_through_verified_host_api"],
                "preserve": ["active_root_user_session", "unrelated_sessions", "unaccepted_or_running_children"],
                "capability_field": "host_team.session_lifecycle",
                "if_unsupported": "retain_under_editor_host_retention_and_report_limitation",
                "never_delete_editor_private_storage_directly": True,
            },
            "root_workspace": str(state.get("root_workspace") or ""),
            "shared_ipc_dir": str(office.root.resolve()),
            "host_team": ({
                "available": True,
                "native": True,
                "context_role": "root_coordinator",
                "spawn_tool": native_spawn_tool.strip(),
                "max_concurrency": native_capacity,
                "model_policy": normalized_model_policy,
                "worker_spawn_policy": normalized_worker_spawn_policy,
                "coordinator_shell_policy": normalized_coordinator_shell_policy,
                **({"session_lifecycle": dict(native_session_lifecycle)}
                   if isinstance(native_session_lifecycle, Mapping) else {}),
                **({"resume_tool": native_resume_tool.strip()}
                   if isinstance(native_resume_tool, str) and native_resume_tool.strip() else {}),
            } if native_capacity is not None else None),
            "instructions": prompts.SPLIT_HOST_INSTRUCTIONS,
        }

def task_status(state: Mapping[str, Any]) -> Dict[str, str]:
    """A compact status map suitable for a team digest, tolerant of bad UI input."""
    tasks = state.get("tasks")
    if not isinstance(tasks, Mapping):
        return {}
    return {
        str(task_id): str(item.get("status", "unknown"))
        for task_id, item in tasks.items()
        if isinstance(task_id, str) and isinstance(item, Mapping)
    }
