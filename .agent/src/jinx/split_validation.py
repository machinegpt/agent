# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Schema and state-machine validation for the shared worker task queue.

Keep pure plan and persisted-state validation separate from scheduling and
filesystem transactions. Public names are re-exported by split.py for API
compatibility; this module does not import split.py.
"""

from __future__ import annotations

import math
import os
import re
import time
import unicodedata
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import yaml

from . import errors, mail, prompts
from .config import (
    SPLIT_DEFAULT_MAX_ATTEMPTS as DEFAULT_MAX_ATTEMPTS,
    SPLIT_MAX_ATTEMPTS as MAX_ATTEMPTS,
    SPLIT_MAX_FILES_PER_TASK as MAX_FILES_PER_TASK,
    SPLIT_MAX_PLAN_BYTES as MAX_PLAN_BYTES,
    SPLIT_MAX_QUEUE_BYTES as MAX_QUEUE_BYTES,
    SPLIT_MAX_CRITERIA as MAX_CRITERIA,
    SPLIT_MAX_TEXT_CHARS as MAX_TEXT,
    SPLIT_DEFAULT_ESTIMATED_SECONDS, SPLIT_MAX_ESTIMATED_SECONDS,
    SPLIT_MAX_MODEL_HINT_CHARS, SPLIT_MAX_REPORT_FILES,
    SPLIT_REPORT_SUMMARY_CHARS, SPLIT_REPORT_ITEM_CHARS, SPLIT_REPORT_BRANCH_CHARS,
    SPLIT_REPORT_EVIDENCE_PER_CRITERION, SPLIT_PLAN_WARNING_TASK_COUNT,
    SPLIT_PLAN_WARNING_DEPENDENCY_COUNT, SPLIT_PLAN_DIAGNOSTICS_LIMIT,
    SPLIT_WORKSPACE_ROOT_CHARS, SPLIT_UNKNOWN_FIELDS_LIMIT, SPLIT_ACCEPTANCE_ITEM_CHARS,
    AGENT_DIR,
)


PROTOCOL_VERSION = 2  # v2 makes the dynamic-workforce plan contract explicit


SUPPORTED_PROTOCOL_VERSIONS = frozenset((1, PROTOCOL_VERSION))  # read v1; write v2


_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")


_TERMINAL = frozenset(("completed", "failed", "blocked", "cancelled"))


_PROFILES = frozenset(("general", "research", "implementation", "verification", "architecture", "observer", "recovery"))


_OBSERVER_KINDS = frozenset(("liveness", "loop", "communication"))


class SplitError(ValueError):
    """A malformed plan, stale claim, or unsafe task transition."""


def _session_id(value: Any) -> str:
    """Validate an IPC session id before it is used in a filesystem path."""
    if not isinstance(value, str) or not mail._SID_RE.fullmatch(value):
        raise SplitError(prompts.SPLIT_PARENT_ID_INVALID)
    return value


def _text(value: Any, label: str, limit: int = MAX_TEXT) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SplitError(prompts.SPLIT_TEXT_REQUIRED.format(label=label))
    value = value.strip()
    if len(value) > limit:
        raise SplitError(prompts.SPLIT_TEXT_TOO_LONG.format(label=label, limit=limit))
    return value


def _path(value: Any) -> str:
    try:
        path = mail.check_relpath(value)
    except (TypeError, ValueError) as exc:
        raise SplitError(prompts.SPLIT_INVALID_OWNED_PATH.format(error=exc)) from None
    folded = unicodedata.normalize("NFC", path).casefold()
    if folded == ".git" or folded.startswith(".git/"):
        raise SplitError(prompts.SPLIT_CANNOT_OWN_GIT)
    # A task may edit JINX's source under .agent/src, but it must never reserve
    # an ancestor of the runtime IPC/worktree roots (for example `.agent`).
    # Ancestor checks matter just as much as rejecting the reserved directory
    # itself: otherwise a broad write set could bypass the scheduler's guards.
    for reserved in (".agent/ipc", ".agent/worktrees"):
        if _paths_overlap(folded, reserved):
            raise SplitError(prompts.SPLIT_CANNOT_OWN_IPC if reserved.endswith("/ipc") else
                             prompts.SPLIT_CANNOT_OWN_WORKTREES)
    return path


def _path_key(path: str) -> str:
    """Portable comparison key, actual spelling is retained for editor writes."""
    return unicodedata.normalize("NFC", path).casefold()


def _paths_overlap(left: str, right: str) -> bool:
    """Whether two paths name the same resource or one is a directory ancestor."""
    a, b = _path_key(left).rstrip("/"), _path_key(right).rstrip("/")
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def _path_list(value: Any, *, task_id: str, field: str) -> List[str]:
    if not isinstance(value, list):
        raise SplitError(errors.ERROR_MESSAGES["split.path_list_required"].format(
            task_id=task_id, field=field,
        ))
    if len(value) > MAX_FILES_PER_TASK:
        raise SplitError(prompts.SPLIT_FILE_LIMIT.format(task_id=f"{task_id}.{field}", maximum=MAX_FILES_PER_TASK))
    paths = [_path(item) for item in value]
    keys = [_path_key(path) for path in paths]
    if len(set(keys)) != len(keys):
        raise SplitError(errors.ERROR_MESSAGES["split.path_list_duplicate"].format(
            task_id=task_id, field=field,
        ))
    return paths


def _valid_timestamp(value: Any) -> bool:
    """Accept only finite, non-negative numeric timestamps without coercion leaks."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except (OverflowError, TypeError, ValueError):
        return False


def _queue_time(state: Mapping[str, Any], candidate: Optional[float] = None) -> float:
    """Return one finite, non-decreasing wall-clock value for a queue transition.

    System time can move backwards (NTP, VM resume, manual correction). Queue
    timestamps are ordered by the last durable ``updated_at`` instead, so a
    clock adjustment cannot make a valid worker completion look older than its
    start or the queue creation time.
    """
    previous = state.get("updated_at")
    if not _valid_timestamp(previous):
        raise SplitError(prompts.SPLIT_STATE_INVALID)
    current = time.time() if candidate is None else candidate
    if not _valid_timestamp(current):
        raise SplitError(prompts.SPLIT_STATE_INVALID)
    return max(float(previous), float(current))


def validate_plan(raw: Any, *, allow_legacy_duplicates: bool = False, allow_internal_fields: bool = False) -> Dict[str, Any]:
    """Validate and normalize a complete split plan before any task is created.

    Plan shape: v2 has dynamic task/workforce semantics. Version-1 queues are
    accepted for forward migration, but normalized and written as v2. Legacy
    ``files`` remains a read/context hint, ``writes`` is a cooperative write
    reservation used by the scheduler, not a host-level security boundary.
    """
    if not isinstance(raw, Mapping):
        raise SplitError(prompts.SPLIT_PLAN_MAPPING)
    unknown_plan_fields = set(raw) - {"version", "max_attempts", "tasks", "max_workers", "max_concurrency", "workspace_mode"}
    if unknown_plan_fields:
        raise SplitError(prompts.SPLIT_UNKNOWN_FIELDS.format(
            scope="plan", fields=", ".join(sorted(str(key) for key in unknown_plan_fields)[:SPLIT_UNKNOWN_FIELDS_LIMIT])
        ))
    version = raw.get("version", PROTOCOL_VERSION)
    if type(version) is not int or version not in SUPPORTED_PROTOCOL_VERSIONS:
        raise SplitError(prompts.SPLIT_PLAN_VERSION.format(version=version))
    tasks_raw = raw.get("tasks")
    if not isinstance(tasks_raw, list) or len(tasks_raw) < 1:
        raise SplitError(prompts.SPLIT_TASK_COUNT)
    # ``max_workers`` and ``max_concurrency`` remain tolerated for old plan files,
    # but do not control staffing or runtime dispatch. The root coordinator owns
    # workforce sizing; only verified native host capacity bounds each live wave.
    max_concurrency = raw.get("max_concurrency")
    if max_concurrency is not None and (
        isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int)
        or max_concurrency < 1
    ):
        raise SplitError(errors.ERROR_MESSAGES["split.max_concurrency_invalid"].format(
            maximum="any positive integer (legacy field; ignored by scheduler)",
        ))
    workspace_mode = raw.get("workspace_mode", "shared")
    if workspace_mode not in ("shared", "worktree"):
        raise SplitError(errors.ERROR_MESSAGES["split.workspace_mode_invalid"])
    max_attempts = raw.get("max_attempts", DEFAULT_MAX_ATTEMPTS)
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int):
        raise SplitError(prompts.SPLIT_MAX_ATTEMPTS_INTEGER)
    if not 1 <= max_attempts <= MAX_ATTEMPTS:
        raise SplitError(prompts.SPLIT_MAX_ATTEMPTS_RANGE.format(maximum=MAX_ATTEMPTS))
    tasks: List[Dict[str, Any]] = []
    ids: set[str] = set()
    for index, item in enumerate(tasks_raw):
        if not isinstance(item, Mapping):
            raise SplitError(prompts.SPLIT_TASK_MAPPING.format(number=index + 1))
        allowed_task_fields = {
            "id", "description", "acceptance", "depends_on", "files", "context",
            "reads", "writes", "artifacts", "profile", "model_hint", "estimated_seconds",
            "milestone_ids", "observer_kind",
        }
        if allow_internal_fields:
            allowed_task_fields.add("_write_scope_declared")
        unknown_task_fields = set(item) - allowed_task_fields
        if unknown_task_fields:
            raise SplitError(prompts.SPLIT_UNKNOWN_FIELDS.format(
                scope="task %d" % (index + 1),
                fields=", ".join(sorted(str(key) for key in unknown_task_fields)[:SPLIT_UNKNOWN_FIELDS_LIMIT]),
            ))
        task_id = item.get("id")
        if not isinstance(task_id, str) or not _ID.fullmatch(task_id):
            raise SplitError(prompts.SPLIT_TASK_ID.format(number=index + 1))
        if task_id in ids:
            raise SplitError(prompts.SPLIT_DUPLICATE_TASK_ID.format(task_id=task_id))
        ids.add(task_id)

        acceptance = item.get("acceptance")
        if not isinstance(acceptance, list) or not 1 <= len(acceptance) <= MAX_CRITERIA:
            raise SplitError(prompts.SPLIT_ACCEPTANCE_COUNT.format(task_id=task_id, maximum=MAX_CRITERIA))
        criteria = [_text(x, f"{task_id}.acceptance item", SPLIT_ACCEPTANCE_ITEM_CHARS) for x in acceptance]
        if len(set(criteria)) != len(criteria):
            if not allow_legacy_duplicates:
                raise SplitError(errors.ERROR_MESSAGES["split.acceptance_duplicate"].format(task_id=task_id))
            # Earlier v1 queues allowed duplicates. Normalize them in first-seen
            # order so existing work remains readable and reviewable.
            criteria = list(dict.fromkeys(criteria))

        dependencies = item.get("depends_on", [])
        if (not isinstance(dependencies, list)
                or any(not isinstance(dep, str) or not _ID.fullmatch(dep) for dep in dependencies)
                or len(set(dependencies)) != len(dependencies)):
            raise SplitError(prompts.SPLIT_DEPENDENCY_LIST.format(task_id=task_id))

        # File lists provide task context and coordination hints only. They do
        # not grant or restrict editor file access.
        file_hints = item.get("files", [])
        if not isinstance(file_hints, list):
            raise SplitError(prompts.SPLIT_FILES_LIST.format(task_id=task_id))
        if len(file_hints) > MAX_FILES_PER_TASK:
            raise SplitError(prompts.SPLIT_FILE_LIMIT.format(
                task_id=task_id, maximum=MAX_FILES_PER_TASK
            ))
        normalized_files = [_path(value) for value in file_hints]
        keys = [_path_key(path) for path in normalized_files]
        if len(set(keys)) != len(keys):
            raise SplitError(prompts.SPLIT_DUPLICATE_FILES.format(task_id=task_id))

        reads = _path_list(item.get("reads", normalized_files), task_id=task_id, field="reads")
        writes = _path_list(item.get("writes", []), task_id=task_id, field="writes")
        artifacts = _path_list(item.get("artifacts", []), task_id=task_id, field="artifacts")
        profile = item.get("profile", "general")
        if not isinstance(profile, str) or profile not in _PROFILES:
            raise SplitError(errors.ERROR_MESSAGES["split.profile_invalid"].format(
                task_id=task_id, profiles=", ".join(sorted(_PROFILES)),
            ))
        observer_kind = item.get("observer_kind")
        if profile == "observer":
            if observer_kind not in _OBSERVER_KINDS or writes or artifacts:
                raise SplitError(errors.ERROR_MESSAGES["split.observer_contract_invalid"].format(task_id=task_id))
        elif observer_kind is not None:
            raise SplitError(errors.ERROR_MESSAGES["split.observer_kind_for_non_observer"].format(task_id=task_id))
        model_hint = item.get("model_hint", "")
        if (not isinstance(model_hint, str)
                or (model_hint and (
                    len(model_hint) > SPLIT_MAX_MODEL_HINT_CHARS
                    or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/@+\-]*", model_hint)
                ))):
            raise SplitError(errors.ERROR_MESSAGES["split.model_hint_invalid"].format(task_id=task_id))
        # Keep accepting the legacy v1 field so existing task plans remain
        # readable, but never forward a task-authored model choice to the host.
        # The user's editor setting (or the editor's maximum when no user
        # selection exists) is authoritative for the entire swarm.
        estimate = item.get("estimated_seconds", SPLIT_DEFAULT_ESTIMATED_SECONDS)
        if isinstance(estimate, bool) or not isinstance(estimate, (int, float)):
            raise SplitError(errors.ERROR_MESSAGES["split.estimate_invalid"].format(task_id=task_id))
        try:
            estimate = float(estimate)
        except (TypeError, ValueError, OverflowError):
            raise SplitError(errors.ERROR_MESSAGES["split.estimate_invalid"].format(task_id=task_id)) from None
        if not math.isfinite(estimate) or not 1.0 <= estimate <= SPLIT_MAX_ESTIMATED_SECONDS:
            raise SplitError(errors.ERROR_MESSAGES["split.estimate_range"].format(
                task_id=task_id, maximum=int(SPLIT_MAX_ESTIMATED_SECONDS),
            ))

        context = item.get("context", "")
        if not isinstance(context, str) or len(context) > MAX_TEXT:
            raise SplitError(prompts.SPLIT_CONTEXT_LENGTH.format(task_id=task_id, maximum=MAX_TEXT))
        declared_write_scope = item.get("_write_scope_declared", "writes" in item)
        if type(declared_write_scope) is not bool:
            raise SplitError(prompts.SPLIT_PLAN_INVALID.format(error="invalid internal write-scope marker"))
        milestone_ids = item.get("milestone_ids", [])
        if (not isinstance(milestone_ids, list)
                or any(not isinstance(value, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", value) for value in milestone_ids)
                or len(set(milestone_ids)) != len(milestone_ids)):
            raise SplitError(prompts.SPLIT_PLAN_INVALID.format(error=f"invalid milestone_ids for {task_id}"))
        tasks.append({
            "id": task_id,
            "_write_scope_declared": declared_write_scope,
            "description": _text(item.get("description"), f"{task_id}.description"),
            "acceptance": criteria,
            "depends_on": list(dependencies),
            "files": normalized_files,
            "reads": reads,
            "writes": writes,
            "artifacts": artifacts,
            "profile": profile,
            "model_hint": "",
            "estimated_seconds": estimate,
            "context": context.strip(),
            "milestone_ids": list(milestone_ids),
            **({"observer_kind": observer_kind} if profile == "observer" else {}),
        })

    by_id = {task["id"]: task for task in tasks}
    for task in tasks:
        for dep in task["depends_on"]:
            if dep not in by_id:
                raise SplitError(prompts.SPLIT_MISSING_DEPENDENCY.format(task_id=task["id"], dependency=dep))
            if dep == task["id"]:
                raise SplitError(prompts.SPLIT_SELF_DEPENDENCY.format(task_id=task["id"]))

    # Topological validation is iterative so a large/deep plan cannot hit Python's recursion limit.
    dependents: Dict[str, List[str]] = {task_id: [] for task_id in by_id}
    indegree = {task_id: len(task["depends_on"]) for task_id, task in by_id.items()}
    for task_id, task in by_id.items():
        for dep in task["depends_on"]:
            dependents[dep].append(task_id)
    ready = deque(task_id for task_id, degree in indegree.items() if degree == 0)
    topological: List[str] = []
    while ready:
        current = ready.popleft()
        topological.append(current)
        for child in dependents[current]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    if len(topological) != len(by_id):
        raise SplitError(prompts.SPLIT_DEPENDENCY_CYCLE)
    plan = {
        "version": PROTOCOL_VERSION,
        "max_attempts": max_attempts,
        "tasks": tasks,
    }
    if max_concurrency is not None:
        plan["max_concurrency"] = max_concurrency
    if workspace_mode != "shared":
        plan["workspace_mode"] = workspace_mode
    try:
        serialized_size = len(mail.dump_yaml(plan).encode("utf-8"))
    except (TypeError, ValueError, yaml.YAMLError) as exc:
        raise SplitError(prompts.SPLIT_PLAN_INVALID.format(error=exc)) from None
    if serialized_size > MAX_PLAN_BYTES:
        raise SplitError(prompts.SPLIT_PLAN_TOO_LARGE.format(
            actual=serialized_size, maximum=MAX_PLAN_BYTES
        ))
    return plan


def validate_required_swarm_plan(raw: Any) -> Dict[str, Any]:
    """Validate a root swarm without imposing fixed worker counts or roles.

    The durable task graph describes useful work. The runtime scheduler alone
    determines how many native workers to dispatch from ready, non-conflicting
    tasks and verified host capacity.
    """
    plan = validate_plan(raw)
    if plan.get("workspace_mode") != "worktree":
        raise SplitError(errors.ERROR_MESSAGES["split.root_swarm_requires_worktree_isolation"])
    initially_ready = [task for task in plan.get("tasks", []) if not task.get("depends_on")]
    if not initially_ready:
        raise SplitError(errors.ERROR_MESSAGES["split.root_swarm_requires_initial_ready_task"])
    return plan


def plan_diagnostics(plan: Mapping[str, Any]) -> List[str]:
    """Deterministic preflight critic for common decomposition/ownership defects.

    These are actionable warnings, not semantic proof: an LLM coordinator still
    needs to judge whether task boundaries and interfaces make sense.
    """
    tasks = list(plan.get("tasks") or [])
    by_id = {str(task.get("id")): task for task in tasks if isinstance(task, Mapping)}
    ancestors: Dict[str, set[str]] = {task_id: set() for task_id in by_id}
    for task_id, task in by_id.items():
        pending = list(task.get("depends_on") or [])
        while pending:
            dependency = str(pending.pop())
            if dependency in ancestors[task_id]:
                continue
            ancestors[task_id].add(dependency)
            parent = by_id.get(dependency)
            if parent:
                pending.extend(parent.get("depends_on") or [])

    warnings: List[str] = []
    implementation_count = sum(1 for task in tasks if task.get("profile") == "implementation")
    has_verification = any(task.get("profile") == "verification" for task in tasks)
    if implementation_count >= 2 and not has_verification:
        warnings.append(prompts.SPLIT_WARNING_NO_VERIFICATION)
    if len(tasks) > SPLIT_PLAN_WARNING_TASK_COUNT:
        warnings.append(prompts.SPLIT_WARNING_TOO_FRAGMENTED.format(limit=SPLIT_PLAN_WARNING_TASK_COUNT))
    for task_id, task in by_id.items():
        profile = str(task.get("profile") or "general")
        writes = list(task.get("writes") or [])
        if profile == "implementation" and not writes:
            warnings.append(prompts.SPLIT_WARNING_NO_WRITES.format(task_id=task_id))
        if len(task.get("depends_on") or []) > SPLIT_PLAN_WARNING_DEPENDENCY_COUNT:
            warnings.append(prompts.SPLIT_WARNING_MANY_DEPENDENCIES.format(
                task_id=task_id, limit=SPLIT_PLAN_WARNING_DEPENDENCY_COUNT,
            ))
        for artifact in task.get("artifacts") or []:
            key = _path_key(str(artifact))
            if not any(key == _path_key(write) or key.startswith(_path_key(write).rstrip("/") + "/")
                       for write in writes):
                warnings.append(prompts.SPLIT_WARNING_ARTIFACT_OUTSIDE_WRITES.format(
                    task_id=task_id, artifact=artifact,
                ))

    # Index path ancestors/descendants once. A pairwise task scan multiplied
    # by every path was O(tasks^2 * paths^2), which made large valid plans slow.
    # The trie finds overlaps in path depth plus the number of actual conflicts.
    trie: Dict[str, Any] = {
        "children": {}, "exact_reads": set(), "exact_writes": set(),
        "subtree_reads": set(), "subtree_writes": set(),
    }
    conflict_pairs: set[tuple[str, str]] = set()

    def query_path(path: str, role: str, task_id: str) -> None:
        components = _path_key(path).strip("/").split("/")
        node = trie
        matching: set[str] = set()
        # A shorter registered path is an ancestor of this one.
        exact_keys = ("exact_reads", "exact_writes") if role == "write" else ("exact_writes",)
        for component in components:
            for key in exact_keys:
                matching.update(node[key])
            child = node["children"].get(component)
            if child is None:
                node = None
                break
            node = child
        if node is not None:
            subtree_keys = ("subtree_reads", "subtree_writes") if role == "write" else ("subtree_writes",)
            for key in subtree_keys:
                matching.update(node[key])
        for other_id in matching:
            if other_id != task_id:
                conflict_pairs.add(tuple(sorted((task_id, other_id))))

    def insert_path(path: str, role: str, task_id: str) -> None:
        components = _path_key(path).strip("/").split("/")
        node = trie
        exact_key = "exact_writes" if role == "write" else "exact_reads"
        subtree_key = "subtree_writes" if role == "write" else "subtree_reads"
        node[subtree_key].add(task_id)
        for component in components:
            node = node["children"].setdefault(component, {
                "children": {}, "exact_reads": set(), "exact_writes": set(),
                "subtree_reads": set(), "subtree_writes": set(),
            })
            node[subtree_key].add(task_id)
        node[exact_key].add(task_id)

    for task_id, task in by_id.items():
        reads = list(task.get("reads", task.get("files", [])) or [])
        writes = list(task.get("writes") or [])
        for resource in writes:
            query_path(str(resource), "write", task_id)
            insert_path(str(resource), "write", task_id)
        for resource in reads:
            query_path(str(resource), "read", task_id)
            insert_path(str(resource), "read", task_id)

    for left_id, right_id in sorted(conflict_pairs):
        if right_id in ancestors.get(left_id, set()) or left_id in ancestors.get(right_id, set()):
            continue
        warnings.append(prompts.SPLIT_WARNING_OVERLAPPING_PATHS.format(
            left_id=left_id, right_id=right_id,
        ))
        if len(warnings) >= SPLIT_PLAN_DIAGNOSTICS_LIMIT:
            break
    return warnings[:SPLIT_PLAN_DIAGNOSTICS_LIMIT]


def ready_tasks(plan: Mapping[str, Any], completed: Sequence[str]) -> List[Dict[str, Any]]:
    """Return tasks whose dependencies are complete, in plan order."""
    done = set(completed)
    return [task for task in plan["tasks"] if set(task["depends_on"]) <= done]


def _attempt_budget(plan: Mapping[str, Any]) -> int:
    """Return a safe retry budget, legacy or malformed queues retain one-shot behavior."""
    value = plan.get("max_attempts", 1)
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_ATTEMPTS:
        return 1
    return value


def _attempt_count(item: Mapping[str, Any]) -> int:
    """Read an attempt counter without letting a damaged queue break recovery."""
    value = item.get("attempts", 0)
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _mark_failed(item: Dict[str, Any], result: str, max_attempts: int, now: float) -> str:
    """Retry a failed attempt while budget remains, otherwise make it terminal."""
    message = str(result or prompts.SPLIT_WORKER_NO_RESULT)[:MAX_TEXT]
    previous_report = item.get("report")
    if _attempt_count(item) < max_attempts:
        if isinstance(item.get("workspace_root"), str) and item.get("workspace_root"):
            item["last_workspace_root"] = item["workspace_root"]
        item.update(
            status="pending", worker="", started_at=None, finished_at=None,
            result="", last_error=message, workspace_root=None,
        )
        if isinstance(previous_report, dict):
            item["last_report"] = previous_report
        return "pending"
    item.update(status="failed", result=message, last_error=message, finished_at=now)
    return "failed"


def _report_covers_acceptance(task: Mapping[str, Any], report: Mapping[str, Any]) -> bool:
    """Require a passing, evidenced result for every exact criterion in the plan."""
    entries = report.get("acceptance") if isinstance(report.get("acceptance"), list) else []
    by_criterion = {entry.get("criterion"): entry for entry in entries if isinstance(entry, Mapping)}
    for criterion in task.get("acceptance", []):
        entry = by_criterion.get(criterion)
        if (not isinstance(entry, Mapping) or entry.get("status") != "pass"
                or not isinstance(entry.get("evidence"), list) or not entry.get("evidence")):
            return False
    return True


def _normalize_review_evidence(task: Mapping[str, Any], raw: Any) -> List[Dict[str, str]]:
    """Bind every independent reviewer check to one exact acceptance criterion."""
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or not 1 <= len(raw) <= MAX_CRITERIA:
        raise SplitError(errors.ERROR_MESSAGES["split.review_evidence_count"].format(maximum=MAX_CRITERIA))
    allowed = set(task.get("acceptance") or [])
    seen: set[str] = set()
    normalized: List[Dict[str, str]] = []
    for index, entry in enumerate(raw):
        if not isinstance(entry, Mapping) or set(entry) != {"criterion", "evidence"}:
            raise SplitError(errors.ERROR_MESSAGES["split.review_evidence_shape"].format(index=index))
        criterion = _text(entry.get("criterion"), f"review evidence[{index}].criterion", SPLIT_ACCEPTANCE_ITEM_CHARS)
        evidence = _text(entry.get("evidence"), f"review evidence[{index}].evidence", SPLIT_REPORT_ITEM_CHARS)
        if criterion not in allowed:
            raise SplitError(errors.ERROR_MESSAGES["split.review_evidence_unknown_criterion"])
        if criterion in seen:
            raise SplitError(errors.ERROR_MESSAGES["split.review_evidence_duplicate_criterion"])
        seen.add(criterion)
        normalized.append({"criterion": criterion, "evidence": evidence})
    return normalized


def _review_covers_acceptance(task: Mapping[str, Any], evidence: Any) -> bool:
    if not isinstance(evidence, list):
        return False
    criteria = list(task.get("acceptance") or [])
    return (
        len(evidence) == len(criteria)
        and {entry.get("criterion") for entry in evidence if isinstance(entry, Mapping)} == set(criteria)
    )


def _normalize_report(raw: Any, fallback: str = "") -> Dict[str, Any]:
    """Validate a worker handoff without treating its self-reported checks as proof."""
    if isinstance(raw, str):
        raw = {"summary": raw}
    if not isinstance(raw, Mapping):
        raise SplitError(errors.ERROR_MESSAGES["split.worker_result_shape"])
    allowed = {
        "summary", "files_changed", "observed_files", "scope_violations",
        "acceptance", "tests", "decisions", "unresolved", "artifacts", "git_branch", "git_commit",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise SplitError(errors.ERROR_MESSAGES["split.worker_result_unknown_fields"].format(
            fields=", ".join(sorted(str(x) for x in unknown)[:SPLIT_UNKNOWN_FIELDS_LIMIT]),
        ))
    summary = _text(raw.get("summary", fallback), "result.summary", SPLIT_REPORT_SUMMARY_CHARS)

    def strings(field: str, *, paths: bool = False, limit: int = MAX_CRITERIA) -> List[str]:
        values = raw.get(field, [])
        if not isinstance(values, list) or len(values) > limit:
            raise SplitError(errors.ERROR_MESSAGES["split.worker_result_list_invalid"].format(
                field=field, limit=limit,
            ))
        output = [
            _path(value) if paths else _text(value, f"result.{field} item", SPLIT_REPORT_ITEM_CHARS)
            for value in values
        ]
        keys = [_path_key(value) for value in output] if paths else output
        if len(set(keys)) != len(keys):
            raise SplitError(errors.ERROR_MESSAGES["split.worker_result_duplicates"].format(field=field))
        return output

    acceptance_raw = raw.get("acceptance", [])
    if not isinstance(acceptance_raw, list) or len(acceptance_raw) > MAX_CRITERIA:
        raise SplitError(errors.ERROR_MESSAGES["split.worker_acceptance_limit"].format(maximum=MAX_CRITERIA))
    acceptance = []
    for index, entry in enumerate(acceptance_raw):
        if not isinstance(entry, Mapping) or set(entry) - {"criterion", "status", "evidence"}:
            raise SplitError(errors.ERROR_MESSAGES["split.worker_acceptance_entry"].format(index=index))
        status = entry.get("status")
        if status not in ("pass", "fail", "not_run", "unknown"):
            raise SplitError(errors.ERROR_MESSAGES["split.worker_acceptance_status"].format(index=index))
        evidence = entry.get("evidence", [])
        if not isinstance(evidence, list) or len(evidence) > SPLIT_REPORT_EVIDENCE_PER_CRITERION:
            raise SplitError(errors.ERROR_MESSAGES["split.worker_acceptance_evidence"].format(index=index))
        criterion = _text(entry.get("criterion"), f"result.acceptance[{index}].criterion", SPLIT_ACCEPTANCE_ITEM_CHARS)
        if any(existing["criterion"] == criterion for existing in acceptance):
            raise SplitError(errors.ERROR_MESSAGES["split.worker_acceptance_duplicate"])
        acceptance.append({
            "criterion": criterion,
            "status": status,
            "evidence": [_text(value, "acceptance evidence", SPLIT_REPORT_ITEM_CHARS) for value in evidence],
        })

    tests_raw = raw.get("tests", [])
    if not isinstance(tests_raw, list) or len(tests_raw) > MAX_CRITERIA:
        raise SplitError(errors.ERROR_MESSAGES["split.worker_tests_limit"].format(maximum=MAX_CRITERIA))
    tests = []
    for index, entry in enumerate(tests_raw):
        if not isinstance(entry, Mapping) or set(entry) - {"command", "status", "exit_code", "summary"}:
            raise SplitError(errors.ERROR_MESSAGES["split.worker_test_entry"].format(index=index))
        test_status = entry.get("status", "unknown")
        exit_code = entry.get("exit_code")
        if test_status not in ("passed", "failed", "not_run", "unknown"):
            raise SplitError(errors.ERROR_MESSAGES["split.worker_test_status"].format(index=index))
        if exit_code is not None and (isinstance(exit_code, bool) or not isinstance(exit_code, int)):
            raise SplitError(errors.ERROR_MESSAGES["split.worker_test_exit_code"].format(index=index))
        tests.append({
            "command": _text(entry.get("command"), f"result.tests[{index}].command", SPLIT_REPORT_ITEM_CHARS),
            "status": test_status,
            "exit_code": exit_code,
            "summary": str(entry.get("summary") or "")[:SPLIT_REPORT_ITEM_CHARS],
        })

    git_branch = raw.get("git_branch", "")
    git_commit = raw.get("git_commit", "")
    if (not isinstance(git_branch, str) or len(git_branch) > SPLIT_REPORT_BRANCH_CHARS
            or any(ord(ch) < 32 for ch in git_branch)):
        raise SplitError(errors.ERROR_MESSAGES["split.worker_branch_invalid"])
    if not isinstance(git_commit, str) or (git_commit and not re.fullmatch(r"[0-9a-fA-F]{7,64}", git_commit)):
        raise SplitError(errors.ERROR_MESSAGES["split.worker_commit_invalid"])
    return {
        "summary": summary,
        "git_branch": git_branch,
        "git_commit": git_commit.lower(),
        "files_changed": strings("files_changed", paths=True, limit=SPLIT_MAX_REPORT_FILES),
        "observed_files": strings("observed_files", paths=True, limit=SPLIT_MAX_REPORT_FILES),
        "scope_violations": strings("scope_violations", paths=True, limit=SPLIT_MAX_REPORT_FILES),
        "acceptance": acceptance,
        "tests": tests,
        "decisions": strings("decisions", limit=MAX_CRITERIA),
        "unresolved": strings("unresolved", limit=MAX_CRITERIA),
        "artifacts": strings("artifacts", paths=True, limit=SPLIT_MAX_REPORT_FILES),
    }


def _validate_queue_state(
    state: Dict[str, Any], parent_sid: str,
    legacy_write_scopes: Optional[Mapping[str, bool]] = None,
) -> None:
    """Validate durable task state before it is allowed to grant or release work."""
    if not state:
        return
    allowed_state_fields = {"version", "parent", "status", "created_at", "updated_at", "plan", "tasks", "root_workspace", "parent_preflight_contract"}
    if set(state) - allowed_state_fields:
        raise SplitError(prompts.SPLIT_STATE_INVALID)
    if (
        state.get("parent") != parent_sid
        or state.get("status") not in ("active", "completed", "failed")
        or type(state.get("version")) is not int
        or state.get("version") not in SUPPORTED_PROTOCOL_VERSIONS
        or not _valid_timestamp(state.get("created_at"))
        or not _valid_timestamp(state.get("updated_at"))
        or state.get("updated_at") < state.get("created_at")
    ):
        raise SplitError(prompts.SPLIT_STATE_INVALID)

    plan_raw, tasks = state.get("plan"), state.get("tasks")
    if not isinstance(plan_raw, dict) or not isinstance(tasks, dict):
        raise SplitError(prompts.SPLIT_STATE_INCOMPLETE)
    # The previous runtime normalized every task to include ``writes: []``.
    # Therefore the durable queue alone cannot distinguish an old writable
    # task (no declaration) from an explicitly read-only task. Recover that
    # distinction from the parent's original JINX.yaml protocol.split. If the
    # manifest is unavailable, fail open for legacy compatibility: the root
    # still reviews every observed path, but we must not silently turn old
    # writable tasks into read-only tasks.
    if isinstance(legacy_write_scopes, Mapping):
        raw_tasks = plan_raw.get("tasks")
        if isinstance(raw_tasks, list):
            for raw_task in raw_tasks:
                if not isinstance(raw_task, dict) or "_write_scope_declared" in raw_task:
                    continue
                task_id = raw_task.get("id")
                if isinstance(task_id, str):
                    raw_task["_write_scope_declared"] = bool(legacy_write_scopes.get(task_id, False))
    try:
        plan = validate_plan(plan_raw, allow_legacy_duplicates=True, allow_internal_fields=True)
    except SplitError as exc:
        raise SplitError(prompts.SPLIT_STATE_INVALID + ": " + str(exc)) from None
    # Old v1 queues may omit optional task.context. Persist the normalized plan
    # so claim_next can always build a complete assignment before consuming an
    # attempt. Keep the legacy one-attempt policy: validate_plan's new default
    # must not silently increase the retry budget of an existing queue.
    if "max_attempts" not in plan_raw:
        plan.pop("max_attempts", None)
    state["plan"] = plan
    if "root_workspace" not in state:
        state["root_workspace"] = _workspace_root()
    root_workspace = state.get("root_workspace")
    if (not isinstance(root_workspace, str) or not root_workspace or len(root_workspace) > SPLIT_WORKSPACE_ROOT_CHARS
            or not os.path.isabs(root_workspace) or any(ord(ch) < 32 for ch in root_workspace)):
        raise SplitError(prompts.SPLIT_STATE_INVALID)

    plan_by_id = {task["id"]: task for task in plan["tasks"]}
    if set(tasks) != set(plan_by_id) or any(not isinstance(key, str) for key in tasks):
        raise SplitError(prompts.SPLIT_STATE_INVALID)

    max_attempts = _attempt_budget(plan_raw)
    running_workers: set[str] = set()
    statuses = {"pending", "running", "submitted", "completed", "failed", "blocked", "cancelled"}

    for task_id, task in plan_by_id.items():
        item = tasks.get(task_id)
        allowed_task_fields = {
            "status", "worker", "attempts", "started_at", "finished_at",
            "result", "last_error", "generation", "report", "last_report",
            "review", "last_review", "review_history", "duration_seconds", "workspace_root", "last_workspace_root",
            "recovery_count", "next_retry_at", "supervisor_fenced", "supervisor_reason", "supervisor_signals", "recovery_history",
        }
        if (
            not isinstance(item, dict)
            or set(item) - allowed_task_fields
            or item.get("status") not in statuses
        ):
            raise SplitError(prompts.SPLIT_STATE_INVALID)

        # Read legacy v1 queues created before assignment generations and
        # structured result reports existed. Defaults become durable next save.
        item.setdefault(
            "generation",
            1 if item.get("status") in ("running", "submitted", "completed", "failed") else 0,
        )
        item.setdefault("workspace_root", None)
        item.setdefault("last_workspace_root", None)
        item.setdefault("last_review", None)
        item.setdefault("review_history", [])
        item.setdefault("recovery_count", 0)
        item.setdefault("next_retry_at", 0.0)
        item.setdefault("supervisor_fenced", False)
        item.setdefault("supervisor_reason", "")
        item.setdefault("supervisor_signals", [])
        item.setdefault("recovery_history", [])
        if not isinstance(item["recovery_history"], list) or len(item["recovery_history"]) > 32:
            raise SplitError(prompts.SPLIT_STATE_INVALID)
        if (isinstance(item["recovery_count"], bool) or not isinstance(item["recovery_count"], int)
                or item["recovery_count"] < 0 or not _valid_timestamp(item["next_retry_at"])
                or type(item["supervisor_fenced"]) is not bool
                or not isinstance(item["supervisor_reason"], str) or len(item["supervisor_reason"]) > MAX_TEXT
                or not isinstance(item["supervisor_signals"], list) or len(item["supervisor_signals"]) > 16
                or any(not isinstance(code, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", code)
                       for code in item["supervisor_signals"])):
            raise SplitError(prompts.SPLIT_STATE_INVALID)
        if not isinstance(item["review_history"], list) or len(item["review_history"]) > MAX_ATTEMPTS:
            raise SplitError(prompts.SPLIT_STATE_INVALID)

        attempts = item.get("attempts", 0)
        if isinstance(attempts, bool) or not isinstance(attempts, int) or not 0 <= attempts <= max_attempts:
            raise SplitError(prompts.SPLIT_STATE_INVALID)
        worker = item.get("worker", "")
        if not isinstance(worker, str) or (worker and not mail._SID_RE.fullmatch(worker)):
            raise SplitError(prompts.SPLIT_STATE_INVALID)
        result = item.get("result", "")
        last_error = item.get("last_error", "")
        if not isinstance(result, str) or len(result) > MAX_TEXT:
            raise SplitError(prompts.SPLIT_STATE_INVALID)
        if not isinstance(last_error, str) or len(last_error) > MAX_TEXT:
            raise SplitError(prompts.SPLIT_STATE_INVALID)
        generation = item.get("generation")
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
            raise SplitError(prompts.SPLIT_STATE_INVALID)
        for report_field in ("report", "last_report"):
            report_value = item.get(report_field)
            if report_value is not None:
                try:
                    item[report_field] = _normalize_report(report_value)
                except SplitError as exc:
                    raise SplitError(prompts.SPLIT_STATE_INVALID + ": " + str(exc)) from None
        review = item.get("review")
        for review_value in (review, item.get("last_review"), *item.get("review_history", [])):
            if review_value is None:
                continue
            if isinstance(review_value, dict):
                review_value.setdefault("generation", max(1, generation))
            if (
                not isinstance(review_value, dict)
                or set(review_value) - {"decision", "reviewer", "reviewed_at", "reason", "evidence", "generation"}
                or review_value.get("decision") not in ("accept", "revise")
                or not isinstance(review_value.get("reviewer"), str)
                or not mail._SID_RE.fullmatch(review_value.get("reviewer", ""))
                or not _valid_timestamp(review_value.get("reviewed_at"))
                or not isinstance(review_value.get("reason"), str)
                or len(review_value.get("reason", "")) > MAX_TEXT
                or isinstance(review_value.get("generation"), bool)
                or not isinstance(review_value.get("generation"), int)
                or review_value.get("generation") < 1
            ):
                raise SplitError(prompts.SPLIT_STATE_INVALID)
            try:
                review_value["evidence"] = _normalize_review_evidence(task, review_value.get("evidence"))
            except SplitError as exc:
                raise SplitError(prompts.SPLIT_STATE_INVALID + ": " + str(exc)) from None
        review_generations = [entry.get("generation") for entry in item["review_history"]]
        if len(set(review_generations)) != len(review_generations):
            raise SplitError(prompts.SPLIT_STATE_INVALID)
        for workspace_field in ("workspace_root", "last_workspace_root"):
            workspace_value = item.get(workspace_field)
            if workspace_value is not None and (
                not isinstance(workspace_value, str) or not workspace_value
                or len(workspace_value) > SPLIT_WORKSPACE_ROOT_CHARS or not os.path.isabs(workspace_value)
                or any(ord(ch) < 32 for ch in workspace_value)
            ):
                raise SplitError(prompts.SPLIT_STATE_INVALID)
        duration = item.get("duration_seconds")
        if duration is not None and (
            isinstance(duration, bool) or not isinstance(duration, (int, float))
            or not math.isfinite(float(duration)) or duration < 0
        ):
            raise SplitError(prompts.SPLIT_STATE_INVALID)
        started_at, finished_at = item.get("started_at"), item.get("finished_at")
        if started_at is not None and not _valid_timestamp(started_at):
            raise SplitError(prompts.SPLIT_STATE_INVALID)
        if finished_at is not None and not _valid_timestamp(finished_at):
            raise SplitError(prompts.SPLIT_STATE_INVALID)
        if started_at is not None and finished_at is not None and finished_at < started_at:
            raise SplitError(prompts.SPLIT_STATE_INVALID)

        status = item["status"]
        if status == "running":
            if (
                (plan.get("workspace_mode") == "worktree" and not item.get("workspace_root"))
                or not worker or worker in running_workers or attempts < 1
                or generation < 1 or not _valid_timestamp(started_at) or finished_at is not None or result
            ):
                raise SplitError(prompts.SPLIT_INVALID_RUNNING_TASK.format(task_id=task_id))
            running_workers.add(worker)
        elif status == "pending":
            # A pending task may carry a prior failed attempt as retry context,
            # but it must still have budget left and a concrete reason for retry.
            if (
                worker or started_at is not None or finished_at is not None or result
                or (attempts >= max_attempts and item.get("recovery_count", 0) == 0)
                or (attempts == 0 and last_error and item.get("recovery_count", 0) == 0)
                or (attempts > 0 and not last_error)
            ):
                raise SplitError(prompts.SPLIT_STATE_INVALID)
        elif status == "submitted":
            if (
                (plan.get("workspace_mode") == "worktree" and not item.get("workspace_root"))
                or not worker or attempts < 1 or generation < 1
                or not _valid_timestamp(started_at) or not _valid_timestamp(finished_at)
                or not result or last_error or not isinstance(item.get("report"), dict)
                or review is not None
            ):
                raise SplitError(prompts.SPLIT_STATE_INVALID)
        elif status == "completed":
            if (plan.get("workspace_mode") == "worktree" and not item.get("workspace_root")) or not worker or attempts < 1 or not _valid_timestamp(started_at) or not _valid_timestamp(finished_at) or last_error:
                raise SplitError(prompts.SPLIT_STATE_INVALID)
            if review is not None:
                if (review.get("decision") != "accept"
                        or not _report_covers_acceptance(task, item.get("report") or {})
                        or not _review_covers_acceptance(task, review.get("evidence"))):
                    raise SplitError(prompts.SPLIT_STATE_INVALID)
        elif status == "failed":
            if (
                not worker or attempts != max_attempts
                or not _valid_timestamp(started_at) or not _valid_timestamp(finished_at)
                or not result or not last_error
            ):
                raise SplitError(prompts.SPLIT_STATE_INVALID)
        elif status == "blocked":
            if (
                worker or started_at is not None or not _valid_timestamp(finished_at) or result
            ):
                raise SplitError(prompts.SPLIT_STATE_INVALID)
        else:  # cancelled: an explicit coordinator decision, never an implicit worker failure.
            if (
                worker or not _valid_timestamp(finished_at) or not result or last_error
            ):
                raise SplitError(prompts.SPLIT_STATE_INVALID)

    # Running/completed/failed tasks require completed prerequisites. A pending
    # task must not remain runnable after a prerequisite has failed, refresh_status
    # propagates that condition to blocked before every published transition.
    for task_id, task in plan_by_id.items():
        item_status = tasks[task_id]["status"]
        dependency_states = [tasks[dep]["status"] for dep in task["depends_on"]]
        if item_status in ("running", "submitted", "completed", "failed") and any(
            status != "completed" for status in dependency_states
        ):
            raise SplitError(prompts.SPLIT_STATE_INVALID)
        if item_status == "pending" and any(
            status in ("failed", "blocked", "cancelled") for status in dependency_states
        ):
            raise SplitError(prompts.SPLIT_STATE_INVALID)
        if item_status == "blocked" and not any(
            status in ("failed", "blocked") for status in dependency_states
        ):
            raise SplitError(prompts.SPLIT_STATE_INVALID)
        # A cancelled prerequisite invalidates its entire dependent branch. A
        # partially cancelled branch must never leave runnable work behind.
        if "cancelled" in dependency_states and item_status != "cancelled":
            raise SplitError(prompts.SPLIT_STATE_INVALID)

    # Queue timestamps are the publication boundary for every task transition.
    # Reject future/out-of-order task records instead of granting work from a
    # state file assembled from stale or manually edited fragments.
    for item in tasks.values():
        for timestamp in (item.get("started_at"), item.get("finished_at")):
            if timestamp is not None and timestamp > state["updated_at"]:
                raise SplitError(prompts.SPLIT_STATE_INVALID)
        if item.get("started_at") is not None and item["started_at"] < state["created_at"]:
            raise SplitError(prompts.SPLIT_STATE_INVALID)

    terminal = all(item["status"] in _TERMINAL for item in tasks.values())
    expected_status = (
        "failed" if any(item["status"] in ("failed", "blocked") for item in tasks.values())
        else "completed"
    ) if terminal else "active"
    if state.get("status") != expected_status:
        raise SplitError(prompts.SPLIT_STATE_INVALID)


def _workspace_root() -> str:
    """Resolve the worker's current checkout, keeping shared IPC independent of its cwd."""
    raw = os.environ.get("JINX_PROJECT_ROOT")
    candidate = Path(raw).expanduser() if raw else AGENT_DIR.parent
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise SplitError(errors.ERROR_MESSAGES["split.worker_root_unavailable"].format(error=exc)) from None
    if not resolved.is_dir():
        raise SplitError(errors.ERROR_MESSAGES["split.worker_root_invalid"])
    return str(resolved)
