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
# --------------------------------------------------------------------------- split_validation (inlined)
# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.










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
