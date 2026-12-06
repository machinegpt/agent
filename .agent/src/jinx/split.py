"""Validated, durable task plans for cooperative JINX sessions.

The editor remains responsible for driving model calls. This module owns the
shared DAG and atomic work claims; any live session in the team room may claim
the next ready task, so idle workers naturally take work as they become free.
"""
from __future__ import annotations

import math
import re
import time
import unicodedata
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import yaml

from .yamlutil import load_yaml_document

from . import mail, prompts
from .config import (
    SPLIT_DEFAULT_MAX_ATTEMPTS as DEFAULT_MAX_ATTEMPTS,
    SPLIT_MAX_ATTEMPTS as MAX_ATTEMPTS,
    SPLIT_MAX_TASKS as MAX_TASKS,
    SPLIT_MAX_FILES_PER_TASK as MAX_FILES_PER_TASK,
    SPLIT_MAX_PLAN_BYTES as MAX_PLAN_BYTES,
    SPLIT_MAX_QUEUE_BYTES as MAX_QUEUE_BYTES,
    SPLIT_MAX_CRITERIA as MAX_CRITERIA,
    SPLIT_MAX_TEXT_CHARS as MAX_TEXT,
    TEAM_SWARM_MEMBER_LIMIT,
    SPLIT_LOCK_TIMEOUT_S, SPLIT_LOCK_POLL_MAX_S,
)


PROTOCOL_VERSION = 1
_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
_TERMINAL = frozenset(("completed", "failed", "blocked", "cancelled"))


class SplitError(ValueError):
    """A malformed plan, stale claim, or unsafe task transition."""


class SplitBusy(SplitError):
    """The shared plan lease is held by another live session."""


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
    if folded == ".agent/ipc" or folded.startswith(".agent/ipc/"):
        raise SplitError(prompts.SPLIT_CANNOT_OWN_IPC)
    # The canonical config is independently validated and protected by its
    # own per-file lease, so a swarm may assign it as one exclusive work lane.
    if folded == ".agent/src/jinx/config.yaml":
        # Preserve one canonical spelling even on case-sensitive filesystems.
        # Otherwise a plan could reserve an uppercase alias while file_write
        # targets a different path (or the same file on Windows).
        return ".agent/src/jinx/config.yaml"
    protected = (
        ".agent/src/jinx",
        ".agent/jinx.py",
        ".agent/lessons.yaml",
        ".agent/jinx.yaml",
        ".agent/notices",
        ".agent/.selfpatch",
        ".claude/skills/jinx",
    )
    if any(folded == prefix or folded.startswith(prefix + "/") for prefix in protected):
        raise SplitError(prompts.SPLIT_CANNOT_OWN_FRAMEWORK)
    return path


def _path_key(path: str) -> str:
    """Portable comparison key; actual spelling is retained for editor writes."""
    return unicodedata.normalize("NFC", path).casefold()


def _paths_overlap(left: str, right: str) -> bool:
    """Treat exact, case-folded and parent/child paths as one write lane."""
    a, b = _path_key(left), _path_key(right)
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def _path_sets_overlap(left: Sequence[str], right: Sequence[str]) -> bool:
    return any(_paths_overlap(a, b) for a in left for b in right)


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


def validate_plan(raw: Any) -> Dict[str, Any]:
    """Validate and normalize a complete split plan before any task is created.

    Plan shape: {version: 1, max_attempts: 1..3,
    tasks: [{id, description, acceptance: [str], depends_on: [id],
    files: [project-relative path], context?: str}]}.
    """
    if not isinstance(raw, Mapping):
        raise SplitError(prompts.SPLIT_PLAN_MAPPING)
    unknown_plan_fields = set(raw) - {"version", "max_attempts", "tasks", "max_workers"}
    if unknown_plan_fields:
        raise SplitError(prompts.SPLIT_UNKNOWN_FIELDS.format(
            scope="plan", fields=", ".join(sorted(str(key) for key in unknown_plan_fields)[:8])
        ))
    version = raw.get("version", PROTOCOL_VERSION)
    if type(version) is not int or version != PROTOCOL_VERSION:
        raise SplitError(prompts.SPLIT_PLAN_VERSION.format(version=version))
    tasks_raw = raw.get("tasks")
    if not isinstance(tasks_raw, list) or len(tasks_raw) < 2:
        raise SplitError(prompts.SPLIT_TASK_COUNT)
    if len(tasks_raw) > MAX_TASKS:
        raise SplitError(prompts.SPLIT_TASK_LIMIT.format(maximum=MAX_TASKS))

    # Legacy max_workers fields are deliberately ignored. A fixed per-plan
    # throttle would reintroduce a ceiling on otherwise independent work.
    # Concurrency follows the ready tasks and their exclusive file ownership.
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
        unknown_task_fields = set(item) - {"id", "description", "acceptance", "depends_on", "files", "context"}
        if unknown_task_fields:
            raise SplitError(prompts.SPLIT_UNKNOWN_FIELDS.format(
                scope="task %d" % (index + 1),
                fields=", ".join(sorted(str(key) for key in unknown_task_fields)[:8]),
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
        criteria = [_text(x, f"{task_id}.acceptance item", 1_000) for x in acceptance]

        dependencies = item.get("depends_on", [])
        if (not isinstance(dependencies, list)
                or any(not isinstance(dep, str) or not _ID.fullmatch(dep) for dep in dependencies)
                or len(set(dependencies)) != len(dependencies)):
            raise SplitError(prompts.SPLIT_DEPENDENCY_LIST.format(task_id=task_id))

        # New prompt contracts require an explicit files list. Legacy plans
        # that omit it normalize to an empty (read-only) scope, never write access.
        owned = item.get("files", [])
        if not isinstance(owned, list):
            raise SplitError(prompts.SPLIT_FILES_LIST.format(task_id=task_id))
        if len(owned) > MAX_FILES_PER_TASK:
            raise SplitError(prompts.SPLIT_FILE_LIMIT.format(
                task_id=task_id, maximum=MAX_FILES_PER_TASK
            ))
        normalized_files = [_path(value) for value in owned]
        keys = [_path_key(path) for path in normalized_files]
        if len(set(keys)) != len(keys):
            raise SplitError(prompts.SPLIT_DUPLICATE_FILES.format(task_id=task_id))

        context = item.get("context", "")
        if not isinstance(context, str) or len(context) > MAX_TEXT:
            raise SplitError(prompts.SPLIT_CONTEXT_LENGTH.format(task_id=task_id, maximum=MAX_TEXT))
        tasks.append({
            "id": task_id,
            "description": _text(item.get("description"), f"{task_id}.description"),
            "acceptance": criteria,
            "depends_on": list(dependencies),
            "files": normalized_files,
            "context": context.strip(),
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
    topological_rank = {task_id: index for index, task_id in enumerate(topological)}

    def depends_on(task_id: str, ancestor_id: str) -> bool:
        """Iterative reachability; called only for tasks sharing an owned path."""
        pending = list(by_id[task_id]["depends_on"])
        seen: set[str] = set()
        while pending:
            current = pending.pop()
            if current == ancestor_id:
                return True
            if current not in seen:
                seen.add(current)
                pending.extend(by_id[current]["depends_on"])
        return False

    owners_by_path: Dict[str, List[str]] = {}
    display_path: Dict[str, str] = {}
    for task_id, task in by_id.items():
        for owned_path in task["files"]:
            key = _path_key(owned_path)
            owners_by_path.setdefault(key, []).append(task_id)
            display_path.setdefault(key, owned_path)

    def require_order(left_id: str, right_id: str, owned_path: str) -> None:
        if left_id == right_id:
            return
        if depends_on(left_id, right_id) or depends_on(right_id, left_id):
            return
        raise SplitError(prompts.SPLIT_OVERLAPPING_OWNERSHIP.format(
            left_id=left_id, right_id=right_id, path=owned_path
        ))

    # Owners of the same path must form a dependency chain. Adjacent owners
    # in topological order are enough because dependency reachability is
    # transitive.
    for key, owners in owners_by_path.items():
        ordered = sorted(owners, key=topological_rank.__getitem__)
        for left_id, right_id in zip(ordered, ordered[1:]):
            if not depends_on(right_id, left_id):
                raise SplitError(prompts.SPLIT_OVERLAPPING_OWNERSHIP.format(
                    left_id=left_id, right_id=right_id, path=display_path[key]
                ))

    # Directory-like scopes overlap every descendant. This matters even when
    # the planner names a not-yet-created file path: a later worker may create
    # the descendant while the broad-scope worker edits its parent or layout.
    # Only actual path ancestors (slash-delimited) are considered; README and
    # README.old remain independent.
    for key, descendants in owners_by_path.items():
        segments = key.split("/")
        for index in range(1, len(segments)):
            ancestor = "/".join(segments[:index])
            ancestors = owners_by_path.get(ancestor)
            if not ancestors:
                continue
            for ancestor_id in ancestors:
                for descendant_id in descendants:
                    require_order(ancestor_id, descendant_id, display_path[ancestor])

    plan = {
        "version": PROTOCOL_VERSION,
        "max_attempts": max_attempts,
        "tasks": tasks,
    }
    try:
        serialized_size = len(mail.dump_yaml(plan).encode("utf-8"))
    except (TypeError, ValueError, yaml.YAMLError) as exc:
        raise SplitError(prompts.SPLIT_PLAN_INVALID.format(error=exc)) from None
    if serialized_size > MAX_PLAN_BYTES:
        raise SplitError(prompts.SPLIT_PLAN_TOO_LARGE.format(
            actual=serialized_size, maximum=MAX_PLAN_BYTES
        ))
    return plan


def ready_tasks(plan: Mapping[str, Any], completed: Sequence[str]) -> List[Dict[str, Any]]:
    """Return tasks whose dependencies are complete, in plan order."""
    done = set(completed)
    return [task for task in plan["tasks"] if set(task["depends_on"]) <= done]


def _critical_first(plan: Mapping[str, Any], candidates: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Prioritize ready tasks on the longest remaining dependency chain.

    Starting a task that unlocks a long chain earlier reduces idle time in later
    waves. Ties retain the author's original plan order for deterministic runs.
    """
    tasks = list(plan.get("tasks") or [])
    dependents: Dict[str, List[str]] = {str(task["id"]): [] for task in tasks}
    for task in tasks:
        for dependency in task.get("depends_on") or []:
            if dependency in dependents:
                dependents[dependency].append(str(task["id"]))

    # Compute a topological order iteratively. A model may produce a long chain;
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
    remaining: Dict[str, int] = {task_id: 1 for task_id in dependents}
    if len(topological) == len(tasks):
        for task_id in reversed(topological):
            remaining[task_id] = 1 + max((remaining[child] for child in dependents[task_id]), default=0)

    positions = {str(task["id"]): index for index, task in enumerate(tasks)}
    return sorted(
        candidates,
        key=lambda task: (-remaining.get(str(task["id"]), 1), positions.get(str(task["id"]), len(positions))),
    )


def _attempt_budget(plan: Mapping[str, Any]) -> int:
    """Return a safe retry budget; legacy or malformed queues retain one-shot behavior."""
    value = plan.get("max_attempts", 1)
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_ATTEMPTS:
        return 1
    return value


def _attempt_count(item: Mapping[str, Any]) -> int:
    """Read an attempt counter without letting a damaged queue break recovery."""
    value = item.get("attempts", 0)
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _mark_failed(item: Dict[str, Any], result: str, max_attempts: int, now: float) -> str:
    """Retry a failed attempt while budget remains; otherwise make it terminal."""
    message = str(result or prompts.SPLIT_WORKER_NO_RESULT)[:MAX_TEXT]
    if _attempt_count(item) < max_attempts:
        item.update(
            status="pending", worker="", started_at=None, finished_at=None,
            result="", last_error=message,
        )
        return "pending"
    item.update(status="failed", result=message, last_error=message, finished_at=now)
    return "failed"


def _recover_lost_workers(office: mail.Office, state: Dict[str, Any]) -> bool:
    """Requeue abandoned workers, or fail tasks whose retry budget is exhausted."""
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
        # A running assignment is leased to the session identity. It is reclaimed
        # only when that session ends or its heartbeat lease expires; moving a
        # still-live session between rooms does not revoke file locks atomically.
        if not old_sid or card.get("state") == "done" or not office.alive(old_sid, card):
            reason = prompts.SPLIT_WORKER_STOPPED.format(session=old_sid or prompts.SPLIT_UNKNOWN_SESSION)
            _mark_failed(item, reason, max_attempts, now)
            changed = True
    return changed


def _validate_queue_state(state: Dict[str, Any], parent_sid: str) -> None:
    """Validate durable task state before it is allowed to grant or release work."""
    if not state:
        return
    allowed_state_fields = {"version", "parent", "status", "created_at", "updated_at", "plan", "tasks"}
    if set(state) - allowed_state_fields:
        raise SplitError(prompts.SPLIT_STATE_INVALID)
    if (
        state.get("parent") != parent_sid
        or state.get("status") not in ("active", "completed", "failed")
        or type(state.get("version")) is not int
        or state.get("version") != PROTOCOL_VERSION
        or not _valid_timestamp(state.get("created_at"))
        or not _valid_timestamp(state.get("updated_at"))
        or state.get("updated_at") < state.get("created_at")
    ):
        raise SplitError(prompts.SPLIT_STATE_INVALID)

    plan_raw, tasks = state.get("plan"), state.get("tasks")
    if not isinstance(plan_raw, dict) or not isinstance(tasks, dict):
        raise SplitError(prompts.SPLIT_STATE_INCOMPLETE)
    try:
        plan = validate_plan(plan_raw)
    except SplitError as exc:
        raise SplitError(prompts.SPLIT_STATE_INVALID + ": " + str(exc)) from None
    # Old v1 queues may omit optional task.context. Persist the normalized plan
    # so claim_next can always build a complete assignment before consuming an
    # attempt. Keep the legacy one-attempt policy: validate_plan's new default
    # must not silently increase the retry budget of an existing queue.
    if "max_attempts" not in plan_raw:
        plan.pop("max_attempts", None)
    state["plan"] = plan

    plan_by_id = {task["id"]: task for task in plan["tasks"]}
    if set(tasks) != set(plan_by_id) or any(not isinstance(key, str) for key in tasks):
        raise SplitError(prompts.SPLIT_STATE_INVALID)

    max_attempts = _attempt_budget(plan_raw)
    running_paths: List[Tuple[str, List[str]]] = []
    running_workers: set[str] = set()
    statuses = {"pending", "running", "completed", "failed", "blocked", "cancelled"}

    for task_id, task in plan_by_id.items():
        item = tasks.get(task_id)
        allowed_task_fields = {
            "status", "worker", "attempts", "started_at", "finished_at",
            "result", "last_error",
        }
        if (
            not isinstance(item, dict)
            or set(item) - allowed_task_fields
            or item.get("status") not in statuses
        ):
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
                not worker or worker in running_workers or attempts < 1
                or not _valid_timestamp(started_at) or finished_at is not None or result
            ):
                raise SplitError(prompts.SPLIT_INVALID_RUNNING_TASK.format(task_id=task_id))
            running_workers.add(worker)
            running_paths.append((task_id, task["files"]))
        elif status == "pending":
            # A pending task may carry a prior failed attempt as retry context,
            # but it must still have budget left and a concrete reason for retry.
            if (
                worker or started_at is not None or finished_at is not None or result
                or attempts >= max_attempts
                or (attempts == 0 and last_error)
                or (attempts > 0 and not last_error)
            ):
                raise SplitError(prompts.SPLIT_STATE_INVALID)
        elif status == "completed":
            if not worker or attempts < 1 or not _valid_timestamp(started_at) or not _valid_timestamp(finished_at) or last_error:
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
    # task must not remain runnable after a prerequisite has failed; refresh_status
    # propagates that condition to blocked before every published transition.
    for task_id, task in plan_by_id.items():
        item_status = tasks[task_id]["status"]
        dependency_states = [tasks[dep]["status"] for dep in task["depends_on"]]
        if item_status in ("running", "completed", "failed") and any(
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

    for index, (left_id, left_files) in enumerate(running_paths):
        for right_id, right_files in running_paths[index + 1:]:
            if _path_sets_overlap(left_files, right_files):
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


def _queue_path(office: mail.Office, parent_sid: str) -> Path:
    sid = _session_id(parent_sid)
    sessions_root = office.sessions_dir.resolve()
    session_dir = office.sessions_dir / sid
    # A session directory is created by Mail.Office; rejecting a symlink here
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
        # retry makes every process hammer the same file lease in lockstep; a
        # bounded backoff gives the current writer room to publish the next
        # queue generation and still lets waiters react quickly under low load.
        delay = min(SPLIT_LOCK_POLL_MAX_S, 0.02 * (2 ** min(attempt // 4, 5)))
        time.sleep(delay)
        attempt += 1
    try:
        yield _queue_path(office, parent_sid)
    finally:
        owner.release(lock_name)


def _load(path: Path, parent_sid: str) -> Dict[str, Any]:
    try:
        if path.is_symlink():
            raise SplitError(prompts.SPLIT_STATE_PATH_UNSAFE)
        with path.open("rb") as stream:
            payload = stream.read(MAX_QUEUE_BYTES + 1)
        if len(payload) > MAX_QUEUE_BYTES:
            raise SplitError(prompts.SPLIT_STATE_TOO_LARGE.format(
                actual=len(payload), maximum=MAX_QUEUE_BYTES
            ))
        data = load_yaml_document(payload.decode("utf-8"))
    except FileNotFoundError:
        return {}
    except SplitError:
        raise
    except (OSError, UnicodeError, yaml.YAMLError, ValueError, RecursionError) as exc:
        raise SplitError(prompts.SPLIT_STATE_READ_FAILED.format(error=exc)) from None
    if (
        not isinstance(data, dict)
        or type(data.get("version")) is not int
        or data.get("version") != PROTOCOL_VERSION
    ):
        raise SplitError(prompts.SPLIT_STATE_INVALID)
    _validate_queue_state(data, _session_id(parent_sid))
    return data


def _save(office: mail.Office, path: Path, state: Dict[str, Any]) -> None:
    parent_sid = _session_id(state.get("parent") if isinstance(state, dict) else None)
    canonical_path = _queue_path(office, parent_sid)
    if path != canonical_path or path.is_symlink():
        raise SplitError(prompts.SPLIT_STATE_PATH_UNSAFE)
    state["updated_at"] = _queue_time(state)
    _validate_queue_state(state, parent_sid)
    payload = mail.dump_yaml(state)
    size = len(payload.encode("utf-8"))
    if size > MAX_QUEUE_BYTES:
        raise SplitError(prompts.SPLIT_STATE_TOO_LARGE.format(
            actual=size, maximum=MAX_QUEUE_BYTES
        ))
    mail.atomic_write(path, payload, office.fsync)


def plans_equivalent(stored: Any, declared: Any) -> bool:
    """Compare a durable plan with a declaration, including legacy v1 queues.

    A v1 queue predating ``max_attempts`` is equivalent only when every other
    normalized field matches. Its missing field retains the historical
    one-attempt policy; it is never upgraded merely by being read or compared.
    """
    if not isinstance(stored, Mapping):
        return False
    try:
        expected = validate_plan(declared)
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


def create_plan(office: mail.Office, parent: mail.Session, raw: Any) -> Dict[str, Any]:
    """Validate the entire plan, then atomically publish it; repeated identical setup is safe."""
    plan = validate_plan(raw)
    with _locked(office, parent.sid, parent) as path:
        if path.is_symlink():
            raise SplitError(prompts.SPLIT_STATE_PATH_UNSAFE)
        existing = _load(path, parent.sid) if path.exists() else {}
        if existing:
            previous = existing.get("plan")
            if plans_equivalent(previous, raw):
                return existing
            raise SplitError(prompts.SPLIT_PARENT_PLAN_EXISTS)
        now = time.time()
        state = {
            "version": PROTOCOL_VERSION,
            "parent": parent.sid,
            "status": "active",
            "created_at": now,
            "updated_at": now,
            "plan": plan,
            "tasks": {
                task["id"]: {
                    "status": "pending", "worker": "", "attempts": 0,
                    "started_at": None, "finished_at": None, "result": "",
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


def _assignment(plan: Mapping[str, Any], task_id: str, item: Mapping[str, Any]) -> Dict[str, Any]:
    task = next(task for task in plan["tasks"] if task["id"] == task_id)
    return {
        "id": task_id,
        "description": task["description"],
        "context": task.get("context", ""),
        "acceptance": list(task["acceptance"]),
        "depends_on": list(task["depends_on"]),
        "files": list(task["files"]),
        "attempt": int(item.get("attempts", 0)),
        "retry_context": str(item.get("last_error") or "")[:MAX_TEXT],
    }


def _team_peers(office: mail.Office, parent_sid: str) -> List[Dict[str, Any]]:
    """Return a verified room roster; never treat an IPC error as free capacity."""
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


def claim_next(office: mail.Office, parent_sid: str, worker: mail.Session) -> Optional[Dict[str, Any]]:
    """Atomically claim any ready task; an idle worker may take work from the shared queue."""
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
                assignment = _assignment(plan, task_id, item)
                worker.beat(task=assignment["description"], doing=assignment["description"],
                            split_team=parent_sid, split_task=task_id,
                            split_files=list(assignment["files"]), split_assignment=assignment)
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
        member_limit = max(1, TEAM_SWARM_MEMBER_LIMIT)
        active_members = peer_ids | _running_worker_ids(state)
        if len(active_members) > member_limit - 1:
            _refresh_status(state)
            _save(office, path, state)
            return None
        # Room membership is the concurrency authority; plan metadata cannot
        # raise it. This count is only a defensive upper bound for malformed state.
        worker_capacity = len(plan.get("tasks") or [])
        if len(running) >= worker_capacity:
            _refresh_status(state)
            _save(office, path, state)
            return None

        by_id = {task["id"]: task for task in plan["tasks"]}
        pending_ready = [
            task for task in plan["tasks"]
            if tasks[task["id"]].get("status") == "pending"
            and all(tasks[dep].get("status") == "completed" for dep in task["depends_on"])
        ]
        for task in _critical_first(plan, pending_ready):
            item = tasks[task["id"]]
            if item.get("status") != "pending":
                continue
            if any(tasks[dep].get("status") != "completed" for dep in task["depends_on"]):
                continue
            files = task["files"]
            if any(_path_sets_overlap(files, by_id[other_id]["files"])
                   for other_id, other in tasks.items() if other.get("status") == "running"):
                continue
            previous_attempts = _attempt_count(item)
            transition_at = _queue_time(state)
            item.update(
                status="running", worker=worker.sid, attempts=previous_attempts + 1,
                started_at=transition_at,
            )
            # Build the complete worker payload before committing the running
            # transition. A malformed legacy item must not consume an attempt.
            assignment = _assignment(plan, task["id"], item)
            _refresh_status(state, now=transition_at)
            _save(office, path, state)
            try:
                worker.beat(task=assignment["description"], doing=assignment["description"],
                            split_team=parent_sid, split_task=task["id"], split_files=list(task["files"]),
                            split_assignment=assignment)
            except (OSError, mail.MailError) as exc:
                item.update(status="pending", worker="", attempts=previous_attempts, started_at=None)
                _refresh_status(state)
                _save(office, path, state)
                raise SplitError(prompts.SPLIT_ASSIGNMENT_SAVE_FAILED.format(error=exc)) from None
            return assignment

        _refresh_status(state)
        _save(office, path, state)
        return None


def complete_task(office: mail.Office, parent_sid: str, worker: mail.Session, task_id: str,
                  result: str = "", *, failed: bool = False) -> str:
    """Record a task result once; a stale or different worker cannot complete another worker's task."""
    if not isinstance(task_id, str) or not _ID.fullmatch(task_id):
        raise SplitError(prompts.SPLIT_UNKNOWN_TASK.format(task_id=str(task_id)[:80]))
    with _locked(office, parent_sid, worker) as path:
        state = _load(path, parent_sid)
        tasks = state.get("tasks")
        if not isinstance(tasks, dict) or task_id not in tasks:
            raise SplitError(prompts.SPLIT_UNKNOWN_TASK.format(task_id=task_id))
        item = tasks[task_id]
        if item.get("status") in ("failed", "completed") and item.get("worker") == worker.sid:
            return str(item["status"])
        if item.get("status") != "running" or item.get("worker") != worker.sid:
            raise SplitError(prompts.SPLIT_NOT_TASK_OWNER.format(session_id=worker.sid, task_id=task_id))
        transition_at = _queue_time(state)
        if failed:
            plan = state.get("plan") if isinstance(state.get("plan"), dict) else {}
            max_attempts = _attempt_budget(plan)
            outcome = _mark_failed(item, str(result or ""), max_attempts, transition_at)
        else:
            verified_result = _text(result, "task result", MAX_TEXT)
            item.update(
                status="completed", result=verified_result,
                last_error="", finished_at=transition_at,
            )
            outcome = "completed"
        _refresh_status(state, now=transition_at)
        _save(office, path, state)
        try:
            worker.beat(split_team=None, split_task=None, split_files=None, split_assignment=None)
        except (OSError, mail.MailError):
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

    Running work is never force-cancelled: its owner may still hold filesystem
    leases. The coordinator must let that worker stop and release its leases
    before retrying the cancellation. Completed work is immutable.
    """
    parent_sid = _session_id(parent_sid)
    if not isinstance(coordinator, mail.Session) or coordinator.sid != parent_sid:
        raise SplitError(prompts.SPLIT_CANCEL_COORDINATOR_REQUIRED)
    if not isinstance(task_id, str) or not _ID.fullmatch(task_id):
        raise SplitError(prompts.SPLIT_UNKNOWN_TASK.format(task_id=str(task_id)[:80]))
    reason = _text(reason, "cancellation reason", MAX_TEXT)

    with _locked(office, parent_sid, coordinator) as path:
        state = _load(path, parent_sid)
        tasks = state.get("tasks")
        plan = state.get("plan")
        if not isinstance(tasks, dict) or not isinstance(plan, dict) or task_id not in tasks:
            raise SplitError(prompts.SPLIT_UNKNOWN_TASK.format(task_id=task_id))

        # A worker may have exited after its last queue write. Reconcile its
        # durable lease under this queue lock before deciding that cancellation
        # is forbidden; a genuinely live worker remains running and protected.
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
                    *, force: bool = False) -> Optional[Dict[str, Any]]:
    """Build a host request from durable queue state; queue state remains authoritative."""
    import contextlib
    parent_sid = _session_id(parent_sid)
    # Use the same queue lock as claim_next so closed worker recovery and handoff counts
    # are published from one atomic view of the durable state.
    with contextlib.ExitStack() as stack:
        try:
            parent = office.session(parent_sid)
        except mail.MailError as exc:
            raise SplitError(prompts.SPLIT_PARENT_OPEN_FAILED.format(error=exc)) from None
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
        # Bound *concurrent* child sessions by the existing team capacity.
        # Pending tasks remain durable and are dispatched in later waves; no
        # work is discarded merely because the provider/editor has fewer slots.
        configured_limit = TEAM_SWARM_MEMBER_LIMIT
        live_teammates = _team_peers(office, parent_sid)
        # Count both current room members and live sessions that still own a
        # running assignment from this room. Moving a session does not release
        # its project file leases, so it must not free a concurrency slot.
        occupied_members = {peer["id"] for peer in live_teammates} | _running_worker_ids(state)
        available_members = max(0, configured_limit - 1 - len(occupied_members))
        workers = min(len(ready), available_members)
        if not force and not workers and not running:
            return None
        return {
            "type": "team",
            "parent": parent_sid,
            "workers": workers,
            "worker_command": worker_command,
            "resume_sessions": sorted({str(item["worker"]) for item in running if item.get("worker")}),
            "plan": plan,
            "status": task_status(state),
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
