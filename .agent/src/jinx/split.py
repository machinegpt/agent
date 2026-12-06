"""Validated, durable task plans for cooperative JINX sessions.

The editor remains responsible for driving model calls. This module owns the
shared DAG and atomic work claims; any live session in the team room may claim
the next ready task, so idle workers naturally take work as they become free.
"""
from __future__ import annotations

import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

import yaml

from .yamlutil import load_yaml_document

from . import mail, prompts
from .config import (
    SPLIT_DEFAULT_MAX_ATTEMPTS as DEFAULT_MAX_ATTEMPTS,
    SPLIT_MAX_ATTEMPTS as MAX_ATTEMPTS, SPLIT_MAX_CRITERIA as MAX_CRITERIA,
    SPLIT_MAX_TEXT_CHARS as MAX_TEXT, SPLIT_LOCK_TIMEOUT_S, SPLIT_LOCK_POLL_MAX_S,
)


PROTOCOL_VERSION = 1
_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
_TERMINAL = frozenset(("completed", "failed", "blocked"))


class SplitError(ValueError):
    """A malformed plan, stale claim, or unsafe task transition."""


class SplitBusy(SplitError):
    """The shared plan lease is held by another live session."""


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
    folded = path.casefold()
    if folded == ".git" or folded.startswith(".git/"):
        raise SplitError(prompts.SPLIT_CANNOT_OWN_GIT)
    if folded == ".agent/ipc" or folded.startswith(".agent/ipc/"):
        raise SplitError(prompts.SPLIT_CANNOT_OWN_IPC)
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


def validate_plan(raw: Any) -> Dict[str, Any]:
    """Validate and normalize a complete split plan before any task is created.

    Plan shape: {version: 1, max_attempts: 1..3,
    tasks: [{id, description, acceptance: [str], depends_on: [id],
    files: [project-relative path], context?: str}]}.
    """
    if not isinstance(raw, Mapping):
        raise SplitError(prompts.SPLIT_PLAN_MAPPING)
    version = raw.get("version", PROTOCOL_VERSION)
    if version != PROTOCOL_VERSION or isinstance(version, bool):
        raise SplitError(prompts.SPLIT_PLAN_VERSION.format(version=version))
    tasks_raw = raw.get("tasks")
    if not isinstance(tasks_raw, list) or len(tasks_raw) < 2:
        raise SplitError(prompts.SPLIT_TASK_COUNT)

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

        owned = item.get("files", [])
        if not isinstance(owned, list):
            raise SplitError(prompts.SPLIT_FILES_LIST.format(task_id=task_id))
        normalized_files = [_path(value) for value in owned]
        if not normalized_files:
            raise SplitError(prompts.SPLIT_FILES_REQUIRED.format(task_id=task_id))
        if len(set(normalized_files)) != len(normalized_files):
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
    ready = [task_id for task_id, degree in indegree.items() if degree == 0]
    topological: List[str] = []
    while ready:
        current = ready.pop()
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
    for task_id, task in by_id.items():
        for owned_path in task["files"]:
            owners_by_path.setdefault(owned_path, []).append(task_id)
    for owned_path, owners in owners_by_path.items():
        # In a valid ordering, owners of one path form a chain. Checking adjacent
        # owners in topological order is sufficient (reachability is transitive)
        # and avoids quadratic pair checks for long serial task plans.
        ordered = sorted(owners, key=topological_rank.__getitem__)
        for left_id, right_id in zip(ordered, ordered[1:]):
            if not depends_on(right_id, left_id):
                raise SplitError(prompts.SPLIT_OVERLAPPING_OWNERSHIP.format(
                    left_id=left_id, right_id=right_id, path=owned_path
                ))

    return {
        "version": PROTOCOL_VERSION,
        "max_attempts": max_attempts,
        "tasks": tasks,
    }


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
    ready = [task_id for task_id, degree in indegree.items() if degree == 0]
    topological: List[str] = []
    while ready:
        current = ready.pop()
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


def _mark_failed(item: Dict[str, Any], result: str, max_attempts: int) -> str:
    """Retry a failed attempt while budget remains; otherwise make it terminal."""
    message = str(result or prompts.SPLIT_WORKER_NO_RESULT)[:MAX_TEXT]
    now = time.time()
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
    changed = False
    for task_id, item in tasks.items():
        if not isinstance(item, dict) or item.get("status") != "running":
            continue
        old_sid = str(item.get("worker") or "")
        card = office.card(old_sid) if old_sid else {}
        if not old_sid or card.get("state") == "done" or not office.alive(old_sid, card):
            reason = prompts.SPLIT_WORKER_STOPPED.format(session=old_sid or prompts.SPLIT_UNKNOWN_SESSION)
            _mark_failed(item, reason, max_attempts)
            changed = True
    return changed


def _queue_path(office: mail.Office, parent_sid: str) -> Path:
    return office.sessions_dir / parent_sid / "split.yaml"


def _lock_name(office: mail.Office, parent_sid: str) -> str:
    return office.path("sessions", parent_sid, "split-plan")


@contextmanager
def _locked(office: mail.Office, parent_sid: str, owner: mail.Session,
            timeout: float = SPLIT_LOCK_TIMEOUT_S) -> Iterator[Path]:
    lock_name = _lock_name(office, parent_sid)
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
        delay = min(SPLIT_LOCK_POLL_MAX_S, 0.02 * (1 + attempt // 4))
        time.sleep(delay)
        attempt += 1
    try:
        yield _queue_path(office, parent_sid)
    finally:
        owner.release(lock_name)


def _load(path: Path) -> Dict[str, Any]:
    try:
        data = load_yaml_document(path.read_text("utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise SplitError(prompts.SPLIT_STATE_READ_FAILED.format(error=exc)) from None
    if not isinstance(data, dict) or data.get("version") != PROTOCOL_VERSION:
        raise SplitError(prompts.SPLIT_STATE_INVALID)
    return data


def _save(office: mail.Office, path: Path, state: Dict[str, Any]) -> None:
    mail.atomic_write(path, mail.dump_yaml(state), office.fsync)


def create_plan(office: mail.Office, parent: mail.Session, raw: Any) -> Dict[str, Any]:
    """Validate the entire plan, then atomically publish it; repeated identical setup is safe."""
    plan = validate_plan(raw)
    with _locked(office, parent.sid, parent) as path:
        existing = _load(path) if path.exists() else {}
        if existing:
            previous = existing.get("plan")
            if previous == plan:
                return existing
            # Protocol v1 queues written before max_attempts was introduced
            # remain resumable and keep their original one-shot failure policy.
            if isinstance(previous, dict) and "max_attempts" not in previous:
                comparable = dict(plan)
                comparable.pop("max_attempts", None)
                if previous == comparable:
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
    """Read the durable plan and execution state for a parent session."""
    if not isinstance(parent_sid, str) or not parent_sid:
        raise SplitError(prompts.SPLIT_PARENT_ID_REQUIRED)
    return _load(_queue_path(office, parent_sid))


def _refresh_status(state: Dict[str, Any]) -> None:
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
    failed_at = time.time()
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
        state["status"] = "completed" if all(
            item["status"] == "completed" for item in tasks.values()
        ) else "failed"
    else:
        state["status"] = "active"
    state["updated_at"] = time.time()


def _assignment(plan: Mapping[str, Any], task_id: str, item: Mapping[str, Any]) -> Dict[str, Any]:
    task = next(task for task in plan["tasks"] if task["id"] == task_id)
    return {
        "id": task_id,
        "description": task["description"],
        "context": task["context"],
        "acceptance": list(task["acceptance"]),
        "depends_on": list(task["depends_on"]),
        "files": list(task["files"]),
        "attempt": int(item.get("attempts", 0)),
        "retry_context": str(item.get("last_error") or "")[:MAX_TEXT],
    }


def claim_next(office: mail.Office, parent_sid: str, worker: mail.Session) -> Optional[Dict[str, Any]]:
    """Atomically claim any ready task; an idle worker may take work from the shared queue."""
    with _locked(office, parent_sid, worker) as path:
        state = _load(path)
        tasks = state.get("tasks")
        plan = state.get("plan")
        if not isinstance(tasks, dict) or not isinstance(plan, dict):
            raise SplitError(prompts.SPLIT_STATE_INCOMPLETE)
        if state.get("status") != "active":
            return None

        # Idempotent resume for a worker whose assignment was persisted before a restart.
        for task_id, item in tasks.items():
            if item.get("status") == "running" and item.get("worker") == worker.sid:
                assignment = _assignment(plan, task_id, item)
                worker.beat(task=assignment["description"], doing=assignment["description"],
                            split_team=parent_sid, split_task=task_id,
                            split_files=list(assignment["files"]), split_assignment=assignment)
                return assignment

        # Reclaim work only after its session lease has expired or the session closed.
        _recover_lost_workers(office, state)
        running = [item for item in tasks.values() if item.get("status") == "running"]
        # Do not honor legacy max_workers from a persisted queue: old values
        # such as 1 or 32 are not a swarm limit in the current runtime.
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
            files = set(task["files"])
            if any(files & set(by_id[other_id]["files"])
                   for other_id, other in tasks.items() if other.get("status") == "running"):
                continue
            previous_attempts = _attempt_count(item)
            item.update(
                status="running", worker=worker.sid, attempts=previous_attempts + 1,
                started_at=time.time(),
            )
            _refresh_status(state)
            _save(office, path, state)
            try:
                assignment = _assignment(plan, task["id"], item)
                worker.beat(task=assignment["description"], doing=assignment["description"],
                            split_team=parent_sid, split_task=task["id"], split_files=list(task["files"]),
                            split_assignment=assignment)
            except (OSError, mail.MailError) as exc:
                item.update(status="pending", worker="", attempts=previous_attempts, started_at=None)
                _refresh_status(state)
                _save(office, path, state)
                raise SplitError(prompts.SPLIT_ASSIGNMENT_SAVE_FAILED.format(error=exc)) from None
            return _assignment(plan, task["id"], item)

        _refresh_status(state)
        _save(office, path, state)
        return None


def complete_task(office: mail.Office, parent_sid: str, worker: mail.Session, task_id: str,
                  result: str = "", *, failed: bool = False) -> str:
    """Record a task result once; a stale or different worker cannot complete another worker's task."""
    with _locked(office, parent_sid, worker) as path:
        state = _load(path)
        tasks = state.get("tasks")
        if not isinstance(tasks, dict) or task_id not in tasks:
            raise SplitError(prompts.SPLIT_UNKNOWN_TASK.format(task_id=task_id))
        item = tasks[task_id]
        if item.get("status") in ("failed", "completed") and item.get("worker") == worker.sid:
            return str(item["status"])
        if item.get("status") != "running" or item.get("worker") != worker.sid:
            raise SplitError(prompts.SPLIT_NOT_TASK_OWNER.format(session_id=worker.sid, task_id=task_id))
        if failed:
            plan = state.get("plan") if isinstance(state.get("plan"), dict) else {}
            max_attempts = _attempt_budget(plan)
            outcome = _mark_failed(item, str(result or ""), max_attempts)
        else:
            item.update(
                status="completed", result=str(result or "")[:MAX_TEXT],
                last_error="", finished_at=time.time(),
            )
            outcome = "completed"
        _refresh_status(state)
        _save(office, path, state)
        try:
            worker.beat(split_team=None, split_task=None, split_files=None, split_assignment=None)
        except (OSError, mail.MailError):
            pass
        return outcome


def handoff_request(office: mail.Office, parent_sid: str, worker_command: str,
                    *, force: bool = False) -> Optional[Dict[str, Any]]:
    """Build a host request from durable queue state; queue state remains authoritative."""
    import contextlib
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

        path = _queue_path(office, parent_sid)
        state = _load(path)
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
        # One worker may own each task; no configured worker ceiling applies.
        slots = max(0, len(plan.get("tasks") or []) - len(running))
        workers = min(slots, len(ready))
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
    """A compact status map suitable for a team digest."""
    tasks = state.get("tasks")
    if not isinstance(tasks, Mapping):
        return {}
    return {str(task_id): str(item.get("status", "unknown"))
            for task_id, item in tasks.items() if isinstance(item, Mapping)}
