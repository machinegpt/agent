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

from . import mail


PROTOCOL_VERSION = 1
MAX_TASKS = 32
MAX_WORKERS = 8
MAX_CRITERIA = 20
MAX_TEXT = 8_000
_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
_TERMINAL = frozenset(("completed", "failed", "blocked"))


class SplitError(ValueError):
    """A malformed plan, stale claim, or unsafe task transition."""


class SplitBusy(SplitError):
    """The shared plan lease is held by another live session."""


def _text(value: Any, label: str, limit: int = MAX_TEXT) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SplitError(f"{label} must be a non-empty string")
    value = value.strip()
    if len(value) > limit:
        raise SplitError(f"{label} is longer than {limit} characters")
    return value


def _path(value: Any) -> str:
    try:
        path = mail.check_relpath(value)
    except (TypeError, ValueError) as exc:
        raise SplitError(f"invalid owned file path: {exc}") from None
    folded = path.casefold()
    if folded == ".git" or folded.startswith(".git/"):
        raise SplitError("a task cannot own .git files")
    if folded == ".agent/ipc" or folded.startswith(".agent/ipc/"):
        raise SplitError("a task cannot own JINX IPC files")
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
        raise SplitError("a task cannot own JINX framework or session-state files")
    return path


def validate_plan(raw: Any) -> Dict[str, Any]:
    """Validate and normalize a complete split plan before any task is created.

    Plan shape: {version: 1, max_workers: 1..8, tasks: [{id, description,
    acceptance: [str], depends_on: [id], files: [project-relative path],
    context?: str}]}.
    """
    if not isinstance(raw, Mapping):
        raise SplitError("split plan must be a mapping")
    version = raw.get("version", PROTOCOL_VERSION)
    if version != PROTOCOL_VERSION or isinstance(version, bool):
        raise SplitError(f"unsupported split plan version: {version!r}")
    max_workers = raw.get("max_workers", min(MAX_WORKERS, 4))
    if isinstance(max_workers, bool) or not isinstance(max_workers, int):
        raise SplitError("max_workers must be an integer")
    if not 1 <= max_workers <= MAX_WORKERS:
        raise SplitError(f"max_workers must be between 1 and {MAX_WORKERS}")
    tasks_raw = raw.get("tasks")
    if not isinstance(tasks_raw, list) or not 2 <= len(tasks_raw) <= MAX_TASKS:
        raise SplitError(f"tasks must contain between 2 and {MAX_TASKS} items")

    tasks: List[Dict[str, Any]] = []
    ids: set[str] = set()
    for index, item in enumerate(tasks_raw):
        if not isinstance(item, Mapping):
            raise SplitError(f"task {index + 1} must be a mapping")
        task_id = item.get("id")
        if not isinstance(task_id, str) or not _ID.fullmatch(task_id):
            raise SplitError(f"task {index + 1} has an invalid id")
        if task_id in ids:
            raise SplitError(f"duplicate task id: {task_id}")
        ids.add(task_id)

        acceptance = item.get("acceptance")
        if not isinstance(acceptance, list) or not 1 <= len(acceptance) <= MAX_CRITERIA:
            raise SplitError(f"{task_id}.acceptance must contain 1 to {MAX_CRITERIA} strings")
        criteria = [_text(x, f"{task_id}.acceptance item", 1_000) for x in acceptance]

        dependencies = item.get("depends_on", [])
        if (not isinstance(dependencies, list)
                or any(not isinstance(dep, str) or not _ID.fullmatch(dep) for dep in dependencies)
                or len(set(dependencies)) != len(dependencies)):
            raise SplitError(f"{task_id}.depends_on must be a list of unique task ids")

        owned = item.get("files", [])
        if not isinstance(owned, list):
            raise SplitError(f"{task_id}.files must be a list")
        normalized_files = [_path(value) for value in owned]
        if not normalized_files:
            raise SplitError(f"{task_id}.files must contain at least one project-relative path")
        if len(set(normalized_files)) != len(normalized_files):
            raise SplitError(f"{task_id}.files contains duplicate paths")

        context = item.get("context", "")
        if not isinstance(context, str) or len(context) > MAX_TEXT:
            raise SplitError(f"{task_id}.context must be text no longer than {MAX_TEXT} characters")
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
                raise SplitError(f"{task['id']} depends on missing task {dep}")
            if dep == task["id"]:
                raise SplitError(f"{task['id']} cannot depend on itself")

    # Compute transitive ancestry and reject cycles before checking ownership.
    ancestors: Dict[str, set[str]] = {}
    visiting: set[str] = set()

    def collect(task_id: str) -> set[str]:
        if task_id in ancestors:
            return ancestors[task_id]
        if task_id in visiting:
            raise SplitError("split plan contains a dependency cycle")
        visiting.add(task_id)
        found: set[str] = set()
        for dep in by_id[task_id]["depends_on"]:
            found.add(dep)
            found.update(collect(dep))
        visiting.remove(task_id)
        ancestors[task_id] = found
        return found

    for task_id in by_id:
        collect(task_id)

    ordered = list(by_id)
    for i, left_id in enumerate(ordered):
        left = by_id[left_id]
        for right_id in ordered[i + 1:]:
            right = by_id[right_id]
            overlap = set(left["files"]) & set(right["files"])
            if overlap and left_id not in ancestors[right_id] and right_id not in ancestors[left_id]:
                path = sorted(overlap)[0]
                raise SplitError(
                    f"parallel tasks {left_id} and {right_id} both own {path}; add a dependency"
                )

    return {"version": PROTOCOL_VERSION, "max_workers": max_workers, "tasks": tasks}


def ready_tasks(plan: Mapping[str, Any], completed: Sequence[str]) -> List[Dict[str, Any]]:
    """Return tasks whose dependencies are complete, in plan order."""
    done = set(completed)
    return [task for task in plan["tasks"] if set(task["depends_on"]) <= done]


def _queue_path(office: mail.Office, parent_sid: str) -> Path:
    return office.sessions_dir / parent_sid / "split.yaml"


def _lock_name(office: mail.Office, parent_sid: str) -> str:
    return office.path("sessions", parent_sid, "split-plan")


@contextmanager
def _locked(office: mail.Office, parent_sid: str, owner: mail.Session,
            timeout: float = 5.0) -> Iterator[Path]:
    lock_name = _lock_name(office, parent_sid)
    deadline = time.monotonic() + timeout
    while True:
        claim = owner.claim(lock_name)
        if claim.ok:
            break
        if time.monotonic() >= deadline:
            raise SplitBusy(f"split plan {parent_sid} is being updated by {claim.holder or 'another session'}")
        time.sleep(0.02)
    try:
        yield _queue_path(office, parent_sid)
    finally:
        owner.release(lock_name)


def _load(path: Path) -> Dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text("utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise SplitError(f"cannot read split state: {exc}") from None
    if not isinstance(data, dict) or data.get("version") != PROTOCOL_VERSION:
        raise SplitError("split state has an invalid shape or protocol version")
    return data


def _save(office: mail.Office, path: Path, state: Dict[str, Any]) -> None:
    mail.atomic_write(path, mail.dump_yaml(state), office.fsync)


def create_plan(office: mail.Office, parent: mail.Session, raw: Any) -> Dict[str, Any]:
    """Validate the entire plan, then atomically publish it; repeated identical setup is safe."""
    plan = validate_plan(raw)
    with _locked(office, parent.sid, parent) as path:
        existing = _load(path) if path.exists() else {}
        if existing:
            if existing.get("plan") == plan:
                return existing
            raise SplitError("this parent session already has a different split plan")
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
        raise SplitError("parent session id is required")
    return _load(_queue_path(office, parent_sid))


def _refresh_status(state: Dict[str, Any]) -> None:
    tasks = state["tasks"]
    changed = True
    by_id = {task["id"]: task for task in state["plan"]["tasks"]}
    while changed:
        changed = False
        for task_id, item in tasks.items():
            if item["status"] != "pending":
                continue
            if any(tasks[dep]["status"] in ("failed", "blocked")
                   for dep in by_id[task_id]["depends_on"]):
                item["status"] = "blocked"
                item["finished_at"] = time.time()
                changed = True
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
    }


def claim_next(office: mail.Office, parent_sid: str, worker: mail.Session) -> Optional[Dict[str, Any]]:
    """Atomically claim any ready task; an idle worker may take work from the shared queue."""
    with _locked(office, parent_sid, worker) as path:
        state = _load(path)
        tasks = state.get("tasks")
        plan = state.get("plan")
        if not isinstance(tasks, dict) or not isinstance(plan, dict):
            raise SplitError("split state is incomplete")
        if state.get("status") != "active":
            return None

        # Idempotent resume for a worker whose assignment was persisted before a restart.
        for task_id, item in tasks.items():
            if item.get("status") == "running" and item.get("worker") == worker.sid:
                assignment = _assignment(plan, task_id, item)
                worker.beat(split_team=parent_sid, split_task=task_id,
                            split_files=list(assignment["files"]), split_assignment=assignment)
                return assignment

        # Reclaim work only after its session lease has expired or the session closed.
        for item in tasks.values():
            if item.get("status") != "running":
                continue
            old_sid = item.get("worker")
            card = office.card(str(old_sid)) if old_sid else {}
            if not old_sid or card.get("state") == "done" or not office.alive(str(old_sid), card):
                item.update(status="pending", worker="", started_at=None)

        running = [item for item in tasks.values() if item.get("status") == "running"]
        if len(running) >= int(plan.get("max_workers", 1)):
            _refresh_status(state)
            _save(office, path, state)
            return None

        by_id = {task["id"]: task for task in plan["tasks"]}
        for task in plan["tasks"]:
            item = tasks[task["id"]]
            if item.get("status") != "pending":
                continue
            if any(tasks[dep].get("status") != "completed" for dep in task["depends_on"]):
                continue
            files = set(task["files"])
            if any(files & set(by_id[other_id]["files"])
                   for other_id, other in tasks.items() if other.get("status") == "running"):
                continue
            item.update(
                status="running", worker=worker.sid, attempts=int(item.get("attempts", 0)) + 1,
                started_at=time.time(),
            )
            _refresh_status(state)
            _save(office, path, state)
            try:
                assignment = _assignment(plan, task["id"], item)
                worker.beat(split_team=parent_sid, split_task=task["id"], split_files=list(task["files"]),
                            split_assignment=assignment)
            except (OSError, mail.MailError) as exc:
                item.update(status="pending", worker="", started_at=None)
                _refresh_status(state)
                _save(office, path, state)
                raise SplitError(f"could not record the worker assignment: {exc}") from None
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
            raise SplitError(f"unknown split task: {task_id}")
        item = tasks[task_id]
        if item.get("status") == ("failed" if failed else "completed") and item.get("worker") == worker.sid:
            return str(item["status"])
        if item.get("status") != "running" or item.get("worker") != worker.sid:
            raise SplitError(f"session {worker.sid} does not own running task {task_id}")
        item.update(
            status="failed" if failed else "completed",
            result=str(result or "")[:MAX_TEXT],
            finished_at=time.time(),
        )
        _refresh_status(state)
        _save(office, path, state)
        try:
            worker.beat(split_team=None, split_task=None, split_files=None, split_assignment=None)
        except (OSError, mail.MailError):
            pass
        return str(item["status"])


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
            raise SplitError(f"cannot open split parent: {exc}") from None
        owner = parent
        lock_name = _lock_name(office, parent_sid)
        claim = owner.claim(lock_name)
        if not claim.ok:
            raise SplitBusy(f"split plan {parent_sid} is being updated by {claim.holder or 'another session'}")
        stack.callback(owner.release, lock_name)

        path = _queue_path(office, parent_sid)
        state = _load(path)
        if state.get("status") != "active":
            return None
        plan, tasks = state.get("plan"), state.get("tasks")
        if not isinstance(plan, dict) or not isinstance(tasks, dict):
            raise SplitError("split state is incomplete")

        for item in tasks.values():
            if item.get("status") != "running":
                continue
            old_sid = str(item.get("worker") or "")
            card = office.card(old_sid) if old_sid else {}
            if not old_sid or card.get("state") == "done" or not office.alive(old_sid, card):
                item.update(status="pending", worker="", started_at=None)
        _refresh_status(state)
        _save(office, path, state)

        if state.get("status") != "active":
            return None
        completed = {task_id for task_id, item in tasks.items() if item.get("status") == "completed"}
        ready = [task for task in ready_tasks(plan, completed)
                 if tasks.get(task["id"], {}).get("status") == "pending"]
        running = [item for item in tasks.values() if item.get("status") == "running"]
        slots = max(0, int(plan.get("max_workers", 1)) - len(running))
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
            "instructions": (
                "Start the requested number of worker sessions with worker_command, or resume the listed "
                "sessions. Drive each child through its normal JINX llm_generate and tool_calls file-IPC "
                "requests until it exits. The split queue is authoritative: do not mark tasks completed, "
                "failed or blocked from host output; only worker completion requests update queue state. "
                "Return only after the current wave has finished."
            ),
        }


def task_status(state: Mapping[str, Any]) -> Dict[str, str]:
    """A compact status map suitable for a team digest."""
    tasks = state.get("tasks")
    if not isinstance(tasks, Mapping):
        return {}
    return {str(task_id): str(item.get("status", "unknown"))
            for task_id, item in tasks.items() if isinstance(item, Mapping)}
