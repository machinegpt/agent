# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Safe post-acceptance cleanup for root-owned JINX swarms.

Only a root coordinator may invoke this module. It removes the root's dedicated
JINX IPC session tree and direct split-worker session trees after every DAG task
has been accepted and every process has closed. It also removes only the
per-root temporary-artifact namespace. Project tests, deliverables, exports,
shared knowledge and host-owned editor transcripts are never removed here.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Set

from . import mail, scope, split
from .locking import process_lock
from .pathutil import is_link_or_reparse_point

logger = logging.getLogger("jinx.swarm_cleanup")


def ensure_task_scratch_root(root: Path, root_sid: str, task_id: str) -> Path:
    """Create a private disposable-artifact directory owned by one root/task.

    All throwaway tests, generated fixtures, benchmark output and temporary logs
    live below the project-local JINX namespace. The function refuses symlinks,
    reparse points and paths that escape the project root.
    """
    if (not isinstance(root, Path) or not mail._SID_RE.fullmatch(str(root_sid))
            or not isinstance(task_id, str) or not split._ID.fullmatch(task_id)):
        raise ValueError("invalid JINX scratch namespace identity")
    root_path = root.resolve(strict=True)
    if is_link_or_reparse_point(root_path) or not root_path.is_dir():
        raise ValueError("project root is not a real directory")

    target = root_path / ".agent" / "tmp" / "jinx-swarm" / root_sid / task_id
    current = root_path
    for part in (".agent", "tmp", "jinx-swarm", root_sid, task_id):
        current = current / part
        if is_link_or_reparse_point(current):
            raise ValueError(f"unsafe JINX scratch path component: {current}")
        try:
            current.mkdir(mode=0o700, exist_ok=True)
        except OSError:
            raise
        if is_link_or_reparse_point(current) or not current.is_dir():
            raise ValueError(f"JINX scratch path is not a real directory: {current}")
        try:
            current.resolve(strict=True).relative_to(root_path)
        except (OSError, RuntimeError, ValueError):
            raise ValueError("JINX scratch path escapes the project root") from None
    return target.resolve(strict=True)


def _queue_fully_accepted(state: Any, root_sid: str) -> bool:
    """Require a completed queue whose every planned task was accepted by this root."""
    if not isinstance(state, Mapping) or state.get("status") != "completed":
        return False
    plan = state.get("plan")
    tasks = state.get("tasks")
    plan_tasks = plan.get("tasks") if isinstance(plan, Mapping) else None
    if not isinstance(plan_tasks, list) or not plan_tasks or not isinstance(tasks, Mapping):
        return False
    seen: Set[str] = set()
    for task in plan_tasks:
        if not isinstance(task, Mapping):
            return False
        task_id = task.get("id")
        item = tasks.get(task_id) if isinstance(task_id, str) else None
        review = item.get("review") if isinstance(item, Mapping) else None
        if (not isinstance(task_id, str) or task_id in seen or not isinstance(item, Mapping)
                or item.get("status") != "completed" or not isinstance(item.get("worker"), str)
                or not item.get("worker") or not isinstance(review, Mapping)
                or review.get("decision") != "accept"
                or review.get("reviewer") != root_sid
                or review.get("generation") != item.get("generation")):
            return False
        seen.add(task_id)
    return len(seen) == len(tasks)


def _tree_has_no_links(path: Path) -> bool:
    """Reject any symlink/reparse point inside a tree before recursive removal."""
    if is_link_or_reparse_point(path) or not path.is_dir():
        return False
    try:
        for root, dirs, files in os.walk(path, topdown=True, followlinks=False):
            current = Path(root)
            if is_link_or_reparse_point(current):
                return False
            for name in dirs + files:
                if is_link_or_reparse_point(current / name):
                    return False
        return True
    except (OSError, RuntimeError, ValueError):
        return False


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve(strict=True).relative_to(parent.resolve(strict=True))
        return True
    except (OSError, RuntimeError, ValueError):
        return False


def _workspace_roots(root: Path, queue: Mapping[str, Any]) -> Set[Path]:
    """Collect only the root checkout and worktrees explicitly recorded in the accepted DAG."""
    workspaces: Set[Path] = {root.resolve(strict=True)}
    tasks = queue.get("tasks")
    if not isinstance(tasks, Mapping):
        return workspaces
    worktree_base = root / ".agent" / "worktrees"
    for item in tasks.values():
        if not isinstance(item, Mapping):
            continue
        candidate = item.get("workspace_root")
        if not isinstance(candidate, str) or not candidate.strip():
            continue
        path = Path(candidate).expanduser()
        if is_link_or_reparse_point(path) or not path.is_dir():
            continue
        if _is_within(path, worktree_base):
            workspaces.add(path.resolve(strict=True))
    return workspaces


def _remove_scratch_namespaces(root: Path, root_sid: str, queue: Mapping[str, Any]) -> int:
    """Delete only `.agent/tmp/jinx-swarm/<root_sid>` in known project workspaces."""
    removed = 0
    for workspace in _workspace_roots(root, queue):
        target = workspace / ".agent" / "tmp" / "jinx-swarm" / root_sid
        parent = target.parent
        if not target.exists():
            continue
        # The namespace and all of its ancestors must be real directories. The
        # final tree is walked before rmtree so a worker cannot redirect cleanup.
        try:
            if any(is_link_or_reparse_point(part) for part in (
                workspace / ".agent", workspace / ".agent" / "tmp",
                workspace / ".agent" / "tmp" / "jinx-swarm", target,
            )):
                logger.warning("Leaving unsafe swarm scratch namespace: %s", target)
                continue
            target.resolve(strict=True).relative_to(parent.resolve(strict=True))
            if not _tree_has_no_links(target):
                logger.warning("Leaving swarm scratch namespace containing links or unsafe entries: %s", target)
                continue
            shutil.rmtree(target)
            removed += 1
        except (OSError, RuntimeError, ValueError):
            logger.warning("Could not remove swarm scratch namespace: %s", target, exc_info=True)
    return removed


def _has_remaining_scratch_namespaces(root: Path, root_sid: str, queue: Mapping[str, Any]) -> bool:
    """Keep the IPC recovery pointer while any per-root scratch path remains."""
    for workspace in _workspace_roots(root, queue):
        target = workspace / ".agent" / "tmp" / "jinx-swarm" / root_sid
        if is_link_or_reparse_point(target) or target.exists():
            return True
    return False


def _registered_worktrees(root: Path) -> Set[Path]:
    """Return Git worktree paths registered by the root checkout."""
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "worktree", "list", "--porcelain"],
            capture_output=True, text=True, timeout=15, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    if result.returncode != 0:
        return set()
    paths: Set[Path] = set()
    for line in result.stdout.splitlines():
        if line.startswith("worktree "):
            candidate = Path(line[9:])
            try:
                paths.add(candidate.resolve(strict=True))
            except (OSError, RuntimeError, ValueError):
                continue
    return paths


def _has_remaining_recorded_worktrees(root: Path, queue: Mapping[str, Any]) -> bool:
    """Return true when a task worktree still exists after cleanup was attempted.

    The root IPC queue is the recovery pointer for an unintegrated, dirty, or
    unregistered worktree. Never delete that queue while one of its recorded
    worktrees remains on disk.
    """
    tasks = queue.get("tasks")
    if not isinstance(tasks, Mapping):
        return False
    base = root / ".agent" / "worktrees"
    for item in tasks.values():
        if not isinstance(item, Mapping):
            continue
        raw_path = item.get("workspace_root")
        if not isinstance(raw_path, str) or not raw_path.strip():
            continue
        path = Path(raw_path).expanduser()
        if is_link_or_reparse_point(path):
            return True
        if not path.exists():
            continue
        try:
            path.resolve(strict=True).relative_to(base.resolve(strict=True))
            return True
        except (OSError, RuntimeError, ValueError):
            continue
    return False


def _remove_integrated_worktrees(root: Path, queue: Mapping[str, Any]) -> int:
    """Remove only clean accepted worktrees whose actual and reported HEADs are integrated."""
    tasks = queue.get("tasks")
    plan = queue.get("plan")
    plan_tasks = plan.get("tasks") if isinstance(plan, Mapping) else None
    if not isinstance(tasks, Mapping) or not isinstance(plan_tasks, list):
        return 0
    try:
        root_path = root.resolve(strict=True)
        root_head_result = subprocess.run(
            ["git", "-C", str(root_path), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=15, check=False,
        )
        if root_head_result.returncode != 0:
            return 0
        root_head = root_head_result.stdout.strip()
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        return 0
    task_ids = {item.get("id") for item in plan_tasks if isinstance(item, Mapping)}
    registered = _registered_worktrees(root_path)
    base = root_path / ".agent" / "worktrees"
    removed = 0
    for task_id in task_ids:
        item = tasks.get(task_id) if isinstance(task_id, str) else None
        if not isinstance(item, Mapping) or item.get("status") != "completed":
            continue
        raw_path = item.get("workspace_root")
        report = item.get("report") if isinstance(item.get("report"), Mapping) else {}
        reported_commit = report.get("git_commit")
        if not isinstance(raw_path, str) or not raw_path:
            continue
        path = Path(raw_path).expanduser()
        if is_link_or_reparse_point(path) or not path.is_dir():
            continue
        try:
            resolved = path.resolve(strict=True)
            resolved.relative_to(base.resolve(strict=True))
        except (OSError, RuntimeError, ValueError):
            continue
        if resolved not in registered or not _tree_has_no_links(resolved):
            continue
        try:
            status = subprocess.run(
                ["git", "-C", str(resolved), "status", "--porcelain", "--untracked-files=all"],
                capture_output=True, text=True, timeout=15, check=False,
            )
            actual_head = subprocess.run(
                ["git", "-C", str(resolved), "rev-parse", "HEAD"],
                capture_output=True, text=True, timeout=15, check=False,
            )
            if status.returncode != 0 or status.stdout.strip() or actual_head.returncode != 0:
                continue
            # The report is model-produced data; it cannot stand in for the
            # actual commit currently checked out in the worktree. Both must
            # be ancestors of the root's captured HEAD before removal.
            candidates = [actual_head.stdout.strip()]
            if isinstance(reported_commit, str) and reported_commit.strip():
                candidates.append(reported_commit.strip())
            if not all(
                bool(commit) and subprocess.run(
                    ["git", "-C", str(root_path), "merge-base", "--is-ancestor", commit, root_head],
                    capture_output=True, text=True, timeout=15, check=False,
                ).returncode == 0
                for commit in candidates
            ):
                continue
            # No --force: Git itself refuses removal if an uncommitted change
            # appeared after the checks above.
            result = subprocess.run(
                ["git", "-C", str(root_path), "worktree", "remove", str(resolved)],
                capture_output=True, text=True, timeout=30, check=False,
            )
            if result.returncode == 0:
                removed += 1
        except (OSError, subprocess.SubprocessError):
            continue
    if removed:
        try:
            subprocess.run(
                ["git", "-C", str(root_path), "worktree", "prune"],
                capture_output=True, text=True, timeout=15, check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass
    return removed


def _has_live_children(office: mail.Office, sid: str, cards: Mapping[str, Mapping[str, Any]]) -> bool:
    for child_sid, card in cards.items():
        if card.get("parent") != sid:
            continue
        if card.get("state") != "done":
            return True
        # A done card is authoritative for a completed run, but a stale active
        # request/run-state file means another driver may still be finalizing it.
        directory = office._session_dir(child_sid)
        if directory is None or any((directory / name).exists() for name in (
            "jinx_request.yaml", "jinx_response.yaml", "jinx_run_state.yaml",
        )):
            return True
    return False


def _remove_session_dir(office: mail.Office, sid: str, *, expected_parent: Optional[str],
                        expected_task: Optional[str] = None) -> bool:
    """Remove one closed session under admission and stable sidecar locks, never following links."""
    directory = office._session_dir(sid)
    if directory is None:
        return False
    card = office.card(sid)
    if not card or card.get("state") != "done":
        return False
    if expected_parent is not None and (
        card.get("parent") != expected_parent or card.get("root") != expected_parent
        or card.get("via") != "flag" or str(card.get("room") or "") != expected_parent
    ):
        return False
    if expected_task is not None and (
        card.get("split_team") != expected_parent or card.get("split_task") != expected_task
    ):
        return False
    if any((directory / name).exists() for name in (
        "jinx_request.yaml", "jinx_response.yaml", "jinx_run_state.yaml",
    )):
        return False

    lock_paths = (
        mail.session_step_lock_path(office.sessions_dir, sid),
        office.sessions_dir / f".{sid}.mail-send.lock",
    )
    from contextlib import ExitStack
    try:
        # Session creation uses the same admission lock. Holding it through
        # sidecar removal prevents an explicit reuse of this sid from racing
        # with deletion of its stable lock files.
        with scope.admission(office):
            with ExitStack() as stack:
                # The step lock prevents a concurrent resume; the mail-send lock
                # prevents a sender already admitted to this session from publishing
                # into the directory while it is being removed.
                for lock_path in lock_paths:
                    if is_link_or_reparse_point(lock_path):
                        return False
                    if not stack.enter_context(process_lock(lock_path, timeout=0.0, create_parent=False)):
                        return False

                directory = office._session_dir(sid)
                card = office.card(sid)
                if directory is None or not card or card.get("state") != "done":
                    return False
                if expected_parent is not None and (
                    card.get("parent") != expected_parent or card.get("root") != expected_parent
                    or card.get("via") != "flag" or str(card.get("room") or "") != expected_parent
                ):
                    return False
                if expected_task is not None and (
                    card.get("split_team") != expected_parent or card.get("split_task") != expected_task
                ):
                    return False
                if any((directory / name).exists() for name in (
                    "jinx_request.yaml", "jinx_response.yaml", "jinx_run_state.yaml",
                )) or not _tree_has_no_links(directory):
                    return False
                try:
                    directory.resolve(strict=True).relative_to(office.sessions_dir.resolve(strict=True))
                except (OSError, RuntimeError, ValueError):
                    return False
                shutil.rmtree(directory)

            # Both stable locks are released, but admission remains held, so no
            # new session with this explicit id can appear before sidecar unlink.
            for lock_path in lock_paths:
                try:
                    if lock_path.exists() and not is_link_or_reparse_point(lock_path) and lock_path.is_file():
                        lock_path.unlink(missing_ok=True)
                except OSError:
                    logger.debug("Could not remove stale session lock file %s", lock_path, exc_info=True)
    except (OSError, RuntimeError, ValueError, scope.Refused):
        logger.warning("Could not remove completed JINX session %s", sid, exc_info=True)
        return False
    return True



def cleanup_accepted_task(office: mail.Office, root: Path, root_sid: str, task_id: str) -> Dict[str, Any]:
    """Remove one accepted worker's scratch data and JINX session after root review.

    The task is re-read from the durable root queue. A model message or stale
    in-memory decision cannot authorize cleanup. If the worker is still closing,
    its session and scratch files are preserved for the final root cleanup.
    """
    result: Dict[str, Any] = {
        "eligible": False,
        "scratch_removed": 0,
        "worker_session_removed": False,
        "native_sessions_deleted": 0,
        "native_sessions_retained": None,
        "native_cleanup_reason": (
            "JINX owns only its IPC session directories, not editor-native transcripts. "
            "The host must close/delete mapped child sessions through its verified native API; "
            "otherwise the transcript remains under the editor's retention policy."
        ),
    }
    if (not isinstance(office, mail.Office) or not isinstance(root, Path)
            or not mail._SID_RE.fullmatch(root_sid) or not split._ID.fullmatch(task_id)):
        return result
    root_card = office.card(root_sid)
    if (not root_card or root_card.get("state") == "done" or root_card.get("parent")
            or root_card.get("split_team") or root_card.get("split_task")
            or str(root_card.get("room") or root_sid) != root_sid):
        return result
    try:
        queue = split.read_plan(office, root_sid)
    except (OSError, ValueError, TypeError, mail.MailError, split.SplitError):
        return result
    if not isinstance(queue, Mapping) or queue.get("status") not in ("active", "completed"):
        return result
    tasks = queue.get("tasks") if isinstance(queue, Mapping) else None
    item = tasks.get(task_id) if isinstance(tasks, Mapping) else None
    review = item.get("review") if isinstance(item, Mapping) and isinstance(item.get("review"), Mapping) else {}
    worker_sid = item.get("worker") if isinstance(item, Mapping) else None
    if (not isinstance(item, Mapping) or item.get("status") != "completed"
            or review.get("decision") != "accept" or review.get("reviewer") != root_sid
            or review.get("generation") != item.get("generation")
            or not isinstance(worker_sid, str) or not mail._SID_RE.fullmatch(worker_sid)):
        return result
    worker_card = office.card(worker_sid)
    if (not worker_card or worker_card.get("state") != "done"
            or worker_card.get("parent") != root_sid or worker_card.get("root") != root_sid
            or worker_card.get("via") != "flag" or str(worker_card.get("room") or "") != root_sid
            or worker_card.get("split_team") != root_sid or worker_card.get("split_task") != task_id):
        return result
    result["eligible"] = True

    # First prove that the worker process has released its step lock and remove
    # the entire private JINX session. If it is still closing, retain its scratch
    # files too; the final root cleanup will retry after every process is closed.
    result["worker_session_removed"] = _remove_session_dir(
        office, worker_sid, expected_parent=root_sid, expected_task=task_id,
    )
    if not result["worker_session_removed"]:
        return result

    try:
        root_path = root.resolve(strict=True)
        if is_link_or_reparse_point(root_path) or not root_path.is_dir():
            return result
        candidate_workspaces = {root_path}
        raw_workspace = item.get("workspace_root")
        if isinstance(raw_workspace, str) and raw_workspace.strip():
            workspace = Path(raw_workspace).expanduser()
            base = root_path / ".agent" / "worktrees"
            if (not is_link_or_reparse_point(workspace) and workspace.is_dir()
                    and _is_within(workspace, base)):
                candidate_workspaces.add(workspace.resolve(strict=True))
        for workspace in candidate_workspaces:
            target = workspace / ".agent" / "tmp" / "jinx-swarm" / root_sid / task_id
            if not target.exists():
                continue
            if any(is_link_or_reparse_point(part) for part in (
                workspace / ".agent", workspace / ".agent" / "tmp",
                workspace / ".agent" / "tmp" / "jinx-swarm",
                workspace / ".agent" / "tmp" / "jinx-swarm" / root_sid, target,
            )) or not _tree_has_no_links(target):
                logger.warning("Leaving unsafe task scratch namespace: %s", target)
                continue
            shutil.rmtree(target)
            result["scratch_removed"] += 1
    except (OSError, RuntimeError, ValueError):
        logger.warning("Could not remove accepted task scratch data %s/%s", root_sid, task_id, exc_info=True)
    return result

def cleanup_completed_root_swarm(ctx: Any) -> Dict[str, Any]:
    """Purge internal swarm sessions only after root completion and final queue acceptance.

    Native editor transcripts belong to the CLI host and are deliberately not
    removed here. Their deletion requires the host's exact per-child session
    delete API and is requested through the handoff cleanup contract.
    """
    result: Dict[str, Any] = {
        "eligible": False,
        "worker_sessions_removed": 0,
        "root_session_removed": False,
        "scratch_namespaces_removed": 0,
        "worktrees_removed": 0,
        "native_sessions_deleted": 0,
        "native_sessions_retained": None,
        "native_cleanup_reason": (
            "JINX owns only its IPC session directories, not editor-native transcripts. "
            "The host must close/delete mapped child sessions through its verified native API; "
            "otherwise the transcript remains under the editor's retention policy."
        ),
    }
    if ctx is None or not getattr(ctx, "sid", None) or getattr(ctx, "split_team", "") or getattr(ctx, "split_task", ""):
        return result
    office = getattr(ctx, "office", None)
    root = getattr(ctx, "root", None)
    if not isinstance(office, mail.Office) or not isinstance(root, Path):
        return result
    root_sid = str(ctx.sid)
    root_card = office.card(root_sid)
    if (not root_card or root_card.get("state") != "done" or root_card.get("parent")
            or root_card.get("split_team") or root_card.get("split_task")
            or str(root_card.get("room") or root_sid) != root_sid):
        return result
    try:
        queue = split.read_plan(office, root_sid)
    except (OSError, ValueError, TypeError, mail.MailError, split.SplitError):
        return result
    if not _queue_fully_accepted(queue, root_sid):
        return result
    result["eligible"] = True

    try:
        recorded_root = queue.get("root_workspace")
        if not isinstance(recorded_root, str) or not recorded_root or not Path(recorded_root).is_absolute():
            return result
        root_path = Path(recorded_root).expanduser().resolve(strict=True)
        context_root = root.resolve(strict=True)
        if (is_link_or_reparse_point(root_path) or not root_path.is_dir()
                or root_path != context_root):
            # Never clean the caller's current directory by accident. The
            # durable queue records the original root workspace; it must still
            # resolve to the workspace from which this cleanup was invoked.
            return result
    except (OSError, RuntimeError, ValueError):
        logger.warning("Could not resolve completed swarm workspace for cleanup", exc_info=True)
        return result

    cards = {sid: office.card(sid) for sid in office.session_ids()}
    cards = {sid: card for sid, card in cards.items() if isinstance(card, Mapping) and card}
    worker_ids = sorted(
        sid for sid, card in cards.items()
        if sid != root_sid and card.get("parent") == root_sid
        and card.get("root") == root_sid and card.get("via") == "flag"
        and str(card.get("room") or "") == root_sid
    )
    if _has_live_children(office, root_sid, cards):
        logger.warning("Keeping completed root JINX session %s: child sessions are still active", root_sid)
        return result
    worker_id_set = set(worker_ids)
    if any(
        sid != root_sid and sid not in worker_id_set
        and str(card.get("room") or "") == root_sid and card.get("state") != "done"
        for sid, card in cards.items()
    ):
        logger.warning("Keeping completed root JINX session %s: an unrelated live room peer remains", root_sid)
        return result
    for worker_sid in worker_ids:
        worker_card = cards.get(worker_sid, {})
        if worker_card.get("state") != "done" or _has_live_children(office, worker_sid, cards):
            logger.warning("Keeping completed root JINX session %s: worker %s is not safely closed", root_sid, worker_sid)
            return result
    for worker_sid in worker_ids:
        if _remove_session_dir(office, worker_sid, expected_parent=root_sid):
            result["worker_sessions_removed"] += 1
        else:
            logger.warning("Keeping root JINX session %s because worker session %s could not be purged", root_sid, worker_sid)
            return result

    # Only after every worker session was actually removed (therefore its step
    # lock is released) may root remove disposable artifacts and worktrees.
    result["scratch_namespaces_removed"] = _remove_scratch_namespaces(root_path, root_sid, queue)
    if _has_remaining_scratch_namespaces(root_path, root_sid, queue):
        result["scratch_cleanup_pending"] = True
        logger.warning(
            "Keeping completed root JINX session %s: disposable scratch data remains or could not be safely removed",
            root_sid,
        )
        return result
    result["scratch_cleanup_pending"] = False
    result["worktrees_removed"] = _remove_integrated_worktrees(root_path, queue)
    if _has_remaining_recorded_worktrees(root_path, queue):
        logger.warning(
            "Keeping completed root JINX session %s: a recorded worktree remains unintegrated, dirty, or unsafe to remove",
            root_sid,
        )
        return result

    # The caller invokes this only after the root step lock has been released.
    # Reacquiring the stable sibling lock verifies that no resume won the race.
    if _remove_session_dir(office, root_sid, expected_parent=None):
        result["root_session_removed"] = True
    return result


def cleanup_stale_completed_root_swarms(
    office: mail.Office, root: Path, *, exclude_sid: Optional[str] = None, limit: int = 32,
) -> Dict[str, int]:
    """Retry cleanup only for eligible completed root swarms.

    Non-swarm and unfinished sessions do not consume the bounded sweep budget.
    A selected worker/helper protects its parent root from opportunistic cleanup.
    """
    summary = {"examined": 0, "removed": 0, "retained": 0}
    if (not isinstance(office, mail.Office) or not isinstance(root, Path)
            or isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        return summary
    try:
        session_ids = office.session_ids()
    except (OSError, mail.MailError, ValueError, TypeError):
        return summary
    try:
        current_root = root.resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return summary
    from types import SimpleNamespace
    for sid in session_ids:
        if sid == exclude_sid:
            continue
        if summary["examined"] >= min(limit, 128):
            break
        try:
            card = office.card(sid)
            if (not isinstance(card, Mapping) or card.get("state") != "done"
                    or card.get("parent") or card.get("split_team") or card.get("split_task")
                    or str(card.get("room") or sid) != sid):
                continue
            queue = split.read_plan(office, sid)
            if not _queue_fully_accepted(queue, sid):
                continue
            recorded_root = queue.get("root_workspace") if isinstance(queue, Mapping) else None
            if not isinstance(recorded_root, str) or not recorded_root:
                continue
            queue_root = Path(recorded_root).expanduser().resolve(strict=True)
            if queue_root != current_root:
                continue
            tasks = queue.get("tasks") if isinstance(queue, Mapping) else {}
            workers = {
                str(item.get("worker")) for item in (tasks or {}).values()
                if isinstance(item, Mapping) and isinstance(item.get("worker"), str)
            }
            # If this invocation is a selected worker/peer of the root, leave
            # its parent alone. Cleanup must not delete the session being used.
            if exclude_sid and exclude_sid in workers:
                continue
            excluded_card = office.card(exclude_sid) if exclude_sid else {}
            if isinstance(excluded_card, Mapping) and (
                excluded_card.get("parent") == sid or excluded_card.get("split_team") == sid
                or str(excluded_card.get("room") or "") == sid
            ):
                continue
        except (OSError, ValueError, TypeError, mail.MailError, split.SplitError, RuntimeError):
            continue
        summary["examined"] += 1
        ctx = SimpleNamespace(sid=sid, office=office, root=queue_root, split_team="", split_task="")
        try:
            result = cleanup_completed_root_swarm(ctx)
        except Exception:
            logger.warning("Could not retry stale completed swarm cleanup for %s", sid, exc_info=True)
            summary["retained"] += 1
            continue
        if result.get("root_session_removed"):
            summary["removed"] += 1
        elif result.get("eligible"):
            summary["retained"] += 1
    return summary
