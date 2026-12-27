# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Passive editor-batch file observations for session round attribution.

These hooks observe completed editor tool calls and maintain per-round file
read/write metadata. They never authorize, deny, or execute editor operations.
Session identity and IPC directory resolution remain owned by :mod:`sessions`.
"""

from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from . import errors, export, mail
from .config import (
    SHELL_ADOPT_CAP, SHELL_SCRIPT_KEEP_CHARS, SHELL_UNATTRIBUTED_CAP,
    SHELL_WATCH_BUDGET_S, SHELL_STALE_S,
)
from .state import AGENT_DIR

if TYPE_CHECKING:
    from .sessions import Context

logger = logging.getLogger("jinx.sessions")


def _ipc_dir() -> Path:
    # Lazy import avoids a cycle: sessions re-exports these observation hooks.
    from .sessions import ipc_dir

    return ipc_dir()


# ------------------------------------------------------------------------------ file observations
def project_rel(ctx: Context, raw: str) -> Optional[str]:
    """``raw`` relative to the project root, or None when it lies outside the project."""
    try:
        p = Path(raw)
        if not p.is_absolute():
            p = ctx.root / p
        return Path(os.path.realpath(p)).relative_to(ctx.root).as_posix()
    except (ValueError, OSError):
        return None


def _in_ipc(ctx: Context, rel: str) -> bool:
    """Compare resolved paths so symlinked project/IPC roots cannot bypass exclusion."""
    try:
        candidate = Path(rel)
        if not candidate.is_absolute():
            candidate = ctx.root / candidate
        resolved = candidate.resolve()
        ipc_path = Path(_ipc_dir())
        if not ipc_path.is_absolute():
            ipc_path = ctx.root / ipc_path
        ipc_resolved = ipc_path.resolve()
        return resolved == ipc_resolved or ipc_resolved in resolved.parents
    except (OSError, RuntimeError, ValueError):
        # If a path cannot be resolved, omit it from observational snapshots.
        return True


def record_file_read(ctx: Context, params: Dict[str, Any]) -> None:
    """Record a project read for round summaries. Never gate editor access."""
    raw = params.get("path")
    if not isinstance(raw, str) or not raw.strip():
        return None
    rel = project_rel(ctx, raw)
    if rel is None:
        return
    try:
        if not _in_ipc(ctx, rel):
            ctx.round.note_read(rel)
    except (OSError, ValueError, mail.MailError) as exc:
        logger.debug(errors.LOG_MESSAGES['sessions.file_read_record_failed'], raw, exc)


def _own_prefixes(ctx: Context) -> List[str]:
    """Paths of JINX's own bookkeeping: never part of anybody's round."""
    agent = ctx.rel(AGENT_DIR)
    return [f"{agent}/ipc/", f"{agent}/{export.EXPORT_DIR}/",
            f"{agent}/lessons.yaml", f"{agent}/JINX.yaml", f"{agent}/jinx_"]


def before_batch(ctx: Context, calls: List[Dict[str, Any]]) -> None:
    """Snapshot the working tree before editor writes so round patches can be recorded.

    This is passive bookkeeping for completed file_write and bash_exec calls. It
    does not inspect permissions, lock a target file, or reject an editor action.
    """
    shell_scripts = [
        str((call.get("params") or {}).get("script") or "")
        for call in calls if call.get("name") == "bash_exec"
    ]
    write_paths = [
        rel for call in calls if call.get("name") == "file_write"
        for rel in [project_rel(ctx, (call.get("params") or {}).get("path"))]
        if rel is not None and not _in_ipc(ctx, rel)
    ]
    if not shell_scripts and not write_paths:
        return
    started = time.time()
    try:
        rnd = ctx.round
        rnd.begin()
        if not rnd.git or not rnd.watch or rnd.shell:
            return
        t0 = time.monotonic()
        pre = mail.dirty_files(ctx.root, _own_prefixes(ctx))
        elapsed = time.monotonic() - t0
        if elapsed > SHELL_WATCH_BUDGET_S:
            rnd.watch = False
            logger.warning(errors.LOG_MESSAGES['sessions.inspecting_working_tree_took'], elapsed)
        rnd.shell = {
            "started": started,
            "dirty": {path: (list(entry) if entry else None) for path, entry in pre.items()},
            "script": "\n".join(shell_scripts)[:SHELL_SCRIPT_KEEP_CHARS],
            "paths": sorted(set(write_paths)),
            "has_shell": bool(shell_scripts),
        }
        rnd._save()
        if shell_scripts:
            ctx.session.beat(shell=started)
    except (OSError, ValueError, mail.MailError) as exc:
        logger.warning(errors.LOG_MESSAGES['sessions.not_record_pre_shell'], exc)


def _mentions(script: str, rel: str) -> bool:
    """Whether a shell script names this path, whole or just its file name, as a word of its own.

    ("a.txt" is not named by "data.txt" or "a.txt.bak", "bash/a.txt" is named by "./bash/a.txt".)
    """
    for name in {rel, Path(rel).name}:
        if name and re.search(r"(?<![\w.\-])" + re.escape(name) + r"(?![\w\-]|\.\w)", script):
            return True
    return False


def _shell_overlap(ctx: Context, started: float) -> bool:
    """Whether another session may have been running shell commands while this session's batch was out.

    A command that changes files without naming them (`sed -i ... *.py`, a formatter, a generator) leaves
    the tree different, and the before/after comparison cannot tell whose command did it when two were
    running at once. Cautious: anything that cannot be read counts as an overlap.
    """
    now = time.time()
    for sid in ctx.office.session_ids():
        if sid == ctx.sid:
            continue
        card = ctx.office.card(sid)
        if not card:
            return True
        try:
            out = float(card.get("shell") or 0.0)
            ended = float(card.get("shell_ended") or 0.0)
        except (TypeError, ValueError):
            return True
        if out and now - out < SHELL_STALE_S and ctx.office.alive(sid, card):
            return True                       # its batch is out with its editor right now
        if ended >= started:
            return True                       # it finished a batch after ours began
    return False


def after_batch(ctx: Context) -> None:
    """Attribute shell changes to this round when they can be identified safely.

    This is bookkeeping only. A concurrent change can make attribution ambiguous,
    but it never blocks, rejects, or asks the editor to retry a file operation.
    """
    rnd = ctx.round
    if not rnd.shell:
        return
    try:
        data = rnd.shell
        pre: Dict[str, mail.Entry] = {p: (tuple(e) if e else None) for p, e in (data.get("dirty") or {}).items()}
        script = str(data.get("script") or "")
        direct_paths = set(data.get("paths") or [])
        has_shell = bool(data.get("has_shell"))
        try:
            started = float(data.get("started") or 0.0)
        except (TypeError, ValueError):
            started = 0.0
        rnd.shell = None
        rnd._save()
        if has_shell:
            ctx.session.beat(shell=None, shell_ended=time.time())
        post = mail.dirty_files(ctx.root, _own_prefixes(ctx), store=False)
        changed: List[Tuple[str, mail.Entry]] = []
        for path in sorted(set(pre) | set(post)):
            before = pre[path] if path in pre else mail.head_entry(ctx.root, path)
            after = post[path] if path in post else mail.head_entry(ctx.root, path)
            if before != after:
                changed.append((path, before))
        if not changed:
            return

        if has_shell:
            rnd.shell_write_generation += 1
            rnd._save()
        if len(changed) > SHELL_ADOPT_CAP:
            rnd.notes["shell_unrecorded"] = len(changed)
            rnd._save()
            return

        peers = [item["id"] for item in ctx.office.peers(exclude=ctx.sid)]
        overlap = bool(peers) and _shell_overlap(ctx, started)
        unattributed: List[str] = []
        for path, before in changed:
            if path in rnd.base:
                continue
            named = path in direct_paths or _mentions(script, path)
            if overlap and not named:
                unattributed.append(path)
                continue
            # This snapshot is only for the round patch. It never gates editor access.
            if overlap:
                rnd.adopt(path, before, mail.head_entry(ctx.root, path))
            else:
                rnd.adopt(path, before)

        if unattributed:
            kept = sorted(set(rnd.notes.get("shell_unattributed") or []) | set(unattributed))
            rnd.notes["shell_unattributed"] = kept[:SHELL_UNATTRIBUTED_CAP]
            rnd._save()
    except (OSError, ValueError, mail.MailError) as exc:
        logger.warning(errors.LOG_MESSAGES['sessions.not_attribute_shell_changes'], exc)
