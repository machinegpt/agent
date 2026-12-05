# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX End User License Agreement (EULA):
# the LICENSE.md file at the root of the JINX repository and in the `.agent` folder.
# =============================================================================
"""Shared readiness registry and preparation gate for project agent skills.

Every project skill is treated as untrusted input until an agent has adapted it
for JINX and the swarm, recorded the preparation evidence, and the runtime has
validated the skill tree. Readiness is tied to a content fingerprint: changing
any tracked file invalidates the previous approval.

The registry is deliberately a small YAML file shared by every session. A
process lock protects every read/modify/write transition, while the filesystem
fingerprint makes stale approvals detectable without storing copies of skill
content or injecting those contents into every agent prompt.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import logging
import os
import re
import shlex
import stat
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import unquote

import yaml

from . import prompts, selfpatch
from .state import AGENT_DIR, atomic_write_yaml
from .yamlutil import load_yaml_document

logger = logging.getLogger("jinx.skill_registry")

REGISTRY_PATH = AGENT_DIR / "skills.yaml"
REGISTRY_LOCK = REGISTRY_PATH.with_suffix(".lock")
SCHEMA_VERSION = 1
BOOTSTRAP_SKILL = "skill-preparer"
# Pinned fingerprint for the trusted bootstrap skill shipped with this runtime. A
# user-provided directory with the same name must not inherit the bootstrap bypass.
TRUSTED_BOOTSTRAP_FINGERPRINT = "fc717a37f276ae5718fc0167a838f86500ea5f67321d0967239094a43d006c7c"
# These are the project-level skill locations JINX/editor integrations use.
# User-installed and downloaded skills in either tree are discovered equally.
SKILL_ROOTS: Tuple[str, ...] = (".agents/skills", ".claude/skills")
IGNORED_PARTS = frozenset((".git", "__pycache__", ".venv", "node_modules"))
IGNORED_NAMES = frozenset((".DS_Store",))
MAX_FILES = 400
MAX_BYTES = 12 * 1024 * 1024
MAX_LEASE_SECONDS = 3600
DEFAULT_LEASE_SECONDS = 1800
# Follow the moving npm latest dist-tag and ask npm to re-check registry metadata.
# This intentionally favors freshness over reproducible CLI versions.
SKILLS_CLI_PACKAGE = "skills@latest"

# Semantic checks are supplied in a short YAML evidence document by the
# preparing agent. Mechanical checks below are independently computed here.
REQUIRED_CHECKS: Tuple[str, ...] = (
    "purpose_preserved",
    "task_agnostic",
    "jinx_workflow_compatible",
    "multi_agent_safe",
    "portable_paths_and_commands",
    "references_reviewed",
    "scripts_safety_reviewed",
    "context_efficient",
    "side_effects_safe",
)


class SkillRegistryError(RuntimeError):
    """Invalid registry state, ownership or preparation evidence."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _epoch() -> float:
    return time.time()


def project_root(root: Optional[Path] = None) -> Path:
    if root is not None:
        return Path(root).resolve()
    return Path(os.environ.get("JINX_PROJECT_ROOT") or AGENT_DIR.parent).resolve()


def _norm_name(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9._-]+", "-", text)
    text = re.sub(r"-{2,}", "-", text).strip("-.")
    if not text or len(text) > 80 or text in (".", ".."):
        raise SkillRegistryError(prompts.SKILL_NAME_INVALID)
    return text


def _lexical_path(path: Path) -> Path:
    """Normalize `.` and `..` without resolving symlinks, preserving the trust boundary."""
    return Path(os.path.abspath(os.fspath(path)))


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except (OSError, ValueError):
        return False


def _has_symlink_component(root: Path, path: Path) -> bool:
    base = _lexical_path(root)
    candidate = _lexical_path(path)
    try:
        relative = candidate.relative_to(base)
    except ValueError:
        return False
    current = base
    for part in relative.parts:
        current = current / part
        try:
            if current.is_symlink():
                return True
        except OSError:
            return True
    return False


def _safe_skill_path(root: Path, rel: str, *, allow_missing: bool = False) -> Path:
    root_abs = _lexical_path(root)
    lexical = _lexical_path(root_abs / rel)
    try:
        relative = lexical.relative_to(root_abs)
    except ValueError as exc:
        raise SkillRegistryError(prompts.SKILL_PATH_ESCAPES_ROOT) from exc
    normalized = relative.as_posix().strip("/")
    valid_location = any(
        normalized.startswith(prefix + "/") and len(Path(normalized).parts) == len(Path(prefix).parts) + 1
        for prefix in SKILL_ROOTS
    )
    if not valid_location:
        raise SkillRegistryError(prompts.SKILL_PATH_NOT_DIRECT_CHILD)
    if _has_symlink_component(root_abs, lexical):
        raise SkillRegistryError(prompts.SKILL_PATH_HAS_LINK.format(path=rel))
    candidate = lexical.resolve()
    if not _inside(candidate, root_abs):
        raise SkillRegistryError(prompts.SKILL_PATH_ESCAPES_ROOT)
    if not allow_missing and not candidate.is_dir():
        raise SkillRegistryError(prompts.SKILL_DIRECTORY_MISSING.format(path=rel))
    return candidate


def _has_skill_root_segment(path: Path) -> bool:
    """Detect skill-root-shaped paths even when they are outside this project."""
    parts = [part for part in str(path).replace("\\", "/").split("/") if part]
    return any(
        parts[index] in (".agents", ".claude") and parts[index + 1] == "skills"
        for index in range(len(parts) - 1)
    )


def _has_named_skill_root_segment(path: Path) -> bool:
    parts = [part for part in str(path).replace("\\", "/").split("/") if part]
    return any(
        parts[index] in (".agents", ".claude")
        and parts[index + 1] == "skills"
        and len(parts) > index + 2
        for index in range(len(parts) - 1)
    )


def _skill_name_from_path(root: Path, path: Path) -> Optional[str]:
    lexical = _lexical_path(path)
    for prefix in SKILL_ROOTS:
        base = _lexical_path(root / prefix)
        try:
            relative = lexical.relative_to(base)
        except (OSError, ValueError):
            continue
        if len(relative.parts) >= 1:
            try:
                return _norm_name(relative.parts[0])
            except SkillRegistryError:
                return None
    return None


def skill_name_for_path(path_value: Any, *, root: Optional[Path] = None) -> Optional[str]:
    """Return the project skill name only for a canonical ``SKILL.md`` file."""
    base = project_root(root)
    text = str(path_value or "").strip().replace("\\", "/")
    if not text:
        return None
    candidate = Path(text)
    if not candidate.is_absolute():
        candidate = base / candidate
    lexical = _lexical_path(candidate)
    for prefix in SKILL_ROOTS:
        try:
            relative = lexical.relative_to(_lexical_path(base / prefix))
        except ValueError:
            continue
        # A nested references/SKILL.md is supporting material, not the skill's
        # entrypoint. Only <root>/<slug>/SKILL.md can satisfy the skill gate.
        if len(relative.parts) != 2 or relative.parts[1].casefold() != "skill.md":
            return None
        try:
            return _norm_name(relative.parts[0])
        except SkillRegistryError:
            return None
    return None


def _tree_files(skill_dir: Path) -> List[Path]:
    """List only bounded, fingerprinted files and prune ignored trees before descent."""
    files: List[Path] = []
    pending = [skill_dir]
    while pending:
        folder = pending.pop()
        try:
            with os.scandir(folder) as scan:
                for item in scan:
                    if item.name in IGNORED_PARTS or item.name in IGNORED_NAMES:
                        continue
                    path = Path(item.path)
                    if item.is_symlink():
                        raise SkillRegistryError(prompts.SKILL_TREE_HAS_LINK.format(path=path))
                    if item.is_dir(follow_symlinks=False):
                        pending.append(path)
                    elif item.is_file(follow_symlinks=False):
                        files.append(path)
                        if len(files) > MAX_FILES:
                            raise SkillRegistryError(prompts.SKILL_TREE_TOO_MANY_FILES.format(maximum=MAX_FILES))
                    else:
                        raise SkillRegistryError(prompts.SKILL_TREE_NONREGULAR_ENTRY.format(path=path))
        except SkillRegistryError:
            raise
        except OSError as exc:
            raise SkillRegistryError(prompts.SKILL_TREE_INSPECT_FAILED.format(folder=folder, error=exc)) from exc
    return sorted(files, key=lambda path: path.relative_to(skill_dir).as_posix())


def _fingerprint(skill_dirs: Sequence[Path]) -> str:
    digest = hashlib.sha256()
    total = 0
    for skill_dir in sorted((p.resolve() for p in skill_dirs), key=lambda p: p.as_posix()):
        if not skill_dir.is_dir():
            continue
        digest.update(b"DIR\0" + skill_dir.name.encode("utf-8", "replace") + b"\0")
        for path in _tree_files(skill_dir):
            relative = path.relative_to(skill_dir).as_posix()
            try:
                metadata = path.stat()
                if not stat.S_ISREG(metadata.st_mode):
                    raise SkillRegistryError(prompts.SKILL_NONREGULAR_FILE.format(path=path))
                remaining = MAX_BYTES - total
                if metadata.st_size > remaining:
                    raise SkillRegistryError(prompts.SKILL_TREE_TOO_LARGE.format(maximum=MAX_BYTES))
                with path.open("rb") as stream:
                    data = stream.read(remaining + 1)
                if len(data) > remaining:
                    raise SkillRegistryError(prompts.SKILL_TREE_TOO_LARGE.format(maximum=MAX_BYTES))
                after = path.stat()
                stable_before = (metadata.st_ino, metadata.st_size, metadata.st_mtime_ns)
                stable_after = (after.st_ino, after.st_size, after.st_mtime_ns)
                if stable_before != stable_after or len(data) != after.st_size:
                    raise SkillRegistryError(prompts.SKILL_FILE_CHANGED_DURING_FINGERPRINT.format(path=path))
            except SkillRegistryError:
                raise
            except OSError as exc:
                raise SkillRegistryError(prompts.SKILL_FILE_READ_FAILED.format(path=path, error=exc)) from exc
            total += len(data)
            # Text skills may be checked out with CRLF on Windows. Normalize only
            # valid UTF-8 text; binary assets remain byte-for-byte fingerprinted.
            normalized = data
            if b"\0" not in data:
                try:
                    data.decode("utf-8")
                except UnicodeDecodeError:
                    pass
                else:
                    normalized = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            digest.update(relative.encode("utf-8", "replace") + b"\0")
            digest.update(len(normalized).to_bytes(8, "big"))
            digest.update(normalized)
    return digest.hexdigest()


def _is_trusted_bootstrap_dir(path: Path) -> bool:
    """True only for a byte-for-byte copy of the bootstrap shipped by this runtime."""
    try:
        return path.name == BOOTSTRAP_SKILL and path.is_dir() and not path.is_symlink() and (
            _fingerprint([path.resolve()]) == TRUSTED_BOOTSTRAP_FINGERPRINT
        )
    except (OSError, SkillRegistryError):
        return False


def _is_trusted_bootstrap_target(root: Path, target: Path) -> bool:
    for prefix in SKILL_ROOTS:
        skill_dir = (root / prefix / BOOTSTRAP_SKILL).resolve()
        if _inside(target, skill_dir) and _is_trusted_bootstrap_dir(skill_dir):
            return True
    return False


def discover_skills(root: Optional[Path] = None) -> Dict[str, List[str]]:
    """Return skill directory paths, grouped by name, in deterministic order."""
    base = project_root(root)
    found: Dict[str, List[str]] = {}
    for prefix in SKILL_ROOTS:
        folder = base / prefix
        if not folder.is_dir() or folder.is_symlink():
            continue
        for candidate in sorted(folder.iterdir(), key=lambda p: p.name.casefold()):
            if candidate.name == "jinx" or candidate.name.startswith("."):
                continue
            try:
                name = _norm_name(candidate.name)
                if candidate.is_symlink() or not candidate.is_dir():
                    continue
                if name == BOOTSTRAP_SKILL and _is_trusted_bootstrap_dir(candidate):
                    continue
                resolved = candidate.resolve()
                if not _inside(resolved, base):
                    continue
            except (OSError, SkillRegistryError):
                continue
            found.setdefault(name, []).append(candidate.relative_to(base).as_posix())
    return {name: sorted(paths) for name, paths in sorted(found.items())}


def _load_doc(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"schema": SCHEMA_VERSION, "updated_at": _now(), "skills": {}}
    try:
        value = load_yaml_document(path.read_text("utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError, ValueError, RecursionError) as exc:
        raise SkillRegistryError(prompts.SKILL_REGISTRY_READ_FAILED.format(path=path, error=exc)) from exc
    if not isinstance(value, dict) or value.get("schema") != SCHEMA_VERSION or not isinstance(value.get("skills"), dict):
        raise SkillRegistryError(prompts.SKILL_REGISTRY_SCHEMA_INVALID.format(path=path))
    return value


def _write_doc(path: Path, doc: Dict[str, Any]) -> None:
    doc["updated_at"] = _now()
    atomic_write_yaml(path, doc)


def _parse_expiry(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _install_live(entry: Dict[str, Any], now: Optional[float] = None) -> bool:
    """Whether an already-dispatched installer still owns the skill slug."""
    return bool(
        entry.get("install_in_progress_by")
        and _parse_expiry(entry.get("install_in_progress_until")) > (now if now is not None else _epoch())
    )


def _entry_paths(root: Path, paths: Sequence[str]) -> List[Path]:
    result: List[Path] = []
    for rel in paths:
        try:
            path = _safe_skill_path(root, str(rel), allow_missing=True)
        except SkillRegistryError:
            continue
        if path.is_dir():
            result.append(path)
    return result


def _refresh_doc(root: Path, doc: Dict[str, Any], names: Optional[Sequence[str]] = None) -> bool:
    """Reconcile discovery, expirations and fingerprints; return whether doc changed.

    A malformed skill must not make the registry unavailable for every other skill.
    Targeted refreshes are used by read/write gates so reading one skill does not
    repeatedly hash every unrelated skill in a large project.
    """
    changed = False
    entries: Dict[str, Any] = doc.setdefault("skills", {})
    discovered = discover_skills(root)
    all_names = set(entries) | set(discovered) if names is None else set(names)
    now = _epoch()

    for name in sorted(all_names):
        old = entries.get(name)
        entry = dict(old) if isinstance(old, dict) else {}
        paths = discovered.get(name, [])
        if name == BOOTSTRAP_SKILL and paths:
            # This reserved name is never user-preparable. Only the pinned copy
            # shipped with JINX is trusted; a same-name replacement is blocked.
            try:
                fingerprint = _fingerprint(_entry_paths(root, paths))
                reason = "bootstrap_fingerprint_mismatch"
                detail = None
            except SkillRegistryError as exc:
                fingerprint = None
                reason = "bootstrap_unverifiable"
                detail = str(exc)[:300]
            entry.update({
                "status": "blocked", "reason": reason,
                "paths": paths,
            })
            if fingerprint is not None:
                entry["fingerprint"] = fingerprint
            if detail:
                entry["validation_error"] = detail
            else:
                entry.pop("validation_error", None)
            for key in ("owner", "lease_until", "ready_fingerprint"):
                entry.pop(key, None)
            if entry != old:
                entries[name] = entry
                changed = True
            continue
        if paths:
            dirs = _entry_paths(root, paths)
            try:
                fingerprint = _fingerprint(dirs)
            except SkillRegistryError as exc:
                # Preserve a live preparer's lease so it can repair ordinary
                # malformed/oversized files. An unclaimed bad tree is blocked,
                # but it does not prevent other skills from being inspected.
                lease_live = (
                    entry.get("status") == "preparing"
                    and (_parse_expiry(entry.get("lease_until")) > now or _install_live(entry, now))
                    and bool(entry.get("owner"))
                )
                entry.update({
                    "status": "preparing" if lease_live else "blocked",
                    "reason": "skill_tree_unverifiable",
                    "paths": paths,
                    "validation_error": str(exc)[:300],
                })
                entry.pop("ready_fingerprint", None)
                if not lease_live:
                    entry.pop("owner", None)
                    entry.pop("lease_until", None)
                if entry != old:
                    entries[name] = entry
                    changed = True
                continue

            if entry.get("paths") != paths:
                entry["paths"] = paths
                changed = True
            if entry.get("fingerprint") != fingerprint:
                entry["fingerprint"] = fingerprint
                changed = True
            entry.pop("validation_error", None)
            if entry.get("status") == "ready" and entry.get("ready_fingerprint") != fingerprint:
                entry.update({"status": "needs_preparation", "reason": "skill_content_changed"})
                entry.pop("owner", None)
                entry.pop("lease_until", None)
                changed = True
            elif entry.get("status") == "preparing":
                expiry = _parse_expiry(entry.get("lease_until"))
                if expiry <= now and not _install_live(entry, now):
                    entry.update({"status": "needs_preparation", "reason": "preparation_lease_expired"})
                    entry.pop("owner", None)
                    entry.pop("lease_until", None)
                    changed = True
            elif entry.get("status") not in ("ready", "preparing", "blocked", "needs_preparation"):
                entry.update({"status": "needs_preparation", "reason": "not_yet_prepared"})
                changed = True
        else:
            # A newly-created skill is intentionally claimed before its directory
            # exists. Keep that live lease across status refreshes so a peer cannot
            # revoke the creator's ownership simply by asking for the registry.
            preparing = entry.get("status") == "preparing"
            lease_live = preparing and (
                _parse_expiry(entry.get("lease_until")) > now or _install_live(entry, now)
            )
            if not lease_live:
                if entry.get("status") != "missing":
                    entry.update({"status": "missing", "reason": "skill_not_found"})
                    entry.pop("owner", None)
                    entry.pop("lease_until", None)
                    changed = True

        if entry != old:
            entries[name] = entry
            changed = True

    return changed


def _locked_update(root: Path, operation, refresh_names: Optional[Sequence[str]] = None):
    lock_path = root / ".agent" / "skills.lock"
    with selfpatch.file_lock(lock_path, 5.0) as held:
        if not held:
            raise SkillRegistryError(prompts.SKILL_REGISTRY_BUSY)
        registry = root / ".agent" / "skills.yaml"
        doc = _load_doc(registry)
        changed = _refresh_doc(root, doc, names=refresh_names)
        result, write = operation(doc)
        if changed or write:
            _write_doc(registry, doc)
        return result


def _status_payload(doc: Dict[str, Any], name: Optional[str] = None) -> Dict[str, Any]:
    entries = doc.get("skills") if isinstance(doc.get("skills"), dict) else {}
    selected = {name: entries[name]} if name and name in entries else entries
    counts: Dict[str, int] = {}
    rows: List[Dict[str, Any]] = []
    for key in sorted(selected):
        item = selected[key] if isinstance(selected[key], dict) else {}
        state = str(item.get("status") or "needs_preparation")
        counts[state] = counts.get(state, 0) + 1
        row = {"name": key, **item}
        rows.append(row)
    return {
        "schema": SCHEMA_VERSION,
        "registry": ".agent/skills.yaml",
        "counts": counts,
        "skills": rows,
    }


def status(root: Optional[Path] = None, name: Optional[str] = None) -> Dict[str, Any]:
    base = project_root(root)
    target = _norm_name(name) if name else None

    def operation(doc):
        if target and target not in doc.get("skills", {}):
            raise SkillRegistryError(prompts.SKILL_UNKNOWN.format(name=target))
        return _status_payload(doc, target), False

    return _locked_update(base, operation, refresh_names=([target] if target else None))


def is_ready(name: str, *, root: Optional[Path] = None) -> bool:
    """True only when the registry and current on-disk fingerprint both say ready."""
    return bool(ready_fingerprint(name, root=root))


def ready_fingerprint(name: str, *, root: Optional[Path] = None) -> Optional[str]:
    """Return the current fingerprint only when registry and disk both agree it is ready."""
    try:
        payload = status(root=root, name=name)
    except (OSError, SkillRegistryError):
        return None
    rows = payload.get("skills") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
        return None
    row = rows[0]
    fingerprint = row.get("fingerprint")
    if (row.get("status") == "ready" and isinstance(fingerprint, str) and fingerprint
            and row.get("ready_fingerprint") == fingerprint):
        return fingerprint
    return None


def claim(
    name: str,
    agent: str,
    *,
    source: str = "existing",
    path: Optional[str] = None,
    lease_seconds: int = DEFAULT_LEASE_SECONDS,
    root: Optional[Path] = None,
) -> Dict[str, Any]:
    base = project_root(root)
    skill_name = _norm_name(name)
    if skill_name == BOOTSTRAP_SKILL:
        raise SkillRegistryError(prompts.SKILL_BOOTSTRAP_RESERVED)
    owner = str(agent or "").strip()[:100]
    if not owner:
        raise SkillRegistryError(prompts.SKILL_AGENT_REQUIRED)
    lease = max(60, min(int(lease_seconds), MAX_LEASE_SECONDS))
    allowed_sources = {"existing", "user", "downloaded", "created", "bundled", "unknown"}
    if source not in allowed_sources:
        raise SkillRegistryError(prompts.SKILL_SOURCE_UNSUPPORTED.format(source=source))

    def operation(doc):
        entries = doc.setdefault("skills", {})
        entry = dict(entries.get(skill_name) or {})
        discovered = discover_skills(base).get(skill_name, [])
        if path:
            selected = _safe_skill_path(base, path, allow_missing=True)
            if _norm_name(selected.name) != skill_name:
                raise SkillRegistryError(prompts.SKILL_PATH_NAME_MISMATCH)
            selected_rel = selected.relative_to(base).as_posix()
            if selected_rel not in discovered:
                discovered = sorted(discovered + [selected_rel])
        elif not discovered:
            selected_rel = ".agents/skills/%s" % skill_name
            _safe_skill_path(base, selected_rel, allow_missing=True)
            discovered = [selected_rel]
        else:
            selected_rel = discovered[0]

        audited_paths = set(entry.get("paths") or [])
        if (entry.get("status") == "ready"
                and entry.get("ready_fingerprint") == entry.get("fingerprint")
                and set(discovered).issubset(audited_paths)
                and selected_rel in audited_paths):
            return {
                "status": "ready", "name": skill_name,
                "fingerprint": entry.get("ready_fingerprint"),
                "message": prompts.SKILL_ALREADY_READY_MESSAGE,
            }, False

        expiry = _parse_expiry(entry.get("lease_until"))
        current_owner = str(entry.get("owner") or "")
        if _install_live(entry):
            return {
                "status": "busy", "name": skill_name,
                "owner": str(entry.get("install_in_progress_by") or current_owner),
                "lease_until": entry.get("install_in_progress_until"),
                "message": prompts.SKILL_PREPARING_BY_OTHER_MESSAGE,
            }, False
        entry.pop("install_in_progress_by", None)
        entry.pop("install_in_progress_until", None)
        if entry.get("status") == "preparing" and expiry > _epoch() and current_owner and current_owner != owner:
            return {
                "status": "busy", "name": skill_name, "owner": current_owner,
                "lease_until": entry.get("lease_until"),
                "message": prompts.SKILL_PREPARING_BY_OTHER_MESSAGE,
            }, False

        dirs = _entry_paths(base, discovered)
        try:
            claimed_fingerprint = _fingerprint(dirs)
            fingerprint_error = None
        except SkillRegistryError as exc:
            claimed_fingerprint = None
            fingerprint_error = str(exc)[:300]
        entry.update({
            "status": "preparing",
            "source": source,
            "paths": discovered,
            "fingerprint": claimed_fingerprint,
            "claim_fingerprint": claimed_fingerprint,
            "owner": owner,
            "claimed_at": _now(),
            "lease_until": _epoch() + lease,
            "reason": "preparation_in_progress",
        })
        if fingerprint_error:
            entry["validation_error"] = fingerprint_error
        else:
            entry.pop("validation_error", None)
        entry.pop("ready_fingerprint", None)
        entry.pop("prepared_at", None)
        entries[skill_name] = entry
        return {
            "status": "claimed", "name": skill_name, "owner": owner,
            "paths": discovered, "fingerprint": claimed_fingerprint,
            "lease_seconds": lease,
            "message": prompts.SKILL_PREPARATION_CLAIMED_MESSAGE,
        }, True

    return _locked_update(base, operation, refresh_names=[skill_name])


def begin_install(name: str, agent: str, *, root: Optional[Path] = None) -> bool:
    """Pin a downloaded skill's lease for the lifetime of an installer command."""
    base = project_root(root)
    skill_name = _norm_name(name)
    owner = str(agent or "").strip()[:100]
    if not owner:
        return False

    def operation(doc):
        entries = doc.setdefault("skills", {})
        entry = dict(entries.get(skill_name) or {})
        now = _epoch()
        paths = entry.get("paths") if isinstance(entry.get("paths"), list) else []
        if not (
            entry.get("status") == "preparing"
            and entry.get("source") == "downloaded"
            and str(entry.get("owner") or "") == owner
            and paths == [".agents/skills/%s" % skill_name]
            and _parse_expiry(entry.get("lease_until")) > now
        ):
            return False, False
        if _install_live(entry, now):
            return False, False
        entry["install_in_progress_by"] = owner
        entry["install_in_progress_until"] = now + MAX_LEASE_SECONDS
        # Extend the regular lease as well. The separate marker keeps the
        # owner pinned after that lease expires while the host runs the command.
        entry["lease_until"] = max(_parse_expiry(entry.get("lease_until")), now + MAX_LEASE_SECONDS)
        entries[skill_name] = entry
        return True, True

    try:
        return bool(_locked_update(base, operation, refresh_names=[skill_name]))
    except (OSError, SkillRegistryError):
        return False


def finish_install(name: str, agent: str, *, root: Optional[Path] = None) -> None:
    """Release an install pin after the host has returned the installer result."""
    base = project_root(root)
    skill_name = _norm_name(name)
    owner = str(agent or "").strip()[:100]

    def operation(doc):
        entries = doc.setdefault("skills", {})
        entry = dict(entries.get(skill_name) or {})
        if str(entry.get("install_in_progress_by") or "") != owner:
            return None, False
        entry.pop("install_in_progress_by", None)
        entry.pop("install_in_progress_until", None)
        entries[skill_name] = entry
        return None, True

    _locked_update(base, operation, refresh_names=[skill_name])


def _frontmatter(skill_file: Path) -> Tuple[Dict[str, Any], str]:
    try:
        raw = skill_file.read_text("utf-8")
    except (OSError, UnicodeError) as exc:
        raise SkillRegistryError(prompts.SKILL_FILE_READ_FAILED.format(path=skill_file, error=exc)) from exc
    match = re.match(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)", raw, re.S)
    if not match:
        raise SkillRegistryError(prompts.SKILL_FRONTMATTER_REQUIRED.format(path=skill_file))
    try:
        metadata = load_yaml_document(match.group(1))
    except (yaml.YAMLError, ValueError, RecursionError) as exc:
        raise SkillRegistryError(prompts.SKILL_FRONTMATTER_INVALID.format(path=skill_file, error=exc)) from exc
    if not isinstance(metadata, dict):
        raise SkillRegistryError(prompts.SKILL_FRONTMATTER_MAPPING)
    return metadata, raw[match.end():]


_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def _mechanical_checks(root: Path, paths: Sequence[str], expected_name: str) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "skill_md_present": True,
        "frontmatter_valid": True,
        "references_resolve": True,
        "python_scripts_parse": True,
        "yaml_files_parse": True,
        "tree_within_limits": True,
        "files": [],
        "errors": [],
    }
    dirs = _entry_paths(root, paths)
    if not dirs:
        raise SkillRegistryError(prompts.SKILL_DIRECTORY_SET_EMPTY)
    errors: List[str] = []
    for skill_dir in dirs:
        skill_file = skill_dir / "SKILL.md"
        if not skill_file.is_file():
            result["skill_md_present"] = False
            errors.append(prompts.SKILL_MISSING_ENTRYPOINT.format(path=skill_dir.relative_to(root).as_posix()))
            continue
        try:
            metadata, body = _frontmatter(skill_file)
            front_name = _norm_name(metadata.get("name"))
            if front_name != expected_name:
                raise SkillRegistryError(prompts.SKILL_FRONTMATTER_NAME_MISMATCH.format(actual=front_name, expected=expected_name))
            description = str(metadata.get("description") or "").strip()
            if not description or len(description) > 1000:
                raise SkillRegistryError(prompts.SKILL_DESCRIPTION_LENGTH)
            if len(body.strip()) < 80:
                raise SkillRegistryError(prompts.SKILL_INSTRUCTIONS_TOO_SHORT)
        except SkillRegistryError as exc:
            result["frontmatter_valid"] = False
            errors.append(prompts.SKILL_DIAGNOSTIC.format(path=skill_file.relative_to(root).as_posix(), detail=exc))
            continue

        try:
            files = _tree_files(skill_dir)
        except SkillRegistryError as exc:
            result["tree_within_limits"] = False
            errors.append(str(exc))
            continue

        result["files"].extend(
            file_path.relative_to(root).as_posix() for file_path in files
        )
        for file_path in files:
            suffix = file_path.suffix.lower()
            if suffix == ".py":
                try:
                    ast.parse(file_path.read_text("utf-8"), filename=str(file_path))
                except (OSError, UnicodeError, SyntaxError) as exc:
                    result["python_scripts_parse"] = False
                    errors.append(prompts.SKILL_DIAGNOSTIC.format(path=file_path.relative_to(root).as_posix(), detail=exc))
            elif suffix in (".yaml", ".yml"):
                try:
                    load_yaml_document(file_path.read_text("utf-8"))
                except (OSError, UnicodeError, yaml.YAMLError, ValueError, RecursionError) as exc:
                    result["yaml_files_parse"] = False
                    errors.append(prompts.SKILL_DIAGNOSTIC.format(path=file_path.relative_to(root).as_posix(), detail=exc))
            if suffix in (".md", ".markdown"):
                try:
                    text = file_path.read_text("utf-8")
                except (OSError, UnicodeError) as exc:
                    result["references_resolve"] = False
                    errors.append(prompts.SKILL_DIAGNOSTIC.format(path=file_path.relative_to(root).as_posix(), detail=exc))
                    continue
                for link in _MD_LINK_RE.findall(text):
                    link_parts = link.strip().split(maxsplit=1)
                    if not link_parts:
                        continue
                    target = unquote(link_parts[0].split("#", 1)[0])
                    if not target or target.startswith(("http://", "https://", "mailto:", "tel:")):
                        continue
                    if target.startswith("#"):
                        continue
                    linked = (file_path.parent / target).resolve()
                    if not _inside(linked, skill_dir) or not linked.exists():
                        result["references_resolve"] = False
                        errors.append(prompts.SKILL_BROKEN_LOCAL_LINK.format(path=file_path.relative_to(root).as_posix(), link=link))

    result["errors"] = errors[:40]
    result["passed"] = all(
        result[key] for key in (
            "skill_md_present", "frontmatter_valid", "references_resolve",
            "python_scripts_parse", "yaml_files_parse", "tree_within_limits",
        )
    )
    return result


def complete(
    name: str,
    agent: str,
    evidence_file: str,
    *,
    root: Optional[Path] = None,
) -> Dict[str, Any]:
    base = project_root(root)
    skill_name = _norm_name(name)
    owner = str(agent or "").strip()[:100]
    evidence_path = (base / evidence_file).resolve()
    if not _inside(evidence_path, base) or not evidence_path.is_file():
        raise SkillRegistryError(prompts.SKILL_EVIDENCE_OUTSIDE_ROOT)
    try:
        evidence = load_yaml_document(evidence_path.read_text("utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError, ValueError, RecursionError) as exc:
        raise SkillRegistryError(prompts.SKILL_EVIDENCE_READ_FAILED.format(error=exc)) from exc
    if not isinstance(evidence, dict) or evidence.get("schema") != 1 or _norm_name(evidence.get("skill")) != skill_name:
        raise SkillRegistryError(prompts.SKILL_EVIDENCE_MAPPING)
    evidence_fingerprint = evidence.get("fingerprint")
    if not isinstance(evidence_fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", evidence_fingerprint):
        raise SkillRegistryError(prompts.SKILL_EVIDENCE_FINGERPRINT)
    checks = evidence.get("checks")
    if not isinstance(checks, dict):
        raise SkillRegistryError(prompts.SKILL_EVIDENCE_CHECKS_REQUIRED)
    missing = [key for key in REQUIRED_CHECKS if checks.get(key) is not True]
    if missing:
        raise SkillRegistryError(prompts.SKILL_EVIDENCE_CHECKS_FALSE.format(checks=", ".join(missing)))
    summary = " ".join(str(evidence.get("summary") or "").split())
    findings = evidence.get("findings")
    inspected = evidence.get("inspected_files")
    finding_texts = [" ".join(str(item).split()) for item in findings] if isinstance(findings, list) else []
    if not summary or len(summary) > 600 or len(finding_texts) < 3 or any(len(item) < 12 for item in finding_texts):
        raise SkillRegistryError(prompts.SKILL_EVIDENCE_FINDINGS_REQUIRED)
    if (not isinstance(inspected, list) or not inspected
            or any(not isinstance(item, str) or not item.strip() for item in inspected)
            or len({item.strip() for item in inspected if isinstance(item, str)}) != len(inspected)):
        raise SkillRegistryError(prompts.SKILL_EVIDENCE_FILES_REQUIRED)

    def operation(doc):
        entries = doc.setdefault("skills", {})
        entry = dict(entries.get(skill_name) or {})
        if entry.get("status") != "preparing" or str(entry.get("owner") or "") != owner:
            raise SkillRegistryError(prompts.SKILL_COMPLETION_OWNER_REQUIRED)
        if _parse_expiry(entry.get("lease_until")) <= _epoch():
            raise SkillRegistryError(prompts.SKILL_COMPLETION_LEASE_EXPIRED)
        paths = discover_skills(base).get(skill_name, [])
        if not paths:
            raise SkillRegistryError(prompts.SKILL_FILES_STILL_MISSING)
        before_validation = _fingerprint(_entry_paths(base, paths))
        mechanical = _mechanical_checks(base, paths, skill_name)
        current_paths = discover_skills(base).get(skill_name, [])
        after_validation = _fingerprint(_entry_paths(base, current_paths))
        if current_paths != paths or before_validation != after_validation:
            raise SkillRegistryError(prompts.SKILL_TREE_CHANGED)
        if evidence_fingerprint != before_validation:
            raise SkillRegistryError(prompts.SKILL_EVIDENCE_STALE_FINGERPRINT)
        if _parse_expiry(entry.get("lease_until")) <= _epoch():
            raise SkillRegistryError(prompts.SKILL_LEASE_EXPIRED_DURING_VALIDATION)
        expected_files = set(mechanical.get("files") or [])
        inspected_files = {item.strip() for item in inspected}
        if inspected_files != expected_files:
            missing_files = sorted(expected_files - inspected_files)
            extra_files = sorted(inspected_files - expected_files)
            raise SkillRegistryError(prompts.SKILL_EVIDENCE_FILES_MISMATCH.format(
                missing=missing_files[:20], extra=extra_files[:20]
            ))
        mechanical_record = {key: value for key, value in mechanical.items() if key != "files"}
        mechanical_record["file_count"] = len(expected_files)
        if not mechanical.get("passed"):
            entry.update({"status": "needs_preparation", "reason": "mechanical_validation_failed", "mechanical": mechanical_record})
            entry.pop("owner", None)
            entry.pop("lease_until", None)
            entries[skill_name] = entry
            return {"status": "rejected", "name": skill_name, "mechanical": mechanical_record}, True
        fingerprint = after_validation
        entry.update({
            "status": "ready",
            "source": entry.get("source") or "existing",
            "paths": paths,
            "fingerprint": fingerprint,
            "ready_fingerprint": fingerprint,
            "prepared_at": _now(),
            "prepared_by": owner,
            "preparation_summary": summary,
            "preparation_findings": [item[:160] for item in finding_texts[:5]],
            "inspected_file_count": len(inspected_files),
            "checks": {key: True for key in REQUIRED_CHECKS},
            "mechanical": mechanical_record,
        })
        for key in ("owner", "lease_until", "claim_fingerprint", "claimed_at", "reason"):
            entry.pop(key, None)
        entries[skill_name] = entry
        return {
            "status": "ready", "name": skill_name,
            "fingerprint": fingerprint,
            "message": prompts.SKILL_PREPARATION_COMPLETED_MESSAGE,
        }, True

    return _locked_update(base, operation, refresh_names=[skill_name])


def abandon(name: str, agent: str, reason: str, *, root: Optional[Path] = None) -> Dict[str, Any]:
    base = project_root(root)
    skill_name = _norm_name(name)
    owner = str(agent or "").strip()[:100]
    note = " ".join(str(reason or "").split())[:400]
    if not note:
        raise SkillRegistryError(prompts.SKILL_REASON_REQUIRED)

    def operation(doc):
        entry = dict(doc.setdefault("skills", {}).get(skill_name) or {})
        if entry.get("status") != "preparing" or str(entry.get("owner") or "") != owner:
            raise SkillRegistryError(prompts.SKILL_ABANDON_OWNER_REQUIRED)
        entry.update({"status": "needs_preparation", "reason": note, "last_attempt_at": _now()})
        for key in ("owner", "lease_until", "claim_fingerprint"):
            entry.pop(key, None)
        doc["skills"][skill_name] = entry
        return {"status": "needs_preparation", "name": skill_name, "reason": note}, True

    return _locked_update(base, operation, refresh_names=[skill_name])


def guard_file_write(path_value: str, agent: str, *, root: Optional[Path] = None) -> Optional[str]:
    """Refuse direct registry edits and skill edits without the owning lease."""
    base = project_root(root)
    raw = Path(str(path_value or ""))
    target = _lexical_path(raw if raw.is_absolute() else base / raw)
    try:
        target_resolved = target.resolve()
    except (OSError, RuntimeError):
        target_resolved = target
    registry = (base / ".agent" / "skills.yaml").resolve()
    if target == registry or target_resolved == registry or target == registry.with_suffix(".lock") or target_resolved == registry.with_suffix(".lock"):
        return prompts.SKILL_REGISTRY_RUNTIME_OWNED

    lexical_skill_name = _skill_name_from_path(base, target)
    resolved_skill_name = _skill_name_from_path(base, target_resolved)
    skill_name = lexical_skill_name or resolved_skill_name
    if not skill_name:
        if _has_skill_root_segment(target) or _has_skill_root_segment(target_resolved):
            return prompts.SKILL_WRITE_OUTSIDE_PROJECT
        return None
    if lexical_skill_name != resolved_skill_name:
        return prompts.SKILL_WRITE_ALIAS
    if _has_symlink_component(base, target):
        return prompts.SKILL_WRITE_SYMLINK
    if skill_name == BOOTSTRAP_SKILL:
        if _is_trusted_bootstrap_target(base, target):
            return prompts.SKILL_BOOTSTRAP_PROTECTED
        return prompts.SKILL_BOOTSTRAP_UNTRUSTED_WRITE
    owner = str(agent or "").strip()
    try:
        doc = _load_doc(registry)
    except SkillRegistryError as exc:
        return prompts.SKILL_WRITE_REGISTRY_ERROR.format(error=exc)
    entry = (doc.get("skills") or {}).get(skill_name) or {}
    if entry.get("status") != "preparing":
        return prompts.SKILL_WRITE_NOT_CLAIMED.format(name=skill_name, owner=owner or "<session-id>")
    if str(entry.get("owner") or "") != owner:
        return prompts.SKILL_WRITE_OTHER_OWNER.format(name=skill_name, owner=entry.get("owner") or "another agent")
    if _parse_expiry(entry.get("lease_until")) <= _epoch():
        return prompts.SKILL_WRITE_LEASE_EXPIRED.format(name=skill_name)
    return None


def guard_file_read(path_value: str, agent: str, *, root: Optional[Path] = None) -> Optional[str]:
    """Allow skill contents only to agents with a ready skill or its preparation lease."""
    base = project_root(root)
    raw = Path(str(path_value or ""))
    target = _lexical_path(raw if raw.is_absolute() else base / raw)
    try:
        target_resolved = target.resolve()
    except (OSError, RuntimeError):
        target_resolved = target
    lexical_skill_name = _skill_name_from_path(base, target)
    resolved_skill_name = _skill_name_from_path(base, target_resolved)
    skill_name = lexical_skill_name or resolved_skill_name
    if not skill_name:
        if _has_skill_root_segment(target) or _has_skill_root_segment(target_resolved):
            return prompts.SKILL_READ_OUTSIDE_PROJECT
        return None
    if lexical_skill_name != resolved_skill_name:
        return prompts.SKILL_READ_ALIAS
    if _has_symlink_component(base, target):
        return prompts.SKILL_READ_SYMLINK
    if skill_name == BOOTSTRAP_SKILL:
        for prefix in SKILL_ROOTS:
            bootstrap_dir = (base / prefix / BOOTSTRAP_SKILL).resolve()
            if _inside(target_resolved, bootstrap_dir) and _is_trusted_bootstrap_dir(bootstrap_dir):
                try:
                    if target_resolved in {item.resolve() for item in _tree_files(bootstrap_dir)}:
                        return None
                except (OSError, SkillRegistryError):
                    break
        return prompts.SKILL_BOOTSTRAP_UNTRUSTED_READ
    owner = str(agent or "").strip()
    try:
        current = status(root=base, name=skill_name)
    except (SkillRegistryError, OSError, ValueError) as exc:
        return prompts.SKILL_READ_REGISTRY_ERROR.format(error=exc)
    rows = current.get("skills") or []
    entry = rows[0] if rows else {}
    readable_paths: set[Path] = set()
    try:
        for rel in entry.get("paths") or []:
            skill_dir = _safe_skill_path(base, rel)
            readable_paths.update(item.resolve() for item in _tree_files(skill_dir))
    except (OSError, SkillRegistryError) as exc:
        return prompts.SKILL_READ_TREE_ERROR.format(error=exc)
    if target_resolved not in readable_paths:
        return prompts.SKILL_READ_UNTRACKED
    if entry.get("status") == "ready" and entry.get("ready_fingerprint") == entry.get("fingerprint"):
        return None
    if (entry.get("status") == "preparing"
            and str(entry.get("owner") or "") == owner
            and _parse_expiry(entry.get("lease_until")) > _epoch()):
        return None
    if entry.get("status") == "preparing":
        return prompts.SKILL_READ_PREPARING.format(name=skill_name, owner=entry.get("owner") or "another agent")
    return prompts.SKILL_READ_NOT_READY.format(name=skill_name, status=entry.get("status") or "unknown")


_SHELL_REGISTRY_PATH_RE = re.compile(r"(?<![A-Za-z0-9_.-])\.agent/skills\.(?:yaml|lock)(?![A-Za-z0-9_.-])")
_SHELL_RUNTIME_GUARD_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])\.agent[\\/]src[\\/]jinx[\\/]skill_registry\.py(?![A-Za-z0-9_.-])"
)
_SHELL_SKILL_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(?P<root>\.agents[\\/]skills|\.claude[\\/]skills)(?:[\\/](?P<name>[A-Za-z0-9][A-Za-z0-9._-]*))?"
)
_SHELL_PATH_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(?P<path>(?:[A-Za-z]:[\\/]|/|\./|\.\./)?(?:[A-Za-z0-9._-]+[\\/])+[A-Za-z0-9._-]+)"
)
_SHELL_READ_ONLY_COMMANDS = frozenset((
    "cat", "head", "tail", "less", "more", "grep", "rg", "wc", "stat",
    "file", "sha256sum", "shasum", "md5sum", "ls", "du", "cmp", "diff",
))


def _shell_command_is_read_only(command: str) -> bool:
    """Allow only one simple, well-known read command to bypass the write lease gate."""
    text = str(command or "").strip()
    if not text or "\n" in text or "\r" in text:
        return False
    if any(token in text for token in (";", "&&", "||", "|", ">", "<", "`", "$(", "${")):
        return False
    try:
        argv = shlex.split(text, posix=True)
    except ValueError:
        return False
    if not argv:
        return False
    executable = Path(argv[0]).name.lower()
    return executable in _SHELL_READ_ONLY_COMMANDS


def _safe_skill_validator_target(script: str, root: Path) -> Optional[Path]:
    """Recognize the bundled read-only validator, never an arbitrary Python script."""
    try:
        segments = _shell_segments(script)
    except ValueError:
        return None
    if len(segments) != 1:
        return None
    argv = segments[0]
    if len(argv) != 3:
        return None
    executable = Path(argv[0]).name.casefold()
    if not re.fullmatch(r"(?:python|python3|py)(?:\d+(?:\.\d+)*)?", executable):
        return None
    validator = Path(argv[1])
    validator = _lexical_path(validator if validator.is_absolute() else root / validator)
    trusted = {
        _lexical_path(root / prefix / "skill-creator" / "scripts" / "quick_validate.py")
        for prefix in SKILL_ROOTS
    }
    if validator not in trusted or not validator.is_file() or validator.is_symlink():
        return None
    target = Path(argv[2])
    target = _lexical_path(target if target.is_absolute() else root / target)
    for prefix in SKILL_ROOTS:
        try:
            relative = target.relative_to(_lexical_path(root / prefix))
        except ValueError:
            continue
        if len(relative.parts) == 1 and not target.is_symlink():
            return target
    return None


def _skill_claim_command_status(
    script: str, agent: str, *, root: Optional[Path] = None,
) -> Tuple[bool, bool, Optional[str]]:
    """Classify the one shell command allowed to establish a skill's first read lease.

    Returns ``(recognized, permitted, refusal)``. Recognition is tied to an actual argv token resolving to the
    installed entry script; a grep/search command that merely mentions the example string is not intercepted. A
    recognized but malformed or cross-session invocation is refused rather than falling through to the generic
    mutating-shell path.
    """
    text = str(script or "").strip()
    if not text:
        return False, False, None
    base = project_root(root)
    expected = (base / ".agent" / "jinx.py").resolve()
    try:
        argv = shlex.split(text, posix=(os.name != "nt"))
    except ValueError:
        # An unbalanced quote around a direct claim invocation is not eligible for the bootstrap exception.
        hint = text.replace("\\", "/")
        if re.search(r"(?i)(?:^|\s)\S*python\S*\s+\S*\.agent/jinx\.py\s+--skills\s+claim(?:\s|$)", hint):
            return True, False, prompts.SKILL_CLAIM_COMMAND_REFUSED
        return False, False, None
    if not argv:
        return False, False, None

    entry_positions: List[int] = []
    for index, token in enumerate(argv[:-2]):
        try:
            entry = Path(token)
            if not entry.is_absolute():
                entry = base / entry
            if entry.resolve() == expected and argv[index + 1:index + 3] == ["--skills", "claim"]:
                entry_positions.append(index)
        except (OSError, RuntimeError, ValueError):
            continue
    if not entry_positions:
        return False, False, None

    # The command must be exactly: interpreter, installed entry script, --skills, claim, arguments.
    if len(entry_positions) != 1 or entry_positions[0] != 1:
        return True, False, prompts.SKILL_CLAIM_COMMAND_REFUSED
    if any(token in text for token in ("\n", "\r", ";", "&&", "||", "|", ">", "<", "`", "$(", "${")):
        return True, False, prompts.SKILL_CLAIM_COMMAND_REFUSED
    executable = re.split(r"[\\/]", argv[0])[-1].casefold()
    executable = executable[:-4] if executable.endswith(".exe") else executable
    if not re.fullmatch(r"(?:python(?:3(?:\.\d+)?)?|py)", executable):
        return True, False, prompts.SKILL_CLAIM_COMMAND_REFUSED

    class _ClaimParser(argparse.ArgumentParser):
        def error(self, message):
            raise ValueError(message)

    parser = _ClaimParser(add_help=False, allow_abbrev=False)
    parser.add_argument("name")
    parser.add_argument("--agent", required=True)
    parser.add_argument(
        "--source", default="existing",
        choices=("existing", "user", "downloaded", "created", "bundled", "unknown"),
    )
    parser.add_argument("--path", default=None)
    parser.add_argument("--lease", type=int, default=DEFAULT_LEASE_SECONDS)
    try:
        args = parser.parse_args(argv[4:])
        _norm_name(args.name)
    except (SystemExit, ValueError, SkillRegistryError):
        return True, False, prompts.SKILL_CLAIM_COMMAND_REFUSED
    if str(args.agent).strip() != str(agent or "").strip():
        return True, False, prompts.SKILL_CLAIM_COMMAND_REFUSED
    return True, True, None


def is_skill_claim_command(script: str, agent: str, *, root: Optional[Path] = None) -> bool:
    """Whether ``script`` is the exact standalone claim command for this active session."""
    recognized, permitted, _refusal = _skill_claim_command_status(script, agent, root=root)
    return recognized and permitted


def _shell_segments(script: str) -> List[List[str]]:
    """Tokenize shell commands, respecting line comments and quoted search text."""
    segments: List[List[str]] = []
    # Parse one physical line at a time so a comment cannot consume commands on
    # the next line. Newlines are command separators in the host shell; a quoted
    # multiline command is rejected as malformed rather than guessed at.
    for line in str(script or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        lexer = shlex.shlex(line, posix=(os.name != "nt"), punctuation_chars=";&|<>")
        lexer.whitespace_split = True
        lexer.commenters = "#"
        current: List[str] = []
        for token in lexer:
            if token and all(char in ";&|<>" for char in token):
                if current:
                    segments.append(current)
                    current = []
            else:
                current.append(token)
        if current:
            segments.append(current)
    return segments


def _unwrap_shell_argv(argv: Sequence[str]) -> List[str]:
    """Remove harmless env/command prefixes and leading shell assignments."""
    tokens = list(argv)
    while tokens:
        executable = Path(tokens[0]).name.casefold()
        if executable.endswith((".cmd", ".exe", ".bat")):
            executable = executable.rsplit(".", 1)[0]
        if executable == "env":
            tokens = tokens[1:]
            while tokens:
                item = tokens[0]
                if item == "--":
                    tokens = tokens[1:]
                    break
                if item in ("-i", "--ignore-environment"):
                    tokens = tokens[1:]
                elif item in ("-u", "--unset", "-C", "--chdir"):
                    tokens = tokens[2:] if len(tokens) > 1 else []
                elif item.startswith(("--unset=", "--chdir=")) or re.match(r"^-C.+", item):
                    tokens = tokens[1:]
                elif re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", item):
                    tokens = tokens[1:]
                else:
                    break
            continue
        if executable == "command":
            tokens = tokens[1:]
            while tokens and tokens[0] in ("-p", "-v", "-V"):
                tokens = tokens[1:]
            if tokens[:1] == ["--"]:
                tokens = tokens[1:]
            continue
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tokens[0]):
            tokens = tokens[1:]
            continue
        break
    return tokens


def _skill_install_target(script: str) -> Tuple[bool, Optional[str]]:
    """Recognize Skills CLI installers; permit only the standalone latest-tag command."""
    text = str(script or "").strip()
    if not text:
        return False, None
    try:
        segments = _shell_segments(text)
    except ValueError:
        return False, None

    install_segments: List[Tuple[List[str], List[str]]] = []
    install_actions = ("add", "install", "download")
    for segment in segments:
        argv = _unwrap_shell_argv(segment)
        if not argv:
            continue
        executable = Path(argv[0]).name.casefold()
        if executable.endswith((".cmd", ".exe", ".bat")):
            executable = executable.rsplit(".", 1)[0]

        if executable == "npx":
            # Detect bare, pinned and floating-tag Skills CLI invocations so that
            # unsupported spellings fail closed instead of bypassing this guard.
            for index in range(1, len(argv) - 1):
                package_token = argv[index]
                if (
                    package_token == "skills" or package_token.startswith("skills@")
                ) and argv[index + 1] in install_actions:
                    install_segments.append((segment, argv))
                    break
        elif executable in ("skills", "clawhub", "skillhub") and len(argv) >= 2 \
                and argv[1] in install_actions:
            install_segments.append((segment, argv))

    if not install_segments:
        return False, None
    # Only the exact standalone latest-tag npx invocation is allowed. A shell
    # composition, wrapper, second command or alternative CLI is refused.
    if len(segments) != 1 or len(install_segments) != 1:
        return True, None
    original, argv = install_segments[0]
    if original != argv or len(argv) != 7:
        return True, None
    executable = Path(argv[0]).name.casefold()
    if executable.endswith((".cmd", ".exe", ".bat")):
        executable = executable.rsplit(".", 1)[0]
    expected_prefix = ["--yes", "--prefer-online", SKILLS_CLI_PACKAGE, "add"]
    if (executable != "npx" or argv[1:5] != expected_prefix
            or argv[6] not in ("-y", "--yes")):
        return True, None
    package = re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+@([A-Za-z0-9._-]+)", argv[5])
    if not package:
        return True, None
    try:
        return True, _norm_name(package.group(1))
    except SkillRegistryError:
        return True, None


def _skill_install_permitted(name: str, agent: str, *, root: Path) -> bool:
    """A downloaded skill can be installed only under its live preparation lease."""
    try:
        payload = status(root=root, name=name)
    except (OSError, SkillRegistryError):
        return False
    rows = payload.get("skills") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
        return False
    entry = rows[0]
    paths = entry.get("paths") if isinstance(entry.get("paths"), list) else []
    return bool(
        entry.get("status") == "preparing"
        and entry.get("source") == "downloaded"
        and str(entry.get("owner") or "") == str(agent or "")
        and paths == [".agents/skills/%s" % name]
        and _parse_expiry(entry.get("lease_until")) > _epoch()
    )


def guard_shell_command(script: str, agent: str, *, root: Optional[Path] = None) -> Optional[str]:
    """Screen explicit shell access to a skill tree before the shell is dispatched."""
    command = str(script or "")
    base = project_root(root)
    recognized_claim, permitted_claim, claim_refusal = _skill_claim_command_status(command, agent, root=base)
    if recognized_claim:
        return None if permitted_claim else claim_refusal
    install_command, install_name = _skill_install_target(command)
    if install_command:
        try:
            install_argv = shlex.split(command, posix=(os.name != "nt"))
        except ValueError:
            install_argv = []
        executable = Path(install_argv[0]) if install_argv else None
        if executable is not None and (executable.is_absolute() or "/" in str(executable).replace("\\", "/")):
            executable_path = _lexical_path(executable if executable.is_absolute() else base / executable)
            if _skill_name_from_path(base, executable_path) or _has_named_skill_root_segment(executable_path):
                return prompts.SKILL_SHELL_OUTSIDE_PROJECT
        if install_name and _skill_install_permitted(install_name, agent, root=base):
            return None
        return prompts.SKILL_DOWNLOAD_REFUSED
    # Unknown shell tools fail closed: only a single allowlisted read command
    # is treated as read-only. A command that could mutate a ready skill must
    # hold the exclusive preparation lease, which ready entries do not grant.
    validator_target = _safe_skill_validator_target(command, base)
    read_only = _shell_command_is_read_only(command) or validator_target is not None
    mutating = not read_only
    try:
        shell_argv = shlex.split(command, posix=True)
    except ValueError:
        shell_argv = []
    shell_executable = Path(shell_argv[0]).name.casefold() if shell_argv else ""
    recursive_directory_read = shell_executable in ("grep", "rg", "diff", "ls") and any(
        option in ("-r", "-R", "--recursive") or
        (option.startswith("-") and not option.startswith("--") and "R" in option[1:])
        for option in shell_argv[1:]
    )
    if _SHELL_REGISTRY_PATH_RE.search(command):
        return prompts.SKILL_SHELL_REGISTRY_REFUSED
    if mutating and _SHELL_RUNTIME_GUARD_RE.search(command):
        return prompts.SKILL_SHELL_RUNTIME_REFUSED
    # Resolve explicit path-like arguments as well: otherwise `cat docs/alias/SKILL.md`
    # could bypass the canonical skill or runtime-state boundary via a symlink.
    registry_targets = {
        (base / ".agent" / "skills.yaml").resolve(),
        (base / ".agent" / "skills.lock").resolve(),
    }
    runtime_guard = (base / ".agent" / "src" / "jinx" / "skill_registry.py").resolve()
    for path_match in _SHELL_PATH_TOKEN_RE.finditer(command):
        token_path = Path(path_match.group("path").replace("\\", "/"))
        candidate = _lexical_path(token_path if token_path.is_absolute() else base / token_path)
        try:
            resolved = candidate.resolve()
        except (OSError, RuntimeError):
            continue
        if candidate in registry_targets or resolved in registry_targets:
            return prompts.SKILL_SHELL_REGISTRY_REFUSED
        if mutating and (candidate == runtime_guard or resolved == runtime_guard):
            return prompts.SKILL_SHELL_RUNTIME_REFUSED
        lexical_name = _skill_name_from_path(base, candidate)
        resolved_name = _skill_name_from_path(base, resolved)
        if resolved_name and lexical_name != resolved_name:
            return prompts.SKILL_SHELL_ALIAS_REFUSED
        if (_has_named_skill_root_segment(candidate) or _has_named_skill_root_segment(resolved)) and (
            not _inside(candidate, base) or not lexical_name
        ):
            return prompts.SKILL_SHELL_OUTSIDE_PROJECT
        if lexical_name:
            # A ready skill grants read access only to files included in its
            # verified fingerprint. Checking SKILL.md as a proxy for every
            # shell path would let `cat skill/node_modules/...` bypass the
            # exact-path gate used by file_read. Directories are only listable
            # at the skill root; nested/ignored directories are not audited
            # filesystem objects and therefore fail closed.
            guarded_path = candidate
            if read_only and candidate.is_dir():
                if validator_target is not None and candidate == validator_target:
                    guarded_path = candidate / "SKILL.md"
                else:
                    try:
                        relative_dir = candidate.relative_to(base)
                    except ValueError:
                        return prompts.SKILL_SHELL_OUTSIDE_PROJECT
                    skill_root_listing = (
                        len(relative_dir.parts) == 3
                        and relative_dir.parts[0] in (".agents", ".claude")
                        and relative_dir.parts[1] == "skills"
                        and shell_executable == "ls"
                        and not recursive_directory_read
                    )
                    if skill_root_listing:
                        guarded_path = candidate / "SKILL.md"
                    else:
                        return prompts.SKILL_READ_UNTRACKED
            try:
                guarded_relative = guarded_path.relative_to(base).as_posix()
            except ValueError:
                return prompts.SKILL_SHELL_OUTSIDE_PROJECT
            reason = (
                guard_file_read(guarded_relative, agent, root=base)
                if read_only else guard_file_write(guarded_relative, agent, root=base)
            )
            if reason:
                return reason

    matches = list(_SHELL_SKILL_PATH_RE.finditer(command))
    if not matches:
        return None
    checked = set()
    for match in matches:
        name = match.group("name")
        if not name:
            return prompts.SKILL_SHELL_NAME_REQUIRED
        try:
            skill_name = _norm_name(name)
        except SkillRegistryError:
            return prompts.SKILL_SHELL_INVALID_PATH
        key = (skill_name, mutating)
        if key in checked:
            continue
        checked.add(key)
        relative = "%s/%s/SKILL.md" % (match.group("root").replace("\\", "/"), skill_name)
        reason = (
            guard_file_write(relative, agent, root=root) if mutating
            else guard_file_read(relative, agent, root=root)
        )
        if reason:
            return reason
    return None


def _print_yaml(value: Any) -> None:
    print(yaml.safe_dump(value, allow_unicode=True, sort_keys=False, default_flow_style=False), end="")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="jinx --skills", description="Shared YAML registry and preparation gate for project skills.")
    sub = parser.add_subparsers(dest="command", required=True)

    status_parser = sub.add_parser("status", help=prompts.SKILL_STATUS_HELP)
    status_parser.add_argument("name", nargs="?", help=prompts.SKILL_STATUS_NAME_HELP)
    inspect_parser = sub.add_parser("inspect", help=prompts.SKILL_INSPECT_HELP)
    inspect_parser.add_argument("name")

    claim_parser = sub.add_parser("claim", help=prompts.SKILL_HELP_CLAIM)
    claim_parser.add_argument("name")
    claim_parser.add_argument("--agent", required=True, help=prompts.SKILL_HELP_AGENT)
    claim_parser.add_argument("--source", default="existing", choices=("existing", "user", "downloaded", "created", "bundled", "unknown"))
    claim_parser.add_argument("--path", default=None, help=prompts.SKILL_HELP_PATH_ARG)
    claim_parser.add_argument("--lease", type=int, default=DEFAULT_LEASE_SECONDS)

    complete_parser = sub.add_parser("complete", help=prompts.SKILL_HELP_COMPLETE)
    complete_parser.add_argument("name")
    complete_parser.add_argument("--agent", required=True)
    complete_parser.add_argument("--evidence", required=True, help=prompts.SKILL_EVIDENCE_HELP)

    abandon_parser = sub.add_parser("abandon", help=prompts.SKILL_HELP_ABANDON)
    abandon_parser.add_argument("name")
    abandon_parser.add_argument("--agent", required=True)
    abandon_parser.add_argument("--reason", required=True)

    path_parser = sub.add_parser("path", help=prompts.SKILL_HELP_PATH)

    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command in ("status", "inspect"):
            result = status(name=args.name if args.command == "status" else args.name)
        elif args.command == "claim":
            result = claim(args.name, args.agent, source=args.source, path=args.path, lease_seconds=args.lease)
        elif args.command == "complete":
            result = complete(args.name, args.agent, args.evidence)
        elif args.command == "abandon":
            result = abandon(args.name, args.agent, args.reason)
        elif args.command == "path":
            print(prompts.SKILL_REGISTRY_PATH)
            return 0
        else:
            parser.error("unknown command")
            return 2
        _print_yaml(result)
        return 0 if result.get("status") not in ("busy", "rejected") else 2
    except (SkillRegistryError, OSError, ValueError) as exc:
        _print_yaml({"status": "error", "error": str(exc)})
        return 1


__all__ = [
    "BOOTSTRAP_SKILL", "REQUIRED_CHECKS", "REGISTRY_PATH", "SkillRegistryError",
    "TRUSTED_BOOTSTRAP_FINGERPRINT",
    "abandon", "claim", "complete", "discover_skills", "guard_file_read",
    "guard_file_write", "guard_shell_command", "is_skill_claim_command", "main", "status",
]
