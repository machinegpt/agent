# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX End User License Agreement.
# ==============================================================================
"""Fingerprint-verified project file reuse for JINX agents.

A successful editor ``file_read`` seeds a bounded, project-local snapshot cache.
A later exact ``--context-cache-read`` command may return that snapshot without
asking the editor to send the same file again. Every hit re-hashes the current
file and the cached blob; changed, missing, unsafe, oversized or non-text files
fail closed and require the normal editor read path.

The cache is an optimization, never an authority source. It stores only regular
UTF-8 project files that an agent has already read, excludes secret/runtime
paths, and leaves source files untouched. A cache hit is also recorded as the
current round's read fingerprint so the existing stale-write and lease guards
remain effective.
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from . import prompts
from .timeutil import utc_now_iso
from .config import (
    FILE_CACHE_MAX_FILE_BYTES as MAX_FILE_BYTES,
    FILE_CACHE_MAX_TOTAL_BYTES as MAX_TOTAL_BYTES,
    FILE_CACHE_MAX_ENTRIES as MAX_ENTRIES,
    FILE_CACHE_LOCK_TIMEOUT_S as LOCK_TIMEOUT,
    FILE_CACHE_MAP_DEFAULT_LINES,
)
from .locking import process_lock
from .fileops import replace_file
from .state import atomic_write_yaml
from .yamlutil import load_yaml_document


SCHEMA = 1

_SKIP_DIRS = frozenset((
    ".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__",
    ".tox", ".mypy_cache", ".ruff_cache", ".pytest_cache", "dist", "build",
    "coverage", "context-cache",
))
_SKIP_AGENT_DIRS = frozenset(("ipc", ".selfpatch_baseline", "knowledge", "lessons"))
_SECRET_COMPONENT = re.compile(
    r"(?:^|[._-])(?:secret|secrets|credential|credentials|token|tokens|password|passwd|private|"
    r"id_rsa|id_ed25519|service_account)(?:[._-]|$)", re.IGNORECASE,
)
_SECRET_SUFFIXES = frozenset((".pem", ".key", ".p12", ".pfx", ".kdbx", ".keystore", ".jks"))
_SECRET_NAMES = frozenset((".env", ".npmrc", ".pypirc", "credentials", "credentials.json", "secrets.yaml", "secrets.yml"))
_SECRET_CONTENT_PATTERNS = tuple(re.compile(pattern, re.IGNORECASE | re.MULTILINE) for pattern in (
    r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----",
    r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    r"\bgh[pousr]_[A-Za-z0-9]{24,}\b",
    r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b",
    r"\bsk-[A-Za-z0-9_-]{24,}\b",
    r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b",
    r"\bBearer\s+[A-Za-z0-9._~+/-]{20,}\b",
    r"^\s*(?:(?:export|const|let|var|set)\s+)?[A-Za-z_][A-Za-z0-9_.-]*(?:api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|password|passwd|secret|token)\s*[:=]\s*(['\"]?)(?!your[_ -]|example|changeme|placeholder|replace[_ -]|xxx)([A-Za-z0-9_./+=-]{20,})\1\s*;?\s*$",
    r"^\s*(?:api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|password|passwd|secret|token)\s*[:=]\s*(['\"]?)(?!your[_ -]|example|changeme|placeholder|replace[_ -]|xxx)([A-Za-z0-9_./+=-]{20,})\1\s*;?\s*$",
))
_MARKER = "JINX_CACHE_HIT"


def _root(path: Optional[Path | str]) -> Path:
    if path is not None:
        return Path(path).resolve()
    env = os.environ.get("JINX_PROJECT_ROOT")
    if env:
        return Path(env).resolve()
    from .state import AGENT_DIR
    return AGENT_DIR.parent.resolve()


def _cache_dir(root: Path) -> Path:
    return root / ".agent" / "context-cache"


def _storage_is_safe(root: Path) -> bool:
    """Reject symlinked runtime/cache locations; snapshots must stay project-local."""
    candidates = (
        root / ".agent",
        root / ".agent" / "context-cache",
        root / ".agent" / "context-cache" / "blobs",
        root / ".agent" / "context-cache" / "index.yaml",
        root / ".agent" / "context-cache" / "index.lock",
    )
    return not any(path.is_symlink() for path in candidates)


def _contains_secret_material(text: str) -> bool:
    return any(pattern.search(text) for pattern in _SECRET_CONTENT_PATTERNS)


def _index_path(root: Path) -> Path:
    return _cache_dir(root) / "index.yaml"


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _safe_target(root: Path, raw_path: str) -> Tuple[Optional[Path], Optional[str], str]:
    """Resolve a regular project file and reject secrets, symlinks and runtime data."""
    if not _storage_is_safe(root):
        return None, None, "cache-storage-symlink"
    value = str(raw_path or "").strip()
    if not value:
        return None, None, "empty"
    try:
        supplied = Path(value)
        lexical = supplied if supplied.is_absolute() else root / supplied
        lexical = Path(os.path.abspath(str(lexical)))
        rel_path = lexical.relative_to(root)
        if not rel_path.parts:
            return None, None, "root"
        # Do not let a path component redirect the cache outside the project.
        cursor = root
        for part in rel_path.parts:
            cursor = cursor / part
            if cursor.is_symlink():
                return None, None, "symlink"
        resolved = lexical.resolve(strict=True)
        if not _inside(resolved, root) or not resolved.is_file():
            return None, None, "outside-or-not-file"
        rel = rel_path.as_posix()
    except (OSError, RuntimeError, ValueError, TypeError):
        return None, None, "unresolvable"

    parts = tuple(p.casefold() for p in Path(rel).parts)
    name = Path(rel).name.casefold()
    if any(part in _SKIP_DIRS for part in parts):
        return None, None, "generated-or-vendored"
    if len(parts) >= 2 and parts[0] == ".agent" and parts[1] in _SKIP_AGENT_DIRS:
        return None, None, "runtime-state"
    if any(part.startswith(".env") for part in parts):
        return None, None, "secret"
    if name in _SECRET_NAMES or Path(name).suffix in _SECRET_SUFFIXES:
        return None, None, "secret"
    if any(_SECRET_COMPONENT.search(part) for part in parts):
        return None, None, "secret"
    return resolved, rel, "ok"


def _load_index(root: Path) -> Dict[str, Any]:
    if not _storage_is_safe(root):
        return {"schema": SCHEMA, "entries": {}}
    try:
        doc = load_yaml_document(_index_path(root).read_text(encoding="utf-8")) or {}
    except (OSError, UnicodeError, yaml.YAMLError):
        doc = {}
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA or not isinstance(doc.get("entries"), dict):
        return {"schema": SCHEMA, "entries": {}}
    return doc


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        replace_file(temp, path)
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass


def _prune(root: Path, entries: Dict[str, Any]) -> Dict[str, Any]:
    ordered = sorted(
        ((str(path), item) for path, item in entries.items() if isinstance(item, dict)),
        key=lambda pair: str(pair[1].get("cached_at") or ""), reverse=True,
    )
    kept: Dict[str, Any] = {}
    used = 0
    for path, item in ordered:
        try:
            size = max(0, int(item.get("size") or 0))
        except (TypeError, ValueError):
            continue
        if len(kept) >= MAX_ENTRIES or used + size > MAX_TOTAL_BYTES:
            continue
        kept[path] = item
        used += size
    return kept


def read_payload_text(result: Any) -> Optional[str]:
    """Extract an unambiguous single text payload from a successful file_read result."""
    content = result.get("content") if isinstance(result, dict) else None
    if isinstance(content, str):
        return content
    if isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict):
        block = content[0]
        if block.get("type", "text") == "text" and isinstance(block.get("text"), str):
            return block["text"]
    return None


def capture_path(
    root: Optional[Path | str], raw_path: str, *, observed_content: Optional[str] = None,
) -> Dict[str, Any]:
    """Cache only when the successful editor payload exactly matches current disk text."""
    base = _root(root)
    target, rel, reason = _safe_target(base, raw_path)
    if target is None or rel is None:
        return {"status": "skipped", "reason": reason}
    try:
        before = target.stat()
        if before.st_size > MAX_FILE_BYTES:
            return {"status": "skipped", "reason": "too-large", "size": before.st_size}
        raw = target.read_bytes()
        after = target.stat()
    except OSError:
        return {"status": "skipped", "reason": "unreadable"}
    if (before.st_size, before.st_mtime_ns, getattr(before, "st_ino", 0)) != (
        after.st_size, after.st_mtime_ns, getattr(after, "st_ino", 0),
    ):
        return {"status": "skipped", "reason": "changed-during-capture"}
    if len(raw) > MAX_FILE_BYTES or b"\x00" in raw:
        return {"status": "skipped", "reason": "binary-or-too-large", "size": len(raw)}
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return {"status": "skipped", "reason": "non-utf8"}
    if observed_content is None or observed_content != text:
        return {"status": "skipped", "reason": "read-payload-does-not-match-disk"}
    if _contains_secret_material(text):
        return {"status": "skipped", "reason": "secret-content"}

    if not _storage_is_safe(base):
        return {"status": "skipped", "reason": "cache-storage-symlink"}
    digest = hashlib.sha256(raw).hexdigest()
    directory = _cache_dir(base)
    blob = directory / "blobs" / (digest + ".txt")
    lock_path = directory / "index.lock"
    with process_lock(lock_path, timeout=LOCK_TIMEOUT) as held:
        if not held:
            return {"status": "busy", "reason": "lock-timeout"}
        try:
            if blob.is_symlink():
                return {"status": "skipped", "reason": "cache-blob-symlink"}
            if not blob.is_file():
                _atomic_bytes(blob, raw)
            index = _load_index(base)
            entries = dict(index.get("entries") or {})
            entries[rel] = {
                "sha256": digest,
                "blob": blob.name,
                "size": len(raw),
                "lines": len(text.splitlines()),
                "cached_at": utc_now_iso(),
                "mtime_ns": int(after.st_mtime_ns),
            }
            entries = _prune(base, entries)
            atomic_write_yaml(_index_path(base), {"schema": SCHEMA, "entries": entries})
            # Unreferenced blobs are harmless but bounded storage should stay bounded.
            referenced = {str(item.get("blob")) for item in entries.values() if isinstance(item, dict)}
            for old_blob in (directory / "blobs").glob("*.txt"):
                if old_blob.name not in referenced:
                    try:
                        old_blob.unlink()
                    except OSError:
                        pass
        except (OSError, ValueError, TypeError):
            return {"status": "skipped", "reason": "cache-write-failed"}
    return {"status": "cached", "path": rel, "sha256": digest, "size": len(raw)}


def seed_path(root: Optional[Path | str], raw_path: str) -> Dict[str, Any]:
    """Seed a trusted, already-installed project file into the bounded snapshot cache.

    This is used by the installer for the compact settings skill and its source
    catalog. The normal path still applies every path, size, encoding, symlink,
    fingerprint and secret-content check used for editor-read captures.
    """
    base = _root(root)
    target, rel, reason = _safe_target(base, raw_path)
    if target is None or rel is None:
        return {"status": "skipped", "reason": reason}
    try:
        observed = target.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return {"status": "skipped", "reason": "unreadable"}
    return capture_path(base, rel, observed_content=observed)


def _entry(root: Path, raw_path: str, *, verify_blob: bool = True) -> Dict[str, Any]:
    target, rel, reason = _safe_target(root, raw_path)
    if target is None or rel is None:
        return {"status": "excluded", "reason": reason}
    index = _load_index(root)
    item = (index.get("entries") or {}).get(rel)
    if not isinstance(item, dict):
        return {"status": "miss", "path": rel}
    try:
        current = target.read_bytes()
        digest = hashlib.sha256(current).hexdigest()
        current_text = current.decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return {"status": "stale", "path": rel, "reason": "source-missing-or-non-utf8"}
    if _contains_secret_material(current_text):
        return {"status": "excluded", "path": rel, "reason": "secret-content"}
    expected = str(item.get("sha256") or "")
    if not expected or digest != expected:
        return {"status": "stale", "path": rel, "reason": "fingerprint-changed"}
    blob_name = str(item.get("blob") or "")
    if not re.fullmatch(r"[0-9a-f]{64}\.txt", blob_name):
        return {"status": "corrupt", "path": rel, "reason": "invalid-blob-name"}
    if not _storage_is_safe(root):
        return {"status": "corrupt", "path": rel, "reason": "cache-storage-symlink"}
    blob = _cache_dir(root) / "blobs" / blob_name
    if blob.is_symlink():
        return {"status": "corrupt", "path": rel, "reason": "cache-blob-symlink"}
    try:
        data = blob.read_bytes()
    except OSError:
        return {"status": "corrupt", "path": rel, "reason": "blob-missing"}
    if hashlib.sha256(data).hexdigest() != expected:
        return {"status": "corrupt", "path": rel, "reason": "blob-fingerprint-mismatch"}
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return {"status": "corrupt", "path": rel, "reason": "blob-not-utf8"}
    return {"status": "hit", "path": rel, "sha256": expected, "size": len(data), "text": text, "entry": item}


def read_cached(
    root: Optional[Path | str], raw_path: str,
    start_line: Optional[int] = None, end_line: Optional[int] = None,
) -> Dict[str, Any]:
    """Return cached text only when source and blob fingerprints still agree."""
    base = _root(root)
    result = _entry(base, raw_path)
    if result.get("status") != "hit":
        return result
    lines = str(result["text"]).splitlines(keepends=True)
    total = len(lines)
    first = 1 if start_line is None else int(start_line)
    last = max(first, total) if end_line is None and total == 0 else (total if end_line is None else int(end_line))
    if first < 1 or last < first or (total > 0 and first > total) or (total == 0 and (start_line is not None or end_line is not None)):
        return {"status": "invalid-range", "path": result["path"], "lines": total}
    result["text"] = "".join(lines[first - 1:last])
    result["start_line"] = first
    result["end_line"] = min(last, total)
    result["total_lines"] = total
    return result


@dataclass(frozen=True)
class CacheReadCommand:
    path: str
    start_line: Optional[int] = None
    end_line: Optional[int] = None


def looks_like_cache_read_command(script: str) -> bool:
    return "--context-cache-read" in str(script or "")


def parse_cache_read_command(script: str, root: Optional[Path | str] = None) -> Optional[CacheReadCommand]:
    """Accept only a single exact JINX cache-read invocation; no shell composition."""
    text = str(script or "").strip()
    if not text or "\n" in text or "\r" in text or any(token in text for token in (";", "&&", "||", "|", ">", "<", "`", "$(", "${")):
        return None
    try:
        argv = shlex.split(text, posix=(os.name != "nt"))
    except ValueError:
        return None
    if len(argv) < 4:
        return None
    executable = Path(argv[0]).name.casefold()
    if executable not in ("python", "python3", "py", "python.exe", "python3.exe"):
        return None
    base = _root(root)
    entry = Path(argv[1])
    entry_path = entry if entry.is_absolute() else base / entry
    try:
        if entry_path.resolve(strict=True) != (base / ".agent" / "jinx.py").resolve(strict=True):
            return None
    except (OSError, RuntimeError):
        return None
    if argv[2] != "--context-cache-read":
        return None
    path = argv[3]
    if not path or Path(path).is_absolute() or path.startswith("-"):
        return None
    start = end = None
    rest = argv[4:]
    if len(rest) % 2:
        return None
    for flag, value in zip(rest[::2], rest[1::2]):
        if flag not in ("--context-cache-start-line", "--context-cache-end-line") or not value.isdigit():
            return None
        number = int(value)
        if number < 1:
            return None
        if flag == "--context-cache-start-line":
            if start is not None:
                return None
            start = number
        else:
            if end is not None:
                return None
            end = number
    if start is not None and end is not None and end < start:
        return None
    return CacheReadCommand(path=path, start_line=start, end_line=end)


def cache_read_command_target(script: str, root: Optional[Path | str] = None) -> Optional[str]:
    """Return a path only for an exact, currently fingerprint-valid cache command."""
    command = parse_cache_read_command(script, root)
    if command is None:
        return None
    result = _entry(_root(root), command.path)
    return str(result.get("path")) if result.get("status") == "hit" else None


def result_is_cache_hit(result: Any) -> bool:
    """Confirm the command returned the cache's positive marker, not a miss/stale notice."""
    values: List[str] = []
    if isinstance(result, dict):
        content = result.get("content")
    else:
        content = result
    if isinstance(content, str):
        values.append(content)
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, dict):
                for key in ("text", "content"):
                    if isinstance(block.get(key), str):
                        values.append(block[key])
    text = "\n".join(values)[:1200]
    return text.startswith(_MARKER) or ("\n" + _MARKER) in text


def render_read(root: Optional[Path | str], command: CacheReadCommand) -> Dict[str, Any]:
    """Return a machine-marked snapshot or an explicit fallback reason."""
    result = read_cached(root, command.path, command.start_line, command.end_line)
    if result.get("status") != "hit":
        result["message"] = prompts.FILE_CACHE_FALLBACK.format(
            status=str(result.get("status") or "unknown").upper(), path=command.path,
            reason=result.get("reason", "not cached"),
        )
        return result
    result["output"] = prompts.FILE_CACHE_HIT_HEADER.format(
        path=result["path"], sha256=result["sha256"],
        start=result["start_line"], end=result["end_line"], total=result["total_lines"],
    ) + "\n" + result["text"] + prompts.FILE_CACHE_HIT_FOOTER
    return result


def read_main(
    raw_path: str, root: Optional[Path | str] = None,
    start_line: Optional[int] = None, end_line: Optional[int] = None,
) -> int:
    result = render_read(root, CacheReadCommand(raw_path, start_line, end_line))
    print(result.get("output") or result.get("message") or prompts.FILE_CACHE_FALLBACK.format(
        status="error", path=raw_path, reason="unknown",
    ))
    return 0 if result.get("status") == "hit" else 2


def map_text(root: Optional[Path | str], query: str = "", limit: int = FILE_CACHE_MAP_DEFAULT_LINES) -> str:
    base = _root(root)
    entries = _load_index(base).get("entries") or {}
    term = str(query or "").casefold().strip()
    rows = []
    for path, item in entries.items():
        if not isinstance(path, str) or not isinstance(item, dict):
            continue
        if term and term not in path.casefold():
            continue
        rows.append((str(item.get("cached_at") or ""), path, item))
    rows.sort(reverse=True)
    lines = [prompts.FILE_CACHE_MAP_HEADER.format(count=len(rows), shown=min(len(rows), limit))]
    for _, path, item in rows[:max(1, limit)]:
        try:
            size = max(0, int(item.get("size") or 0))
        except (TypeError, ValueError, OverflowError):
            size = 0
        try:
            line_count = max(0, int(item.get("lines") or 0))
        except (TypeError, ValueError, OverflowError):
            line_count = 0
        lines.append(prompts.FILE_CACHE_MAP_LINE.format(
            path=path, size=size, lines=line_count,
            sha256=str(item.get("sha256") or "")[:12],
        ))
    if len(rows) > limit:
        lines.append(prompts.FILE_CACHE_MAP_MORE.format(count=len(rows) - limit))
    return "\n".join(lines)


def status_text(root: Optional[Path | str]) -> str:
    base = _root(root)
    entries = _load_index(base).get("entries") or {}
    valid = stale = 0
    total = 0
    for path, item in entries.items():
        if not isinstance(item, dict):
            continue
        try:
            total += max(0, int(item.get("size") or 0))
        except (TypeError, ValueError, OverflowError):
            pass
        state = _entry(base, str(path)).get("status")
        if state == "hit":
            valid += 1
        else:
            stale += 1
    return prompts.FILE_CACHE_STATUS.format(entries=len(entries), valid=valid, stale=stale, bytes=total)


def map_main(root: Optional[Path | str], query: str = "") -> int:
    print(map_text(root, query))
    return 0


def status_main(root: Optional[Path | str]) -> int:
    print(status_text(root))
    return 0


__all__ = [
    "CacheReadCommand", "capture_path", "seed_path", "cache_read_command_target", "looks_like_cache_read_command", "read_payload_text",
    "map_main", "map_text", "parse_cache_read_command", "read_cached", "read_main",
    "render_read", "result_is_cache_hit", "status_main", "status_text",
]
