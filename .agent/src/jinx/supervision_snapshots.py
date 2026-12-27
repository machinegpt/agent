# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Crash-safe snapshots of the durable split queue.

Snapshots are immutable, digest-bound generations. The active pointer is
published only after both data and metadata are durable; restore validates the
digest, ownership, YAML limits and queue schema before replacing live state.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from . import errors, mail, split
from .fileops import read_bytes
from .yamlutil import load_yaml_document
from .pathutil import is_link_or_reparse_point

_MAX_CONTROL_BYTES = 64 * 1024


def _supervision_helpers():
    # Lazy imports keep supervision.py as the compatibility facade without a
    # module-import cycle between the coordinator and snapshot implementation.
    from .supervision import (
        SupervisorError, _read_yaml, _safe_path, _sid, _supervision_dir,
    )

    return _read_yaml, _safe_path, _sid, _supervision_dir, SupervisorError


def _snapshot_paths(office: mail.Office, parent_sid: str) -> Tuple[Path, Path]:
    _read_yaml, _safe_path, _sid, _supervision_dir, SupervisorError = _supervision_helpers()
    directory = _supervision_dir(office, parent_sid)
    return directory, directory / "queue-snapshot.latest.yaml"


def _verified_snapshot_payload(directory: Path, parent_sid: str, filename: str) -> Optional[Tuple[str, str]]:
    """Read one filename-bound snapshot only after its adjacent digest record verifies."""
    _read_yaml, _safe_path, _sid, _supervision_dir, SupervisorError = _supervision_helpers()
    if (not isinstance(filename, str) or Path(filename).name != filename
            or not filename.startswith("queue-snapshot-") or not filename.endswith(".yaml")):
        return None
    snapshot = directory / filename
    metadata_path = directory / (filename + ".meta.yaml")
    if not _safe_path(snapshot) or not _safe_path(metadata_path):
        return None
    metadata = _read_yaml(metadata_path, _MAX_CONTROL_BYTES)
    if metadata.get("version") != 2 or metadata.get("parent") != parent_sid:
        return None
    try:
        payload = read_bytes(snapshot, split.MAX_QUEUE_BYTES).decode("utf-8")
    except (OSError, UnicodeError, ValueError):
        return None
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    if not isinstance(metadata.get("sha256"), str) or digest != metadata.get("sha256"):
        return None
    return payload, digest


def persist_queue_snapshot(office: mail.Office, parent_sid: str, payload: str) -> Dict[str, Any]:
    """Persist an immutable, digest-bound queue generation before moving the latest pointer.

    The previous pointer remains valid if the process crashes before the new pointer
    is atomically published. This avoids destroying the only known-good snapshot
    while replacing it.
    """
    _read_yaml, _safe_path, _sid, _supervision_dir, SupervisorError = _supervision_helpers()
    if not isinstance(payload, str) or len(payload.encode("utf-8")) > split.MAX_QUEUE_BYTES:
        raise SupervisorError(errors.ERROR_MESSAGES["supervision.snapshot_invalid_or_too_large"])
    directory, latest_path = _snapshot_paths(office, parent_sid)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    filename = f"queue-snapshot-{time.time_ns()}-{digest[:16]}.yaml"
    snapshot = directory / filename
    metadata_path = directory / (filename + ".meta.yaml")
    if not _safe_path(snapshot) or not _safe_path(metadata_path) or not _safe_path(latest_path):
        raise SupervisorError(errors.ERROR_MESSAGES["supervision.unsafe_control_path"])
    mail.atomic_write(snapshot, payload, fsync=True)
    mail.atomic_write(metadata_path, mail.dump_yaml({
        "version": 2, "parent": _sid(parent_sid), "filename": filename,
        "sha256": digest, "updated_at": time.time(),
    }), fsync=True)
    mail.atomic_write(latest_path, mail.dump_yaml({
        "version": 2, "parent": _sid(parent_sid), "filename": filename,
        "sha256": digest, "updated_at": time.time(),
    }), fsync=True)

    # Retain a few immutable generations so a later disk-level corruption of the
    # newest file does not erase every recovery point. Cleanup is best-effort.
    try:
        snapshots = sorted(
            (entry for entry in directory.glob("queue-snapshot-*.yaml")
             if not entry.name.endswith(".meta.yaml") and _safe_path(entry)),
            key=lambda entry: entry.stat().st_mtime,
            reverse=True,
        )
        for obsolete in snapshots[4:]:
            meta = directory / (obsolete.name + ".meta.yaml")
            if not is_link_or_reparse_point(obsolete) and (not meta.exists() or not is_link_or_reparse_point(meta)):
                obsolete.unlink(missing_ok=True)
                meta.unlink(missing_ok=True)
    except OSError:
        pass
    return {"sha256": digest, "filename": filename}


def restore_last_good_queue(office: mail.Office, parent_sid: str) -> Dict[str, Any]:
    """Restore the newest digest-verified, schema-valid snapshot without guessing."""
    _read_yaml, _safe_path, _sid, _supervision_dir, SupervisorError = _supervision_helpers()
    parent_sid = _sid(parent_sid)
    directory, latest_path = _snapshot_paths(office, parent_sid)
    pointer = _read_yaml(latest_path, _MAX_CONTROL_BYTES)
    candidates: List[str] = []
    if pointer.get("version") == 2 and pointer.get("parent") == parent_sid:
        filename = pointer.get("filename")
        if isinstance(filename, str):
            candidates.append(filename)
    # If the pointer or its target was corrupted, search retained immutable
    # generations from newest to oldest and accept only adjacent digest records.
    try:
        older = sorted(
            (entry for entry in directory.glob("queue-snapshot-*.yaml")
             if not entry.name.endswith(".meta.yaml") and _safe_path(entry)),
            key=lambda entry: entry.stat().st_mtime,
            reverse=True,
        )
        candidates.extend(entry.name for entry in older if entry.name not in candidates)
    except OSError:
        pass

    last_status = "no_verified_snapshot"
    for filename in candidates:
        verified = _verified_snapshot_payload(directory, parent_sid, filename)
        if verified is None:
            last_status = "snapshot_digest_or_metadata_invalid"
            continue
        payload, digest = verified
        try:
            restored = load_yaml_document(payload.encode("utf-8"), max_bytes=split.MAX_QUEUE_BYTES)
            if not isinstance(restored, dict) or restored.get("parent") != parent_sid:
                last_status = "snapshot_schema_invalid"
                continue
            contract = restored.get("parent_preflight_contract", {})
            restored["parent_preflight_contract"] = split._validate_preflight_contract(contract)
            split._validate_queue_state(
                restored, parent_sid,
                split._legacy_write_scope_markers(split._queue_path(office, parent_sid), restored.get("plan")),
            )
            normalized = mail.dump_yaml(restored)
            if len(normalized.encode("utf-8")) > split.MAX_QUEUE_BYTES:
                last_status = "snapshot_too_large"
                continue
        except (OSError, ValueError, TypeError, yaml.YAMLError, split.SplitError, RecursionError):
            last_status = "snapshot_schema_invalid"
            continue
        target = split._queue_path(office, parent_sid)
        if not _safe_path(target):
            return {"status": "queue_target_unsafe"}
        mail.atomic_write(target, normalized, office.fsync)
        # Repair the pointer to the generation actually restored.
        mail.atomic_write(latest_path, mail.dump_yaml({
            "version": 2, "parent": parent_sid, "filename": filename,
            "sha256": digest, "updated_at": time.time(),
        }), fsync=True)
        return {"status": "restored", "sha256": digest, "filename": filename}
    return {"status": last_status}
