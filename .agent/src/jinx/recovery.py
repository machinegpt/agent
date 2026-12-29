# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Crash-resilient recovery vault for deliverables and editor file writes.

JINX cannot guarantee that an editor host or the underlying disk will never
fail. It can, however, ensure that a file-write request is not handed to the
host until its exact intended bytes have been durably checkpointed locally,
then verify the host's structured write receipt and read the resulting file
back before allowing the task to claim completion.

The vault consists of immutable SHA-256 blobs and an append-only, hash-chained
YAML document-stream journal. Journal appends and blob writes are fsync'd. A
damaged journal fails closed instead of silently discarding older history.
Existing JSONL journals are read as legacy input and converted on the first
subsequent journal write.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import yaml

from . import errors
from .config import AGENT_DIR
from .fileops import read_bytes
from .locking import process_lock
from .pathutil import is_link_or_reparse_point
from .tools import host_result_succeeded as _host_result_reports_success
from .yamlutil import canonical_yaml_bytes, dump_yaml_document, load_yaml_documents

logger = logging.getLogger("jinx.recovery")

MAX_RECOVERY_FILE_BYTES = 16 * 1024 * 1024
MAX_JOURNAL_BYTES = 128 * 1024 * 1024
MAX_JOURNAL_EVENTS = 250_000


class RecoveryError(RuntimeError):
    """The recovery vault could not safely checkpoint or restore an artifact."""


def _canonical_legacy_json(value: Mapping[str, Any]) -> bytes:
    """Canonical encoding retained solely to validate pre-YAML journal hashes."""
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _event_hash(value: Mapping[str, Any]) -> str:
    """Hash new events as canonical YAML and validate legacy JSONL events."""
    if value.get("hash_format") == "yaml-v1":
        encoded = canonical_yaml_bytes(value)
    else:
        encoded = _canonical_legacy_json(value)
    return _sha256(encoded)


def _fsync_directory(path: Path) -> None:
    """Persist directory-entry changes where the platform exposes directory fsync."""
    if os.name == "nt":
        return
    descriptor: Optional[int] = None
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        os.fsync(descriptor)
    except OSError:
        # Some filesystems do not support directory fsync. File contents are
        # still fsync'd. The limitation is reflected by the host's durability
        # receipt rather than turning a portable local vault into a deadlock.
        logger.debug(errors.LOG_MESSAGES["recovery.directory_fsync_unavailable"], path, exc_info=True)
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _canonical_storage_path(path: Path) -> Path:
    """Normalize macOS's system ``/var`` alias without allowing arbitrary links.

    macOS exposes ``/var`` as a symlink to ``/private/var``. Temporary and
    installed package paths can therefore be lexically under ``/var`` even
    though their physical location is under ``/private/var``. Check the exact
    system target before rewriting it. Every component of the canonical path
    is still checked by :func:`_mkdir_safe` for links and reparse points.
    """
    absolute = Path(os.path.abspath(str(path)))
    if absolute.anchor == "/" and len(absolute.parts) > 1 and absolute.parts[1] == "var":
        system_alias = Path("/var")
        expected_target = Path("/private/var")
        if is_link_or_reparse_point(system_alias):
            try:
                alias_target = system_alias.resolve(strict=True)
            except (OSError, RuntimeError):
                alias_target = None
            if alias_target == expected_target:
                return expected_target.joinpath(*absolute.parts[2:])
    return absolute


def _mkdir_safe(path: Path) -> None:
    """Create directory components without traversing symlinks or reparse points."""
    absolute = _canonical_storage_path(path)
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current = current / part
        if current.exists():
            if is_link_or_reparse_point(current) or not current.is_dir():
                raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.recovery_storage_path_is_not_a_real_directory_value'].format(current=current))
        else:
            try:
                current.mkdir()
            except FileExistsError:
                # Another process may have created the same directory. It must
                # still pass the no-link check before any file is opened.
                pass
            if is_link_or_reparse_point(current) or not current.is_dir():
                raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.recovery_storage_path_was_replaced_by_a_link_or_non_directory_value'].format(current=current))


def _atomic_bytes(path: Path, data: bytes) -> None:
    """Write an immutable vault object using a same-directory fsync'd replace."""
    _mkdir_safe(path.parent)
    if is_link_or_reparse_point(path):
        raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.refusing_to_write_through_a_link_reparse_point_value'].format(path=path))
    temp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp")
    descriptor: Optional[int] = None
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        descriptor = os.open(temp, flags, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            descriptor = None
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        _fsync_directory(path.parent)
    except Exception:
        if descriptor is not None:
            os.close(descriptor)
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            logger.warning(errors.LOG_MESSAGES["recovery.staging_cleanup_failed"], temp, exc_info=True)
        raise


def _normalize_path(raw: str, root: Path) -> Tuple[str, Optional[Path]]:
    """Return a stable path label and a safe in-project target, when applicable.

    Inspect the lexical path before resolving it: resolving first could follow
    an in-project symlink to an external target and incorrectly classify that
    destination as an ordinary external path.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.file_write_file_read_path_must_be_a_nonblank_string'])
    candidate = Path(raw).expanduser()
    lexical = candidate if candidate.is_absolute() else root / candidate
    try:
        lexical_absolute = Path(os.path.abspath(str(lexical)))
        lexical_relative = lexical_absolute.relative_to(root)
    except (ValueError, OSError):
        try:
            return str(candidate.resolve(strict=False)), None
        except (OSError, RuntimeError) as exc:
            raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.could_not_resolve_artifact_path_value_value'].format(raw=raw, exc=exc)) from exc

    current = root
    for part in lexical_relative.parts:
        current = current / part
        if current.exists() and is_link_or_reparse_point(current):
            raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.artifact_path_traverses_a_link_reparse_point_value'].format(current=current))

    try:
        resolved = lexical_absolute.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.could_not_resolve_artifact_path_value_value'].format(raw=raw, exc=exc)) from exc
    try:
        relative = resolved.relative_to(root)
    except ValueError as exc:
        raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.an_in_project_artifact_path_resolves_outside_the_project_root']) from exc
    return relative.as_posix(), resolved


class RecoveryStore:
    """Per-project durable object store and append-only recovery journal."""

    def __init__(self, project_root: Optional[Path] = None, store_dir: Optional[Path] = None):
        self.root = (project_root or Path.cwd()).resolve()
        project_agent = self.root / ".agent"
        self.directory = store_dir or (
            project_agent / "recovery"
            if project_agent.is_dir() and not is_link_or_reparse_point(project_agent)
            else AGENT_DIR / "recovery"
        )
        self.objects = self.directory / "objects"
        self.journal = self.directory / "journal.yaml"
        self.legacy_journal = self.directory / "journal.jsonl"
        self.lock = self.directory / "recovery.lock"

    def _object_path(self, digest: str) -> Path:
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.invalid_recovery_object_digest'])
        return self.objects / digest[:2] / f"{digest}.blob"

    def _store_object(self, data: bytes) -> str:
        if len(data) > MAX_RECOVERY_FILE_BYTES:
            raise RecoveryError(
                errors.ERROR_MESSAGES['recovery.validation.artifact_exceeds_the_value_byte_recovery_limit_refusing_an_uncheckpointed_write'].format(MAX_RECOVERY_FILE_BYTES=MAX_RECOVERY_FILE_BYTES)
            )
        digest = _sha256(data)
        path = self._object_path(digest)
        if is_link_or_reparse_point(path):
            raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.recovery_object_path_is_a_link_reparse_point_value'].format(path=path))
        if path.exists():
            if not path.is_file():
                raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.recovery_object_path_is_not_a_regular_file_value'].format(path=path))
            existing = read_bytes(path, MAX_RECOVERY_FILE_BYTES)
            if _sha256(existing) != digest:
                raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.recovery_object_hash_mismatch_value'].format(path=path))
            return digest
        _atomic_bytes(path, data)
        return digest

    def _read_events_locked(self) -> Tuple[List[Dict[str, Any]], str]:
        use_yaml = self.journal.exists()
        path = self.journal if use_yaml else self.legacy_journal
        if not path.exists():
            return [], "0" * 64
        if is_link_or_reparse_point(path):
            raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.recovery_journal_is_a_link_reparse_point'])
        raw = read_bytes(path, MAX_JOURNAL_BYTES)
        if not raw:
            return [], "0" * 64
        if not raw.endswith(b"\n"):
            raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.recovery_journal_has_an_incomplete_final_record_preserve_it_and_inspect_before_continuing'])

        if use_yaml:
            try:
                entries = load_yaml_documents(
                    raw, max_bytes=MAX_JOURNAL_BYTES, max_tokens=MAX_JOURNAL_BYTES + 2,
                    max_documents=MAX_JOURNAL_EVENTS,
                )
            except (UnicodeError, ValueError, yaml.YAMLError, RecursionError) as exc:
                raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.recovery_journal_record_value_is_unreadable_value'].format(line_number="unknown", exc=exc)) from exc
            numbered_entries = enumerate(entries, 1)
        else:
            numbered_entries = []
            for line_number, line in enumerate(raw.splitlines(), 1):
                if not line:
                    continue
                try:
                    entry = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.recovery_journal_record_value_is_unreadable_value'].format(line_number=line_number, exc=exc)) from exc
                numbered_entries.append((line_number, entry))

        events: List[Dict[str, Any]] = []
        previous = "0" * 64
        for line_number, entry in numbered_entries:
            if not isinstance(entry, dict):
                raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.recovery_journal_record_value_is_not_an_object'].format(line_number=line_number))
            claimed = entry.get("event_hash")
            unsigned = dict(entry)
            unsigned.pop("event_hash", None)
            hash_format = entry.get("hash_format")
            actual = _event_hash(unsigned)
            if ((hash_format not in (None, "yaml-v1"))
                    or type(entry.get("seq")) is not int or entry.get("seq") != len(events) + 1
                    or entry.get("previous_hash") != previous
                    or claimed != actual or not isinstance(entry.get("action"), str)
                    or not isinstance(entry.get("record"), dict)):
                raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.recovery_journal_integrity_check_failed_at_record_value'].format(line_number=line_number))
            events.append(entry)
            previous = actual
            if len(events) > MAX_JOURNAL_EVENTS:
                raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.recovery_journal_event_limit_exceeded'])
        return events, previous

    def _append(self, action: str, record: Mapping[str, Any]) -> Dict[str, Any]:
        _mkdir_safe(self.directory)
        if is_link_or_reparse_point(self.lock):
            raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.recovery_journal_lock_is_a_link_reparse_point'])
        with process_lock(self.lock, timeout=None) as acquired:
            if not acquired:
                raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.could_not_acquire_the_recovery_journal_lock'])
            events, previous = self._read_events_locked()
            if len(events) >= MAX_JOURNAL_EVENTS:
                raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.recovery_journal_event_limit_exceeded'])

            # Upgrade the old append-only JSONL journal once, under the same
            # lock, before adding the first YAML event. Legacy event hashes are
            # preserved so the historical chain remains independently checkable.
            if not self.journal.exists() and self.legacy_journal.exists():
                migrated = b"".join(
                    dump_yaml_document(event, explicit_start=True, include_index=False).encode("utf-8")
                    for event in events
                )
                if len(migrated) > MAX_JOURNAL_BYTES:
                    raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.recovery_journal_event_limit_exceeded'])
                if migrated:
                    _atomic_bytes(self.journal, migrated)

            unsigned: Dict[str, Any] = {
                "seq": len(events) + 1,
                "timestamp": time.time(),
                "action": action,
                "record": dict(record),
                "previous_hash": previous,
                "hash_format": "yaml-v1",
            }
            entry = dict(unsigned)
            entry["event_hash"] = _event_hash(unsigned)
            document = dump_yaml_document(entry, explicit_start=True, include_index=False).encode("utf-8")
            current_size = self.journal.stat().st_size if self.journal.exists() else 0
            if current_size + len(document) > MAX_JOURNAL_BYTES:
                raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.recovery_journal_event_limit_exceeded'])
            if is_link_or_reparse_point(self.journal):
                raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.recovery_journal_is_a_link_reparse_point'])
            with open(self.journal, "ab") as stream:
                written = stream.write(document)
                if written != len(document):
                    raise OSError("short write while appending the recovery journal")
                stream.flush()
                os.fsync(stream.fileno())
            _fsync_directory(self.directory)
            return entry

    def events(self) -> List[Dict[str, Any]]:
        with process_lock(self.lock, timeout=None) as acquired:
            if not acquired:
                raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.could_not_acquire_the_recovery_journal_lock'])
            return self._read_events_locked()[0]

    def records(self, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return the latest state for each immutable artifact checkpoint."""
        latest: Dict[str, Dict[str, Any]] = {}
        for event in self.events():
            record = event["record"]
            artifact_id = record.get("artifact_id")
            if not isinstance(artifact_id, str):
                continue
            if session_id is not None and record.get("session_id") != session_id:
                continue
            current = latest.setdefault(artifact_id, {})
            current.update(record)
            current["status"] = {
                "prepare": "prepared",
                "host_written": "host_written",
                "host_unconfirmed": "host_unconfirmed",
                "verified": "verified",
                "restored": "restored",
                "conflict": "conflict",
            }.get(event["action"], current.get("status", "prepared"))
            current["last_action"] = event["action"]
        return list(latest.values())

    def _find_record(self, artifact_id: str) -> Optional[Dict[str, Any]]:
        return next((item for item in self.records() if item.get("artifact_id") == artifact_id), None)

    def prepare_file_writes(
        self, tool_calls: Sequence[Mapping[str, Any]], *, session_id: str,
    ) -> List[Dict[str, Any]]:
        """Durably snapshot exact file_write payloads before the host sees them.

        A tool-use ID is the idempotency key within one session. Serialize the
        lookup/checkpoint sequence with a separate lock so concurrent runner
        processes cannot both accept different payloads for the same call ID.
        """
        if not any(call.get("name") == "file_write" for call in tool_calls):
            return []
        _mkdir_safe(self.directory)
        prepare_lock = self.directory / "prepare.lock"
        if is_link_or_reparse_point(prepare_lock):
            raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.recovery_journal_lock_is_a_link_reparse_point'])
        with process_lock(prepare_lock, timeout=None) as acquired:
            if not acquired:
                raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.could_not_acquire_the_recovery_journal_lock'])
            return self._prepare_file_writes_locked(tool_calls, session_id=session_id)

    def _prepare_file_writes_locked(
        self, tool_calls: Sequence[Mapping[str, Any]], *, session_id: str,
    ) -> List[Dict[str, Any]]:
        prepared: List[Dict[str, Any]] = []
        records_by_call: Dict[str, List[Dict[str, Any]]] = {}
        for item in self.records(session_id):
            existing_id = item.get("tool_call_id")
            if isinstance(existing_id, str):
                records_by_call.setdefault(existing_id, []).append(item)

        for call in tool_calls:
            if call.get("name") != "file_write":
                continue
            call_id = call.get("id")
            params = call.get("params") if isinstance(call.get("params"), Mapping) else {}
            if not isinstance(call_id, str) or not call_id.strip():
                raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.file_write_call_has_no_stable_tool_use_id'])
            raw_path = params.get("path")
            content = params.get("content")
            if not isinstance(content, str):
                raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.file_write_value_has_no_complete_text_content'].format(call_id=call_id))
            content_bytes = content.encode("utf-8")
            if len(content_bytes) > MAX_RECOVERY_FILE_BYTES:
                raise RecoveryError(
                    errors.ERROR_MESSAGES['recovery.validation.file_write_value_is_value_bytes_recovery_limit_is_value'].format(call_id=call_id, size=len(content_bytes), MAX_RECOVERY_FILE_BYTES=MAX_RECOVERY_FILE_BYTES)
                )
            path_label, safe_target = _normalize_path(str(raw_path or ""), self.root)
            content_digest = _sha256(content_bytes)

            # The host's tool-use ID, not the payload hash, is the stable
            # identity of one invocation. The payload hash remains an integrity
            # attribute and must match on replay. This also detects a reused ID
            # that targets a different path, which the old composite artifact
            # ID could never find.
            existing_calls = records_by_call.get(call_id, [])
            if existing_calls:
                if any(
                    item.get("target_path") != path_label
                    or item.get("content_sha256") != content_digest
                    for item in existing_calls
                ):
                    raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.tool_use_id_value_was_reused_for_a_different_artifact_payload'].format(call_id=call_id))
                prepared.append(existing_calls[-1])
                continue

            previous_digest: Optional[str] = None
            previous_blob: Optional[str] = None
            if safe_target is not None and safe_target.exists():
                if is_link_or_reparse_point(safe_target) or not safe_target.is_file():
                    raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.refusing_to_overwrite_non_regular_artifact_target_value'].format(safe_target=safe_target))
                previous_bytes = read_bytes(safe_target, MAX_RECOVERY_FILE_BYTES)
                previous_digest = _sha256(previous_bytes)
                previous_blob = self._store_object(previous_bytes)
            self._store_object(content_bytes)
            artifact_id = _sha256(
                f"{session_id}\0{call_id}\0{path_label}\0{content_digest}".encode("utf-8")
            )[:32]
            record = {
                "artifact_id": artifact_id,
                "session_id": session_id,
                "tool_call_id": call_id,
                "target_path": path_label,
                "in_project": safe_target is not None,
                "content_sha256": content_digest,
                "byte_length": len(content_bytes),
                "snapshot_sha256": content_digest,
                "previous_sha256": previous_digest,
                "previous_snapshot_sha256": previous_blob,
            }
            self._append("prepare", record)
            prepared_record = {**record, "status": "prepared"}
            prepared.append(prepared_record)
            records_by_call.setdefault(call_id, []).append(prepared_record)
        return prepared

    def record_tool_results(
        self,
        calls_by_id: Mapping[str, Mapping[str, Any]],
        results: Sequence[Mapping[str, Any]],
        *,
        session_id: str,
        expected_paths: Optional[Iterable[str]] = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Record host receipts and checkpoint verified deliverable read-backs."""
        notes: Dict[str, List[Dict[str, Any]]] = {"prepared": [], "verified": [], "recovered": []}
        expected = set()
        for raw in expected_paths or []:
            try:
                label, _target = _normalize_path(str(raw), self.root)
                expected.add(label)
            except RecoveryError:
                continue

        for result in results:
            call_id = result.get("tool_use_id")
            if not isinstance(call_id, str):
                continue
            call = calls_by_id.get(call_id)
            if not isinstance(call, Mapping):
                continue
            name = call.get("name")
            params = call.get("params") if isinstance(call.get("params"), Mapping) else {}
            executed = _host_result_reports_success(result)
            structured = result.get("structured_content")
            structured = structured if isinstance(structured, dict) else {}
            file_record = structured.get("file") if isinstance(structured.get("file"), dict) else {}
            if name == "file_write":
                target = self._find_record_by_call(session_id, call_id)
                if target is None:
                    continue
                returned_path = str(file_record.get("path") or "")
                try:
                    returned_label, safe_target = _normalize_path(returned_path, self.root)
                except RecoveryError:
                    returned_label, safe_target = "", None
                # A host-reported receipt is necessary but not sufficient: read
                # the target back in the JINX process and compare exact bytes with
                # the checkpointed payload. This detects path/content mismatches
                # and post-write changes. The host's atomic_replace/fsync flags
                # remain unsigned assertions. This read-back does not authenticate them.
                disk_matches = False
                if safe_target is not None:
                    try:
                        if (safe_target.exists() and safe_target.is_file()
                                and not is_link_or_reparse_point(safe_target)):
                            actual_bytes = read_bytes(safe_target, MAX_RECOVERY_FILE_BYTES)
                            disk_matches = (
                                len(actual_bytes) == target.get("byte_length")
                                and _sha256(actual_bytes) == target.get("content_sha256")
                            )
                    except (OSError, ValueError, RecoveryError):
                        disk_matches = False
                valid = (
                    executed and target.get("in_project") is True and safe_target is not None
                    and file_record.get("write_success") is True
                    and returned_label == target.get("target_path")
                    and type(file_record.get("byte_length")) is int
                    and file_record.get("byte_length") == target.get("byte_length")
                    and file_record.get("atomic_replace") is True
                    and file_record.get("fsync") is True
                    and disk_matches
                )
                action = "host_written" if valid else "host_unconfirmed"
                update = {**target, "host_receipt": valid, "host_result_tool_call_id": call_id}
                self._append(action, update)
                if valid:
                    notes["prepared"].append(update)

            elif name == "file_read":
                content = result.get("content")
                if (not executed or not isinstance(content, str)
                        or file_record.get("read_success") is not True
                        or not self.verify_file_read_result(call, result)):
                    continue
                raw_returned = str(file_record.get("path") or "")
                try:
                    returned_label, _safe_target = _normalize_path(raw_returned, self.root)
                except RecoveryError:
                    continue
                requested_path = str(params.get("path") or "")
                try:
                    requested_label, _ = _normalize_path(requested_path, self.root)
                except RecoveryError:
                    continue
                content_bytes = content.encode("utf-8")
                if returned_label != requested_label or len(content_bytes) > MAX_RECOVERY_FILE_BYTES:
                    continue
                digest = _sha256(content_bytes)
                pending = [item for item in self.records(session_id)
                           if item.get("target_path") == returned_label
                           and item.get("content_sha256") == digest
                           and item.get("status") in ("prepared", "host_written", "restored", "verified")]
                should_checkpoint = bool(pending) or returned_label in expected
                if not should_checkpoint:
                    continue
                blob_hash = self._store_object(content.encode("utf-8"))
                if pending:
                    record = pending[-1]
                    artifact_id = str(record["artifact_id"])
                else:
                    artifact_id = _sha256(
                        f"{session_id}\0{call_id}\0{returned_label}\0{digest}".encode("utf-8")
                    )[:32]
                    record = {
                        "artifact_id": artifact_id,
                        "session_id": session_id,
                        "tool_call_id": call_id,
                        "target_path": returned_label,
                        "in_project": _safe_target is not None,
                        "content_sha256": digest,
                        "byte_length": len(content.encode("utf-8")),
                        "snapshot_sha256": blob_hash,
                        "previous_sha256": None,
                        "previous_snapshot_sha256": None,
                    }
                update = {
                    **record,
                    "snapshot_sha256": blob_hash,
                    "verification_tool_call_id": call_id,
                    "verification_sha256": digest,
                }
                self._append("verified", update)
                notes["verified"].append(update)

        notes["recovered"] = self.recover_confirmed(session_id=session_id)
        return notes

    def verify_file_read_result(
        self, call: Mapping[str, Any], result: Mapping[str, Any],
    ) -> bool:
        """Verify a file_read receipt against bytes read independently by JINX.

        Only in-project regular files are eligible as verified read evidence. A
        host-provided path receipt is not enough: the returned text must equal
        the exact requested line range from the current on-disk file.
        """
        if call.get("name") != "file_read" or not _host_result_reports_success(result):
            return False
        params = call.get("params") if isinstance(call.get("params"), Mapping) else {}
        raw_path = params.get("path")
        content = result.get("content")
        structured = result.get("structured_content")
        file_record = structured.get("file") if isinstance(structured, dict) else None
        if (not isinstance(raw_path, str) or not isinstance(content, str)
                or not isinstance(file_record, dict) or file_record.get("read_success") is not True):
            return False
        try:
            requested_label, target = _normalize_path(raw_path, self.root)
            returned_label, _ = _normalize_path(str(file_record.get("path") or ""), self.root)
            if (target is None or requested_label != returned_label
                    or is_link_or_reparse_point(target) or not target.is_file()):
                return False
            actual_bytes = read_bytes(target, MAX_RECOVERY_FILE_BYTES)
            actual_text = actual_bytes.decode("utf-8")
        except (OSError, UnicodeError, ValueError, RecoveryError):
            return False

        start_value = params.get("start_line")
        start = 1 if start_value is None else start_value
        end = params.get("end_line")
        if type(start) is not int or start < 1 or (end is not None and (type(end) is not int or end < start)):
            return False
        lines = actual_text.splitlines(keepends=True)
        expected = "".join(lines[start - 1:end])
        return content == expected

    def _find_record_by_call(self, session_id: str, call_id: str) -> Optional[Dict[str, Any]]:
        return next((item for item in reversed(self.records(session_id)) if item.get("tool_call_id") == call_id), None)

    def recover_confirmed(self, *, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Restore only host-confirmed writes, and only if the destination is safe."""
        recovered: List[Dict[str, Any]] = []
        for record in self.records(session_id):
            # A confirmed write may have been verified in a previous process and
            # then lost during a later interruption. Keep verified checkpoints
            # eligible for recovery. A merely prepared write is never replayed:
            # without a host receipt JINX cannot know whether it was executed.
            if record.get("status") == "prepared":
                # The host may have completed the atomic replace and the process
                # may have crashed before persisting its response. A local exact
                # digest match is enough to verify the file, but never enough to
                # replay the write when the contents differ.
                if not record.get("in_project"):
                    continue
                try:
                    _label, prepared_target = _normalize_path(str(record.get("target_path") or ""), self.root)
                    if prepared_target is not None and prepared_target.is_file() and not is_link_or_reparse_point(prepared_target):
                        observed = read_bytes(prepared_target, MAX_RECOVERY_FILE_BYTES)
                        observed_hash = _sha256(observed)
                        if observed_hash == record.get("content_sha256"):
                            blob_hash = self._store_object(observed)
                            verified = {
                                **record, "status": "verified", "host_receipt": True,
                                "snapshot_sha256": blob_hash,
                                "verification_sha256": observed_hash,
                                "verification_tool_call_id": "recovery-startup-readback",
                            }
                            self._append("verified", verified)
                            recovered.append(verified)
                            continue
                except (OSError, ValueError, RecoveryError) as exc:
                    logger.error(errors.LOG_MESSAGES["recovery.prepared_artifact_reconcile_failed"], record.get("artifact_id"), exc)
                continue
            if record.get("status") not in ("host_written", "verified", "restored") or not record.get("host_receipt"):
                continue
            if not record.get("in_project"):
                continue
            try:
                _label, target = _normalize_path(str(record.get("target_path") or ""), self.root)
                if target is None:
                    continue
                expected_hash = str(record.get("content_sha256") or "")
                if target.exists():
                    if is_link_or_reparse_point(target) or not target.is_file():
                        continue
                    current = read_bytes(target, MAX_RECOVERY_FILE_BYTES)
                    current_hash = _sha256(current)
                    if current_hash == expected_hash:
                        # The destination survived exactly. No rewrite is needed.
                        continue
                    if current_hash != record.get("previous_sha256"):
                        self._append("conflict", {**record, "conflict_reason": "destination changed after the confirmed write"})
                        continue
                blob_hash = str(record.get("snapshot_sha256") or expected_hash)
                blob = read_bytes(self._object_path(blob_hash), MAX_RECOVERY_FILE_BYTES)
                if _sha256(blob) != expected_hash:
                    raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.recovery_snapshot_digest_does_not_match_the_intended_artifact'])
                _atomic_bytes(target, blob)
                update = {
                    **record, "status": "restored",
                    "restored_at": time.time(), "restored_sha256": expected_hash,
                }
                self._append("restored", update)
                recovered.append(update)
            except (OSError, ValueError, RecoveryError) as exc:
                logger.error(errors.LOG_MESSAGES["recovery.confirmed_artifact_recovery_failed"], record.get("artifact_id"), exc)
        return recovered

    def restore(self, artifact_id: str) -> Dict[str, Any]:
        """Restore one known checkpoint only when the current destination is safe."""
        record = self._find_record(artifact_id)
        if record is None:
            raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.unknown_recovery_artifact_id_value'].format(artifact_id=artifact_id))
        if not record.get("in_project"):
            raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.automatic_restore_is_limited_to_artifacts_inside_this_project_snapshot_remains_available'])
        _label, target = _normalize_path(str(record.get("target_path") or ""), self.root)
        if target is None:
            raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.artifact_path_is_outside_the_project'])
        if target.exists():
            if is_link_or_reparse_point(target) or not target.is_file():
                raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.refusing_to_replace_a_link_or_non_regular_file'])
            current_hash = _sha256(read_bytes(target, MAX_RECOVERY_FILE_BYTES))
            if current_hash not in (record.get("content_sha256"), record.get("previous_sha256")):
                raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.destination_contains_different_data_refusing_to_overwrite_it'])
        digest = str(record.get("snapshot_sha256") or record.get("content_sha256") or "")
        content = read_bytes(self._object_path(digest), MAX_RECOVERY_FILE_BYTES)
        if _sha256(content) != record.get("content_sha256"):
            raise RecoveryError(errors.ERROR_MESSAGES['recovery.validation.stored_recovery_snapshot_failed_sha256_verification'])
        _atomic_bytes(target, content)
        update = {
            **record, "status": "restored",
            "restored_at": time.time(), "restored_sha256": digest,
        }
        self._append("restored", update)
        return update

    def snapshot(self, *, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Bounded receipt view passed to state validation, blobs remain on disk."""
        return [
            {
                key: item.get(key)
                for key in (
                    "artifact_id", "session_id", "tool_call_id", "target_path", "content_sha256",
                    "byte_length", "snapshot_sha256", "status", "host_receipt",
                    "verification_tool_call_id", "verification_sha256", "in_project",
                )
            }
            for item in self.records(session_id)
        ][-200:]

    def unresolved(self, *, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        return [
            item for item in self.records(session_id)
            if item.get("status") in ("prepared", "host_unconfirmed", "host_written", "restored", "conflict")
        ]

    def startup_notice(self) -> str:
        """Summarize preserved but not yet fully verified artifacts for the next task."""
        pending = self.unresolved()
        if not pending:
            return ""
        lines = [
            errors.RUNTIME_NOTICES["recovery.startup_head"],
            errors.RUNTIME_NOTICES["recovery.startup_verify"],
        ]
        for item in pending[-12:]:
            lines.append(
                "- id={id} status={status} path={path} sha256={digest}".format(
                    id=item.get("artifact_id", "?"), status=item.get("status", "unknown"),
                    path=item.get("target_path", "?"), digest=item.get("content_sha256", "?"),
                )
            )
        lines.append(errors.RUNTIME_NOTICES["recovery.startup_actions"])
        return "\n".join(lines)


def recovery_store(project_root: Optional[Path] = None) -> RecoveryStore:
    return RecoveryStore(project_root=project_root)
