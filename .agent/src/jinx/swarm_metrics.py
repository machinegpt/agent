# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Bounded, cross-process telemetry for split-task coordination.

New records use a block-style YAML document stream. Pre-existing JSONL logs
remain read-only inputs during upgrades. The module owns event semantics and
persistence. Every operational limit is owned by :mod:`jinx.config`,
user-facing diagnostics are owned by :mod:`jinx.prompts`. Telemetry is
observational only and never authorizes a queue transition or blocks task
execution when it cannot be recorded.
"""
from __future__ import annotations

import math
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

import yaml

from . import errors, mail, prompts
from .config import (
    SWARM_METRICS_BACKUP_COUNT,
    SWARM_METRICS_EVENT_MAX_BYTES,
    SWARM_METRICS_FIELD_NAME_CHARS,
    SWARM_METRICS_LIST_ITEM_CHARS,
    SWARM_METRICS_LIST_ITEMS,
    SWARM_METRICS_LOCK_TIMEOUT_S,
    SWARM_METRICS_LOG_MAX_BYTES,
    SWARM_METRICS_MAX_COST_USD,
    SWARM_METRICS_MAX_DURATION_MS,
    SWARM_METRICS_MAX_FIELDS,
    SWARM_METRICS_MAX_TOKEN_COUNT,
    SWARM_METRICS_STRING_CHARS,
    SWARM_METRICS_SUMMARY_MAX_EVENTS,
)
from .fileops import read_bytes
from .locking import process_lock
from .pathutil import is_link_or_reparse_point
from .yamlutil import load_yaml_document


def _path(office: mail.Office, parent_sid: str) -> Path:
    if not isinstance(parent_sid, str) or not mail._SID_RE.fullmatch(parent_sid):
        raise ValueError(errors.ERROR_MESSAGES["metrics.invalid_parent_session_id"])
    folder = office.sessions_dir / parent_sid
    if is_link_or_reparse_point(folder) or not folder.is_dir():
        raise ValueError(errors.ERROR_MESSAGES["metrics.unsafe_session_directory"])
    path = folder / "swarm_events.yaml"
    if is_link_or_reparse_point(path):
        raise ValueError(errors.ERROR_MESSAGES["metrics.unsafe_event_log"])
    return path


def _backup_path(path: Path, generation: int) -> Path:
    return path.with_name(f"{path.name}.{generation}")


def _nonnegative_number(value: Any, maximum: float) -> float | None:
    """Normalize untrusted numeric values without overflowing on enormous integers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        numeric = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    if not math.isfinite(numeric) or numeric < 0:
        return None
    return min(numeric, maximum)


def _rotate(path: Path) -> bool:
    """Rotate the active file while retaining only configured generations."""
    if SWARM_METRICS_BACKUP_COUNT <= 0:
        path.unlink(missing_ok=True)
        return True
    oldest = _backup_path(path, SWARM_METRICS_BACKUP_COUNT)
    if is_link_or_reparse_point(oldest):
        return False
    oldest.unlink(missing_ok=True)
    for generation in range(SWARM_METRICS_BACKUP_COUNT - 1, 0, -1):
        source = _backup_path(path, generation)
        destination = _backup_path(path, generation + 1)
        if is_link_or_reparse_point(source) or is_link_or_reparse_point(destination):
            return False
        if source.exists():
            os.replace(source, destination)
    first = _backup_path(path, 1)
    if is_link_or_reparse_point(first):
        return False
    os.replace(path, first)
    return True


def _safe_field_value(key: str, value: Any) -> tuple[bool, Any]:
    """Apply the single telemetry field policy used by every event producer."""
    if key.endswith("_tokens") or key in ("input_tokens", "output_tokens"):
        if isinstance(value, int) and not isinstance(value, bool):
            if 0 <= value <= SWARM_METRICS_MAX_TOKEN_COUNT:
                return True, value
        return False, None
    if key == "cost_usd":
        normalized = _nonnegative_number(value, SWARM_METRICS_MAX_COST_USD)
        return (normalized is not None), normalized
    if key == "duration_ms":
        normalized = _nonnegative_number(value, SWARM_METRICS_MAX_DURATION_MS)
        return (normalized is not None), normalized
    if key == "duration_seconds":
        normalized = _nonnegative_number(value, SWARM_METRICS_MAX_DURATION_MS / 1000.0)
        return (normalized is not None), normalized
    if isinstance(value, str):
        return True, value[:SWARM_METRICS_STRING_CHARS]
    if value is None or type(value) is bool:
        return True, value
    if isinstance(value, int) and not isinstance(value, bool):
        return (abs(value) <= SWARM_METRICS_MAX_TOKEN_COUNT), value
    if type(value) is float and math.isfinite(value):
        return (abs(value) <= SWARM_METRICS_MAX_COST_USD), value
    if isinstance(value, (list, tuple)):
        return True, [str(item)[:SWARM_METRICS_LIST_ITEM_CHARS]
                      for item in value[:SWARM_METRICS_LIST_ITEMS]]
    return False, None


def record(office: mail.Office, parent_sid: str, event: str, **fields: Any) -> None:
    """Append one bounded YAML event document. Telemetry failure never blocks task execution."""
    if not isinstance(event, str) or not event or len(event) > SWARM_METRICS_STRING_CHARS:
        return
    safe: dict[str, Any] = {"ts": round(time.time(), 3), "event": event[:SWARM_METRICS_STRING_CHARS]}
    try:
        for key, value in list(fields.items())[:SWARM_METRICS_MAX_FIELDS]:
            if not isinstance(key, str) or not key or len(key) > SWARM_METRICS_FIELD_NAME_CHARS:
                continue
            accepted, normalized = _safe_field_value(key, value)
            if accepted:
                safe[key] = normalized
        payload = yaml.safe_dump(
            safe, allow_unicode=True, sort_keys=False, default_flow_style=False, explicit_start=True,
        ).encode("utf-8")
        if len(payload) > SWARM_METRICS_EVENT_MAX_BYTES:
            return
        path = _path(office, parent_sid)
        with process_lock(path.with_suffix(".lock"), SWARM_METRICS_LOCK_TIMEOUT_S, create_parent=False) as held:
            if not held:
                return
            if path.exists() and path.stat().st_size + len(payload) > SWARM_METRICS_LOG_MAX_BYTES:
                if not _rotate(path):
                    return
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "ab") as stream:
                stream.write(payload)
                stream.flush()
                if office.fsync:
                    os.fsync(stream.fileno())
    except (OSError, ValueError, TypeError, OverflowError):
        return


def record_usage(
    office: mail.Office,
    parent_sid: str,
    worker_sid: str,
    response_data: Mapping[str, Any],
) -> None:
    """Extract provider usage from a host reply, ``record`` owns validation."""
    usage = response_data.get("usage")
    if not isinstance(usage, Mapping):
        return
    fields: dict[str, Any] = {"worker": worker_sid}
    for key in ("input_tokens", "output_tokens", "cost_usd", "duration_ms"):
        if key in usage:
            fields[key] = usage[key]
    for key in ("model", "provider"):
        value = response_data.get(key, usage.get(key))
        if isinstance(value, str) and value:
            fields[key] = value
    if len(fields) > 1:
        record(office, parent_sid, "llm_usage", **fields)


def _yaml_documents(raw: bytes) -> list[bytes]:
    """Split the explicit-start YAML stream into independently parseable event documents."""
    documents: list[bytes] = []
    current = bytearray()
    for line in raw.splitlines(keepends=True):
        if line.rstrip(b"\r\n") == b"---":
            if current:
                documents.append(bytes(current))
            current = bytearray(line)
        elif current:
            current.extend(line)
    if current and current.endswith(b"\n"):
        documents.append(bytes(current))
    return documents


def _log_candidates(path: Path) -> list[tuple[Path, bool]]:
    """Return current YAML generations plus read-only legacy JSONL generations."""
    candidates = [(path, False)]
    candidates.extend(
        (_backup_path(path, generation), False)
        for generation in range(1, SWARM_METRICS_BACKUP_COUNT + 1)
    )
    legacy = path.with_name("swarm_events.jsonl")
    candidates.append((legacy, True))
    candidates.extend(
        (_backup_path(legacy, generation), True)
        for generation in range(1, SWARM_METRICS_BACKUP_COUNT + 1)
    )
    return candidates


def summary(office: mail.Office, parent_sid: str) -> dict[str, Any]:
    """Return a consistent bounded view of rotated event generations."""
    result: dict[str, Any] = {
        "events": 0, "claims": 0, "submitted": 0, "accepted": 0,
        "revisions": 0, "recoveries": 0, "recovery_deferred": 0,
        "conflict_deferrals": 0, "usage_events": 0, "input_tokens": 0,
        "output_tokens": 0, "provider_cost_usd": 0.0,
        "provider_duration_ms": 0.0, "worker_seconds": 0.0,
    }
    try:
        path = _path(office, parent_sid)
    except (OSError, ValueError, TypeError):
        return result

    # record() rotates and appends while holding this same lock. Read all
    # generations under it so one summary cannot double-count or miss events
    # while a rotation renames files between the candidate scan and read.
    with process_lock(path.with_suffix(".lock"), SWARM_METRICS_LOCK_TIMEOUT_S, create_parent=False) as held:
        if not held:
            return result
        candidates = _log_candidates(path)
        counter: Counter[str] = Counter()
        worker_seconds = 0.0
        input_tokens = 0
        output_tokens = 0
        provider_cost = 0.0
        provider_duration_ms = 0.0
        seen = 0
        for candidate, legacy_jsonl in candidates:
            if seen >= SWARM_METRICS_SUMMARY_MAX_EVENTS:
                break
            try:
                if not candidate.exists() or is_link_or_reparse_point(candidate):
                    continue
                raw = read_bytes(candidate, SWARM_METRICS_LOG_MAX_BYTES)
            except (OSError, ValueError, TypeError):
                # A corrupt/oversized backup must not discard valid events
                # already read from the active generation or other backups.
                continue
            remaining = SWARM_METRICS_SUMMARY_MAX_EVENTS - seen
            if legacy_jsonl:
                entries = raw.splitlines()[-remaining:]
            else:
                # Ignore a possibly torn final append, retaining all complete documents.
                if not raw.endswith(b"\n"):
                    last_newline = raw.rfind(b"\n")
                    raw = raw[:last_newline + 1] if last_newline >= 0 else b""
                entries = _yaml_documents(raw)[-remaining:]
            for entry in entries:
                if len(entry) > SWARM_METRICS_EVENT_MAX_BYTES:
                    continue
                try:
                    if legacy_jsonl:
                        import json  # Read-only support for telemetry written by older releases.

                        item = json.loads(entry)
                    else:
                        item = load_yaml_document(entry, max_bytes=SWARM_METRICS_EVENT_MAX_BYTES)
                except (UnicodeError, ValueError, TypeError, yaml.YAMLError, RecursionError):
                    continue
                if not isinstance(item, dict) or not isinstance(item.get("event"), str):
                    continue
                seen += 1
                counter[item["event"]] += 1
                value = _nonnegative_number(item.get("duration_seconds"), SWARM_METRICS_MAX_DURATION_MS / 1000.0)
                if value is not None:
                    worker_seconds = min(worker_seconds + value, SWARM_METRICS_MAX_DURATION_MS / 1000.0)
                value = item.get("input_tokens")
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    input_tokens = min(input_tokens + value, SWARM_METRICS_MAX_TOKEN_COUNT)
                value = item.get("output_tokens")
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    output_tokens = min(output_tokens + value, SWARM_METRICS_MAX_TOKEN_COUNT)
                value = _nonnegative_number(item.get("cost_usd"), SWARM_METRICS_MAX_COST_USD)
                if value is not None:
                    provider_cost = min(provider_cost + value, SWARM_METRICS_MAX_COST_USD)
                value = _nonnegative_number(item.get("duration_ms"), SWARM_METRICS_MAX_DURATION_MS)
                if value is not None:
                    provider_duration_ms = min(provider_duration_ms + value, SWARM_METRICS_MAX_DURATION_MS)
        result.update({
            "events": seen,
            "claims": counter["task_claimed"],
            "submitted": counter["task_submitted"],
            "accepted": counter["task_accepted"],
            "revisions": counter["task_revision_requested"],
            "recoveries": counter["worker_recovered"],
            "recovery_deferred": counter["worker_recovery_deferred"],
            "conflict_deferrals": counter["task_conflict_deferred"],
            "usage_events": counter["llm_usage"],
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "provider_cost_usd": round(provider_cost, 6),
            "provider_duration_ms": round(provider_duration_ms, 1),
            "worker_seconds": round(worker_seconds, 1),
        })
    return result
