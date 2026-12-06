# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX End User License Agreement (EULA):
# the LICENSE.md file at the root of the JINX repository and in the `.agent` folder.
# ==============================================================================
"""Central runtime configuration for JINX.

Edit the defaults in this file to tune a JINX installation. Existing ``JINX_*``
environment-variable overrides are retained for deployments that configure the
runtime without editing the source tree. Values are read once when this module
is imported (one JINX transition is one process).

Protocol versions and data-schema identifiers are compatibility contracts, not
ordinary tuning knobs. The two mail constants below are exposed here because the
mail subsystem's settings live together, but changing them requires coordinated
changes to the protocol implementation and all communicating peers.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional


def _env_int(
    name: str,
    default: int,
    *,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> int:
    """Read an integer override; malformed values fall back to the safe default."""
    try:
        value = int(os.environ.get(name, str(default)))
    except (TypeError, ValueError, OverflowError):
        value = default
    if minimum is not None:
        value = max(minimum, value)
    if maximum is not None:
        value = min(maximum, value)
    return value


def _env_float(name: str, default: float, *, minimum: Optional[float] = None) -> float:
    """Read a floating-point override; malformed values fall back to the default."""
    try:
        value = float(os.environ.get(name, str(default)))
        if not math.isfinite(value):
            value = default
    except (TypeError, ValueError, OverflowError):
        value = default
    if minimum is not None:
        value = max(minimum, value)
    return value


# Paths -----------------------------------------------------------------------
AGENT_DIR: Path = Path(__file__).resolve().parent.parent.parent
KNOWLEDGE_STORE_PATH: Path = Path(
    os.environ.get("JINX_KNOWLEDGE_PATH", str(AGENT_DIR / "knowledge" / "store.yaml"))
)
KNOWLEDGE_PROJECT = os.environ.get("JINX_KNOWLEDGE_PROJECT", "").strip()
LESSONS_PATH: Path = Path(os.environ.get("JINX_LESSONS_PATH", str(AGENT_DIR / "lessons.yaml")))
LESSONS_ARCHIVE_PATH: Path = Path(
    os.environ.get(
        "JINX_LESSONS_ARCHIVE_PATH",
        str(LESSONS_PATH.with_name(LESSONS_PATH.stem + ".archive.yaml")),
    )
)
SCOPED_LESSONS_DIR: Path = Path(
    os.environ.get("JINX_SCOPED_LESSONS_DIR", str(AGENT_DIR / "lessons"))
)
SELF_PATCH_SRC_DIR: Path = Path(os.environ.get("JINX_SRC_DIR", str(Path(__file__).resolve().parent)))
SELF_PATCH_BASELINE_DIR: Path = Path(
    os.environ.get("JINX_SELF_PATCH_BASELINE", str(AGENT_DIR / ".selfpatch_baseline"))
)


# Mail / inter-agent office ---------------------------------------------------
# Compatibility invariants: do not change unless the wire protocol is upgraded.
PROTOCOL = 1
SEQ_BLOCK = 1

MAX_YAML_BYTES = 64 * 1024
MAX_SUMMARY = 160
MAX_UNREAD: Optional[int] = None
TMP_MAX_AGE_S = 600
DEFAULT_LEASE_S = 900
DEFAULT_TTL_S = 3600
MAX_SHOWN = 3
DEDUP_WINDOW_S = 24 * 3600
BOARD_REFRESH_ROUNDS = 3
MAX_BOARD = 6
MAX_TOUCHED = 8
DOING_CHARS = 56
MAX_RECORDED_TOUCHES = 200
MAIL_NAMES_PREVIEW_LIMIT = 3
MAIL_BLOB_MAX_BYTES = _env_int(
    "JINX_MAIL_BLOB_MAX_BYTES", 1_000_000, minimum=1024, maximum=64 * 1024 * 1024
)
MAIL_SWEEP_CURRENT_AGE_S = _env_float("JINX_MAIL_SWEEP_CURRENT_AGE_S", 24 * 3600, minimum=0.0)
MAIL_SWEEP_ARCHIVE_AGE_S = _env_float("JINX_MAIL_SWEEP_ARCHIVE_AGE_S", 7 * 24 * 3600, minimum=0.0)
MAIL_DIGEST_LIMIT = _env_int("JINX_MAIL_DIGEST_LIMIT", 5, minimum=1, maximum=100)
MAIL_DIGEST_INLINE_CHARS = _env_int("JINX_MAIL_DIGEST_INLINE_CHARS", 300, minimum=0, maximum=10_000)
MAIL_SEEN_CAP: int = _env_int("JINX_MAIL_SEEN_CAP", 300, minimum=1)
MAIL_FORCE_PURE_YAML = bool(os.environ.get("JINX_MAIL_PURE_YAML"))


# Shared state and context budgets -------------------------------------------
FACTS_CAP = _env_int("JINX_FACTS_CAP", 60, minimum=0)
TEXT_ITEM_CHARS = _env_int("JINX_TEXT_ITEM_CHARS", 400, minimum=0)
SKILL_CHARS = _env_int("JINX_SKILL_CHARS", 200, minimum=0)

CONTEXT_DEFAULT_BUDGET_CHARS = 28_000
CONTEXT_MIN_BUDGET_CHARS = 4_000
CONTEXT_MAX_BUDGET_CHARS = 2_000_000
CONTEXT_BUDGET_CHARS = _env_int(
    "JINX_CONTEXT_BUDGET_CHARS",
    CONTEXT_DEFAULT_BUDGET_CHARS,
    minimum=CONTEXT_MIN_BUDGET_CHARS,
    maximum=CONTEXT_MAX_BUDGET_CHARS,
)


# Project file cache ---------------------------------------------------------
FILE_CACHE_MAX_FILE_BYTES = _env_int(
    "JINX_FILE_CACHE_FILE_BYTES", 96 * 1024, minimum=1024, maximum=2 * 1024 * 1024
)
FILE_CACHE_MAX_TOTAL_BYTES = _env_int(
    "JINX_FILE_CACHE_TOTAL_BYTES", 4 * 1024 * 1024,
    minimum=64 * 1024, maximum=64 * 1024 * 1024,
)
FILE_CACHE_MAX_ENTRIES = _env_int(
    "JINX_FILE_CACHE_ENTRIES", 256, minimum=8, maximum=4096
)
FILE_CACHE_LOCK_TIMEOUT_S = 5.0
DEFAULT_FILE_LOCK_TIMEOUT_S = _env_float("JINX_LOCK_TIMEOUT_S", 5.0, minimum=0.0)
FILE_CACHE_MAP_DEFAULT_LINES = _env_int("JINX_FILE_CACHE_MAP_LINES", 80, minimum=1, maximum=2000)


# Shared knowledge store -----------------------------------------------------
KNOWLEDGE_ENABLED = os.environ.get("JINX_KNOWLEDGE", "1").strip().lower() not in (
    "0", "false", "no", "off",
)
KNOWLEDGE_MAX_RECORDS: int = _env_int("JINX_KNOWLEDGE_CAP", 5000, minimum=50)
KNOWLEDGE_MAX_HISTORY: int = _env_int("JINX_KNOWLEDGE_HISTORY_CAP", 500, minimum=50)
KNOWLEDGE_MAX_RELATIONS: int = _env_int("JINX_KNOWLEDGE_RELATIONS_CAP", 64, minimum=4)
KNOWLEDGE_MAX_TAGS: int = _env_int("JINX_KNOWLEDGE_TAGS_CAP", 24, minimum=4)
KNOWLEDGE_INJECT_LIMIT: int = _env_int("JINX_KNOWLEDGE_INJECT_LIMIT", 8, minimum=1)
KNOWLEDGE_BUDGET_CHARS: int = _env_int("JINX_KNOWLEDGE_BUDGET_CHARS", 1800, minimum=200)
KNOWLEDGE_SEARCH_LIMIT: int = _env_int("JINX_KNOWLEDGE_SEARCH_LIMIT", 10, minimum=1)
KNOWLEDGE_GRAPH_DEPTH: int = _env_int("JINX_KNOWLEDGE_GRAPH_DEPTH", 2, minimum=0, maximum=2)
KNOWLEDGE_RECORD_LINE_CHARS: int = _env_int("JINX_KNOWLEDGE_LINE_CHARS", 320, minimum=80)
KNOWLEDGE_TOKEN_MATCH_LIMIT = _env_int("JINX_KNOWLEDGE_TOKEN_MATCH_LIMIT", 8, minimum=1, maximum=64)
KNOWLEDGE_SLUG_MAX_CHARS = 40
KNOWLEDGE_CHAR_NGRAM_SIZE = 3
KNOWLEDGE_BM25_K1 = 1.2
KNOWLEDGE_BM25_B = 0.75
KNOWLEDGE_PREDICATE_WEIGHTS = {
    "confirms": 1.0, "contradicts": 1.0, "depends_on": 0.9,
    "derived_from": 0.9, "refines": 0.8, "supersedes": 0.7,
    "used_in": 0.6, "related_to": 0.5,
}
KNOWLEDGE_STATUS_BOOSTS = {
    "active": 2.0, "disputed": 1.0, "archived": -2.0,
    "superseded": -4.0, "retracted": -4.0,
}
KNOWLEDGE_FIELD_WEIGHTS = (
    ("id", 2.4), ("subject", 3.2), ("object", 3.0),
    ("relation", 2.2), ("tags", 2.4), ("type", 1.2),
    ("body", 1.0), ("context", 1.1), ("evidence", 0.65), ("source", 0.55),
)


# Cross-run lessons / memory -------------------------------------------------
LESSONS_CAP = _env_int("JINX_LESSONS_CAP", 40, minimum=0)
LESSONS_INJECT_LIMIT = _env_int("JINX_LESSONS_INJECT_LIMIT", 12, minimum=0)
LESSONS_BUDGET_CHARS = _env_int("JINX_LESSONS_BUDGET_CHARS", 1200, minimum=0)
LESSONS_REBUILD_INTERVAL_S = _env_int("JINX_LESSONS_REBUILD_INTERVAL_S", 30, minimum=0)

SCOPED_LESSONS_ENABLED = os.environ.get("JINX_SCOPED_LESSONS", "1").strip().lower() not in (
    "0", "false", "no", "off",
)
SESSIONS_ENABLED = os.environ.get("JINX_SESSIONS", "1").strip().lower() not in (
    "0", "false", "no", "off",
)
KEEP_IPC_ON_SIGNAL = os.environ.get("JINX_KEEP_IPC_ON_SIGNAL", "").strip().lower() in (
    "1", "true", "yes", "on",
)
SIGNAL_TTL_S = _env_int("JINX_SIGNAL_TTL_S", 7 * 24 * 3600, minimum=0)
CORE_PROMOTION_SOURCES = _env_int("JINX_CORE_PROMOTION_SOURCES", 2, minimum=1)
LESSON_ARCHIVE_AFTER_S = _env_int("JINX_LESSON_ARCHIVE_S", 30 * 24 * 3600, minimum=0)

SCOPED_SESSION_CAP = _env_int("JINX_SCOPED_SESSION_CAP", 60, minimum=0)
SCOPED_PROJECT_CAP = _env_int("JINX_SCOPED_PROJECT_CAP", 80, minimum=0)
SCOPED_CORE_CAP = _env_int("JINX_SCOPED_CORE_CAP", 80, minimum=0)
SCOPED_INDEX_SHARDS = _env_int("JINX_SCOPED_INDEX_SHARDS", 256, minimum=1)
SCOPED_INDEX_ENTRY_CAP = _env_int("JINX_SCOPED_INDEX_ENTRY_CAP", 128, minimum=1)
SCOPED_PROJECT_AFTER = _env_int("JINX_SCOPED_PROJECT_AFTER", 3, minimum=1)
SCOPED_CORE_AFTER = max(
    SCOPED_PROJECT_AFTER, _env_int("JINX_SCOPED_CORE_AFTER", 10, minimum=1)
)
SCOPED_LESSON_PRIORITY = {"core": 1.0, "project": 2.0, "session": 3.0}
SCOPED_INJECT_LIMIT = _env_int(
    "JINX_SCOPED_INJECT_LIMIT", LESSONS_INJECT_LIMIT, minimum=1
)
SCOPED_BUDGET_CHARS = _env_int(
    "JINX_SCOPED_BUDGET_CHARS", LESSONS_BUDGET_CHARS, minimum=1
)


# Runner limits and history windows ------------------------------------------
RUN_HARD_CAP: int = 40
RUN_TOOL_DEPTH_CAP: int = 20
RUN_DEFAULT_MIN_ROUNDS: int = 10
RUN_SIZING_ROUNDS: int = 2
RUN_CONFIRM_ROUNDS: int = 1
RUN_DEAD_ROUND_CAP: int = 4
RUN_NO_PROGRESS_CAP = 4
RUN_NO_STATE_CAP = 4
RUN_FINAL_HARD_CAP: int = max(RUN_HARD_CAP, _env_int("JINX_FINAL_HARD_CAP", 120))
RUN_REPEAT_WRITE_COOLDOWN_S: int = _env_int("JINX_REPEAT_WRITE_COOLDOWN_S", 30, minimum=1)
RUN_LADDER_CAP = _env_int("JINX_LADDER_CAP", 12, minimum=1)
RUN_REPEAT_NOTICE_AFTER = 3
RUN_CALL_LEDGER_CAP = 48
RUN_BACKGROUND_WAIT_TIMEOUT_S = _env_int("JINX_BACKGROUND_WAIT_TIMEOUT", 30, minimum=0)
RUN_HISTORY_WINDOW = _env_int("JINX_HISTORY_WINDOW", 10, minimum=0)
RUN_HISTORY_PERSIST_WINDOW = _env_int("JINX_HISTORY_PERSIST_WINDOW", 16, minimum=0)
RUN_HISTORY_TOOL_INPUT_CHARS = _env_int("JINX_HISTORY_TOOL_INPUT_CHARS", 1500, minimum=0)
RUN_HISTORY_RESULT_CHARS = _env_int("JINX_HISTORY_RESULT_CHARS", 800, minimum=0)
RUN_TOOL_RESULT_CACHE_CAP = _env_int("JINX_TOOL_RESULT_CACHE_CAP", 64, minimum=0)
RUN_FEEDBACK_DEDUP_MAX_CHARS = _env_int(
    "JINX_RUN_FEEDBACK_DEDUP_MAX_CHARS", 4000, minimum=256, maximum=100_000
)


# Waits, heartbeats and reminders --------------------------------------------
LEASE_S = max(30, int(_env_float("JINX_LEASE_S", DEFAULT_LEASE_S)))
AWAIT_TIMEOUT_S = _env_float("JINX_AWAIT_TIMEOUT_S", 0.0, minimum=0.0)
AWAIT_POLL_S = _env_float("JINX_AWAIT_POLL_S", 2.0, minimum=0.01)
MAIL_NUDGE_TTL_S = _env_float("JINX_MAIL_NUDGE_TTL_SEC", 300.0, minimum=0.0)
MAIL_NUDGE_MAX = _env_int("JINX_MAIL_NUDGE_MAX", 1, minimum=0)
AWAIT_NUDGE_EVERY_S = _env_float(
    "JINX_AWAIT_NUDGE_EVERY_S", MAIL_NUDGE_TTL_S, minimum=0.0
)


# Swarm and export output budgets --------------------------------------------
SWARM_CONTEXT_CHARS = _env_int(
    "JINX_SWARM_CONTEXT_CHARS", 10_000, minimum=2_500, maximum=100_000
)
EXPORT_MAX_DETAIL_CHARS = 240
EXPORT_MAX_LABEL_SESSIONS = 3
EXPORT_DIR_NAME = "export"
EXPORT_UNCOMMITTED_PATH_CAP = _env_int(
    "JINX_EXPORT_UNCOMMITTED_PATH_CAP", 400, minimum=1, maximum=10_000
)


# Session lifecycle and safe file reads --------------------------------------
SCOPE_REAP_AFTER_S = 3600.0
SCOPE_REQUEST_READ_CAP = 2_000_000
SHELL_STALE_S = 3600
SHELL_UNATTRIBUTED_CAP = 20
SHELL_ADOPT_CAP = 100
SHELL_APPEND_CAP = 1_000_000
SHELL_WATCH_BUDGET_S = 2.5
SHELL_SCRIPT_KEEP_CHARS = 8000
RECENT_READS = 12
GATE_ACTIVE_TTL_S = 3600.0
DEFAULT_RAW_TAIL_LINES = 12
EVIDENCE_CHARS = 300
EVIDENCE_FAILED = 8
STATE_REASON_MAX_FIELDS = 3
STATE_REASON_INPUT_CHARS = 40
IDENTITY_ENV_VALUE_CAP = 60


# Skill registry and split-task store ----------------------------------------
SKILL_REGISTRY_MAX_FILES = 400
SKILL_REGISTRY_MAX_BYTES = 12 * 1024 * 1024
SKILL_REGISTRY_MAX_LEASE_SECONDS = 3600
SKILL_REGISTRY_DEFAULT_LEASE_SECONDS = 1800

SPLIT_DEFAULT_MAX_ATTEMPTS = 2
SPLIT_MAX_ATTEMPTS = 3
SPLIT_MAX_CRITERIA = 20
SPLIT_MAX_TEXT_CHARS = 8_000
SPLIT_LOCK_TIMEOUT_S = 60.0
SPLIT_LOCK_POLL_MAX_S = 0.20


# Reasoning diagnostics and decision thresholds ------------------------------
REASONING_LADDER_CLIMBED_SHOWN = 6
REASONING_LADDER_NAME_CHARS = 40
REASONING_FACTS_BUDGET_ITEMS = 24
REASONING_FACTS_BUDGET_CHARS = 2400
REASONING_COMPACT_KEEP_SCORES = 1
REASONING_DEADLOCK_ABORT_CLUSTERS = 3
APPROACH_GRAPH_SIMILARITY_THRESHOLD = 0.7
APPROACH_TEXT_SIMILARITY_THRESHOLD = 0.88
REASONING_MIN_CHECKS_FOR_RECORD = 2
REASONING_MAX_NAMES_IN_NOTE = 4
REASONING_HISTORY_REQUIREMENTS = 4
REASONING_HISTORY_ENTRIES_PER_REQUIREMENT = 6
REASONING_PLAN_MAX_PATHS = 3
REASONING_CITATION_MAX_FILES = 3
REASONING_CITATION_MAX_CITATIONS = 3
REASONING_MAX_NOTE_CHARS = 1800
REASONING_SCORE_CONTRADICTION_WINDOW = 3
REPEAT_CALL_HARD = 5


# Output shaping and synchronization -----------------------------------------
EVIDENCE_MAX_GROUPS = 8
EVIDENCE_MAX_EXAMPLES = 3
LOCK_POLL_INTERVAL_S = 0.02
TEAM_STALLED_MIN_AGE_S = _env_float("JINX_TEAM_STALLED_MIN_AGE_S", 30.0, minimum=0.0)
TEAM_METADATA_MAX_BYTES = _env_int("JINX_TEAM_METADATA_MAX_BYTES", 1_000_000, minimum=1024, maximum=64 * 1024 * 1024)
TEAM_SWARM_MEMBER_LIMIT = _env_int("JINX_TEAM_SWARM_MEMBER_LIMIT", 16, minimum=1, maximum=128)
TEAM_SWARM_TASK_LIMIT = _env_int("JINX_TEAM_SWARM_TASK_LIMIT", 16, minimum=1, maximum=128)
TEAM_SWARM_QUEUE_LIMIT = _env_int("JINX_TEAM_SWARM_QUEUE_LIMIT", 8, minimum=1, maximum=128)
TEAM_MAX_OUT_CHARS = 12_000
TEAM_MAX_FULL_CHARS = 400_000
TEAM_DIFF_LINES = 160
TEAM_FILE_DIFF_LINES = 80
TEAM_DIFF_ROUNDS = 3
TEAM_ROUNDS_SHOWN = 8
TEAM_LIST_SHOWN = 12
TEAM_SYNCHRONIZE_BYTES = 1_048_576
TEAM_MAX_FILE_BYTES = 400_000
TEAM_MAX_PATCH_BYTES = 5_000_000


# Self-patch controls ---------------------------------------------------------
SELF_PATCH_ENABLED = os.environ.get("JINX_SELF_PATCH", "1") not in ("0", "false", "False")
SELF_PATCH_ALLOW_PROTECTED = os.environ.get("JINX_ALLOW_PROTECTED_EDITS", "0") in (
    "1", "true", "True",
)
SELF_PATCH_VERIFY_TIMEOUT_S = _env_int("JINX_SELF_PATCH_TIMEOUT", 600, minimum=0)
SELF_PATCH_FILE_LOCK_TIMEOUT_S = _env_float("JINX_SELF_PATCH_FILE_LOCK_TIMEOUT_S", 10.0, minimum=0.0)
SELF_PATCH_GATE_LOCK_TIMEOUT_S = _env_float("JINX_SELF_PATCH_GATE_LOCK_TIMEOUT_S", 30.0, minimum=0.0)
INSTALL_COMMAND_TIMEOUT_S = _env_int("JINX_INSTALL_COMMAND_TIMEOUT_S", 120, minimum=1, maximum=900)
