# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Pure scoring, strategy similarity and terminal quality-gate rules.

The runner owns process state and execution sequencing. This module owns the
value-level decisions used to determine progress, recovery and completion.
"""

from __future__ import annotations

import difflib
import hashlib
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import yaml

from . import errors, prompts
from .config import (
    APPROACH_GRAPH_SIMILARITY_THRESHOLD, APPROACH_TEXT_SIMILARITY_THRESHOLD,
    RUN_NO_PROGRESS_CAP as NO_PROGRESS_CAP, RUN_NO_STATE_CAP as NO_STATE_CAP,
)
from .state import StateBlock, is_count

logger = logging.getLogger("jinx.runner")

_RESULT_NOISE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:ms|s|sec|secs|seconds)\b|0x[0-9a-fA-F]+"
    r"|\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d+)?Z?"
)

def _digest(text: str) -> str:
    """A short, stable fingerprint. Not a security boundary, only an identity."""
    return hashlib.blake2b(text.encode("utf-8", "replace"), digest_size=6).hexdigest()

def check_exit(
    scores: List[Dict[str, Any]], min_rounds: int, rnd: int,
    *, last_round_had_command: Optional[bool] = None,
    confirmation_pending: bool = False,
) -> bool:
    """Evaluate exit conditions, including command confirmation."""
    if rnd < min_rounds or confirmation_pending:
        return False
    if not scores or len(scores) < 2:
        return False
    # Count distinct, positive, integer round numbers rather than list entries:
    # legacy round=0 defaults, duplicates, and malformed values are not proof
    # that two scored rounds actually ran.
    scored_rounds = set()
    for entry in scores:
        number = _get_val(entry, "round")
        if is_count(number) and number > 0:
            scored_rounds.add(number)
    if len(scored_rounds) < 2:
        return False
    if _get_val(scores[-1], "round") != rnd:
        return False

    has_scores, latest_all_pass = _latest_scores(scores)
    if not has_scores or not latest_all_pass:
        return False
    # A pass directly after a failed score is only a confirmation when the
    # current round actually executed a tool/check. Editing debt or rewriting
    # the score without running the proof is not a confirmation.
    if (
        last_round_had_command is False and len(scores) >= 2
        and not _score_entry_passes(scores[-2])
    ):
        return False

    return True


def _get_val(obj: Any, key: str, default: Any = None) -> Any:
    """Helper to get a value from either a dictionary or an object attribute."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    if hasattr(obj, key):
        return getattr(obj, key)
    return default


def _extract_graph_data(g: Any) -> Optional[Dict[str, Any]]:
    """Extracts graph data from a dict or Pydantic model."""
    if g is None:
        return None
    if hasattr(g, "model_dump"):
        return g.model_dump()
    if isinstance(g, dict):
        return g
    return None


def _node_ids(g: Dict[str, Any]) -> set:
    """Returns the set of normalized node IDs from a graph dict."""
    raw = g.get("nodes")
    if not isinstance(raw, list):
        return set()
    return {
        str(n.get("id", "")).strip().lower()
        for n in raw if isinstance(n, dict) and n.get("id")
    }


def _edge_keys(g: Dict[str, Any]) -> set:
    """Returns the set of (source, relation, target) tuples from a graph dict."""
    raw = g.get("edges")
    if not isinstance(raw, list):
        return set()
    return {
        (
            str(e.get("source", "")).strip().lower(),
            str(e.get("relation", "")).strip().lower(),
            str(e.get("target", "")).strip().lower(),
        )
        for e in raw
        if isinstance(e, dict) and e.get("source") and e.get("target")
    }

def _approach_text(entry: Any) -> str:
    """Return the durable strategy description, excluding fields later abridged from history.

    ``plan``, ``hypothesis`` and ``cause`` are intentionally not identity fields:
    score compaction drops them from older rounds, which otherwise changes a
    historical strategy's signature and can manufacture a new deadlock cluster.
    """
    value = _get_val(entry, "approach", "")
    text = value.casefold() if isinstance(value, str) else str(value or "").casefold()
    text = _RESULT_NOISE.sub(" ", text)
    text = re.sub(r"[^\w\u0400-\u04ff]+", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


def _approach_graph_signature(graph: Any) -> str:
    """Canonical signature for a strategy graph, independent of list ordering."""
    data = _extract_graph_data(graph) or {}
    nodes = sorted(
        (str(node.get("id", "")).strip().casefold(), str(node.get("type", "")).strip().casefold())
        for node in data.get("nodes", []) if isinstance(node, dict) and node.get("id")
    ) if isinstance(data.get("nodes"), list) else []
    edges = sorted(
        (str(edge.get("source", "")).strip().casefold(),
         str(edge.get("relation", "")).strip().casefold(),
         str(edge.get("target", "")).strip().casefold())
        for edge in data.get("edges", [])
        if isinstance(edge, dict) and edge.get("source") and edge.get("target")
    ) if isinstance(data.get("edges"), list) else []
    if not nodes and not edges:
        return ""
    return yaml.safe_dump({"nodes": nodes, "edges": edges}, allow_unicode=True, sort_keys=True, default_flow_style=False)


def _approach_signature(entry: Any) -> str:
    graph = _approach_graph_signature(_get_val(entry, "approach_graph"))
    if graph:
        return "graph:" + graph
    text = _approach_text(entry)
    return "text:" + text if text else "text:unspecified"


def _text_strategy_similarity(entry1: Any, entry2: Any) -> float:
    """Conservative lexical similarity. This is not semantic understanding."""
    left, right = _approach_text(entry1), _approach_text(entry2)
    if not left or not right:
        return 1.0 if left == right and bool(left) else 0.0
    # SequenceMatcher can produce different ratios when its arguments are
    # swapped. Use the conservative minimum of both directions so clustering
    # is a relation, not an artefact of score-history order. Exact matches
    # still have a ratio of 1.0 in both directions.
    sequence = min(
        difflib.SequenceMatcher(None, left, right, autojunk=False).ratio(),
        difflib.SequenceMatcher(None, right, left, autojunk=False).ratio(),
    )
    left_tokens, right_tokens = set(left.split()), set(right.split())
    union = left_tokens | right_tokens
    jaccard = len(left_tokens & right_tokens) / len(union) if union else 0.0
    overlap = len(left_tokens & right_tokens)
    left_coverage = overlap / len(left_tokens) if left_tokens else 0.0
    right_coverage = overlap / len(right_tokens) if right_tokens else 0.0
    # Symmetric containment is deliberately conservative: "inspect parser"
    # must not absorb "inspect parser then replace it with a streaming parser".
    mutual_coverage = min(left_coverage, right_coverage)
    return max(sequence, jaccard, mutual_coverage)


def _are_approaches_similar(entry1: Any, entry2: Any) -> bool:
    """Compare complete graphs first, otherwise catch near-identical prose variants."""
    graph1 = _extract_graph_data(_get_val(entry1, "approach_graph"))
    graph2 = _extract_graph_data(_get_val(entry2, "approach_graph"))

    if graph1 and graph2:
        nodes1, nodes2 = _node_ids(graph1), _node_ids(graph2)
        edges1, edges2 = _edge_keys(graph1), _edge_keys(graph2)
        if nodes1 or edges1 or nodes2 or edges2:
            node_union, edge_union = nodes1 | nodes2, edges1 | edges2
            node_sim = len(nodes1 & nodes2) / len(node_union) if node_union else None
            edge_sim = len(edges1 & edges2) / len(edge_union) if edge_union else None
            available = [value for value in (node_sim, edge_sim) if value is not None]
            return bool(available) and (sum(available) / len(available)) >= APPROACH_GRAPH_SIMILARITY_THRESHOLD

    # A wording-only change must not automatically create a new strategy cluster.
    return _text_strategy_similarity(entry1, entry2) >= APPROACH_TEXT_SIMILARITY_THRESHOLD


def _select_representative(cluster: List[Any], entry: Any) -> Any:
    """Selects the first similar representative of the cluster."""
    for member in cluster:
        if _are_approaches_similar(entry, member):
            return member
    return None

def _deadlock_signature(scores: List[Any]) -> str:
    """Fingerprint stable representatives of the distinct failing strategy clusters."""
    failing_entries_by_req: Dict[str, List[Any]] = {}
    for entry in scores:
        requirements = _get_val(entry, "requirements") or {}
        if not isinstance(requirements, dict):
            continue
        for req, passed in requirements.items():
            if not passed:
                failing_entries_by_req.setdefault(str(req), []).append(entry)

    signatures: List[Tuple[str, List[str]]] = []
    for req, entries in failing_entries_by_req.items():
        clusters: List[List[Any]] = []
        for entry in entries:
            matched = None
            for cluster in clusters:
                if _select_representative(cluster, entry) is not None:
                    matched = cluster
                    break
            if matched is None:
                clusters.append([entry])
            else:
                matched.append(entry)
        if len(clusters) < 3:
            continue
        representatives = []
        for cluster in clusters:
            # This signature must survive score compaction: the durable approach
            # / graph are retained, unlike plan, hypothesis and cause.
            representatives.append(_approach_signature(cluster[0]))
        signatures.append((req, sorted(representatives)))

    if not signatures:
        return ""
    return _digest(yaml.safe_dump(sorted(signatures), allow_unicode=True, sort_keys=True, default_flow_style=False))


def _score_entry_passes(entry: Any) -> bool:
    """Whether one score satisfies the full, non-coercing requirement contract."""
    reqs = _get_val(entry, "requirements")
    if not isinstance(reqs, dict) or not reqs:
        return False
    if any(not isinstance(key, str) or not key.strip() for key in reqs):
        return False
    passed = sum(value is True for value in reqs.values())
    pass_count = _get_val(entry, "pass_count")
    return (
        _get_val(entry, "all_pass", False) is True
        and passed == len(reqs)
        and is_count(pass_count)
        and pass_count == passed
    )


def _latest_scores(scores: List[Any]) -> Tuple[bool, bool]:
    """Return whether a score exists and whether its full requirement contract passes.

    A bare ``all_pass: true`` is not sufficient: a score must name at least one
    requirement, every value must be the literal boolean ``True``, and
    ``pass_count`` must equal the number of passed requirements. Keep this check
    shared with confirmation bookkeeping so an invalid earlier score cannot be
    mistaken for a successful round.
    """
    if not scores:
        return False, False
    return True, _score_entry_passes(scores[-1])

def _no_progress_stalled(ledger: Dict[str, Any]) -> bool:
    """Whether the controller should inject recovery instructions instead of repeating."""
    return (
        ledger.get("no_state_streak", 0) >= NO_STATE_CAP
        or ledger.get("dead_streak", 0) >= NO_PROGRESS_CAP
        or ledger.get("same_state_streak", 0) >= NO_PROGRESS_CAP
    )


def _abort_no_progress(ledger: Dict[str, Any], rnd: int) -> str:
    """Legacy name retained: schedule a recovery turn without ending the agent/session."""
    streak = max(
        int(ledger.get("no_state_streak", 0) or 0),
        int(ledger.get("dead_streak", 0) or 0),
        int(ledger.get("same_state_streak", 0) or 0),
    )
    recoveries = int(ledger.get("recoveries", 0) or 0) + 1
    ledger["recoveries"] = recoveries
    ledger["recovery_mode"] = True
    stage = min(recoveries, 3)
    ledger["recovery_stage"] = stage
    ledger["no_state_streak"] = 0
    ledger["same_state_streak"] = 0
    ledger["dead_streak"] = 0
    ledger["round_calls"] = 0
    ledger["round_novel"] = 0
    logger.warning(errors.LOG_MESSAGES['runner.jinx_entering_recovery_stage'], stage, rnd)
    return (
        prompts.NO_PROGRESS_RECOVERY % {
            "rnd": rnd, "streak": streak, "attempt": recoveries,
        }
        + "\n" + prompts.NO_PROGRESS_RECOVERY_STAGES[stage]
    )


def _recover_deadlock(ledger: Dict[str, Any], rnd: int) -> str:
    """A strategy deadlock is a signal to change route, not a reason to terminate."""
    return _abort_no_progress(ledger, rnd)


def _task_preflight_ready(
    jinx: Dict[str, Any], *, required: bool = False, required_version: Optional[int] = None,
) -> bool:
    """Return whether the current task passed the durable research/design gate.

    Older manifests without ``preflight_required`` retain their existing behavior.
    The flag is written by JINX when a task starts and mirrored in run_state so a
    transient manifest read failure cannot silently reopen the write gate.
    """
    if jinx.get("preflight_required") is not True and not required:
        return True
    state = jinx.get("state") if isinstance(jinx.get("state"), dict) else {}
    try:
        report = StateBlock.model_validate({"preflight": state.get("preflight")}).preflight
        minimum_version = required_version if required_version is not None else jinx.get("preflight_schema_required")
        return (report is not None and report.stage == "ready"
                and (not isinstance(minimum_version, int) or report.schema_version >= minimum_version))
    except Exception:
        return False



def _quality_review_dimension_floor(jinx: Dict[str, Any]) -> int:
    """Return the number of distinct quality dimensions required by task depth."""
    state = jinx.get("state") if isinstance(jinx.get("state"), dict) else {}
    preflight = state.get("preflight") if isinstance(state.get("preflight"), dict) else {}
    return {"light": 1, "standard": 2, "deep": 3}.get(preflight.get("depth"), 2)


def _quality_review_requires_execution_check(jinx: Dict[str, Any]) -> bool:
    """Whether required code deliverables need executable final-review evidence.

    Use the structured preflight deliverable contract, never task-word
    heuristics: reading a source file cannot prove that code builds or runs.
    """
    state = jinx.get("state") if isinstance(jinx.get("state"), dict) else {}
    preflight = state.get("preflight") if isinstance(state.get("preflight"), dict) else {}
    if preflight.get("output_mode") not in ("artifact", "mixed"):
        return False
    deliverables = preflight.get("deliverables")
    if not isinstance(deliverables, list):
        return False
    executable_kinds = {"source", "patch", "build"}
    return any(
        isinstance(item, dict)
        and item.get("required") is True
        and item.get("kind") in executable_kinds
        for item in deliverables
    )


def _quality_review_ready(
    jinx: Dict[str, Any], scores: List[Any], rnd: int,
    ledger: Optional[Dict[str, Any]] = None,
) -> bool:
    """Require a current plateau review and executable evidence for code artifacts."""
    preflight_required = bool(
        jinx.get("preflight_required") is True
        or (ledger and ledger.get("preflight_required") is True)
    )
    if not preflight_required:
        return True  # Preserve exit behavior for legacy sessions created before preflight.
    state = jinx.get("state") if isinstance(jinx.get("state"), dict) else {}
    review = state.get("quality_review") if isinstance(state.get("quality_review"), dict) else {}
    if not review or review.get("verdict") != "no_material_gap":
        return False
    latest = scores[-1] if scores else None
    latest_round = _get_val(latest, "round", None)
    if latest_round != rnd or review.get("reviewed_round") != rnd:
        return False
    requirements = _get_val(latest, "requirements", {}) or {}
    if (
        not isinstance(requirements, dict) or not requirements
        or not all(type(value) is bool and value for value in requirements.values())
        or _get_val(latest, "all_pass", False) is not True
        or _get_val(latest, "pass_count", None) != len(requirements)
    ):
        return False
    dimensions = review.get("dimensions")
    evidence = review.get("evidence")
    requirement_evidence = review.get("requirement_evidence")
    if not isinstance(dimensions, list) or len(set(dimensions)) < _quality_review_dimension_floor(jinx):
        return False
    if not isinstance(evidence, list) or not evidence or any(not str(item).strip() for item in evidence):
        return False
    # The state merger validates evidence IDs against host receipts. Keep a
    # defensive runtime check too: a persisted/legacy review must not bypass
    # the requirement-to-proof contract at the terminal gate.
    if (not isinstance(requirement_evidence, dict)
            or set(requirement_evidence) != set(requirements)
            or any(not isinstance(refs, list) or not refs
                   or any(not isinstance(ref, str) or not ref.strip() for ref in refs)
                   for refs in requirement_evidence.values())):
        return False
    if ledger is not None:
        # A review cannot authorize an artifact version that was subsequently
        # changed. The plateau review must itself be write-free and after it a
        # fresh read or executable check must have inspected the final version.
        if int(ledger.get("last_round_file_writes", 0) or 0) != 0:
            return False
        if int(ledger.get("quality_review_file_write_count", -1)) != int(ledger.get("file_write_count", 0)):
            return False
        preflight = state.get("preflight") if isinstance(state.get("preflight"), dict) else {}
        if preflight.get("output_mode") in ("artifact", "mixed"):
            deliverables = preflight.get("deliverables")
            required_deliverables = [
                item for item in deliverables
                if isinstance(item, dict) and item.get("required") is True
            ] if isinstance(deliverables, list) else []
            required_readback_ids = {
                item.get("verification_tool_call_id")
                for item in required_deliverables
                if isinstance(item.get("verification_tool_call_id"), str)
                and item.get("verification_tool_call_id").strip()
            }
            successful_ids = ledger.get("last_round_successful_check_ids")
            verified_read_ids = ledger.get("last_round_verified_read_ids")
            referenced_ids = {
                reference
                for references in requirement_evidence.values()
                for reference in references
            }
            # A final review must inspect the exact read-back receipts for every
            # required artifact in this write-free cycle. A fresh read of an
            # unrelated file cannot stand in for the promised deliverable.
            if (not required_deliverables
                    or len(required_readback_ids) != len(required_deliverables)
                    or not isinstance(verified_read_ids, list)
                    or not required_readback_ids.issubset(set(verified_read_ids))
                    or not required_readback_ids.issubset(referenced_ids)):
                return False
            if _quality_review_requires_execution_check(jinx):
                # For source/patch/build, byte-level read-back is necessary but
                # not sufficient: the exact final review cycle must also cite a
                # host-confirmed successful command receipt.
                if (int(ledger.get("last_round_successful_checks", 0) or 0) <= 0
                        or not isinstance(successful_ids, list)
                        or not referenced_ids.intersection(successful_ids)):
                    return False
    return True


def _quality_review_pending(
    jinx: Dict[str, Any], scores: List[Any], rnd: int,
    ledger: Optional[Dict[str, Any]] = None,
) -> bool:
    """Whether this task lacks a valid plateau review for its current passing round."""
    if not (jinx.get("preflight_required") is True or (ledger and ledger.get("preflight_required") is True)):
        return False
    return not _quality_review_ready(jinx, scores, rnd, ledger)
