# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Pure score-history and strategy similarity calculations.

This module owns deterministic interpretation of prediction verdicts,
requirement history, approach graphs and repeated attempts. It has no filesystem
side effects and does not render model-facing prose.
"""

from __future__ import annotations

import difflib
import re
from typing import Any, Dict, List, Set, Tuple

from .config import (
    APPROACH_GRAPH_SIMILARITY_THRESHOLD as SIMILARITY_THRESHOLD,
    APPROACH_TEXT_SIMILARITY_THRESHOLD as TEXT_SIMILARITY_THRESHOLD,
    REASONING_HISTORY_REQUIREMENTS as HISTORY_REQUIREMENTS,
    REASONING_HISTORY_ENTRIES_PER_REQUIREMENT as HISTORY_ENTRIES_PER_REQUIREMENT,
)


HIT_WORDS = frozenset((
    "hit", "hits", "confirmed", "correct", "true", "yes", "pass", "passed", "ok",
))
MISS_WORDS = frozenset((
    "miss", "missed", "refuted", "wrong", "false", "no", "fail", "failed", "incorrect",
))
PARTIAL_WORDS = frozenset((
    "partial", "partly", "partially", "mixed", "half", "inconclusive",
))
CAUSE_LABELS: Tuple[str, ...] = (
    "wrong_target",
    "wrong_mechanism",
    "wrong_hypothesis",
    "incomplete_test",
    "env_issue",
    "scope_misread",
    "prompt_wording",
    "unknown",
)
_APPROACH_RESULT_NOISE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:ms|s|sec|secs|seconds)\b|0x[0-9a-fA-F]+"
    r"|\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d+)?Z?"
)

def _val(entry: Any, key: str, default: Any = None) -> Any:
    """Read a score field from a mapping or model object."""
    if isinstance(entry, dict):
        return entry.get(key, default)
    return getattr(entry, key, default)


def classify_prediction(value: Any) -> str:
    """Maps a free-text verdict to 'hit', 'miss', 'partial', or '' when unusable."""
    if value is None:
        return ""
    text = " ".join(str(value).lower().split())
    if not text:
        return ""
    head = re.sub(r"[^a-z]", "", text.split(" ", 1)[0])
    if head in HIT_WORDS or text in HIT_WORDS:
        return "hit"
    if head in MISS_WORDS or text in MISS_WORDS:
        return "miss"
    if head in PARTIAL_WORDS or text in PARTIAL_WORDS:
        return "partial"
    return ""

def cause_label(value: Any) -> str:
    """Normalizes a model-written cause to one of CAUSE_LABELS, or '' if unusable.

    The label is read from free text, so "wrong_target - it is not the guard" and
    "Wrong Target" both have to land on the same label. Separators collapse to
    underscores rather than spaces, because the labels are themselves underscored
    and a space-folded string can no longer be compared against them.
    """
    if value is None:
        return ""
    text = re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")
    if not text:
        return ""
    head = text.split("_", 1)[0]
    if head in CAUSE_LABELS:
        return head
    for label in CAUSE_LABELS:
        if label in text:
            return label
    return ""

def _graph_of(entry: Any) -> Optional[Dict[str, Any]]:
    """The entry's approach graph as a plain dict, or None when it has none."""
    graph = _val(entry, "approach_graph")
    if graph is None:
        return None
    if hasattr(graph, "model_dump"):
        return graph.model_dump()
    return graph if isinstance(graph, dict) else None

def _node_ids(graph: Dict[str, Any]) -> Set[str]:
    raw = graph.get("nodes")
    if not isinstance(raw, list):
        return set()
    return {
        str(n.get("id", "")).strip().lower()
        for n in raw if isinstance(n, dict) and n.get("id")
    }

def _edge_keys(graph: Dict[str, Any]) -> Set[Tuple[str, str, str]]:
    raw = graph.get("edges")
    if not isinstance(raw, list):
        return set()
    return {
        (
            str(e.get("source", "")).strip().lower(),
            str(e.get("relation", "")).strip().lower(),
            str(e.get("target", "")).strip().lower(),
        )
        for e in raw if isinstance(e, dict) and e.get("source") and e.get("target")
    }

def approaches_similar(one: Any, other: Any) -> bool:
    """Mirror runner strategy identity: graph similarity, then symmetric text similarity.

    The runner imports this module through the prompt/reasoning path, so this
    advisory implementation intentionally avoids importing runner. Probe tests
    below keep both implementations aligned.
    """
    g1 = _graph_of(one)
    g2 = _graph_of(other)
    if g1 and g2:
        nodes1, nodes2 = _node_ids(g1), _node_ids(g2)
        edges1, edges2 = _edge_keys(g1), _edge_keys(g2)
        if nodes1 or edges1 or nodes2 or edges2:
            union_nodes = nodes1 | nodes2
            union_edges = edges1 | edges2
            node_sim = len(nodes1 & nodes2) / len(union_nodes) if union_nodes else None
            edge_sim = len(edges1 & edges2) / len(union_edges) if union_edges else None
            available = [value for value in (node_sim, edge_sim) if value is not None]
            return bool(available) and (sum(available) / len(available)) >= SIMILARITY_THRESHOLD

    left = _approach_text(one)
    right = _approach_text(other)
    if not left or not right:
        return bool(left) and left == right
    # SequenceMatcher is not symmetric, take the same conservative minimum
    # as the runner so strategy clusters never depend on score-history order.
    sequence = min(
        difflib.SequenceMatcher(None, left, right, autojunk=False).ratio(),
        difflib.SequenceMatcher(None, right, left, autojunk=False).ratio(),
    )
    left_tokens, right_tokens = set(left.split()), set(right.split())
    union = left_tokens | right_tokens
    jaccard = len(left_tokens & right_tokens) / len(union) if union else 0.0
    overlap = len(left_tokens & right_tokens)
    mutual_coverage = min(
        overlap / len(left_tokens) if left_tokens else 0.0,
        overlap / len(right_tokens) if right_tokens else 0.0,
    )
    return max(sequence, jaccard, mutual_coverage) >= TEXT_SIMILARITY_THRESHOLD

def cluster_count(entries: List[Any]) -> int:
    """How many structurally distinct approaches a list of entries represents."""
    clusters: List[List[Any]] = []
    for entry in entries or []:
        for cluster in clusters:
            if any(approaches_similar(entry, member) for member in cluster):
                cluster.append(entry)
                break
        else:
            clusters.append([entry])
    return len(clusters)

def _pass_count(entry: Any) -> int:
    try:
        return int(_val(entry, "pass_count", 0) or 0)
    except (TypeError, ValueError):
        return 0

def _requirements(entry: Any) -> Dict[str, Any]:
    reqs = _val(entry, "requirements")
    return reqs if isinstance(reqs, dict) else {}

def _key_set(entry: Any) -> Set[str]:
    return {str(k) for k in _requirements(entry)}

def prediction_stats(scores: List[Any]) -> Dict[str, int]:
    """Counts the checked predictions in a score history."""
    hit = miss = partial = 0
    for entry in scores or []:
        verdict = classify_prediction(_val(entry, "prediction_check"))
        if verdict == "hit":
            hit += 1
        elif verdict == "miss":
            miss += 1
        elif verdict == "partial":
            partial += 1
    return {
        "hit": hit,
        "miss": miss,
        "partial": partial,
        "checked": hit + miss + partial,
    }

def _requirement_history(scores: List[Any]) -> Dict[str, List[Tuple[Any, bool]]]:
    """Per requirement, the (round, passed) observations in chronological order."""
    hist: Dict[str, List[Tuple[Any, bool]]] = {}
    for entry in scores or []:
        rnd = _val(entry, "round", "?")
        for req, passed in _requirements(entry).items():
            hist.setdefault(str(req), []).append((rnd, bool(passed)))
    return hist

def _failing_by_requirement(scores: List[Any]) -> Dict[str, List[Any]]:
    reqs: Dict[str, List[Any]] = {}
    for entry in scores or []:
        for req, passed in _requirements(entry).items():
            if not passed:
                reqs.setdefault(str(req), []).append(entry)
    return reqs

def _approach_fingerprint(entry: Any) -> str:
    """An approach sentence reduced to a bag of its content words.

    Case and word order are dropped, because the question is whether two rounds
    described the same attempt in different words, and a word-set answers that
    without pretending to understand the sentence. One- and two-letter words are
    dropped as noise, and that is the only filtering: a filler word like "then"
    does distinguish two descriptions. That limit is stated rather than hidden,
    because the note only ever fires on a disagreement, and a word of difference
    can move a pair from agreement to disagreement.
    """
    words = [w for w in re.findall(r"[a-z]+", str(_val(entry, "approach", "") or "").lower())
             if len(w) > 2]
    return " ".join(sorted(set(words)))

def _approach_text(entry: Any) -> str:
    """Normalize the durable strategy description exactly as runner does."""
    value = _val(entry, "approach", "")
    text = value.casefold() if isinstance(value, str) else str(value or "").casefold()
    text = _APPROACH_RESULT_NOISE.sub(" ", text)
    text = re.sub(r"[^\w\u0400-\u04ff]+", " ", text, flags=re.UNICODE)
    return " ".join(text.split())

def _same_attempt(one: Any, other: Any) -> bool:
    """Whether two entries describe the same attempt, for repetition purposes.

    Wider than the deadlock check's notion in one deliberate way. ``_round_verdict``
    counts *structurally different* approaches, so a model that retries one idea
    forever is a single cluster and never trips it. This is the question that does
    catch it. Two graphs are compared by the shared similarity rule, without graphs
    the sentences are compared, exactly or as a bag of content words, so a retry
    that only reorders or recases the same words is still the same attempt. An
    entry that never named its approach ("unspecified" is the default the schema
    fills in) is not evidence of anything and never matches.
    """
    if _graph_of(one) and _graph_of(other):
        return approaches_similar(one, other)
    first, second = _approach_text(one), _approach_text(other)
    if first in ("", "unspecified") or second in ("", "unspecified"):
        return False
    return first == second or _approach_fingerprint(one) == _approach_fingerprint(other)

def repeat_streak(scores: List[Any]) -> List[Any]:
    """The trailing failing entries that restate one attempt without gaining anything.

    Walks back from the latest entry while the entries before it describe the same
    attempt and passed no fewer requirements than the latest one did, i.e. nothing
    was gained between them and now. A pass ends the walk: a repeat is only a
    problem while the requirements are failing. Fewer than two entries is not a
    repeat, so the result is ``[]`` rather than a streak of one.
    """
    trail: List[Any] = []
    for entry in reversed(list(scores or [])):
        if _val(entry, "all_pass", False):
            break
        trail.append(entry)
    trail.reverse()
    if len(trail) < 2:
        return []
    latest = trail[-1]
    streak = [latest]
    for earlier in reversed(trail[:-1]):
        if _same_attempt(earlier, latest) and _pass_count(earlier) >= _pass_count(latest):
            streak.insert(0, earlier)
        else:
            break
    return streak if len(streak) >= 2 else []
