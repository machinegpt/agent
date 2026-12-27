# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Search indexing, ranking and bounded rendering for the shared knowledge store.

The retrieval layer accepts validated records and does not open files or own
store lifecycle. knowledge.py remains responsible for loading durable records
and exposes compatibility wrappers around these pure ranking operations.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import prompts
from .config import (
    KNOWLEDGE_CHAR_NGRAM_SIZE, KNOWLEDGE_TOKEN_MATCH_LIMIT,
    KNOWLEDGE_BM25_K1 as _BM25_K1, KNOWLEDGE_BM25_B as _BM25_B,
    KNOWLEDGE_PREDICATE_WEIGHTS as PREDICATE_WEIGHT,
    KNOWLEDGE_STATUS_BOOSTS as STATUS_BOOST,
    KNOWLEDGE_FIELD_WEIGHTS as _FIELD_WEIGHTS,
    KNOWLEDGE_GRAPH_DEPTH as GRAPH_DEPTH,
    KNOWLEDGE_SEARCH_LIMIT as SEARCH_LIMIT,
    KNOWLEDGE_BUDGET_CHARS as BUDGET_CHARS,
    KNOWLEDGE_RECORD_LINE_CHARS as RECORD_LINE_CHARS,
)
from .knowledge_text import _age_days, _content_tokens, _norm, _slug, _tokens

SHARED_KNOWLEDGE_HEADER = prompts.SHARED_KNOWLEDGE_HEADER
DEFAULT_STATUSES = ("active", "disputed")


@dataclass
class Hit:
    """A ranked record plus the evidence for its rank (which fields matched)."""

    record: KnowledgeRecord
    score: float = 0.0
    reasons: List[str] = field(default_factory=list)


@dataclass
class _SearchIndex:
    """Small in-memory index built once for a search request."""

    tokens: Dict[str, Dict[str, List[str]]]
    counts: Dict[str, Dict[str, Counter]]
    lengths: Dict[str, Dict[str, int]]
    field_df: Dict[str, Counter]
    global_df: Counter
    average_lengths: Dict[str, float]
    vocabulary: set
    gram_index: Dict[str, set]
    document_count: int


def _field_text(record: KnowledgeRecord) -> Dict[str, str]:
    return {
        "id": record.id,
        "subject": record.subject,
        "object": record.object,
        "relation": record.relation,
        "tags": " ".join(record.tags),
        "type": record.type,
        "body": record.body,
        "context": " ".join(f"{k} {v}" for k, v in record.context.items()),
        "evidence": record.provenance.evidence,
        "source": record.provenance.source,
    }


def _char_ngrams(token: str, size: int = KNOWLEDGE_CHAR_NGRAM_SIZE) -> set:
    if len(token) < size:
        return {token} if token else set()
    return {token[i:i + size] for i in range(len(token) - size + 1)}


def _build_search_index(records: Sequence[KnowledgeRecord]) -> _SearchIndex:
    fields = [name for name, _ in _FIELD_WEIGHTS]
    token_docs: Dict[str, Dict[str, List[str]]] = {}
    count_docs: Dict[str, Dict[str, Counter]] = {}
    length_docs: Dict[str, Dict[str, int]] = {}
    field_df: Dict[str, Counter] = {name: Counter() for name in fields}
    global_df: Counter = Counter()
    vocabulary: set = set()
    gram_index: Dict[str, set] = {}
    total_lengths: Counter = Counter()

    for record in records:
        record_tokens: Dict[str, List[str]] = {}
        record_counts: Dict[str, Counter] = {}
        record_lengths: Dict[str, int] = {}
        all_record_terms: set = set()
        for name, value in _field_text(record).items():
            terms = _tokens(value)
            counts = Counter(terms)
            record_tokens[name] = terms
            record_counts[name] = counts
            record_lengths[name] = len(terms)
            total_lengths[name] += len(terms)
            if counts:
                field_df[name].update(counts.keys())
                all_record_terms.update(counts.keys())
                vocabulary.update(counts.keys())
        token_docs[record.id] = record_tokens
        count_docs[record.id] = record_counts
        length_docs[record.id] = record_lengths
        global_df.update(all_record_terms)

    for token in vocabulary:
        for gram in _char_ngrams(token):
            gram_index.setdefault(gram, set()).add(token)

    count = len(records)
    averages = {
        name: (total_lengths[name] / float(count)) if count else 1.0
        for name in fields
    }
    return _SearchIndex(
        tokens=token_docs,
        counts=count_docs,
        lengths=length_docs,
        field_df=field_df,
        global_df=global_df,
        average_lengths=averages,
        vocabulary=vocabulary,
        gram_index=gram_index,
        document_count=count,
    )


def _idf(document_frequency: int, document_count: int) -> float:
    """Positive BM25 inverse-document-frequency, common words fade naturally."""
    if document_count <= 0:
        return 0.0
    df = max(0, min(document_count, int(document_frequency)))
    return math.log(1.0 + (document_count - df + 0.5) / (df + 0.5))


def _token_similarity(left: str, right: str) -> float:
    """Conservative word-form matching without language-specific stop/suffix lists."""
    if left == right:
        return 1.0
    if min(len(left), len(right)) < 4:
        return 0.0

    # Inflections and many English plurals retain a stable word beginning.
    shorter = left if len(left) <= len(right) else right
    longer = right if shorter is left else left
    if longer.startswith(shorter):
        return 0.86

    left_grams = _char_ngrams(left)
    right_grams = _char_ngrams(right)
    overlap = len(left_grams & right_grams)
    dice = (2.0 * overlap) / float(len(left_grams) + len(right_grams))

    prefix = 0
    for a, b in zip(left, right):
        if a != b:
            break
        prefix += 1
    # Require both a meaningful shared beginning and substantial character
    # overlap. This catches endings such as память/памяти but avoids loose matches.
    if prefix >= 3 and dice >= 0.55:
        return min(0.84, max(0.60, dice))
    if len(left) >= 6 and len(right) >= 6 and dice >= 0.72:
        return min(0.78, dice)
    return 0.0


def _best_token_matches(
    query_token: str,
    index: _SearchIndex,
    limit: int = KNOWLEDGE_TOKEN_MATCH_LIMIT,
) -> List[Tuple[str, float]]:
    """Return exact and nearby word forms, with exact matches ranked first."""
    if len(query_token) < 4 or not index.vocabulary:
        return [(query_token, 1.0)] if query_token in index.vocabulary else []

    candidates: set = set()
    for gram in _char_ngrams(query_token):
        candidates.update(index.gram_index.get(gram, ()))
    if query_token in index.vocabulary:
        candidates.add(query_token)
    if not candidates:
        return []

    matches: List[Tuple[str, float, float]] = []
    for candidate in candidates:
        quality = _token_similarity(query_token, candidate)
        if quality < 0.55:
            continue
        information = _idf(index.global_df.get(candidate, 0), index.document_count)
        matches.append((candidate, quality, information))

    # Keep several close forms: an exact form in one record must not prevent
    # matching inflected forms used by other records.
    matches.sort(key=lambda item: (-item[1], -item[2], item[0]))
    return [(token, quality) for token, quality, _ in matches[:max(1, limit)]]


def _resolve_query_tokens(
    query_tokens: Sequence[str], index: _SearchIndex,
) -> Dict[str, List[Tuple[str, float]]]:
    return {token: _best_token_matches(token, index) for token in dict.fromkeys(query_tokens)}


def _lexical_score(
    record: KnowledgeRecord,
    query_tokens: Sequence[str],
    query_norm: str,
    *,
    index: _SearchIndex,
    resolved_tokens: Dict[str, List[Tuple[str, float]]],
    project: str = "",
    component: str = "",
    prefer_project: str = "",
) -> Tuple[float, List[str], bool]:
    """Field-weighted BM25 with corpus IDF and cautious word-form matching.

    No words are removed. A term repeated in nearly every record contributes
    little through IDF, while distinctive terms have a stronger influence.
    """
    score = 0.0
    reasons: List[str] = []
    matched_importance = 0.0
    total_importance = 0.0
    lexical_match = False
    field_counts = index.counts.get(record.id, {})
    field_lengths = index.lengths.get(record.id, {})
    field_tokens = index.tokens.get(record.id, {})

    for token in dict.fromkeys(query_tokens):
        variants = resolved_tokens.get(token, [])
        variant_importance = max(
            (_idf(index.global_df.get(term, 0), index.document_count) * quality
             for term, quality in variants),
            default=0.0,
        )
        if variants:
            total_importance += max(variant_importance, 0.05)

        token_was_found = False
        for field_name, field_weight in _FIELD_WEIGHTS:
            best_contribution = 0.0
            best_variant = ""
            best_quality = 0.0
            for matched_token, quality in variants:
                tf = field_counts.get(field_name, Counter()).get(matched_token, 0)
                if not tf:
                    continue
                df = index.field_df[field_name].get(matched_token, 0)
                term_idf = _idf(df, index.document_count)
                doc_len = field_lengths.get(field_name, 0)
                avg_len = max(index.average_lengths.get(field_name, 1.0), 1.0)
                denominator = tf + _BM25_K1 * (1.0 - _BM25_B + _BM25_B * doc_len / avg_len)
                bm25 = (tf * (_BM25_K1 + 1.0)) / max(denominator, 1e-9)
                contribution = field_weight * term_idf * bm25 * quality
                if contribution > best_contribution:
                    best_contribution = contribution
                    best_variant = matched_token
                    best_quality = quality
            if best_variant:
                score += best_contribution
                reasons.append(("%s:%s" if best_quality == 1.0 else "%s~%s") % (field_name, token))
                token_was_found = True
                lexical_match = True

        if token_was_found:
            matched_importance += max(variant_importance, 0.05)

    if total_importance:
        score += 1.5 * (matched_importance / total_importance)

    # Adjacent query terms preserve short relationships such as "not enabled"
    # / "не использует". Negation is kept as ordinary searchable text, not a
    # manually maintained special case.
    phrase_fields = {"subject", "object", "relation", "tags", "body", "context"}
    for left_query, right_query in zip(query_tokens, query_tokens[1:]):
        left_variants = {term for term, _ in resolved_tokens.get(left_query, [])}
        right_variants = {term for term, _ in resolved_tokens.get(right_query, [])}
        if not left_variants or not right_variants:
            continue
        pair_found = False
        for name, tokens in field_tokens.items():
            if name not in phrase_fields:
                continue
            if any(tokens[i] in left_variants and tokens[i + 1] in right_variants
                   for i in range(len(tokens) - 1)):
                pair_found = True
                break
        if pair_found:
            left_idf = max(
                (_idf(index.global_df.get(term, 0), index.document_count) * quality
                 for term, quality in resolved_tokens.get(left_query, [])),
                default=0.05,
            )
            right_idf = max(
                (_idf(index.global_df.get(term, 0), index.document_count) * quality
                 for term, quality in resolved_tokens.get(right_query, [])),
                default=0.05,
            )
            score += min(1.2, 0.45 * math.sqrt(max(left_idf, 0.05) * max(right_idf, 0.05)))
            reasons.append("adjacent:%s %s" % (left_query, right_query))
            lexical_match = True

    if query_norm:
        normalized_record_text = _norm(record.statement + " " + record.body)
        if query_norm in normalized_record_text:
            score += 2.0
            reasons.append("phrase")
            lexical_match = True

    score += 2.0 * record.state.confidence
    score += STATUS_BOOST.get(record.state.status, 0.0)
    if record.state.stale:
        score -= 3.0
    score += max(0.0, 1.5 - _age_days(record.provenance.updated_at) / 120.0)

    rec_project = _norm(record.context.get("project"))
    rec_component = _norm(record.context.get("component"))
    if project:
        if rec_project == _norm(project):
            score += 4.0
            reasons.append("project")
        elif rec_project:
            score -= 1.0
    if component:
        if rec_component == _norm(component):
            score += 3.0
            reasons.append("component")
        elif rec_component:
            score -= 0.5
    if prefer_project and rec_project == _norm(prefer_project):
        score += 3.0
        reasons.append("home-project")
    return score, reasons, lexical_match


def _passes_filters(
    record: KnowledgeRecord, *, project: str, component: str,
    types: Optional[Sequence[str]], statuses: Sequence[str], tags: Sequence[str],
) -> bool:
    if record.state.status not in statuses:
        return False
    if types and record.type not in {_slug(t, 32) for t in types}:
        return False
    if project and _norm(record.context.get("project")) not in ("", _norm(project)):
        return False
    if component and _norm(record.context.get("component")) not in ("", _norm(component)):
        return False
    if tags:
        have = {_norm(t) for t in record.tags}
        if not any(_norm(t) in have for t in tags):
            return False
    return True


def search_records(
    all_records: Sequence[Any],
    query: str = "",
    *,
    project: str = "",
    component: str = "",
    types: Optional[Sequence[str]] = None,
    statuses: Optional[Sequence[str]] = None,
    tags: Optional[Sequence[str]] = None,
    limit: int = SEARCH_LIMIT,
    expand: bool = True,
    prefer_project: str = "",
) -> List[Hit]:
    """Search with field-weighted BM25. No stopword lists or language tables.

    Corpus IDF automatically downweights ubiquitous terms. Similar surface forms
    can match through conservative character overlap, while exact field matches
    remain strongest. Relation expansion is kept as a separate second stage.
    """
    records_list = list(all_records)
    wanted_statuses = tuple(statuses) if statuses else DEFAULT_STATUSES
    records = {r.id: r for r in records_list}
    candidates = [
        r for r in records_list
        if _passes_filters(
            r, project=project, component=component,
            types=types, statuses=wanted_statuses, tags=tags or (),
        )
    ]
    query_tokens = _content_tokens(query)
    query_norm = " ".join(_tokens(query))
    search_index = _build_search_index(candidates)
    resolved_tokens = _resolve_query_tokens(query_tokens, search_index)

    # One reverse index per search keeps incoming graph expansion linear in edges.
    incoming: Dict[str, List[Tuple[str, KnowledgeRecord]]] = {}
    for other in records_list:
        for edge in other.relations:
            if edge.target in records:
                incoming.setdefault(edge.target, []).append((edge.predicate, other))

    def neighbors(record: KnowledgeRecord):
        for edge in record.relations:
            other_record = records.get(edge.target)
            if other_record is not None:
                yield edge.predicate, "out", other_record
        for predicate, other_record in incoming.get(record.id, []):
            yield predicate, "in", other_record

    hits: Dict[str, Hit] = {}
    for record in candidates:
        if query_tokens or query_norm:
            score, reasons, lexical_match = _lexical_score(
                record,
                query_tokens,
                query_norm,
                index=search_index,
                resolved_tokens=resolved_tokens,
                project=project,
                component=component,
                prefer_project=prefer_project,
            )
            # Context bonuses alone must not make an unrelated record a text hit.
            if query_tokens and not lexical_match:
                continue
        else:
            score = 2.0 * record.state.confidence + STATUS_BOOST.get(record.state.status, 0.0)
            score += max(0.0, 1.5 - _age_days(record.provenance.updated_at) / 120.0)
            reasons = ["recent"]
            if _norm(record.context.get("project")) == _norm(prefer_project) and prefer_project:
                score += 3.0
                reasons.append("home-project")
        hits[record.id] = Hit(record=record, score=score, reasons=list(dict.fromkeys(reasons)))

    if expand and hits and GRAPH_DEPTH:
        seeds = sorted(hits.values(), key=lambda h: (-h.score, h.record.id))[: max(limit * 2, 12)]
        for seed in seeds:
            best: Dict[str, float] = {seed.record.id: seed.score}
            frontier: List[Tuple[KnowledgeRecord, int]] = [(seed.record, 1)]
            while frontier:
                current, depth = frontier.pop(0)
                if depth > GRAPH_DEPTH:
                    continue
                for predicate, direction, other in neighbors(current):
                    if not _passes_filters(
                        other, project=project, component=component,
                        types=types, statuses=wanted_statuses, tags=tags or (),
                    ):
                        continue
                    decay = 0.35 if depth == 1 else 0.15
                    weight = PREDICATE_WEIGHT.get(predicate, 0.5)
                    proposed = seed.score * decay * weight
                    if proposed <= best.get(other.id, 0.0) + 1e-9:
                        continue
                    best[other.id] = proposed
                    existing = hits.get(other.id)
                    reason = "via %s %s %s" % (direction, predicate, seed.record.id)
                    if existing is None:
                        hits[other.id] = Hit(record=other, score=proposed, reasons=[reason])
                    else:
                        existing.score += proposed * 0.5
                        existing.reasons.append(reason)
                    frontier.append((other, depth + 1))

    ranked = sorted(
        hits.values(),
        key=lambda h: (-h.score, _age_days(h.record.provenance.updated_at), h.record.id),
    )[: max(1, limit)]
    for hit in ranked:
        hit.reasons = list(dict.fromkeys(hit.reasons))
    return ranked


def render_hits( hits: Sequence[Hit], *, budget: int = BUDGET_CHARS) -> Dict[str, Any]:
    """Render ranked hits into one bounded prompt block.

    Returns the text, the ids actually shown (for credit/telemetry) and how many
    were omitted by the budget. The caller can inject the result without
    re-deriving any cost bound.
    """
    header = SHARED_KNOWLEDGE_HEADER
    budget = max(len(header) + 2, int(budget))
    lines: List[str] = []
    applied: List[str] = []
    used = len(header)
    for hit in hits:
        record = hit.record
        # `!` = disputed OR stale: matches SHARED_KNOWLEDGE_HEADER so the model
        # does not treat a stale dependency as a quiet dash.
        marker = "!" if (record.state.status == "disputed" or record.state.stale) else "-"
        meta = "[%s] conf=%.2f %s" % (record.type, record.state.confidence, record.state.status)
        if record.state.stale:
            meta += " STALE"
        line = "%s %s | %s" % (marker, record.statement, meta)
        where = " ".join(
            "%s=%s" % (key, value) for key, value in sorted(record.context.items()) if value
        )
        if where:
            line += " | " + where
        if record.provenance.source:
            line += " | src=" + record.provenance.source
        line += " | id=" + record.id
        via = next((reason[4:] for reason in hit.reasons if reason.startswith("via ")), "")
        if via:
            line += " | via=" + via
        # Never truncate id=: confirm/link/revise/retract need the full handle.
        # Trim the statement/meta head instead, the way tool-result caps keep a
        # usable tail under JINX_HISTORY_RESULT_CHARS.
        if len(line) > RECORD_LINE_CHARS:
            id_suffix = " | id=" + record.id
            via_suffix = (" | via=" + via) if via else ""
            tail = id_suffix + via_suffix
            head_budget = max(48, RECORD_LINE_CHARS - len(tail) - 1)
            head = line[: max(0, len(line) - len(tail))]
            if len(head) > head_budget:
                head = head[:head_budget].rstrip() + "…"
            line = head + tail
        projected = used + 1 + len(line)
        if projected > budget:
            continue
        lines.append(line)
        applied.append(record.id)
        used = projected
    if not lines:
        return {"text": "", "applied": [], "omitted": len(hits)}
    return {
        "text": header + "\n" + "\n".join(lines),
        "applied": applied,
        "omitted": max(0, len(hits) - len(applied)),
    }
