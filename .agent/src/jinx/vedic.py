# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# Use of this software is governed by the JINX End User License Agreement.
"""Deterministic Vedic state projection and addressed arithmetic for JINX.

This module is intentionally an inference-time, pure-Python kernel. It does
not train parameters, run a neural network, start a worker, or persist changes.
It uses the reference geometry (192 rows, base-9 digits, addressed hot-zone
sweeps) while keeping JINX's canonical task state as the source of truth.
"""

from __future__ import annotations

import copy
import json
from functools import lru_cache
from typing import Any, Iterable, Sequence

from . import prompts

BASE_DIGIT = 9
SYMBOL_DIGIT_COUNT = 3  # 9**3 = 729 coordinate codes; covers byte values.
MIND_FIELD_ROWS = 192
MIND_FIELD_COLS = 9

# Reference tensor geometry from the Vedic implementation.
ZONE_DEEP = 4
ZONE_WIDE = 3
ZONE_STEP = BASE_DIGIT
ZONE_STEP_X = ZONE_STEP
ZONE_STEP_Y = ZONE_WIDE * ZONE_STEP_X
ZONE_STEP_Z = ZONE_DEEP * ZONE_STEP_Y
TRAIL_AXIS = ZONE_STEP_Z
AXIS_HERE = ZONE_STEP_Z
AXIS_PEER = ZONE_STEP_Z + ZONE_STEP_Y + ZONE_STEP_X
AXIS_LINK = ZONE_STEP_Z + ZONE_STEP_X
THINK_SWEEP_ROWS = MIND_FIELD_ROWS
HOT_ZONE_END = AXIS_PEER + MIND_FIELD_ROWS
COLD_ZONE_START = HOT_ZONE_END
LEDGER_AXIS = 0
MEM_RING_CHARS = 4096
CHARS_PER_MEM_COLUMN = MIND_FIELD_ROWS // SYMBOL_DIGIT_COUNT
MEM_RING_COLUMNS = (MEM_RING_CHARS + CHARS_PER_MEM_COLUMN - 1) // CHARS_PER_MEM_COLUMN
MIND_TENSOR_COLS = HOT_ZONE_END + MEM_RING_COLUMNS

assert AXIS_HERE == TRAIL_AXIS
assert HOT_ZONE_END == COLD_ZONE_START
assert 0 <= LEDGER_AXIS < ZONE_STEP_Z


# ---------------------------------------------------------------------------
# Base-9 arithmetic and coordinate codec
# ---------------------------------------------------------------------------


def vedic_add(a: int, b: int) -> int:
    """Add two Vedic digits (1..9), returning a digit in the same range."""
    _check_digit(a)
    _check_digit(b)
    return ((a + b - 1) % BASE_DIGIT) + 1


def vedic_sub(a: int, b: int) -> int:
    """Subtract two Vedic digits (1..9), the exact inverse of vedic_add."""
    _check_digit(a)
    _check_digit(b)
    return ((a - b - 1) % BASE_DIGIT) + 1


def _check_digit(value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= BASE_DIGIT:
        raise ValueError("Vedic digits must be integers from 1 through 9")


def symbol_to_digits(symbol_id: int) -> tuple[int, int, int]:
    """Encode an integer coordinate injectively as three digits in 1..9."""
    if isinstance(symbol_id, bool) or not isinstance(symbol_id, int):
        raise TypeError("symbol_id must be an integer")
    if not 0 <= symbol_id < BASE_DIGIT ** SYMBOL_DIGIT_COUNT:
        raise ValueError("symbol_id is outside the three-digit base-9 space")
    value = symbol_id
    digits = []
    for _ in range(SYMBOL_DIGIT_COUNT):
        digits.append(value % BASE_DIGIT + 1)
        value //= BASE_DIGIT
    return tuple(digits)


def digits_to_symbol(digits: Sequence[int]) -> int:
    """Decode a three-digit coordinate produced by :func:`symbol_to_digits`."""
    if len(digits) != SYMBOL_DIGIT_COUNT:
        raise ValueError("a symbol coordinate must contain exactly three digits")
    value = 0
    for digit in reversed(digits):
        _check_digit(digit)
        value = value * BASE_DIGIT + digit - 1
    return value


def vedic_reduce(values: Iterable[int]) -> int:
    """Pairwise-fold digits using the reference's base-9 addition table."""
    work = list(values)
    if not work:
        return 1
    for value in work:
        _check_digit(value)
    while len(work) > 1:
        pairs = [vedic_add(work[i], work[i + 1]) for i in range(0, len(work) - 1, 2)]
        if len(work) % 2:
            pairs.append(work[-1])
        work = pairs
    return work[0]


def learn_step(f: int, b: int, ledger: int, peer: int) -> tuple[int, int]:
    """Apply one addressed arithmetic step when its peer value is known."""
    new_f = vedic_add(f, b)
    new_ledger = vedic_add(ledger, peer)
    return new_f, new_ledger


def erase_step(new_f: int, b: int, new_ledger: int, peer: int) -> tuple[int, int]:
    """Reverse :func:`learn_step` when the same operands/address are supplied."""
    old_ledger = vedic_sub(new_ledger, peer)
    old_f = vedic_sub(new_f, b)
    return old_f, old_ledger


# ---------------------------------------------------------------------------
# Canonical state -> deterministic tensor
# ---------------------------------------------------------------------------


def _state_records(state: dict[str, Any]) -> list[tuple[str, str]]:
    """Return bounded, ordered textual records with stable row labels."""
    phases = state.get("phases") if isinstance(state.get("phases"), list) else []
    scores = state.get("scores") if isinstance(state.get("scores"), list) else []
    facts = state.get("facts") if isinstance(state.get("facts"), list) else []
    open_items = state.get("open") if isinstance(state.get("open"), list) else []
    debt = state.get("debt") if isinstance(state.get("debt"), list) else []

    records: list[tuple[str, str]] = [("TASK", str(state.get("task") or ""))]
    records.extend(
        (f"PHASE:{p.get('id', '')}", f"{p.get('id', '')}|{p.get('status', '')}|{p.get('title', '')}")
        for p in phases[:8] if isinstance(p, dict)
    )
    records.extend((f"FACT:{i + 1}", str(item or "")) for i, item in enumerate(facts[:8]))
    records.extend((f"OPEN:{i + 1}", str(item or "")) for i, item in enumerate(open_items[:8]))
    records.extend((f"DEBT:{i + 1}", str(item or "")) for i, item in enumerate(debt[:8]))
    records.extend(
        (
            f"SCORE:{i + 1}",
            f"{item.get('approach', '')}|{item.get('prediction_check', '')}|{item.get('cause', '')}",
        )
        for i, item in enumerate(scores[-8:]) if isinstance(item, dict)
    )
    return records[:MIND_FIELD_ROWS]


def _text_row(
    value: Any, width: int = MIND_FIELD_COLS, *, max_bytes: int | None = None,
) -> list[int]:
    """Project UTF-8 bytes into a fixed number of base-9 channels."""
    raw = str(value or "").encode("utf-8", errors="replace")
    if max_bytes is not None:
        raw = raw[:max(0, max_bytes)]
    row = [1] * width
    for offset, byte in enumerate(raw):
        for lane, digit in enumerate(symbol_to_digits(byte)):
            column = (offset * SYMBOL_DIGIT_COUNT + lane) % width
            row[column] = vedic_add(row[column], digit)
    return row


def state_matrix(state: dict[str, Any]) -> list[list[int]]:
    """Build the compact 192x9 state view used by the first Vedic patch."""
    rows = [_text_row(value) for _, value in _state_records(state)]
    while len(rows) < MIND_FIELD_ROWS:
        rows.append([1] * MIND_FIELD_COLS)
    return rows


def state_embedding(state: dict[str, Any]) -> list[list[int]]:
    """Build a deterministic 192x400 inference tensor from the current state.

    The 336-column active/ledger region receives the current records. The 64
    cold-ring columns start neutral because this integration does not invent
    persistent history or mutate JINX's storage.
    """
    rows = [
        _text_row(value, HOT_ZONE_END, max_bytes=HOT_ZONE_END * 4) + [1] * MEM_RING_COLUMNS
        for _, value in _state_records(state)
    ]
    neutral = [1] * MIND_TENSOR_COLS
    while len(rows) < MIND_FIELD_ROWS:
        rows.append(neutral.copy())
    return rows


# ---------------------------------------------------------------------------
# Mind-field calculation
# ---------------------------------------------------------------------------


def mind_field(matrix: Sequence[Sequence[int]]) -> tuple[list[int], list[int], list[int], list[int], list[int]]:
    """Return (weights, contrast, combine, overall, ledger).

    This is algebraically identical to the reference pairwise reductions but
    avoids allocating width-squared temporary arrays. Under the Vedic tables,
    addition/subtraction are ordinary addition/subtraction in Z/9Z with zero
    represented by digit 9. Therefore all ordered differences reduce to 9,
    while all ordered pair-sums reduce to ``2 * width * sum(zone)`` modulo 9.
    This reduces the reference O(width**2) work to O(width) without changing
    its result.
    """
    if not matrix or not matrix[0] or any(len(row) != len(matrix[0]) for row in matrix):
        raise ValueError("mind_field expects a non-empty rectangular matrix")
    weights: list[int] = []
    contrast: list[int] = []
    combine: list[int] = []
    overall: list[int] = []
    ledger: list[int] = []
    full_width = len(matrix[0])
    for row in matrix:
        for digit in row:
            _check_digit(digit)
        zone = row[AXIS_HERE:HOT_ZONE_END] if full_width >= HOT_ZONE_END else row
        zone_width = len(zone)
        zone_sum = sum(zone)
        contrast_value = 9 if zone_width else 1
        combine_residue = (2 * zone_width * zone_sum) % BASE_DIGIT
        combine_value = combine_residue or BASE_DIGIT
        overall_residue = sum(row) % BASE_DIGIT
        overall_value = overall_residue or BASE_DIGIT
        ledger_value = row[LEDGER_AXIS] if full_width > LEDGER_AXIS else row[0]
        contrast.append(contrast_value)
        combine.append(combine_value)
        overall.append(overall_value)
        ledger.append(ledger_value)
        weights.append(
            vedic_add(vedic_add(vedic_add(contrast_value, combine_value), overall_value), ledger_value)
        )
    return weights, contrast, combine, overall, ledger


# ---------------------------------------------------------------------------
# Addressed pass and exact reverse replay
# ---------------------------------------------------------------------------

# A step stores (column index, peer operands by row, addressed peer values by
# row, trail columns by row). Capturing both operands lets erase replay the
# exact Vedic subtraction even when earlier/later sweeps mutate their columns.
_SweepStep = tuple[int, list[int], list[int], list[int]]
_SweepTrace = list[_SweepStep]


def _validate_embedding(embedding: Sequence[Sequence[int]]) -> None:
    if len(embedding) != MIND_FIELD_ROWS or any(len(row) != MIND_TENSOR_COLS for row in embedding):
        raise ValueError(f"embedding must have shape ({MIND_FIELD_ROWS}, {MIND_TENSOR_COLS})")
    for row in embedding:
        for digit in row:
            _check_digit(digit)


def _roll_columns(matrix: Sequence[Sequence[int]], shift: int) -> list[list[int]]:
    width = len(matrix[0])
    shift %= width
    if not shift:
        return [list(row) for row in matrix]
    return [list(row[-shift:]) + list(row[:-shift]) for row in matrix]


def sweep_learn_pass(
    embedding: Sequence[Sequence[int]],
) -> tuple[list[list[int]], _SweepTrace, tuple[int, ...], list[int]]:
    """Run one full addressed learn sweep and return its exact inverse trace.

    The sweep order is ``argsort(weights)[-192:]`` (all rows, ascending by
    weight with stable row-index tie breaking), as in the reference. Each row
    uses its own link digit to select the peer column, then its new current
    digit to select the trail column. A +9 column roll finishes the pass.
    """
    _validate_embedding(embedding)
    weights, *_ = mind_field(embedding)
    order = tuple(sorted(range(MIND_FIELD_ROWS), key=lambda row_id: weights[row_id]))
    work = [list(row) for row in embedding]
    trace: _SweepTrace = []

    for i in order:
        peer_operands: list[int] = []
        addressed_peers: list[int] = []
        trail_columns: list[int] = []
        current_column = AXIS_HERE + i
        peer_column = AXIS_PEER + i
        link_column = AXIS_LINK + i
        for row in work:
            f = row[current_column]
            b = row[peer_column]
            address = row[link_column]
            peer = row[AXIS_PEER + address]
            new_f = vedic_add(f, b)
            row[current_column] = new_f
            trail_column = TRAIL_AXIS + new_f
            old_l = row[trail_column]
            row[trail_column] = vedic_add(old_l, peer)
            peer_operands.append(b)
            addressed_peers.append(peer)
            trail_columns.append(trail_column)
        trace.append((i, peer_operands, addressed_peers, trail_columns))

    return _roll_columns(work, ZONE_STEP), trace, order, weights


def sweep_erase_pass(
    learned_embedding: Sequence[Sequence[int]], trace: Sequence[_SweepStep],
) -> list[list[int]]:
    """Restore the exact pre-sweep tensor with inverse Vedic operations.

    This is intentionally not a fresh ``erase_pass`` with recomputed weights:
    recomputing the active order or addresses after mutation can choose a
    different path. The trace captures the exact ``b`` and addressed peer
    operand observed by each forward step, then replays ``VEDIC_SUB`` in the
    reverse step order. This preserves the original path while making erase
    an arithmetic inverse rather than a snapshot rollback.
    """
    _validate_embedding(learned_embedding)
    if len(trace) != THINK_SWEEP_ROWS:
        raise ValueError(f"trace must contain exactly {THINK_SWEEP_ROWS} sweep steps")

    work = _roll_columns(learned_embedding, -ZONE_STEP)
    seen_steps: set[int] = set()
    for step in trace:
        if len(step) != 4:
            raise ValueError("sweep trace entry must contain four fields")
        i, peer_operands, addressed_peers, trail_columns = step
        if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < THINK_SWEEP_ROWS:
            raise ValueError("sweep trace contains an invalid step index")
        if i in seen_steps:
            raise ValueError("sweep trace contains a duplicate step index")
        seen_steps.add(i)
        if not (
            len(peer_operands) == len(addressed_peers) == len(trail_columns) == MIND_FIELD_ROWS
        ):
            raise ValueError("sweep trace row count does not match the embedding")

    if len(seen_steps) != THINK_SWEEP_ROWS:
        raise ValueError("sweep trace does not cover every sweep step")

    for i, peer_operands, addressed_peers, trail_columns in reversed(trace):
        current_column = AXIS_HERE + i
        for row_index, row in enumerate(work):
            trail_column = trail_columns[row_index]
            if (
                isinstance(trail_column, bool)
                or not isinstance(trail_column, int)
                or not TRAIL_AXIS + 1 <= trail_column <= TRAIL_AXIS + BASE_DIGIT
            ):
                raise ValueError("sweep trace contains an invalid trail address")
            peer_operand = peer_operands[row_index]
            addressed_peer = addressed_peers[row_index]
            _check_digit(peer_operand)
            _check_digit(addressed_peer)

            # trail_column = TRAIL_AXIS + new_f, so the forward address also
            # carries the intermediate value needed to invert the f update.
            new_f = trail_column - TRAIL_AXIS
            row[trail_column] = vedic_sub(row[trail_column], addressed_peer)
            row[current_column] = vedic_sub(new_f, peer_operand)
    return work


def _attention_shortlist(
    state: dict[str, Any], weights: Sequence[int],
) -> list[tuple[str, str, int]]:
    """Rank canonical state records by unresolved work, not by raw digits.

    Priorities reuse fields JINX already validates: open blockers, phase
    status, failed/partial score rounds, debt and facts. The Vedic weight is
    only a deterministic tie-break, so the kernel keeps its role without
    becoming a second source of truth.
    """
    records = _state_records(state)
    row_of = {label: row_id for row_id, (label, _) in enumerate(records)}
    best: dict[str, tuple[int, str]] = {}

    def offer(label: str, priority: int, reason: str) -> None:
        if label not in best or priority < best[label][0]:
            best[label] = (priority, reason)

    offer("TASK", 70, "goal")

    phases = state.get("phases") if isinstance(state.get("phases"), list) else []
    for phase in phases[:8]:
        if not isinstance(phase, dict):
            continue
        label = f"PHASE:{phase.get('id', '')}"
        status = str(phase.get("status") or "")
        if status == "blocked":
            offer(label, 10, "blocked phase")
        elif status == "in_progress":
            offer(label, 20, "active phase")
        elif status == "pending":
            offer(label, 50, "pending phase")

    open_items = state.get("open") if isinstance(state.get("open"), list) else []
    for index, _ in enumerate(open_items[:8]):
        offer(f"OPEN:{index + 1}", 5, "unresolved blocker")

    scores = state.get("scores") if isinstance(state.get("scores"), list) else []
    for index, item in enumerate(scores[-8:]):
        if not isinstance(item, dict):
            continue
        requirements = item.get("requirements")
        failed = item.get("all_pass") is False or (
            isinstance(requirements, dict)
            and any(value is False for value in requirements.values())
        )
        check = str(item.get("prediction_check") or "").strip().lower()
        partial = check in ("miss", "missed", "partial", "partly", "partially")
        if failed:
            offer(f"SCORE:{index + 1}", 15, "failed round")
        elif partial:
            offer(f"SCORE:{index + 1}", 25, "partial round")
        else:
            offer(f"SCORE:{index + 1}", 60, "passed round")

    debt = state.get("debt") if isinstance(state.get("debt"), list) else []
    for index, _ in enumerate(debt[:8]):
        offer(f"DEBT:{index + 1}", 55, "known shortcut")

    facts = state.get("facts") if isinstance(state.get("facts"), list) else []
    for index, _ in enumerate(facts[:8]):
        offer(f"FACT:{index + 1}", 65, "fact to re-check")

    ranked: list[tuple[int, int, int, str, str]] = []
    for label, (priority, reason) in best.items():
        row_id = row_of.get(label)
        weight = weights[row_id] if row_id is not None and row_id < len(weights) else 0
        row_key = row_id if row_id is not None else 0
        ranked.append((priority, -weight, row_key, label, reason))
    ranked.sort()
    return [(label, reason, -neg_weight) for _, neg_weight, _, label, reason in ranked[:5]]


def _instant_sweep_uncached(state: dict[str, Any]) -> dict[str, Any]:
    """Compute the deterministic one-pass signal; never train or persist state."""
    embedding = state_embedding(state)
    learned, trace, order, weights = sweep_learn_pass(embedding)

    # Raw counters stay available for diagnostics, but the model-facing prompt
    # now uses the semantic shortlist below instead of these uninterpretable
    # base-9 digits.
    route_counts = [0] * BASE_DIGIT
    for _, _, _, trail_columns in trace:
        for column in trail_columns:
            route_counts[column - TRAIL_AXIS - 1] += 1

    post_rows = [vedic_reduce(row[AXIS_HERE:HOT_ZONE_END]) for row in learned]
    channels = [
        vedic_reduce([weights[(i + j) % MIND_FIELD_ROWS] for j in range(0, MIND_FIELD_ROWS, MIND_FIELD_COLS)])
        for i in range(MIND_FIELD_COLS)
    ]
    post_channels = [vedic_reduce(post_rows[i::MIND_FIELD_COLS]) for i in range(MIND_FIELD_COLS)]

    return {
        "shape": (MIND_FIELD_ROWS, MIND_TENSOR_COLS),
        "sweep_steps": len(trace),
        "addressed_updates": MIND_FIELD_ROWS * len(trace),
        "order": order,
        "weights": weights,
        "channels": channels,
        "post_channels": post_channels,
        "route_counts": route_counts,
        "focus": _attention_shortlist(state, weights),
    }


def _canonical_state_key(state: dict[str, Any]) -> str:
    """Hashable JSON key for an otherwise unhashable canonical state dict."""
    try:
        return json.dumps(state, sort_keys=True, default=str, ensure_ascii=False)
    except Exception:
        return json.dumps({"_repr": repr(state)}, sort_keys=True)


@lru_cache(maxsize=16)
def _instant_sweep_keyed(key: str) -> dict[str, Any]:
    return _instant_sweep_uncached(json.loads(key))


def instant_sweep(state: dict[str, Any]) -> dict[str, Any]:
    """Return a fresh signal, reusing the cached result for an unchanged state."""
    return copy.deepcopy(_instant_sweep_keyed(_canonical_state_key(state)))


def render_state(state: dict[str, Any]) -> str:
    """Render an actionable attention shortlist for the cognitive prompt."""
    signal = instant_sweep(state)
    focus = ", ".join(
        f"{label}({reason})" for label, reason, _ in signal["focus"]
    ) or "none"
    return prompts.VEDIC_FULL_TEMPLATE.format(
        geometry=f"{signal['shape'][0]}x{signal['shape'][1]}",
        focus=focus,
    )


def render_state_brief(state: dict[str, Any]) -> str:
    """Short advisory line that fits the compact cognitive view intact."""
    signal = instant_sweep(state)
    focus = ", ".join(
        f"{label}({reason})" for label, reason, _ in signal["focus"][:2]
    ) or "none"
    return prompts.VEDIC_BRIEF_TEMPLATE.format(focus=focus)
