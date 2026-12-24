# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Deterministic semantic attention ranking over JINX canonical task state.

This module owns priority policy only. It does not construct the Vedic tensor,
mutate task state, persist data, or render model-facing prompt text.
"""

from __future__ import annotations

from typing import Any, Sequence


def rank_attention(
    state: dict[str, Any], weights: Sequence[int], record_labels: Sequence[str],
) -> list[tuple[str, str, int]]:
    """Rank canonical records by unresolved work. Use Vedic weights only for ties."""
    row_of = {label: row_id for row_id, label in enumerate(record_labels)}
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
