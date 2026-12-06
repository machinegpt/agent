# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX End User License Agreement (EULA): the LICENSE.md file
# at the root of the JINX repository (https://github.com/machinegpt/agent), and in the `.agent` folder of
# a project where JINX is installed. It is free for personal, educational and non-commercial use,
# including non-commercial research; commercial use needs a commercial license (section 2 of the EULA).
# =============================================================================
"""JINX runtime context compiler.

The runtime has several durable context sources (task state, swarm board, mail,
lessons and shared knowledge). This module gives their model-facing transport a
single policy and a bounded history window. Compaction is deterministic and
loss-aware: source files/state remain untouched, the latest round prompt is
protected, tool calls/results are kept as complete exchanges, and every cut is
marked so an agent never mistakes a partial transcript for complete evidence.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import prompts
from .config import (
    CONTEXT_DEFAULT_BUDGET_CHARS as DEFAULT_BUDGET_CHARS,
    CONTEXT_MIN_BUDGET_CHARS as MIN_BUDGET_CHARS,
    CONTEXT_MAX_BUDGET_CHARS as MAX_BUDGET_CHARS,
    CONTEXT_BUDGET_CHARS,
)

logger = logging.getLogger("jinx.context")

ROUND_RE = re.compile(r"(?:^|\n)ROUND (\d+)")


@dataclass(frozen=True)
class CompactionResult:
    """A model-facing history window and transparent compaction statistics."""

    messages: List[Dict[str, Any]]
    dropped: List[Dict[str, Any]]
    input_chars: int
    output_chars: int
    shortened_blocks: int = 0

    @property
    def saved_chars(self) -> int:
        return max(0, self.input_chars - self.output_chars)


def budget_chars() -> int:
    """Return the centrally configured, bounded request-history budget."""
    return CONTEXT_BUDGET_CHARS


def system_prompt(base: str) -> str:
    """Attach the concise runtime instruction router to every JINX model request."""
    core = str(base or "").rstrip()
    router = str(prompts.RUNTIME_CONTEXT_ROUTER or "").strip()
    if not router or router in core:
        return core
    return core + "\n\n" + router


def _content_text(message: Dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if not isinstance(block, dict):
                continue
            for key in ("text", "content"):
                value = block.get(key)
                if isinstance(value, str):
                    parts.append(value)
        return "\n".join(parts)
    return ""


def _round_number(message: Dict[str, Any]) -> Optional[int]:
    if message.get("role") != "user":
        return None
    match = ROUND_RE.search(_content_text(message))
    return int(match.group(1)) if match else None


def _newest_round_index(messages: Sequence[Dict[str, Any]]) -> int:
    for index in range(len(messages) - 1, -1, -1):
        if _round_number(messages[index]) is not None:
            return index
    return -1


def _has_tool_result(message: Dict[str, Any]) -> bool:
    content = message.get("content")
    return isinstance(content, list) and any(
        isinstance(block, dict) and block.get("type") == "tool_result"
        for block in content
    )


def _message_size(message: Dict[str, Any]) -> int:
    try:
        return len(json.dumps(message, ensure_ascii=False, separators=(",", ":")))
    except (TypeError, ValueError):
        return len(repr(message))


def _window_size(messages: Sequence[Dict[str, Any]]) -> int:
    return sum(_message_size(message) for message in messages)


def _marked_cut(text: str, cap: int, *, kind: str) -> str:
    """Keep the start and end of a payload and mark the unavailable middle."""
    if cap <= 0 or len(text) <= cap:
        return text
    omitted = max(1, len(text) - cap)
    marker = ""
    usable = 0
    for _ in range(4):
        marker = prompts.HISTORY_BUDGET_TRUNCATED.format(kind=kind, omitted=omitted)
        if cap <= len(marker):
            # Adaptive batch budgets can push an individual historic value below
            # the full explanatory marker length. Keep a compact, truthful marker
            # rather than returning more characters than the requested cap.
            return (f"[JINX {kind[:10]} cut]")[:cap]
        usable = max(0, cap - len(marker))
        updated = max(1, len(text) - usable)
        if updated == omitted:
            break
        omitted = updated
    head = usable // 2
    tail = usable - head
    return (text[:head] if head else "") + marker + (text[-tail:] if tail else "")


def _copy_message(message: Dict[str, Any]) -> Dict[str, Any]:
    """Copy only the mutable message/content/block layers that compaction edits."""
    copied = dict(message)
    content = message.get("content")
    if isinstance(content, list):
        copied["content"] = [dict(block) if isinstance(block, dict) else block for block in content]
    return copied


def _string_lengths(value: Any) -> List[int]:
    """Lengths of string leaves in a JSON-like tool payload."""
    if isinstance(value, str):
        return [len(value)]
    if isinstance(value, dict):
        return [length for child in value.values() for length in _string_lengths(child)]
    if isinstance(value, list):
        return [length for child in value for length in _string_lengths(child)]
    return []


def _json_size(value: Any) -> int:
    """Serialized size of a JSON-like payload, including containers and scalar leaves."""
    try:
        return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))
    except (TypeError, ValueError, RecursionError):
        return len(repr(value))


def _structure_marker(kind: str, omitted: int, unit: str) -> str:
    return prompts.HISTORY_STRUCTURED_ITEMS_OMITTED.format(
        kind=kind, omitted=max(1, omitted), unit=unit,
    )


def _shrink_string_tree(
    value: Any, cap: int, *, kind: str, depth: int = 0,
) -> Tuple[Any, int]:
    """Compact strings *and container cardinality* while preserving value shape.

    Earlier compaction only shortened long string leaves. A result containing
    tens of thousands of short strings, numbers or small mappings could therefore
    bypass the request budget entirely. Lists/dicts now keep bounded head/tail
    samples with an explicit omission marker; nested values receive a share of
    the remaining serialized budget. This operates only on historical payloads,
    never on the active unanswered tool call.
    """
    if cap <= 0:
        return value, 0
    if _json_size(value) <= cap:
        return value, 0
    if isinstance(value, str):
        return _marked_cut(value, max(1, cap - 2), kind=kind), 1
    if depth >= 10:
        return _structure_marker(kind, 1, "nested level(s)"), 1

    if isinstance(value, list):
        count = len(value)
        if count == 0:
            return value, 0
        # Try a small balanced sample first; if nested items are still large,
        # shrink them recursively and then reduce the sample until it fits.
        max_keep = min(count, max(1, min(32, cap // 48)))
        marker_text = _structure_marker(kind, max(1, count - max_keep), "item(s)")
        marker: Any = (
            {"type": "text", "text": marker_text}
            if kind == "tool result" and all(isinstance(item, dict) for item in value[:min(4, count)])
            else marker_text
        )
        while max_keep >= 1:
            head_count = (max_keep + 1) // 2
            tail_count = max_keep // 2
            selected = list(value[:head_count])
            if tail_count:
                selected.extend(value[-tail_count:])
            omitted = count - len(selected)
            marker_text = _structure_marker(kind, omitted, "item(s)") if omitted else ""
            marker = (
                {"type": "text", "text": marker_text}
                if omitted and kind == "tool result" and all(isinstance(item, dict) for item in value[:min(4, count)])
                else marker_text
            ) if omitted else None
            marker_size = _json_size(marker) + 2 if marker is not None else 0
            child_cap = max(16, (cap - marker_size - len(selected) * 4) // max(1, len(selected)))
            compacted_items: List[Any] = []
            changed = 1 if omitted else 0
            for child in selected:
                compacted, child_changes = _shrink_string_tree(
                    child, child_cap, kind=kind, depth=depth + 1,
                )
                compacted_items.append(compacted)
                changed += child_changes
            if marker is not None:
                out = compacted_items[:head_count] + [marker] + compacted_items[head_count:]
            else:
                out = compacted_items
            if _json_size(out) <= cap:
                return out, max(1, changed)
            if max_keep == 1:
                break
            max_keep = max(1, max_keep // 2)
        minimal = _structure_marker(kind, count, "item(s)")
        marker_value: Any = {"type": "text", "text": minimal} if kind == "tool result" else minimal
        if _json_size([marker_value]) <= cap:
            return [marker_value], 1
        return [minimal[:max(1, cap - 2)]], 1

    if isinstance(value, dict):
        items = list(value.items())
        count = len(items)
        if count == 0:
            return value, 0
        # Preserve common protocol/evidence fields even when a large mapping's
        # middle is elided. Remaining slots are filled from both ends so the
        # sample also retains ordering context.
        priority_names = {
            "path", "script", "command", "task", "state", "status", "result",
            "summary", "error", "message", "content", "input", "output",
            "id", "name", "type", "cwd", "files", "sha256", "round",
        }
        priority_keys = [key for key, _ in items if str(key).casefold() in priority_names]
        max_keep = min(count, max(1, min(32, cap // 64)))
        while max_keep >= 1:
            chosen: List[Any] = []
            for key in priority_keys:
                if key not in chosen and len(chosen) < max_keep:
                    chosen.append(key)
            for key, _ in items:
                if len(chosen) >= max_keep:
                    break
                if key not in chosen:
                    chosen.append(key)
            for key, _ in reversed(items):
                if len(chosen) >= max_keep:
                    break
                if key not in chosen:
                    chosen.append(key)
            selected_keys = set(chosen)
            selected = [(key, child) for key, child in items if key in selected_keys]
            omitted = count - len(selected)
            marker_key = "__jinx_omitted_keys__"
            while marker_key in value:
                marker_key = "_" + marker_key
            marker_size = _json_size({marker_key: omitted}) + 2 if omitted else 0
            child_cap = max(16, (cap - marker_size - len(selected) * 8) // max(1, len(selected)))
            out: Dict[Any, Any] = {}
            changed = 1 if omitted else 0
            for key, child in selected:
                compacted, child_changes = _shrink_string_tree(
                    child, child_cap, kind=kind, depth=depth + 1,
                )
                out[key], changed = compacted, changed + child_changes
            if omitted:
                out[marker_key] = _structure_marker(kind, omitted, "key(s)")
            if _json_size(out) <= cap:
                return out, max(1, changed)
            if max_keep == 1:
                break
            max_keep = max(1, max_keep // 2)
        marker = {"__jinx_omitted_keys__": count}
        return marker, 1

    # Numbers and booleans are atomic. Their only compactable context is the
    # surrounding container, handled above.
    return value, 0


def _payload_blocks(
    messages: Sequence[Dict[str, Any]], protected: set[int], block_type: str,
    field: str,
) -> List[Tuple[int, int, Any, List[int]]]:
    """Locate editable nested payloads, excluding fresh pinned runtime packets."""
    found: List[Tuple[int, int, Any, List[int]]] = []
    for msg_index, message in enumerate(messages):
        if msg_index in protected:
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block_index, block in enumerate(content):
            if not isinstance(block, dict) or block.get("type") != block_type:
                continue
            value = block.get(field)
            lengths = _string_lengths(value)
            # Numeric/null-heavy arrays and maps have no string leaves but can
            # still dominate the serialized request. Include structured values
            # by total JSON size, not only by the length of their text leaves.
            if lengths or _json_size(value) > 64:
                found.append((msg_index, block_index, value, lengths))
    return found


def _replace_payload(
    messages: List[Dict[str, Any]], msg_index: int, block_index: int,
    field: str, value: Any,
) -> None:
    block = messages[msg_index]["content"][block_index]
    block[field] = value


def _shrink_payloads(
    messages: List[Dict[str, Any]], budget: int, round_index: int,
    protected_indices: Optional[set[int]] = None,
) -> int:
    """Fit the whole tool batch and old prose; fresh packets stay intact."""
    protected = protected_indices or set()
    shortened = 0

    # A per-call cap (the older 1,500-character limit in runner.py) is not a
    # request budget: twelve calls can still carry 18 KB of scripts. Compact the
    # nested input leaves proportionally to the number of calls in this batch.
    inputs = _payload_blocks(messages, protected, "tool_use", "input")
    input_leaf_count = sum(max(1, len(item[3])) for item in inputs)
    input_floor = max(48, min(180, budget // max(24, input_leaf_count * 12)))
    input_cap = max(input_floor, min(900, budget // max(12, input_leaf_count * 3)))
    for msg_index, block_index, value, lengths in inputs:
        if _json_size(value) > input_cap:
            compacted, count = _shrink_string_tree(value, input_cap, kind="tool input")
            _replace_payload(messages, msg_index, block_index, "input", compacted)
            shortened += count

    # Tool arguments are historical once their tool_result is present. Reduce
    # them before evidence output, preserving the block id/name/input shape so
    # the conversation remains protocol-valid.
    while _window_size(messages) > budget:
        before_size = _window_size(messages)
        inputs = _payload_blocks(messages, protected, "tool_use", "input")
        largest = max((_json_size(item[2]) for item in inputs), default=0)
        if largest <= input_floor:
            break
        next_cap = max(input_floor, int(largest * 0.65))
        for msg_index, block_index, value, lengths in inputs:
            if _json_size(value) > next_cap:
                compacted, count = _shrink_string_tree(value, next_cap, kind="tool input")
                _replace_payload(messages, msg_index, block_index, "input", compacted)
                shortened += count
        # Character slicing can stop reducing JSON size when escaping overhead
        # dominates. Never spin at the minimum floor without making progress.
        if _window_size(messages) >= before_size:
            break

    # Keep a share of the request budget for every result instead of imposing a
    # fixed 500-character floor that alone can exceed the budget for large tool
    # batches. The result cache and on-disk history retain the complete output.
    results = _payload_blocks(messages, protected, "tool_result", "content")
    result_count = len(results)
    result_floor = max(48, min(500, budget // max(8, result_count * 8)))
    for msg_index, block_index, value, lengths in results:
        active = msg_index >= round_index
        cap_ceiling = 2_000 if active else 900
        cap = max(result_floor, min(cap_ceiling, budget // max(1, result_count * 3)))
        if _json_size(value) > cap:
            compacted, count = _shrink_string_tree(value, cap, kind="tool result")
            _replace_payload(messages, msg_index, block_index, "content", compacted)
            shortened += count

    while _window_size(messages) > budget:
        before_size = _window_size(messages)
        results = _payload_blocks(messages, protected, "tool_result", "content")
        largest = max((_json_size(item[2]) for item in results), default=0)
        if largest <= result_floor:
            break
        next_cap = max(result_floor, int(largest * 0.65))
        for msg_index, block_index, value, lengths in results:
            if _json_size(value) > next_cap:
                compacted, count = _shrink_string_tree(value, next_cap, kind="tool result")
                _replace_payload(messages, msg_index, block_index, "content", compacted)
                shortened += count
        # A payload containing many JSON escapes may not shrink below its
        # serialized-size floor even though its Python string was shortened.
        if _window_size(messages) >= before_size:
            break

    # Old narrative is lower priority than calls, results and the canonical
    # round prompt. Its floor is also shared across blocks, not paid per block.
    text_blocks: List[Tuple[int, int, str]] = []
    for msg_index, message in enumerate(messages):
        if msg_index == round_index or msg_index in protected:
            continue
        content = message.get("content")
        if isinstance(content, str):
            if len(content) > 400:
                text_blocks.append((msg_index, -1, content))
        elif isinstance(content, list):
            for block_index, block in enumerate(content):
                if (isinstance(block, dict) and block.get("type") == "text"
                        and isinstance(block.get("text"), str) and len(block["text"]) > 400):
                    text_blocks.append((msg_index, block_index, block["text"]))

    text_floor = max(80, min(400, budget // max(8, len(text_blocks) * 8)))
    while _window_size(messages) > budget and text_blocks:
        current: List[Tuple[int, int, str]] = []
        for msg_index, block_index, _ in text_blocks:
            content = messages[msg_index].get("content")
            value = content if block_index < 0 else content[block_index].get("text")
            if isinstance(value, str) and len(value) > text_floor:
                current.append((msg_index, block_index, value))
        if not current:
            break
        before_size = _window_size(messages)
        longest = max(len(item[2]) for item in current)
        next_cap = max(text_floor, int(longest * 0.65))
        for msg_index, block_index, value in current:
            if len(value) <= next_cap:
                continue
            compacted = _marked_cut(value, next_cap, kind="message" if block_index < 0 else "text block")
            if block_index < 0:
                messages[msg_index]["content"] = compacted
            else:
                messages[msg_index]["content"][block_index]["text"] = compacted
            shortened += 1
        if _window_size(messages) >= before_size:
            break

    return shortened


def compact_request_messages(
    messages: Sequence[Dict[str, Any]], *, budget: Optional[int] = None,
    protected_tail: int = 0,
) -> CompactionResult:
    """Fit a recent history window to a character budget without losing its anchor.

    The newest ROUND prompt is the canonical task/state anchor and is never
    removed or truncated. The oldest complete exchanges are discarded first;
    then historic tool inputs, outputs and narrative blocks share the remaining
    budget. The caller retains full run state and result caches.
    """
    source = [_copy_message(message) for message in messages if isinstance(message, dict)]
    initial_size = _window_size(source)
    limit = budget_chars() if budget is None else max(512, min(MAX_BUDGET_CHARS, int(budget)))
    try:
        pinned_tail = max(0, min(len(source), int(protected_tail)))
    except (TypeError, ValueError, OverflowError):
        pinned_tail = 0
    protected_indices = set(range(len(source) - pinned_tail, len(source)))
    if initial_size <= limit:
        return CompactionResult(source, [], initial_size, initial_size, 0)

    round_index = _newest_round_index(source)
    if round_index < 0:
        # Before the first ROUND prompt (e.g. a recovery/retry), protect the
        # newest message as the only current request anchor.
        round_index = max(0, len(source) - 1)

    start = 0
    while _window_size(source[start:]) > limit and start < round_index:
        start += 1
        # Removing a tool_use also removes the following result message. A
        # leading tool_result is never sent without its corresponding call.
        while start < round_index and _has_tool_result(source[start]):
            start += 1

    dropped = source[:start]
    kept = source[start:]
    protected_index = max(0, round_index - start)
    kept_protected = {i - start for i in protected_indices if i >= start}
    shortened = _shrink_payloads(kept, limit, protected_index, kept_protected)
    output_size = _window_size(kept)

    if output_size > limit:
        logger.debug(
            prompts.LOG_MESSAGES['context.context_budget_soft_limit'],
            output_size, limit,
        )
    return CompactionResult(kept, dropped, initial_size, output_size, shortened)
