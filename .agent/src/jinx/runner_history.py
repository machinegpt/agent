# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Bounded chat-history selection, compaction and protocol-safe request windows.

The module is a pure transformation layer: the live session is passed to the
request builder explicitly so this code does not depend on runner module globals.
"""

from __future__ import annotations

import logging
import re
import textwrap
from typing import Any, Dict, List, Optional

import yaml

from . import errors, prompts
from . import context as runtime_context
from .config import (
    RUN_HISTORY_WINDOW as HISTORY_WINDOW,
    RUN_HISTORY_PERSIST_WINDOW as HISTORY_PERSIST_WINDOW,
    RUN_HISTORY_TOOL_INPUT_CHARS as HISTORY_TOOL_INPUT_CHARS,
    RUN_HISTORY_RESULT_CHARS as JINX_HISTORY_RESULT_CHARS,
)
from .state import StateBlock
from .yamlutil import load_yaml_document

logger = logging.getLogger("jinx.runner")

def _has_orphan_tool_result(msg: Dict[str, Any]) -> bool:
    """True when the message is a tool_result with no preceding tool_use.

    A history window can slice between a ``tool_use`` and its ``tool_result``.
    Sending an orphan ``tool_result`` to a chat-completions style API is a hard
    error, so the window is nudged forward until it starts on a safe message.
    """
    content = msg.get("content")
    if not isinstance(content, list):
        return False
    return any(
        isinstance(b, dict) and b.get("type") == "tool_result"
        for b in content
    )


def _has_unanswered_tool_use(msg: Dict[str, Any]) -> bool:
    """True when the message requests tools, i.e. its results come later."""
    content = msg.get("content")
    if not isinstance(content, list):
        return False
    return any(
        isinstance(b, dict) and b.get("type") == "tool_use"
        for b in content
    )



_ROUND_PROMPT_RE = re.compile(r"(?:^|\n)(?:WORK PASS|ROUND \d+)(?:\n|$)")
_STATE_FENCE_RE = re.compile(
    r"^[ \t]{0,3}(`{3,}|~{3,})[ \t]*(?:yaml|yml)[ \t]*\r?\n"
    r"(.*?)^[ \t]{0,3}(`{3,}|~{3,})[ \t]*$",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)

def _request_window_indices(
    history: List[Dict[str, Any]], max_messages: Optional[int] = None
) -> List[int]:
    """Keep the newest round anchor plus the recent message window.

    ``HISTORY_WINDOW`` is a recent-activity window, not permission to forget the
    current task. A single round can legitimately contain more tool exchanges
    than the window (for example, an agent reading many files). In that case the
    newest ROUND/CURRENT STATE message is retained as one additional anchor and
    the older exchanges are still bounded by the request character budget.
    """
    limit = HISTORY_WINDOW if max_messages is None else max_messages
    start = 0 if limit <= 0 or len(history) <= limit else len(history) - limit
    tail = list(range(start, len(history)))
    while tail and _has_unanswered_tool_use(history[tail[-1]]):
        tail.pop()
    # The tail may begin halfway through an exchange. Drop only the orphan
    # result(s) at this boundary, then keep the call/result pairs that follow.
    while tail and _has_orphan_tool_result(history[tail[0]]):
        tail.pop(0)
    anchor = _newest_round_index(history)
    prefix = [anchor] if anchor >= 0 and anchor < start else []
    return prefix + tail


def _truncate_result_text(raw: str, cap: int) -> str:
    """``raw`` cut to ``cap`` chars around a marker that names what was left out."""
    cut = len(raw) - cap
    while True:
        marker = prompts.HISTORY_RESULT_TRUNCATED % cut
        payload_budget = max(0, cap - len(marker))
        next_cut = len(raw) - payload_budget
        if next_cut == cut:
            break
        cut = next_cut
    head_size = payload_budget // 2
    tail_size = payload_budget - head_size
    head = raw[:head_size] if head_size else ""
    tail = raw[-tail_size:] if tail_size else ""
    return head + marker + tail


def _is_round_prompt_content(content: Any) -> bool:
    """Whether message content is a JINX round prompt (string or text blocks)."""
    if isinstance(content, str):
        return bool(_ROUND_PROMPT_RE.search(content)) or content.lstrip().startswith("WORK PASS")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict):
                text = block.get("text") or block.get("content") or ""
            else:
                text = str(block) if block is not None else ""
            if isinstance(text, str) and (
                _ROUND_PROMPT_RE.search(text) or text.lstrip().startswith("WORK PASS")
            ):
                return True
    return False


def _newest_round_index(messages: List[Dict[str, Any]]) -> int:
    """Index of the newest user-round prompt in the window, or -1.

    History trimming (``_cap_tool_results``, ``_elide_round_prompts``) must not
    cut the round currently in progress. The boundary is the newest *user*
    message that carries a ROUND prompt: role is the durable signal, the ROUND
    line is the content check. Falling back to a bare content match keeps older
    windows that never set role consistently working.
    """
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if message.get("role") == "user" and _is_round_prompt_content(content):
            return index
        if message.get("role") not in ("user", "assistant", "tool", "system") and _is_round_prompt_content(content):
            return index
    # Last resort: any message with a ROUND marker (legacy windows).
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, dict) and _is_round_prompt_content(message.get("content")):
            return index
    return -1


def _cap_tool_results(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Copies ``messages``, cutting tool results older than the newest round prompt.

    The full text stays in ``tool_result_cache`` for re-issued calls, and the
    request already showed the cut version, so the run state kept a second,
    bigger copy of an output the model cannot see whole anyway. Results of the
    round in progress stay whole: the model may still act on them.
    """
    cap = JINX_HISTORY_RESULT_CHARS
    newest = _newest_round_index(messages)
    if cap <= 0 or newest <= 0:
        return list(messages)
    out: List[Dict[str, Any]] = []
    for index, message in enumerate(messages):
        content = message.get("content") if isinstance(message, dict) else None
        if index >= newest or not isinstance(content, list):
            out.append(message)
            continue
        blocks: List[Any] = []
        changed = False
        for block in content:
            raw = block.get("content") if isinstance(block, dict) else None
            if (
                isinstance(block, dict)
                and block.get("type") == "tool_result"
                and isinstance(raw, str)
                and len(raw) > cap
            ):
                block = dict(block, content=_truncate_result_text(raw, cap))
                changed = True
            blocks.append(block)
        out.append(dict(message, content=blocks) if changed else message)
    return out


def _elide_round_prompts(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Replaces every superseded round prompt with a one-line pointer.

    Only the newest ``CURRENT STATE`` is authoritative: ``facts``, ``debt`` and
    ``open`` are replaced each round and ``scores`` are merged by round number,
    so an older copy is stale in every field. A window with no round prompt is
    returned unchanged: eliding the only state the model can see would cost more
    than the bytes it saves.
    """
    newest = _newest_round_index(messages)
    if newest < 0:
        return list(messages)
    newest_content = messages[newest].get("content")
    out: List[Dict[str, Any]] = []
    for index, message in enumerate(messages):
        content = message.get("content") if isinstance(message, dict) else None
        if index != newest and isinstance(content, str):
            match = _ROUND_PROMPT_RE.search(content)
            if match:
                message = dict(
                    message,
                    content=prompts.ELIDED_ROUND_PROMPT,
                )
        out.append(message)
    return out


def _elide_state_echo_text(text: str) -> str:
    """Replace a previously applied JINX state fence with one short marker.

    The previous fast path required ``exit_ready`` even though the state parser
    accepts a normal update containing ``facts``/``scores``/``debt``. That left
    the largest part of many assistant replies in history, where the following
    ROUND prompt repeated it as CURRENT STATE. Only an explicitly YAML-labelled
    fence with a state wrapper or strong state key is elided, ordinary
    examples and unrelated YAML remain intact.
    """
    if not text or not ("```" in text or "~~~" in text):
        return text

    _strong = {"phases", "lessons", "scores", "facts", "debt", "exit_ready", "deadlock"}
    applied_fence = None
    for match in _STATE_FENCE_RE.finditer(text):
        opening, body, closing = match.groups()
        if opening[0] != closing[0] or len(closing) < len(opening):
            continue
        try:
            parsed = load_yaml_document(textwrap.dedent(body).strip())
        except (yaml.YAMLError, ValueError, RecursionError, TypeError):
            continue
        if not isinstance(parsed, dict):
            continue
        nested = parsed.get("state")
        looks_like_state = bool(nested) or bool(set(parsed) & _strong)
        if not looks_like_state:
            continue
        candidate = nested if isinstance(nested, dict) else parsed
        # A state-looking example is not enough: only discard a block that the
        # same schema used by merge_state would accept. Invalid/partial attempts
        # remain visible so the model can diagnose and repair them on retry.
        try:
            StateBlock.model_validate(candidate)
        except Exception:
            continue
        # parse_state_block applies the last valid state block in the reply.
        # Earlier YAML examples are not authoritative and must remain visible.
        applied_fence = match

    if applied_fence is None:
        return text
    return (
        text[:applied_fence.start()] + prompts.STATE_ECHO_ELIDED
        + text[applied_fence.end():]
    )


def _elide_state_echoes(message: Dict[str, Any]) -> Dict[str, Any]:
    """Strips the applied state block from an assistant reply kept in the history.

    The reply's final `yaml` block repeats the whole state the runner has just
    merged. The next round's ``CURRENT STATE`` says the same thing with newer
    values. The prose around the block is kept, and a reply with no state block
    (a tool-call turn, whose block was ignored anyway) is untouched.
    """
    content = message.get("content")
    if isinstance(content, str):
        text = _elide_state_echo_text(content)
        return dict(message, content=text) if text != content else message
    if isinstance(content, list):
        # State in a reply that also requests tools is not applied by the runner:
        # tool-call turns return before parse_state_block/merge_state. Preserve it.
        if any(isinstance(block, dict) and block.get("type") == "tool_use" for block in content):
            return message
        blocks: List[Any] = []
        changed = False
        for block in content:
            if (
                isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            ):
                text = _elide_state_echo_text(block["text"])
                if text != block["text"]:
                    block = dict(block, text=text)
                    changed = True
            blocks.append(block)
        if changed:
            return dict(message, content=blocks)
    return message


def _elide_duplicate_assistant_text(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Replace exact repeated assistant text with a pointer to its first copy.

    This is applied only inside an already-selected history window, so the
    referenced message is guaranteed to remain present. Tool blocks and user
    messages are never rewritten: a duplicate tool request can carry side
    effects, and repeated user instructions may be intentional emphasis.
    """
    first_seen: Dict[str, int] = {}
    out: List[Dict[str, Any]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            out.append(message)
            continue
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            out.append(message)
            continue
        previous = first_seen.get(content)
        if previous is None:
            first_seen[content] = index + 1
            out.append(message)
            continue
        out.append(dict(
            message,
            content=prompts.DUPLICATE_ASSISTANT_TEXT % previous,
        ))
    return out


def _abridge_history_window(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Apply bounded, loss-aware deduplication to request and persisted history."""
    capped = _cap_tool_results(messages)
    elided = _elide_round_prompts(capped)
    state_elided = [
        _elide_state_echoes(message)
        if isinstance(message, dict) and message.get("role") == "assistant"
        else message
        for message in elided
    ]
    return _elide_duplicate_assistant_text(state_elided)

def compact_history_for_request(
    history: List[Dict[str, Any]], max_messages: Optional[int] = None
) -> List[Dict[str, Any]]:
    """Keep a bounded, protocol-safe window and compact only after selecting it."""
    indices = _request_window_indices(history, max_messages)
    window = [history[index] for index in indices]
    return _abridge_history_window(window)


def _persist_window(history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep the current round anchor plus the newest persisted message window.

    The round anchor may add one message beyond ``HISTORY_PERSIST_WINDOW``. It
    prevents a long tool-heavy round from resuming with results but without the
    task/state that gave those results meaning. The tail still keeps a dangling
    assistant ``tool_use`` for stale-wait retry. Only leading orphan results at
    the tail boundary are removed.
    """
    limit = HISTORY_PERSIST_WINDOW
    start = len(history) - limit if 0 < limit < len(history) else 0
    tail = list(history[start:])
    anchor = _newest_round_index(history)
    prefix = [history[anchor]] if anchor >= 0 and anchor < start else []
    idx = 0
    while idx < len(tail) and _has_orphan_tool_result(tail[idx]):
        idx += 1
    return _abridge_history_window(prefix + tail[idx:])


def _shrink_tool_inputs(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Copies ``messages`` with oversized ``tool_use`` string inputs shortened.

    The model wrote those inputs and the host already ran them, so a request only
    needs enough to recognise the call. The marker says how much was left out. The
    ``id``, ``name`` and ``input`` object stay valid. Nothing is mutated, so the
    history that is persisted and re-issued keeps the full inputs.
    """
    cap = HISTORY_TOOL_INPUT_CHARS
    if cap <= 0:
        return list(messages)
    shrunk: List[Dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            shrunk.append(msg)
            continue
        blocks: List[Any] = []
        changed = False
        for block in content:
            params = block.get("input") if isinstance(block, dict) else None
            if (
                isinstance(block, dict) and block.get("type") == "tool_use"
                and isinstance(params, dict)
                and any(isinstance(v, str) and len(v) > cap for v in params.values())
            ):
                block = dict(block, input={
                    k: v[:cap] + prompts.HISTORY_INPUT_TRUNCATED % (len(v) - cap)
                    if isinstance(v, str) and len(v) > cap else v
                    for k, v in params.items()
                })
                changed = True
            blocks.append(block)
        shrunk.append(dict(msg, content=blocks) if changed else msg)
    return shrunk


def summarize_dropped_history(
    dropped: List[Dict[str, Any]], session: Any = None,
) -> Optional[Dict[str, Any]]:
    """Builds a one-message digest of history that fell outside the window.

    Nothing is lost: the durable record lives in ``JINX.yaml`` via the score
    history, and this note tells the model how much earlier context was elided so
    it does not assume the window is the whole session.
    """
    if not dropped:
        return None
    rounds = [d for d in dropped if isinstance(d, dict)]
    tool_msgs = sum(1 for d in rounds if _has_unanswered_tool_use(d) or _has_orphan_tool_result(d))
    notice = prompts.HISTORY_ELISION_NOTICE % (len(rounds), tool_msgs)
    if session is not None:
        # The saved state of a session lives in its own manifest, not in the shared path.
        notice = notice.replace(".agent/JINX.yaml", session.rel(session.manifest))
    return {"role": "user", "content": notice}

def _request_messages(
    history: List[Dict[str, Any]], *, suffix_messages: Optional[List[Dict[str, Any]]] = None,
    session: Any = None,
    ) -> List[Dict[str, Any]]:
    """Build one bounded request, including and pinning fresh runtime packets."""
    indices = _request_window_indices(history)
    kept_indices = set(indices)
    send_window = _shrink_tool_inputs(compact_history_for_request(history))
    dropped = [message for index, message in enumerate(history) if index not in kept_indices]

    # The fresh packet is appended before compaction and pinned as a whole. It
    # contains current assignment/mail that cannot be reconstructed from a
    # private transcript after its history has been elided.
    fresh = [dict(message) for message in (suffix_messages or []) if isinstance(message, dict)]
    candidate = send_window + fresh
    compacted = runtime_context.compact_request_messages(candidate, protected_tail=len(fresh))
    send_window = compacted.messages
    dropped.extend(compacted.dropped)
    if compacted.saved_chars:
        logger.debug(
            errors.LOG_MESSAGES['runner.jinx_context_compacted_d'],
            compacted.input_chars, compacted.output_chars, runtime_context.budget_chars(),
            len(compacted.dropped), compacted.shortened_blocks,
        )

    notice = summarize_dropped_history(dropped, session)
    if notice:
        # The elision notice is part of the actual request too. Reserve space for
        # it and compact once more, previously it was inserted after compaction,
        # making the configured budget a guaranteed undercount whenever history
        # had been dropped.
        reserve = runtime_context._message_size(notice) + 64
        target = max(512, runtime_context.budget_chars() - reserve)
        refined = runtime_context.compact_request_messages(
            send_window, budget=target, protected_tail=len(fresh),
        )
        send_window = refined.messages
        dropped.extend(refined.dropped)
        notice = summarize_dropped_history(dropped, session) or notice
        if runtime_context._message_size(notice) + 32 > reserve:
            reserve = runtime_context._message_size(notice) + 64
            target = max(512, runtime_context.budget_chars() - reserve)
            refined = runtime_context.compact_request_messages(
                send_window, budget=target, protected_tail=len(fresh),
            )
            send_window = refined.messages
            dropped.extend(refined.dropped)
            notice = summarize_dropped_history(dropped, session) or notice
        send_window.insert(0, notice)
    return send_window
