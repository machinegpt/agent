# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX End User License Agreement (EULA): the LICENSE.md file
# at the root of the JINX repository (https://github.com/machinegpt/agent), and in the `.agent` folder of
# a project where JINX is installed. It is free for personal, educational and non-commercial use,
# including non-commercial research; commercial use needs a commercial license (section 2 of the EULA).
# ==============================================================================
"""Cognitive loop orchestration, execution controller, and IDE-IPC layer for JINX."""

import difflib
import hashlib
import logging
import os
import re
import sys
import textwrap
import signal
import time
from typing import Any, Dict, List, Optional, Tuple

from pathlib import Path
import yaml

from .yamlutil import load_yaml_document

from . import prompts, context as runtime_context
from .prompts import SYSTEM_PROMPT, TOOL_DEPTH_CRITICAL_MSG, construct_round_prompt
from .state import (
    AGENT_SET_KEY, CONFIG_MIN_KEY, StateBlock, is_count, merge_state, read_jinx, replace_file, write_jinx,
)
from .tools import tool_schema
from .pathutil import relative_posix
from . import evidence, knowledge, learning, memory, selfpatch, sessions
from .config import (
    RUN_HARD_CAP as HARD_CAP, RUN_FINAL_HARD_CAP as FINAL_HARD_CAP,
    RUN_REPEAT_WRITE_COOLDOWN_S as REPEAT_WRITE_COOLDOWN_S,
    RUN_TOOL_DEPTH_CAP as TOOL_DEPTH_CAP, RUN_DEFAULT_MIN_ROUNDS as DEFAULT_MIN_ROUNDS,
    RUN_SIZING_ROUNDS as SIZING_ROUNDS, RUN_CONFIRM_ROUNDS as CONFIRM_ROUNDS,
    RUN_DEAD_ROUND_CAP as DEAD_ROUND_CAP, RUN_NO_PROGRESS_CAP as NO_PROGRESS_CAP,
    RUN_NO_STATE_CAP as NO_STATE_CAP, RUN_LADDER_CAP as LADDER_CAP,
    RUN_REPEAT_NOTICE_AFTER as REPEAT_NOTICE_AFTER, RUN_CALL_LEDGER_CAP as CALL_LEDGER_CAP,
    RUN_BACKGROUND_WAIT_TIMEOUT_S as BACKGROUND_WAIT_TIMEOUT,
    RUN_HISTORY_WINDOW as HISTORY_WINDOW, RUN_HISTORY_PERSIST_WINDOW as HISTORY_PERSIST_WINDOW,
    RUN_HISTORY_TOOL_INPUT_CHARS as HISTORY_TOOL_INPUT_CHARS,
    RUN_HISTORY_RESULT_CHARS as JINX_HISTORY_RESULT_CHARS,
    RUN_TOOL_RESULT_CACHE_CAP as TOOL_RESULT_CACHE_CAP, KEEP_IPC_ON_SIGNAL, AGENT_DIR,
    APPROACH_GRAPH_SIMILARITY_THRESHOLD, APPROACH_TEXT_SIMILARITY_THRESHOLD,
    GATE_ACTIVE_TTL_S, DEFAULT_RAW_TAIL_LINES, EVIDENCE_CHARS, EVIDENCE_FAILED,
)

logger = logging.getLogger("jinx.runner")


# Adaptive round count.
#
# How many rounds the loop requires before it will consider an exit is not a
# number the model sets once and walks away from. It is recomputed every round,
# from what the runner actually observed, and it only ever goes UP: a model that is
# tired, hurried or simply wrong has no way to make the loop shorter, which is the
# one direction in which laziness pays. What can move it:
#
#   * the model's own sizing (``protocol.loop.min``), accepted freely through round
#     ``SIZING_ROUNDS`` and ratcheted afterwards, so it can be raised but not lowered;
#   * ``DEAD_ROUND_CAP`` at most extra rounds, one per round that ran nothing new
#     while work was due (such a round does not count and cannot end the run);
#   * one confirming round (``CONFIRM_ROUNDS``) after the last failed round, so a
#     pass that arrives right after a fix has to be re-verified before it counts.
#
# ``--min`` pins the sizing to an exact value and wins over the model; the other
# two still apply on top of it, because "at least N" is what the flag promises.
# The extra rounds are bounded and never push the count past HARD_CAP - 1, so an
# exit stays reachable. These are brake logic: selfpatch protects them.
# No-progress detection is a recovery trigger, not a terminal condition. It is
# checked after the round verdict so verified completion still has priority.
# Recovery counters live in the run ledger and survive File-IPC restarts.
# The task-audit rung opens the skill ladder in round 1; check_exit waits for a
# closing "none" after every task phrase is verified. LADDER_CAP keeps exit reachable.
# Identical (call, result) pairs before the model is told it is repeating itself,
# and how many of them the ledger remembers (bounded: it lives in the run state).

# IPC configuration (can be overridden via environment)


class Dumper(yaml.SafeDumper):
    """Isolated PyYAML dumper class for JINX serialization."""
    pass


def str_presenter(dumper: Dumper, data: str) -> Any:
    """Writes a string with line breaks as a YAML block scalar (``|``), so that it stays readable in the files
    the editor reads."""
    if '\n' in data:
        return dumper.represent_scalar('tag:yaml.org,2002:str', data, style='|')
    return dumper.represent_scalar('tag:yaml.org,2002:str', data)


Dumper.add_representer(str, str_presenter)


class JinxError(Exception):
    """Base exception for all JINX Framework errors."""
    pass


class SerializationError(JinxError):
    """Raised when serialization or deserialization fails."""
    pass


class IPCError(JinxError):
    """Raised during YAML file-IPC operations."""
    pass


class Yaml:
    """YAML serialization engine with atomic writes for JINX operations."""

    @staticmethod
    def dump_to_string(data: Any, width: int = sys.maxsize) -> str:
        """Serializes structures to YAML strings using the isolated dumper.

        Blank lines are preserved verbatim: they occur inside literal block
        scalars (``str_presenter`` renders multi-line strings with ``style='|'``)
        where removing them would change the value, so no blank-line rewriting
        is attempted. Compaction of the state block happens upstream in
        ``state.merge_scores`` / ``state.merge_text_list``, where it is lossless.
        """
        try:
            raw = yaml.dump(
                data, Dumper=Dumper, allow_unicode=True,
                default_flow_style=False, sort_keys=False, width=width
            )
            return raw if raw.endswith('\n') or not raw else raw + '\n'
        except Exception as e:
            raise SerializationError(prompts.RUNNER_YAML_SERIALIZE_FAILED.format(error=e)) from e

    @staticmethod
    def safe_atomic_write(path: Path, data: Any, width: int = sys.maxsize) -> None:
        """Writes data to files atomically via temporary staging files.

        Post-processes YAML to remove blank lines for compact output.
        """
        temp_path = None
        try:
            # Serialize using the canonical dump helper and clean blank lines.
            clean_yaml = Yaml.dump_to_string(data, width=width)
            temp_path = path.with_suffix(path.suffix + ".tmp")
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(temp_path, "w", encoding="utf-8", newline="\n") as f:      # newline: no CR added on Windows
                f.write(clean_yaml)
            replace_file(temp_path, path)
        except Exception as e:
            logger.error(prompts.LOG_MESSAGES['runner.atomic_write_s_s'], path, e, exc_info=True)
            try:
                if temp_path is not None and temp_path.exists():
                    temp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise IPCError(prompts.RUNNER_ATOMIC_WRITE_FAILED.format(name=path.name, error=e)) from e

    @staticmethod
    def load_from_file(path: Path) -> Any:
        """Safely loads and parses YAML structures from disk."""
        try:
            with open(path, "r", encoding="utf-8") as f:
                return load_yaml_document(f)
        except Exception as e:
            raise SerializationError(prompts.RUNNER_YAML_LOAD_FAILED.format(path=path, error=e)) from e


def _yaml_fenced_blocks(text: str) -> List[str]:
    """Return Markdown YAML (or unlabeled) fenced blocks, newest last.

    The editor gateway can split one assistant message into several text blocks, and models do not always use the
    exact three-backtick/lowercase spelling shown in the prompt. Recognize CommonMark-style backtick/tilde fences,
    case-insensitive YAML labels and a final YAML fence whose closing delimiter was truncated at end-of-message.
    A fence with another language label is never treated as protocol state.
    """
    lines = str(text or "").splitlines(keepends=True)
    found: List[str] = []
    index = 0
    while index < len(lines):
        opening = lines[index].rstrip("\r\n")
        match = re.match(r"^[ \t]{0,3}(`{3,}|~{3,})(.*)$", opening)
        if not match:
            index += 1
            continue
        fence, info = match.group(1), match.group(2).strip()
        first_info = info.split(None, 1)[0].casefold() if info else ""
        accepts_yaml = first_info in ("", "yaml", "yml")
        if "`" in info and fence.startswith("`"):
            accepts_yaml = False
        close = None
        cursor = index + 1
        while cursor < len(lines):
            candidate = lines[cursor].rstrip("\r\n")
            closing = re.match(r"^[ \t]{0,3}([`~]+)[ \t]*$", candidate)
            if (closing and closing.group(1)[0] == fence[0]
                    and len(closing.group(1)) >= len(fence)):
                close = cursor
                break
            cursor += 1
        end = close if close is not None else len(lines)
        # Only an explicitly YAML-labelled final fence may be recovered without its closing delimiter. An
        # unlabelled unterminated code sample is too ambiguous to trust as protocol state.
        if close is None and first_info not in ("yaml", "yml"):
            accepts_yaml = False
        if accepts_yaml:
            found.append("".join(lines[index + 1:end]))
        index = (close + 1) if close is not None else len(lines)
    return found


def parse_state_block(text: str) -> Optional[Dict[str, Any]]:
    """Extract the latest valid JINX state update from Markdown YAML fences."""
    code_matches = _yaml_fenced_blocks(text)

    state_keys = {"task", "facts", "scores", "debt", "open", "exit_ready", "deadlock"}
    # Strong markers — these rarely appear in prose so any one of them is a
    # reliable signal that the block is a real state update. We deliberately
    # exclude "task" and "open" from this set because they are common English
    # words and would cause false positives when LLMs embed explanatory YAML.
    strong_marker_keys = {"scores", "facts", "debt", "exit_ready", "deadlock"}

    def _looks_like_state(d: Dict[str, Any]) -> bool:
        """Whether ``d`` reads as a state block: it has the ``state:`` wrapper or one of the strong marker keys."""
        keys = set(d.keys()) & state_keys
        # Either has the canonical "state:" wrapper, or contains at least one
        # strongly identifying marker. Bare "task" / "open" alone is not enough
        # because they appear in normal prose.
        return bool(d.get("state") or (keys & strong_marker_keys))

    if code_matches:
        for body in reversed(code_matches):
            raw = textwrap.dedent(body).strip()
            try:
                data = load_yaml_document(raw)
                if isinstance(data, dict):
                    nested = data.get("state")
                    if _looks_like_state(data):
                        return data
                    if isinstance(nested, dict) and _looks_like_state(nested):
                        return data
            except (yaml.YAMLError, ValueError, RecursionError):
                # Not only malformed YAML: a date that cannot exist (2026-02-30), an integer past Python's digit
                # limit, nesting deeper than the parser can follow. A block like that is skipped, as the others are;
                # an earlier fence that holds the real state must not be lost to a later one that does not parse.
                continue

    logger.debug(prompts.LOG_MESSAGES['runner.no_valid_state_block'])
    return None


def _validate_tool_use_block(block: Dict[str, Any]) -> Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Validate a single `tool_use` block and normalize its `input`.

    Returns (id, name, params, error_result). If validation fails, id/name/params
    are None and error_result contains a `tool_result` dict describing the error.
    """
    tool_use_id = block.get("id")
    name = block.get("name")
    params = block.get("input") if ("input" in block) else {}

    if not isinstance(tool_use_id, str) or not isinstance(name, str):
        logger.error(prompts.LOG_MESSAGES['runner.malformed_tool_use_block'], tool_use_id, name)
        return None, None, None, {
            "type": "tool_result", "tool_use_id": tool_use_id or "",
            "content": prompts.MALFORMED_TOOL_BLOCK_MSG
        }

    if params is None:
        params = {}

    if not isinstance(params, dict):
        logger.error(prompts.LOG_MESSAGES['runner.malformed_tool_use_block_2'], params)
        return None, None, None, {
            "type": "tool_result", "tool_use_id": tool_use_id,
            "content": prompts.INVALID_TOOL_BLOCK_INPUT_MSG
        }

    return tool_use_id, name, params, None


def _clean_block(block: Any) -> Dict[str, Any]:
    """A content block of the editor's reply as a dict whose text, for a text block, is a string.

    The editor writes the reply by hand, as YAML, and a bare scalar there becomes a number, a boolean or
    nothing (``text: 42``, ``text: yes``, an empty ``text:``). Such a reply is still a reply: its text is
    what it says, not a reason to stop the run with a traceback.
    """
    if not isinstance(block, dict):
        return {"type": "text", "text": "" if block is None else str(block)}
    if block.get("type") == "text" and not isinstance(block.get("text"), str):
        text = block.get("text")
        return {**block, "text": "" if text is None else str(text)}
    return block


def check_exit(
    scores: List[Dict[str, Any]], min_rounds: int, rnd: int,
    *, last_round_had_command: Optional[bool] = None,
    confirmation_pending: bool = False, skill_gate_passed: bool = True,
) -> bool:
    """Evaluate exit conditions, including command confirmation and applied-skill evidence."""
    if not skill_gate_passed:
        return False
    if rnd < min_rounds or confirmation_pending:
        return False
    if not scores or len(scores) < 2:
        return False

    has_scores, latest_all_pass = _latest_scores(scores)
    if not has_scores or not latest_all_pass:
        return False
    # A pass directly after a failed score is only a confirmation when the
    # current round actually executed a tool/check. Editing debt or rewriting
    # the score without running the proof is not a confirmation.
    if (
        last_round_had_command is False and len(scores) >= 2
        and not bool(_get_val(scores[-2], "all_pass", False))
    ):
        return False

    if len(scores) >= 4:
        last3_best = max(_get_val(s, "pass_count", 0) for s in scores[-3:])
        prior_history = scores[:-3]
        if prior_history:
            prior_best = max((_get_val(s, "pass_count", 0) for s in prior_history), default=0)
            if last3_best > prior_best:
                return False

    if _ladder_open(scores):
        return False

    return True


def _task_skill_gate_passed(
    scores: List[Any], run_state: Optional[Dict[str, Any]],
) -> bool:
    """Require a used READY domain skill, or an evidence-backed no-skill audit."""
    if not isinstance(run_state, dict) or not isinstance(scores, (list, tuple)) or not scores:
        return False
    raw_used = run_state.get("skills_used", [])
    if raw_used is None:
        raw_used = []
    if not isinstance(raw_used, (list, tuple, set)) or any(not isinstance(name, str) for name in raw_used):
        return False
    used = {name.strip().lower() for name in raw_used if name.strip()}
    support = {"task-audit", "skill-preparer", "find-skills", "skill-creator"}
    domain_used = used - support
    from . import skill_registry
    root = SESSION.root if SESSION is not None else AGENT_DIR.parent
    for score in scores:
        value = _get_val(score, "skill", None)
        if not isinstance(value, str) or not value.strip():
            continue
        declared = value.strip().split(" - ", 1)[0].strip()
        if declared.casefold().startswith("none") or declared.casefold() in support:
            continue
        name = re.sub(r"[^a-z0-9._-]+", "-", declared.lower()).strip("-.")
        if name in domain_used and skill_registry.is_ready(name, root=root):
            return True

    # No-skill closure is an explicit, evidence-bearing alternative for tasks
    # that have no reusable procedure. The model cannot close it in round 1,
    # on an unfinished score, or merely by writing the word "none".
    if domain_used:
        return False
    # State merge may retain legacy unnumbered entries before numbered rounds.
    # Find the actual round-1 audit rather than assuming scores[0] is round 1.
    has_round_one_audit = any(
        isinstance(_get_val(entry, "round", None), int)
        and not isinstance(_get_val(entry, "round", None), bool)
        and _get_val(entry, "round", None) == 1
        and isinstance(_get_val(entry, "skill", None), str)
        and _get_val(entry, "skill", "").strip().casefold().startswith("task-audit")
        for entry in scores
    )
    if not has_round_one_audit:
        return False
    latest = scores[-1]
    latest_round = _get_val(latest, "round", 0)
    if not isinstance(latest_round, int) or isinstance(latest_round, bool) or latest_round < 2:
        return False
    if _get_val(latest, "all_pass", False) is not True:
        return False
    requirements = _get_val(latest, "requirements", None)
    if not isinstance(requirements, dict) or not requirements or any(value is not True for value in requirements.values()):
        return False
    pass_count = _get_val(latest, "pass_count", None)
    if not isinstance(pass_count, int) or isinstance(pass_count, bool) or pass_count != len(requirements):
        return False
    skill_value = _get_val(latest, "skill", None)
    if not isinstance(skill_value, str):
        return False
    audit = skill_value.strip()
    # ScoreEntry.skill is intentionally bounded to a single 200-char line;
    # reject the model's truncated marker rather than treating an incomplete
    # scope/proof pair as a valid no-skill audit.
    if audit.endswith("…"):
        return False
    match = re.fullmatch(
        r"none\s*-\s*no reusable procedure applies;\s*scope=(.+?);\s*proof=(.+)",
        audit,
        flags=re.IGNORECASE,
    )
    return bool(match and match.group(1).strip() and match.group(2).strip())


def _complete_skill_entrypoint_read(
    path_value: Any, params: Any, result: Any, root: Path,
) -> Optional[str]:
    """Return a skill name only for a successful read covering its full SKILL.md."""
    if not isinstance(params, dict):
        return None
    from . import filecache, skill_registry
    skill_name = skill_registry.skill_name_for_path(path_value, root=root)
    if not skill_name:
        return None
    observed = filecache.read_payload_text(result)
    if not isinstance(observed, str) or not observed.strip():
        return None
    target = Path(str(path_value or ""))
    if not target.is_absolute():
        target = root / target
    try:
        source = target.read_text(encoding="utf-8")
    except (OSError, UnicodeError, ValueError):
        return None
    total_lines = len(source.splitlines())
    if total_lines < 1:
        return None
    start = params.get("start_line")
    end = params.get("end_line")
    if start is not None and (not isinstance(start, int) or isinstance(start, bool) or start < 1):
        return None
    if end is not None and (not isinstance(end, int) or isinstance(end, bool) or end < 1):
        return None
    first_line = 1 if start is None else start
    last_line = total_lines if end is None else end
    if first_line > 1 or last_line < total_lines:
        return None
    source_text = source.replace("\r\n", "\n").replace("\r", "\n")
    observed_text = observed.replace("\r\n", "\n").replace("\r", "\n")
    if observed_text == source_text:
        return skill_name
    source_lines = source_text.splitlines()
    observed_lines = observed_text.splitlines()
    if len(observed_lines) != len(source_lines):
        return None
    # Some editor adapters prefix each line with its 1-based line number.
    # Strip only a prefix matching that exact line number; arbitrary output
    # with the same line count must never satisfy the skill-use gate.
    numbered_lines = []
    for number, line in enumerate(observed_lines, 1):
        patterns = (
            rf"^\s*{number}:\s?(.*)$",
            rf"^\s*{number}\t(.*)$",
            rf"^\s*{number}\s*\|\s?(.*)$",
            rf"^\s*{number}\s{{2,}}(.*)$",
        )
        stripped = None
        for pattern in patterns:
            match = re.match(pattern, line)
            if match:
                stripped = match.group(1)
                break
        numbered_lines.append(line if stripped is None else stripped)
    if numbered_lines != source_lines:
        return None
    return skill_name


def _ladder_open(scores: List[Any]) -> bool:
    """True while a run that climbs the skill ladder has not closed it."""
    rungs = []
    for entry in scores:
        value = _get_val(entry, "skill", None)
        if isinstance(value, str) and value.strip():
            rungs.append(value.strip())
    if not rungs or len(rungs) >= LADDER_CAP:
        return False
    return re.match(r"none(?=$|[\s:;,.])", rungs[-1], re.IGNORECASE) is None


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
    """Conservative lexical similarity; this is not semantic understanding."""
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
    """Compare complete graphs first; otherwise catch near-identical prose variants."""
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


def check_deadlock(scores: List[Any], min_rounds: int, rnd: int) -> bool:
    """True when a failing requirement has at least three distinct strategy clusters."""
    return rnd >= min_rounds and bool(_deadlock_signature(scores))


def _latest_scores(scores: List[Any]) -> Tuple[bool, bool]:
    """(has_scores, latest_all_pass)."""
    if not scores:
        return False, False
    latest = scores[-1]
    reqs = _get_val(latest, "requirements")
    all_pass = bool(_get_val(latest, "all_pass", False))
    if isinstance(reqs, dict) and reqs:
        all_pass = all_pass and all(bool(v) for v in reqs.values())
    return True, all_pass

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
    logger.warning(prompts.LOG_MESSAGES['runner.jinx_entering_recovery_stage'], stage, rnd)
    return (
        prompts.NO_PROGRESS_RECOVERY % {
            "rnd": rnd, "streak": streak, "attempt": recoveries,
        }
        + "\n" + prompts.NO_PROGRESS_RECOVERY_STAGES[stage]
    )


def _recover_deadlock(ledger: Dict[str, Any], rnd: int) -> str:
    """A strategy deadlock is a signal to change route, not a reason to terminate."""
    return _abort_no_progress(ledger, rnd)


def _goal_unresolved(
    jinx: Dict[str, Any], scores: List[Any], exit_floor: int, rnd: int,
    ledger: Optional[Dict[str, Any]] = None,
    run_state: Optional[Dict[str, Any]] = None,
) -> bool:
    """True when work remains or exit conditions are not satisfied."""
    state = jinx.get("state") or {}
    if isinstance(state.get("open"), list) and any(str(x).strip() for x in state.get("open") or []):
        return True
    has_scores, latest_all_pass = _latest_scores(scores)
    if not has_scores or not latest_all_pass:
        return True
    command_evidence = None if ledger is None else bool(ledger.get("last_round_checks", 0))
    pending_confirmation = bool(ledger and ledger.get("confirmation_pending_round"))
    skill_gate_passed = _task_skill_gate_passed(scores, run_state)
    if not check_exit(
        scores, exit_floor, rnd, last_round_had_command=command_evidence,
        confirmation_pending=pending_confirmation, skill_gate_passed=skill_gate_passed,
    ):
        return True
    return False


REQUEST_PATH: Path = AGENT_DIR / "jinx_request.yaml"
RESPONSE_PATH: Path = AGENT_DIR / "jinx_response.yaml"
RUN_STATE_PATH: Path = AGENT_DIR / "jinx_run_state.yaml"
SESSION: Optional["sessions.Context"] = None


def bind_session(ctx: "sessions.Context") -> None:
    """Points every file of the run at this session's own directory.

    Without it every process shares ``.agent/jinx_request.yaml`` and friends, so two editors
    that start JINX in one project wipe each other's work. The paths are module attributes read
    at call time, so rebinding them here is all the rest of the runner needs.
    """
    global SESSION, REQUEST_PATH, RESPONSE_PATH, RUN_STATE_PATH
    SESSION = ctx
    REQUEST_PATH, RESPONSE_PATH, RUN_STATE_PATH = ctx.request, ctx.response, ctx.run_state
    # state._resolve_jinx_path() reads this variable on every access, so the manifest follows the session.
    os.environ["JINX_PATH"] = str(ctx.manifest)


NOTICES_DIR = "notices"      # the same name as in jinx.py, which cannot import the package it guards


def _notice_files() -> List[Path]:
    """The verdicts the bootstrap preflight left for this run, oldest first (see jinx.py)."""
    try:
        return sorted((RUN_STATE_PATH.parent / NOTICES_DIR).iterdir())
    except OSError:
        return []


def _dedup_feedback(text: str, limit: int = 4000) -> str:
    """Collapse identical feedback blocks to avoid context-window spam."""
    if not isinstance(text, str):
        return ""
    parts = [p.strip() for p in re.split(r"\n\n+", text) if p and p.strip()]
    seen: set = set()
    uniq: List[str] = []
    for part in parts:
        key = " ".join(part.split())
        if key in seen:
            continue
        seen.add(key)
        uniq.append(part)
    out = "\n\n".join(uniq)
    if len(out) > limit:
        out = out[: max(0, limit - 40)].rstrip() + "\n\n[feedback truncated]"
    return out


def _take_notices() -> str:
    """Reads and removes the preflight's verdicts; the empty string when there are none."""
    messages: List[str] = []
    for p in _notice_files():
        if p.suffix != ".yaml":
            continue
        try:
            data = Yaml.load_from_file(p)
        except Exception:
            data = None
        p.unlink(missing_ok=True)       # an unreadable notice helps nobody, so it goes as well
        text = data.get("message") if isinstance(data, dict) else None
        if isinstance(text, str) and text.strip():
            messages.append(text.strip())
    return _dedup_feedback("\n\n".join(messages))


JINX_GATE_PATH = AGENT_DIR / "ipc" / "jinx_gate.yaml"
_JINX_GATE_TOKEN: Optional[str] = None


def _gate_keep(active: Any, sid: str, now: float) -> List[Dict[str, Any]]:
    """The entries of the shared gate worth keeping when this process adds its own.

    One per session, never this session's own (it is written again below), and none older than
    ``GATE_ACTIVE_TTL_S``: a writer that dies leaves its entry behind, and an entry nobody refreshed
    for an hour names a driver that is gone. Without this the shared file would be a single-slot
    registry - whichever session wrote last would be the only one an editor or a host tool could see.
    """
    kept: List[Dict[str, Any]] = []
    seen = set()
    for item in active if isinstance(active, list) else []:
        if not isinstance(item, dict):
            continue
        who = str(item.get("session") or "")
        if not who or who == sid or who in seen:
            continue
        try:
            fresh = now - float(item.get("updated_at") or 0) <= GATE_ACTIVE_TTL_S
        except (TypeError, ValueError):
            fresh = False
        if not fresh:
            continue
        seen.add(who)
        kept.append(item)
    return kept


def _gate_session_id() -> str:
    if SESSION is not None:
        return str(getattr(SESSION, "sid", "") or "")
    try:
        data = Yaml.load_from_file(RUN_STATE_PATH)
        if isinstance(data, dict):
            sid = data.get("session")
            if isinstance(sid, str) and sid:
                return sid
    except Exception:
        pass
    return ""


def _gate_paths(session_id: str) -> Tuple[str, str]:
    if session_id and SESSION is not None and str(getattr(SESSION, "sid", "")) == session_id:
        req = SESSION.request
        res = SESSION.response
    elif session_id:
        base = AGENT_DIR / "ipc" / "sessions" / session_id
        req = base / sessions.REQUEST_NAME
        res = base / sessions.RESPONSE_NAME
    else:
        req = REQUEST_PATH
        res = RESPONSE_PATH
    try:
        root = Path(os.environ.get("JINX_PROJECT_ROOT") or AGENT_DIR.parent).resolve()
        req_s = relative_posix(req, root)
        res_s = relative_posix(res, root)
    except Exception:
        req_s, res_s = str(req), str(res)
    return req_s, res_s


def _write_jinx_gate(waiting_state: str) -> None:
    global _JINX_GATE_TOKEN
    try:
        sid = _gate_session_id()
        req_s, res_s = _gate_paths(sid)
        token_path = (SESSION.dir / "jinx_gate.token") if SESSION is not None else (AGENT_DIR / "ipc" / "jinx_gate.token")
        if _JINX_GATE_TOKEN is None:
            try:
                _JINX_GATE_TOKEN = token_path.read_text(encoding="utf-8").strip() or None
            except Exception:
                _JINX_GATE_TOKEN = None
        if _JINX_GATE_TOKEN is None:
            _JINX_GATE_TOKEN = hashlib.sha256(f"{sid}:{os.getpid()}:{time.time()}:{os.urandom(8).hex()}".encode("utf-8")).hexdigest()[:24]
            try:
                token_path.parent.mkdir(parents=True, exist_ok=True)
                token_path.write_text(_JINX_GATE_TOKEN, encoding="utf-8")
            except Exception:
                pass
        marker = {
            "version": 2,
            "updated_at": time.time(),
            "pid": os.getpid(),
            "session": sid,
            "state": "active",
            "waiting_for": waiting_state,
            "request": req_s,
            "response": res_s,
            "token": _JINX_GATE_TOKEN,
        }
        payload = {
            "version": 2,
            "updated_at": marker["updated_at"],
            "pid": os.getpid(),
            "session": sid,
            "waiting_for": waiting_state,
            "token": _JINX_GATE_TOKEN,
            "active": [marker] if sid or req_s else [],
        }
        JINX_GATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        # Several sessions write this file at once, so it is a registry and not a single slot: the entries
        # other sessions left are kept, and the read-modify-write runs under the same OS file lock the
        # ledger uses, so two writers cannot drop each other's entry.
        with selfpatch.file_lock(JINX_GATE_PATH.with_suffix(".lock"), 2.0) as held:
            if not held:
                logger.warning(prompts.LOG_MESSAGES['runner.skipping_shared_jinx_gate'])
            else:
                try:
                    old = Yaml.load_from_file(JINX_GATE_PATH) if JINX_GATE_PATH.exists() else None
                except Exception:
                    old = None
                others = _gate_keep(old.get("active") if isinstance(old, dict) else None, sid, marker["updated_at"])
                payload["active"] = others + payload["active"]
                Yaml.safe_atomic_write(JINX_GATE_PATH, payload)
        if sid:
            marker_path = AGENT_DIR / "ipc" / "sessions" / sid / "gate.yaml"
            marker_path.parent.mkdir(parents=True, exist_ok=True)
            Yaml.safe_atomic_write(marker_path, marker)
    except Exception as e:
        logger.warning(prompts.LOG_MESSAGES['runner.not_write_jinx_gate'], e)


def _clear_jinx_gate() -> None:
    global _JINX_GATE_TOKEN
    try:
        sid = _gate_session_id()
        if sid:
            marker_path = AGENT_DIR / "ipc" / "sessions" / sid / "gate.yaml"
            try:
                marker = Yaml.load_from_file(marker_path) if marker_path.exists() else {}
                if not isinstance(marker, dict):
                    marker = {}
                marker.update({"version": 2, "updated_at": time.time(), "session": sid, "state": "closed", "pid": os.getpid()})
                marker_path.parent.mkdir(parents=True, exist_ok=True)
                Yaml.safe_atomic_write(marker_path, marker)
            except Exception:
                pass
        if JINX_GATE_PATH.exists():
            # The file is shared by every session, so this is a read-modify-write like the write above:
            # under the lock, and it removes this session's entry only. Dropping the whole file would
            # take the other sessions' entries with it, and they would look gone to an editor or a host.
            with selfpatch.file_lock(JINX_GATE_PATH.with_suffix(".lock"), 2.0) as held:
                if not held:
                    logger.warning(prompts.LOG_MESSAGES['runner.skipping_shared_jinx_gate_2'])
                    return
                data = Yaml.load_from_file(JINX_GATE_PATH)
                active = data.get("active") if isinstance(data, dict) else None
                if isinstance(active, list) and sid:
                    active = [a for a in active if not (isinstance(a, dict) and str(a.get("session") or "") == sid)]
                    if active:
                        data["active"] = active
                        data["updated_at"] = time.time()
                        Yaml.safe_atomic_write(JINX_GATE_PATH, data)
                        return
                JINX_GATE_PATH.unlink(missing_ok=True)
    except Exception:
        # A failed write leaves a stale entry behind, which the TTL in ``_gate_keep`` drops; the file
        # itself must stay, or the entries of the sessions that are still running would go with it.
        pass
    _JINX_GATE_TOKEN = None
def _remove_ipc_files() -> None:
    """Remove this process's YAML IPC files without touching another session."""
    if _IPC_OWNER:
        for p in (REQUEST_PATH, RESPONSE_PATH, RUN_STATE_PATH, *_notice_files()):
            p.unlink(missing_ok=True)
    _clear_jinx_gate()


def clean_up_ipc_files() -> None:
    """Ends a run: removes its IPC files and, with sessions, frees what the session held."""
    _remove_ipc_files()
    if SESSION is not None:
        sessions.end(SESSION)


def _gate_owner() -> bool:
    """May this process run the self-patch gate (capture, verify, restore, clear the baseline)?

    Always, without sessions. With them, only a session that runs alone or holds the framework
    source: the baseline is one copy of the whole source tree, so a second session reverting
    "changes" would be reverting the first one's work.
    """
    return SESSION is None or sessions.self_patch_allowed(SESSION)


# AGENT_DIR is derived from this module's location, not from the CWD, so the IPC
# paths above are shared by *every* process that imports jinx. An editor, a
# linter or a test runner that merely imports the package and then receives
# Ctrl+C would delete a live session's request, response and run state - the
# session it has no part in, from whatever directory it happens to be in. Only
# the process that actually wrote those files may remove them.
_IPC_OWNER = False


def _claim_ipc_files() -> None:
    """Record that this process created the IPC files and may clean them up."""
    global _IPC_OWNER
    _IPC_OWNER = True


# Register cleanup handlers to ensure IPC files are removed on exit/signals.
def _signal_cleanup(signum=None, frame=None) -> None:
    """The handler of the signals that end a run: removes the IPC files if this process created them (and
    ``JINX_KEEP_IPC_ON_SIGNAL`` is not set), then ends the process."""
    try:
        logger.info(prompts.LOG_MESSAGES['runner.signal_s_received_cleaning'], signum)
    except Exception:
        pass
    # Escape hatch: keep the IPC files so a run interrupted mid-round can be
    # inspected or resumed. Deleting them on Ctrl+C destroys the only record of
    # what the model was last told, which is usually exactly what you need when
    # a loop is misbehaving. Set JINX_KEEP_IPC_ON_SIGNAL=1 to preserve them.
    keep = KEEP_IPC_ON_SIGNAL
    if keep:
        try:
            logger.warning(
                prompts.LOG_MESSAGES['runner.jinx_keep_ipc_signal']
            )
        except Exception:
            pass
    else:
        if _IPC_OWNER:
            try:
                clean_up_ipc_files()
            except Exception:
                pass
        else:
            # Not a failure: a bystander process (editor, linter, test runner)
            # was interrupted, and the session files belong to a run that is
            # still going. Deleting them here would destroy that run's only
            # record of the current round.
            try:
                logger.warning(
                    prompts.LOG_MESSAGES['runner.signal_s_received_process'], signum, AGENT_DIR,
                )
            except Exception:
                pass
    # Use os._exit to avoid sys.exit raising SystemExit inside a signal handler,
    # which can cause recursion if the handler itself was invoked during cleanup.
    try:
        os._exit(1)
    except Exception:
        pass


def _install_signal_handlers() -> None:
    """Installs the IPC cleanup handlers for the signals a run can receive.

    Registration is deliberately deferred to the run entry points instead of
    happening at import time. This module is imported by test runners, editor
    integrations and lint tooling, and the handler ends the process with
    ``os._exit`` while deleting the IPC files. Installed on import, it silently
    disarmed Ctrl+C in every one of those processes and removed files they had
    no business removing; the agent is supposed to be stopped, not to vanish.
    """
    # SIGBREAK is the one Windows actually adds (Ctrl+Break); SIGHUP is the one
    # POSIX hosts have and Windows lacks. Listing both keeps each platform's
    # interrupt path registered instead of relying on getattr to fail.
    for sig in ("SIGINT", "SIGTERM", "SIGBREAK", "SIGHUP"):
        try:
            signum = getattr(signal, sig)
            signal.signal(signum, _signal_cleanup)
        except (AttributeError, OSError, RuntimeError):
            # Some signals may not be available on all platforms (e.g., SIGHUP on Windows)
            continue


def _clamp_min_rounds(value: Any, default: int = DEFAULT_MIN_ROUNDS) -> int:
    """Keep every configured or persisted round floor inside the reachable range."""
    if not is_count(value):
        value = default
    return max(2, min(int(value), HARD_CAP - 1))


def _resolve_min_rounds(jinx: Dict[str, Any], min_override: Optional[int]) -> int:
    """Resolve the minimum round count and clamp untrusted input to the reachable range."""
    if min_override is not None:
        return _clamp_min_rounds(min_override)
    protocol_config = jinx.get("protocol")
    if isinstance(protocol_config, dict):
        loop_config = protocol_config.get("loop")
        if isinstance(loop_config, dict):
            configured_min = loop_config.get("min")
            if is_count(configured_min):
                return _clamp_min_rounds(configured_min)
    return _clamp_min_rounds(DEFAULT_MIN_ROUNDS)


def _loop_of(jinx: Dict[str, Any]) -> Dict[str, Any]:
    """The ``protocol.loop`` mapping stored in the manifest, or a throwaway ``{}``."""
    protocol = jinx.get("protocol")
    if isinstance(protocol, dict):
        loop = protocol.get("loop")
        if isinstance(loop, dict):
            return loop
    return {}


def _scores_of(jinx: Dict[str, Any]) -> List[Any]:
    """A copy of the stored score list, or ``[]`` when the manifest has none."""
    state = jinx.get("state")
    scores = state.get("scores") if isinstance(state, dict) else None
    return list(scores) if isinstance(scores, list) else []


def _discard_sizing(jinx: Dict[str, Any]) -> None:
    """Drops the round count the previous task's model wrote, keeping a configured one.

    ``merge_state`` writes the model's ``protocol.loop.min`` into the manifest, and
    the manifest outlives the task: left in place, a count sized for a one-line
    question would silently become the floor of the next, harder task (or the
    reverse). Only a value the model wrote is dropped; a value a person configured
    is restored from ``config_min`` if sizing had replaced it, and is otherwise
    never touched.
    """
    loop = _loop_of(jinx)
    if not loop.get(AGENT_SET_KEY):
        return
    configured = loop.pop(CONFIG_MIN_KEY, None)
    if is_count(configured):
        loop["min"] = configured
    else:
        loop.pop("min", None)
    loop.pop(AGENT_SET_KEY, None)


def _init_new_session(task: str, jinx: Dict[str, Any]) -> None:
    """Initializes a fresh task session in the JINX state."""
    assignment: Dict[str, Any] = {}
    if SESSION is not None:
        try:
            card = SESSION.session.card()
            raw_assignment = card.get("split_assignment")
            if isinstance(raw_assignment, dict):
                assignment = raw_assignment
        except (OSError, ValueError):
            assignment = {}
    facts: List[str] = []
    if assignment:
        task = prompts.SPLIT_TASK_LABEL.format(
            task_id=assignment.get("id"), description=assignment.get("description")
        )
        context = str(assignment.get("context") or "").strip()
        acceptance = assignment.get("acceptance") if isinstance(assignment.get("acceptance"), list) else []
        files = assignment.get("files") if isinstance(assignment.get("files"), list) else []
        if context:
            facts.append(prompts.SPLIT_CONTEXT_FACT.format(context=context))
        facts.extend(prompts.SPLIT_ACCEPTANCE_FACT.format(criterion=item) for item in acceptance if isinstance(item, str))
        facts.append(prompts.SPLIT_PERMITTED_FILES_FACT.format(files=", ".join(str(path) for path in files) or "(none)"))
        retry_context = str(assignment.get("retry_context") or "").strip()
        if retry_context:
            facts.append(prompts.SPLIT_RETRY_CONTEXT_FACT.format(
                attempt=max(1, int(assignment.get("attempt", 1)) - 1), context=retry_context
            ))
    if not isinstance(jinx.get("state"), dict):
        jinx["state"] = {}
    jinx["state"].update({
        "task": task, "facts": facts, "scores": [], "debt": [],
        "open": [], "exit_ready": False, "deadlock": False
    })
    _discard_sizing(jinx)
    write_jinx(jinx)
    # NOTE: the durable lesson ledger in .agent/lessons.yaml is deliberately left
    # untouched. A new task wipes working memory, but what was learned is exactly
    # what should carry over; resetting it here would make the store decay at the
    # same rate as the state it is supposed to outlast.


# ------------------------------------------------------------------------------
# Adaptive round count: the ledger and the rules that read it.
#
# The ledger lives in the run state (``run_state["rounds"]``) because every round
# is a new process, and it is a handful of integers plus one bounded map, so the
# run state stays flat however long the task runs. Nothing in it is read from the
# model: it is built from what the runner itself saw (the tool calls, what they
# returned, which rounds ended in which verdict).
# ------------------------------------------------------------------------------

# Run-time noise that makes two identical outcomes look different: durations,
# addresses and timestamps. Stripped before a result is fingerprinted, so a
# test run that fails the same way twice is recognised as doing so. It is
# deliberately narrow: digits in general are NOT removed, because "3 failed" and
# "2 failed" are exactly the difference this has to keep.
_RESULT_NOISE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:ms|s|sec|secs|seconds)\b|0x[0-9a-fA-F]+"
    r"|\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d+)?Z?"
)


def _new_ledger() -> Dict[str, Any]:
    """An empty round ledger."""
    return {
        "declared": None, "shown": None, "dead": 0, "dead_streak": 0,
        "last_fail": 0, "round_calls": 0, "round_novel": 0, "calls": {},
        "no_state_streak": 0, "same_state_streak": 0,
        "recoveries": 0, "deadlock_signature": "", "deadlock_reference": "",
        "hard_cap": HARD_CAP, "terminal_cap": FINAL_HARD_CAP,
        "terminal_min_rounds": None,
        "file_write_count": 0, "confirmed_file_write_count": 0,
        "shell_write_generation": 0,
        "write_retry_after": {}, "round_checks": 0, "round_file_writes": 0,
        "last_round_calls": 0, "last_round_checks": 0,
        "last_round_novel": 0, "last_round_file_writes": 0,
        "last_round_confirming": False,
        "confirmation_pending_round": 0, "confirmed_fail_round": 0,
        "recovery_mode": False,
    }


def _ledger_of(run_state: Dict[str, Any]) -> Dict[str, Any]:
    """The run state's round ledger, validated, attached to the run state and returned.

    A ledger read back from disk is as untrusted as the run state around it: a
    truncated, hand-edited or older file has to yield an empty ledger, not a crash
    in the middle of a round, and the call memory is clipped to its bound.
    """
    ledger = _new_ledger()
    raw = run_state.get("rounds")
    if isinstance(raw, dict):
        for key in (
            "dead", "dead_streak", "last_fail", "round_calls", "round_novel",
            "no_state_streak", "same_state_streak", "recoveries", "round_checks",
            "round_file_writes", "confirmed_fail_round", "file_write_count",
            "confirmed_file_write_count", "shell_write_generation",
        ):
            value = raw.get(key)
            ledger[key] = value if is_count(value) and value >= 0 else 0
        # A corrupt/future confirmation marker must never waive a later failure.
        ledger["confirmed_fail_round"] = min(
            ledger["confirmed_fail_round"], ledger["last_fail"],
        )
        ledger["confirmed_file_write_count"] = min(
            ledger["confirmed_file_write_count"], ledger["file_write_count"],
        )
        for key in ("declared", "shown"):
            value = raw.get(key)
            ledger[key] = value if is_count(value) and value >= 0 else None
        calls = raw.get("calls")
        if isinstance(calls, dict):
            for key, entry in list(calls.items())[-CALL_LEDGER_CAP:]:
                if isinstance(entry, str):
                    # New run-state files store each triple in one scalar to avoid
                    # three YAML list items per fingerprint. Read the former list
                    # representation as well for sessions created by older builds.
                    parts = entry.split("|")
                    if len(parts) == 3 and parts[0] and parts[1].isdigit() and parts[2].isdigit():
                        entry = [parts[0], int(parts[1]), int(parts[2])]
                if (
                    isinstance(key, str) and isinstance(entry, list) and len(entry) == 3
                    and isinstance(entry[0], str) and is_count(entry[1]) and entry[1] >= 0
                    and is_count(entry[2]) and entry[2] >= 0
                ):
                    ledger["calls"][key] = [entry[0], entry[1], entry[2]]
    hard_cap = raw.get("hard_cap") if isinstance(raw, dict) else None
    ledger["hard_cap"] = max(HARD_CAP, hard_cap) if is_count(hard_cap) else HARD_CAP
    min_rounds = run_state.get("min_rounds", DEFAULT_MIN_ROUNDS)
    terminal_min = raw.get("terminal_min_rounds") if isinstance(raw, dict) else None
    if not is_count(terminal_min):
        # Legacy run states did not retain the sizing value separately. Use the
        # best available value once, then persist it; never derive a saved cap
        # from the mutable exit floor on subsequent resumes.
        terminal_min = min_rounds if is_count(min_rounds) else DEFAULT_MIN_ROUNDS
    terminal_min = max(2, min(HARD_CAP - 1, terminal_min))
    ledger["terminal_min_rounds"] = terminal_min
    terminal_default = _terminal_cap_for(terminal_min)
    terminal_cap = raw.get("terminal_cap") if isinstance(raw, dict) else None
    # terminal_cap is immutable after the run starts. In particular, do not
    # enlarge it because min_rounds now includes a later failure/confirmation
    # floor written by write_llm_request.
    maximum_terminal_cap = _terminal_cap_for(HARD_CAP - 1)
    ledger["terminal_cap"] = (
        terminal_cap
        if (
            is_count(terminal_cap)
            and FINAL_HARD_CAP <= terminal_cap <= maximum_terminal_cap
        )
        else terminal_default
    )
    for key in ("last_round_calls", "last_round_checks", "last_round_novel", "last_round_file_writes"):
        value = raw.get(key) if isinstance(raw, dict) else None
        ledger[key] = value if is_count(value) and value >= 0 else 0
    last_confirming = raw.get("last_round_confirming") if isinstance(raw, dict) else False
    ledger["last_round_confirming"] = bool(last_confirming)
    pending_round = raw.get("confirmation_pending_round") if isinstance(raw, dict) else None
    ledger["confirmation_pending_round"] = pending_round if is_count(pending_round) and pending_round > 0 else 0
    retry_after = raw.get("write_retry_after") if isinstance(raw, dict) else None
    if isinstance(retry_after, dict):
        for key, value in list(retry_after.items())[-CALL_LEDGER_CAP:]:
            if isinstance(key, str) and isinstance(value, (int, float)) and value > 0:
                ledger["write_retry_after"][key] = float(value)
    recovery_mode = raw.get("recovery_mode") if isinstance(raw, dict) else False
    ledger["recovery_mode"] = bool(recovery_mode)
    for key in ("deadlock_signature", "deadlock_reference"):
        value = raw.get(key) if isinstance(raw, dict) else ""
        ledger[key] = value if isinstance(value, str) else ""
    run_state["rounds"] = ledger
    return ledger


def _terminal_cap_for(min_rounds: int) -> int:
    """Return the immutable terminal cap, leaving room for dead-round and pass confirmation floors."""
    configured_floor = max(2, int(min_rounds)) + DEAD_ROUND_CAP + CONFIRM_ROUNDS + 1
    return max(FINAL_HARD_CAP, configured_floor)


def _digest(text: str) -> str:
    """A short, stable fingerprint. Not a security boundary, only an identity."""
    return hashlib.blake2b(text.encode("utf-8", "replace"), digest_size=6).hexdigest()


def _call_fingerprint(name: Any, params: Any) -> str:
    """Identifies a tool call by its name and its full, canonicalised input."""
    try:
        body = yaml.safe_dump(params, sort_keys=True, default_flow_style=False, allow_unicode=True)
    except (TypeError, ValueError):
        body = repr(params)
    return _digest("%s\n%s" % (name, body))


def _result_text(content: Any) -> str:
    """A tool result as text with run-time noise removed, ready to be fingerprinted."""
    if content is None:
        text = ""
    elif isinstance(content, str):
        text = content
    else:
        try:
            text = Yaml.dump_to_string(content)
        except JinxError:
            text = repr(content)
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return _RESULT_NOISE.sub("#", text)


def _call_label(call: Dict[str, Any]) -> str:
    """A short, readable name for a call, for the notice that reports a repeat."""
    params = call.get("params")
    detail = ""
    if isinstance(params, dict):
        detail = str(params.get("script") or params.get("path") or "")
    detail = " ".join(detail.split())
    if len(detail) > 60:
        detail = detail[:57] + "..."
    name = str(call.get("name") or "tool")
    return "%s `%s`" % (name, detail) if detail else name


def _tool_result_was_executed(result: Dict[str, Any]) -> bool:
    """Read explicit host execution metadata without inspecting result text.

    Newer editor bridges may report ``executed: false`` or ``blocked: true``
    when a tool request was synthetically refused. Older bridges omit these
    fields; those results remain treated as executed for backward compatibility.
    A command's stdout is never parsed for refusal-looking prefixes.
    """
    if result.get("executed") is False or result.get("blocked") is True or result.get("synthetic") is True:
        return False
    status = result.get("status")
    if isinstance(status, str) and status.strip().casefold() in {
        "blocked", "refused", "denied", "not_executed", "not-executed",
    }:
        return False
    return True


def _tool_calls_in(history: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Every well-formed ``tool_use`` block in the history window, keyed by its id.

    The results of a tool batch arrive in a later process, so the call that
    produced a result is found again here, in the history the run state carries.
    """
    found: Dict[str, Dict[str, Any]] = {}
    for msg in history or []:
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                tool_use_id, name, params, err = _validate_tool_use_block(block)
                if err is None and tool_use_id is not None:
                    found[tool_use_id] = {"id": tool_use_id, "name": name, "params": params}
    return found


def _record_tool_results(
    ledger: Dict[str, Any], calls_by_id: Dict[str, Dict[str, Any]],
    results: List[Dict[str, Any]],
) -> List[Tuple[str, int]]:
    """Notes what a tool batch returned and reports the calls that are only repeating.

    A result is *new* when its call was never seen, or was seen but returned
    something different. It is a *repeat* when the same call returned the same
    outcome again, and it is reported at the configured warning thresholds. A
    result that cannot be matched to its originating call is unknown and does not
    count as progress.

    Returns ``(label, times)`` for each call that has reached the threshold.
    """
    repeats: List[Tuple[str, int]] = []
    seen = ledger["calls"]
    for result in results or []:
        if not isinstance(result, dict) or not _tool_result_was_executed(result):
            # A synthetic refusal remains in the model-visible history, but it
            # is not evidence that a command ran. Keep this check here as well
            # as at the transport boundary so future callers cannot accidentally
            # count a blocked result by passing an unfiltered call map.
            continue
        tool_use_id = result.get("tool_use_id")
        call = calls_by_id.get(tool_use_id) if isinstance(tool_use_id, str) else None
        if call is None:
            # Stale/unmatched results remain in history for the model but are
            # not attributed to an executed command.
            continue
        ledger["round_calls"] += 1
        if call.get("name") == "bash_exec":
            # Replaying an already verified file snapshot is inspection, not a
            # fresh execution check for a pass that follows a failed score.
            from . import filecache
            script = str((call.get("params") or {}).get("script") or "")
            if not filecache.looks_like_cache_read_command(script):
                ledger["round_checks"] = ledger.get("round_checks", 0) + 1
        elif call.get("name") == "file_write":
            # A check in the same round as a write cannot prove the final file
            # version: tool batches may be reordered or executed concurrently
            # by the host. Require a later, write-free round for confirmation.
            ledger["round_file_writes"] = ledger.get("round_file_writes", 0) + 1
            ledger["file_write_count"] = ledger.get("file_write_count", 0) + 1
        key = _call_fingerprint(call.get("name"), call.get("params"))
        outcome = _digest(_result_text(result.get("content")))
        previous = seen.pop(key, None)
        total, same = 1, 1
        if previous is not None:
            total = previous[2] + 1
            if previous[0] == outcome:
                same = previous[1] + 1
        seen[key] = [outcome, same, total]
        if same == 1:
            ledger["round_novel"] += 1
        elif same in (REPEAT_NOTICE_AFTER, prompts.REPEAT_CALL_HARD):
            # Emit stable one-shot notices; a changing counter on every retry
            # was itself creating needless prompt noise.
            repeats.append((_call_label(call), same))
    while len(seen) > CALL_LEDGER_CAP:
        seen.pop(next(iter(seen)))
    return repeats


def _record_shell_write_generation(ledger: Dict[str, Any], generation: Any) -> int:
    """Fold observed shell mutations into the confirmation write watermark once.

    The generation is stored in the session's round.yaml and this watermark is
    stored in run_state. If the host crashes between the two writes, replay sees
    the same generation and does not double-count it; if it crashes before the
    ledger is durable, the larger generation remains available for the retry.
    """
    if not is_count(generation) or generation < 0:
        return 0
    previous = ledger.get("shell_write_generation", 0)
    if not is_count(previous) or previous < 0:
        previous = 0
    delta = max(0, generation - previous)
    if delta:
        ledger["round_file_writes"] = ledger.get("round_file_writes", 0) + delta
        ledger["file_write_count"] = ledger.get("file_write_count", 0) + delta
    ledger["shell_write_generation"] = max(previous, generation)
    return delta


def _blocked_repeat_tool_call(ledger: Dict[str, Any], call: Dict[str, Any]) -> Optional[str]:
    """Pause an inert identical file_write briefly, then allow a guarded retry.

    This is not a permanent deny-list. A host denial, expired lease or external
    precondition can change while the parameters remain identical. Every allowed
    retry still passes the normal session, permission and self-patch guards.
    """
    if call.get("name") != "file_write":
        return None
    key = _call_fingerprint(call.get("name"), call.get("params"))
    entry = (ledger.get("calls") or {}).get(key)
    if not (
        isinstance(entry, list) and len(entry) == 3
        and isinstance(entry[0], str) and is_count(entry[1])
        and entry[1] >= prompts.REPEAT_CALL_HARD
    ):
        return None

    now = time.time()
    retry_after = ledger.setdefault("write_retry_after", {})
    allowed_at = retry_after.get(key)
    if isinstance(allowed_at, (int, float)) and now >= float(allowed_at):
        # Reset only the consecutive-identical count. Keep the last digest and
        # lifetime total so later attempts remain observable in diagnostics.
        entry[1] = 0
        retry_after.pop(key, None)
        return None
    if not isinstance(allowed_at, (int, float)):
        allowed_at = now + REPEAT_WRITE_COOLDOWN_S
        retry_after[key] = allowed_at
        while len(retry_after) > CALL_LEDGER_CAP:
            retry_after.pop(next(iter(retry_after)))

    return prompts.REPEAT_WRITE_BLOCKED % (
        _call_label(call), entry[1], REPEAT_WRITE_COOLDOWN_S,
    )


def _finish_round(ledger: Dict[str, Any], prior_scores: List[Any], rnd: int) -> bool:
    """Close this round's tool tally and preserve any outstanding pass confirmation.

    A failed score makes the next round a fixing round: it is dead if no new tool
    result was produced. Once a pass follows a failure, a *later* round must run
    at least one real command/check. That confirmation remains pending across
    further no-command rounds; reducing debt or rewriting state cannot discharge it.
    """
    fixing = bool(prior_scores) and not _get_val(prior_scores[-1], "all_pass", False)
    pending_round = int(ledger.get("confirmation_pending_round", 0) or 0)

    # Reconstruct the pending marker for a run state created before this field was
    # introduced. Use the runner's prior round if the model omitted a valid round.
    if (
        not pending_round and len(prior_scores) >= 2
        and _get_val(prior_scores[-1], "all_pass", False)
        and not _get_val(prior_scores[-2], "all_pass", False)
    ):
        score_round = _get_val(prior_scores[-1], "round", None)
        pending_round = score_round if is_count(score_round) and score_round > 0 else max(1, rnd - 1)
        ledger["confirmation_pending_round"] = pending_round

    confirming = bool(pending_round and rnd > pending_round)
    if fixing:
        dead = ledger["round_novel"] == 0
    elif confirming:
        # Reads/writes are not a test. Require a shell command/check, and also a
        # valid state/score update below, before the pending pass can be confirmed.
        dead = ledger.get("round_checks", 0) == 0
    else:
        dead = False

    ledger["last_round_calls"] = ledger["round_calls"]
    ledger["last_round_checks"] = ledger.get("round_checks", 0)
    ledger["last_round_novel"] = ledger["round_novel"]
    ledger["last_round_file_writes"] = ledger.get("round_file_writes", 0)
    ledger["last_round_confirming"] = confirming
    if dead:
        ledger["dead"] += 1
        ledger["dead_streak"] += 1
    else:
        ledger["dead_streak"] = 0
    ledger["round_calls"] = 0
    ledger["round_checks"] = 0
    ledger["round_novel"] = 0
    ledger["round_file_writes"] = 0
    return dead


def _note_round_result(ledger: Dict[str, Any], scores: List[Any], rnd: int) -> None:
    """Track failures and the first pass that follows each failure."""
    if not scores:
        return
    if not _get_val(scores[-1], "all_pass", False):
        ledger["last_fail"] = rnd
        ledger["confirmation_pending_round"] = 0
        return

    last_fail = int(ledger.get("last_fail", 0) or 0)
    confirmed_fail = int(ledger.get("confirmed_fail_round", 0) or 0)
    file_write_count = int(ledger.get("file_write_count", 0) or 0)
    confirmed_write_count = int(ledger.get("confirmed_file_write_count", 0) or 0)
    has_fresh_check = (
        int(ledger.get("last_round_checks", 0) or 0) > 0
        and int(ledger.get("last_round_file_writes", 0) or 0) == 0
    )
    if ledger.get("last_round_confirming") and has_fresh_check:
        # Remember both the failed score and the file-write generation that was
        # checked. A later write invalidates this confirmation, but the same
        # unchanged failure must not trigger it again on every passing round.
        if last_fail:
            ledger["confirmed_fail_round"] = max(confirmed_fail, last_fail)
        ledger["confirmed_file_write_count"] = file_write_count
        ledger["confirmation_pending_round"] = 0
        return

    needs_confirmation = bool(last_fail) and (
        confirmed_fail < last_fail or confirmed_write_count < file_write_count
    )
    if needs_confirmation and rnd > last_fail:
        if not ledger.get("confirmation_pending_round"):
            ledger["confirmation_pending_round"] = rnd


def _declared_base(
    jinx: Dict[str, Any], min_override: Optional[int], ledger: Dict[str, Any], rnd: int
) -> int:
    """The round count in force before any runner-added rounds. It only ever goes up.

    ``--min`` pins it exactly. Otherwise the model's ``protocol.loop.min`` (marked
    ``agent_set`` by ``merge_state``) sizes the loop: the first value it sends
    through round ``SIZING_ROUNDS`` is taken as it is, because sizing a small task
    below the default is the point of sizing; a first value sent later can only
    raise the count, and every later value is ratcheted with ``max``. Without a
    value from the model the count is the configured one, else the default.

    The value is clamped to ``[2, HARD_CAP - 1]``: nothing can exit before round 2,
    and a count the loop can never reach would just burn rounds to the hard cap.
    """
    if min_override is not None:
        # The override can be restored from an old or edited run-state file; apply
        # the same bounds as at initial CLI resolution rather than trusting it here.
        return _clamp_min_rounds(min_override)
    loop = _loop_of(jinx)
    if loop.get(AGENT_SET_KEY):
        configured, sent = loop.get(CONFIG_MIN_KEY), loop.get("min")
    else:
        configured, sent = loop.get("min"), None
    configured = _clamp_min_rounds(configured)
    declared = ledger.get("declared")
    declared = _clamp_min_rounds(declared) if is_count(declared) else None
    if is_count(sent):
        sent = max(2, min(sent, HARD_CAP - 1))
        if declared is None:
            declared = sent if rnd <= SIZING_ROUNDS else max(configured, sent)
        else:
            declared = max(declared, sent)
    ledger["declared"] = declared
    return declared if declared is not None else configured


def _store_declared(jinx: Dict[str, Any], min_override: Optional[int], base: int) -> None:
    """Writes the ratcheted count back, so the manifest shows what is in force.

    Without it a later, lower value from the model would sit in the manifest while
    the runner ignored it, and anything that reads ``JINX.yaml`` would see a count
    the loop is not using. A pinned run leaves the manifest alone.
    """
    if min_override is not None:
        return
    loop = _loop_of(jinx)
    if loop.get(AGENT_SET_KEY) and loop.get("min") != base:
        loop["min"] = base


def _round_floors(base: int, ledger: Dict[str, Any]) -> Tuple[int, int]:
    """``(floor, exit_floor)``: the round before which a deadlock, resp. an exit, is not considered.

    ``floor`` is the sized count plus one round per dead round, at most
    ``DEAD_ROUND_CAP`` of them. ``exit_floor`` also requires ``CONFIRM_ROUNDS`` more
    rounds after the last failed one. It applies to an exit only: a deadlock is, by
    definition, a run that is still failing, so a floor that moved with every failure
    would put it forever out of reach.

    Confirmation is never clamped to the original checkpoint: when a failure
    happens near a checkpoint, its fresh verification may legitimately fall in
    the next checkpoint. The immutable terminal cap decides whether enough room
    remained; a pass before this floor is never accepted as confirmed.
    """
    floor = max(base, base + min(ledger["dead"], DEAD_ROUND_CAP))
    exit_floor = floor
    if ledger["last_fail"]:
        exit_floor = max(floor, ledger["last_fail"] + 1 + CONFIRM_ROUNDS)
    return floor, exit_floor


def _progress_state_signature(jinx: Dict[str, Any]) -> Tuple[int, int, int, bool]:
    """Return objective counts; wording and changing requirement labels are excluded."""
    state = jinx.get("state") if isinstance(jinx, dict) else None
    state = state if isinstance(state, dict) else {}
    scores = state.get("scores") if isinstance(state.get("scores"), list) else []
    has_scores, effective_all_pass = _latest_scores(scores)
    latest = scores[-1] if scores else {}
    requirements = _get_val(latest, "requirements", {}) or {}
    if not isinstance(requirements, dict):
        requirements = {}
    failed = sum(1 for value in requirements.values() if not bool(value))
    open_items = state.get("open") if isinstance(state.get("open"), list) else []
    debt_items = state.get("debt") if isinstance(state.get("debt"), list) else []
    open_count = sum(1 for item in open_items if str(item).strip())
    debt_count = sum(1 for item in debt_items if str(item).strip())
    return failed, open_count, debt_count, bool(has_scores and effective_all_pass)


def _objective_progressed(
    before: Tuple[int, int, int, bool], after: Tuple[int, int, int, bool]
) -> bool:
    """Only a non-regressing reduction in unresolved work counts as progress."""
    before_failed, before_open, before_debt, before_verified = before
    after_failed, after_open, after_debt, after_verified = after
    did_not_regress = (
        after_failed <= before_failed
        and after_open <= before_open
        and after_debt <= before_debt
    )
    reduced = (
        after_failed < before_failed
        or after_open < before_open
        or after_debt < before_debt
        or (after_verified and not before_verified)
    )
    return did_not_regress and reduced


def _state_has_work_due(jinx: Dict[str, Any], scores: List[Any]) -> bool:
    """Whether unresolved work exists, so idle clean rounds are not called stalled."""
    state = jinx.get("state") if isinstance(jinx, dict) else None
    state = state if isinstance(state, dict) else {}
    open_items = state.get("open") if isinstance(state.get("open"), list) else []
    debt_items = state.get("debt") if isinstance(state.get("debt"), list) else []
    if any(str(item).strip() for item in open_items):
        return True
    if any(str(item).strip() for item in debt_items):
        return True
    has_scores, latest_all_pass = _latest_scores(scores)
    return has_scores and not latest_all_pass


def _advance_round_checkpoint(ledger: Dict[str, Any], rnd: int) -> Tuple[bool, Optional[str]]:
    """Advance a rolling checkpoint without moving the immutable terminal cap."""
    terminal = max(HARD_CAP, int(ledger.get("terminal_cap", FINAL_HARD_CAP)))
    checkpoint = max(HARD_CAP, int(ledger.get("hard_cap", HARD_CAP)))
    if rnd >= terminal:
        return True, prompts.HARD_CAP_REACHED % {"rnd": rnd}
    if rnd >= checkpoint and checkpoint < terminal:
        next_checkpoint = min(terminal, checkpoint + max(10, checkpoint // 4))
        ledger["hard_cap"] = next_checkpoint
        return False, prompts.HARD_CAP_EXTENDED % {"rnd": rnd, "cap": next_checkpoint}
    return False, None


def _close_round(
    jinx: Dict[str, Any], update: Optional[Dict[str, Any]], ledger: Dict[str, Any],
    min_override: Optional[int], rnd: int, diagnostics: List[str],
) -> Dict[str, Any]:
    """Merge state and measure progress from obligations/evidence, not fresh wording."""
    before_signature = _progress_state_signature(jinx)
    dead = _finish_round(ledger, _scores_of(jinx), rnd)
    outcome: Dict[str, Any] = {}
    if update:
        jinx = merge_state(jinx, update, diagnostics=diagnostics, outcome=outcome)
    base = _declared_base(jinx, min_override, ledger, rnd)
    if update:
        _store_declared(jinx, min_override, base)
        write_jinx(jinx)
    scores = _scores_of(jinx)
    applied = bool(outcome.get("applied"))
    if applied:
        _note_round_result(ledger, scores, rnd)
    ledger["no_state_streak"] = 0 if applied else ledger.get("no_state_streak", 0) + 1

    after_signature = _progress_state_signature(jinx)
    state_improved = _objective_progressed(before_signature, after_signature)
    confirming_without_command = (
        bool(ledger.get("last_round_confirming"))
        and int(ledger.get("last_round_checks", 0) or 0) == 0
    )
    if state_improved and dead and not confirming_without_command:
        # State improvements can make a fixing round productive, but they cannot
        # replace the fresh command required to confirm a pass after a failure.
        ledger["dead"] = max(0, ledger.get("dead", 0) - 1)
        ledger["dead_streak"] = 0
        dead = False

    if state_improved:
        ledger["same_state_streak"] = 0
        ledger["recoveries"] = 0
        ledger["recovery_mode"] = False
    elif _state_has_work_due(jinx, scores):
        ledger["same_state_streak"] = ledger.get("same_state_streak", 0) + 1
    else:
        ledger["same_state_streak"] = 0

    floor, exit_floor = _round_floors(base, ledger)
    return {
        "jinx": jinx, "outcome": outcome, "applied": applied, "scores": scores,
        "dead": dead, "base": base, "floor": floor, "exit_floor": exit_floor,
        "hard_cap": ledger.get("hard_cap", HARD_CAP),
    }

NOOP_MARKERS: Tuple[str, ...] = (
    "no-op", "noop", "_noop", "echo ok", "echo_ok", "no new evidence", "no new command",
    "nothing new left to run",
)
# A marker counts as a whole word. "no change to config, but added a test" is real work, and a plain
# substring search called it a no-op, held the exit back and pushed the run towards the hard cap.
_NOOP_RE = re.compile(r"(?<![\w-])(?:%s)(?![\w-])" % "|".join(re.escape(m) for m in NOOP_MARKERS))


def _noop_marker(score: Any) -> str:
    """The marker that makes a score read as a no-op claim, or "" for an ordinary one."""
    if not isinstance(score, dict):
        return ""
    text = " ".join(str(score.get(k) or "") for k in ("approach", "plan", "prediction_check", "hypothesis", "cause")).lower()
    found = _NOOP_RE.search(text)
    return found.group(0) if found else ""


def _is_noop_score(score: Any) -> bool:
    """True for scores that claim completion without new verifiable work."""
    return bool(_noop_marker(score))
def _round_verdict(
    jinx: Dict[str, Any], scores: List[Any], ledger: Dict[str, Any], dead: bool,
    floor: int, exit_floor: int, rnd: int, diagnostics: List[str],
    run_state: Optional[Dict[str, Any]] = None,
) -> str:
    """Return exit, recovery-needed (deadlock), or an ordinary continuing round."""
    flags = jinx.setdefault("state", {})
    counted_dead = dead and ledger["dead"] <= DEAD_ROUND_CAP
    confirmation_pending = bool(ledger.get("confirmation_pending_round"))
    latest_noop = bool(scores) and _is_noop_score(scores[-1])
    skill_gate_passed = _task_skill_gate_passed(scores, run_state)
    if flags.get("exit_ready") and not skill_gate_passed:
        diagnostics.append(prompts.TASK_SKILL_RUNTIME_GATE)
    if flags.get("exit_ready") and confirmation_pending:
        diagnostics.append(prompts.CONFIRMATION_COMMAND_REQUIRED % {
            "failed_round": ledger.get("last_fail", "?"),
            "pass_round": ledger.get("confirmation_pending_round", "?"),
        })
    if flags.get("exit_ready") and latest_noop and check_exit(
        scores, exit_floor, rnd,
        last_round_had_command=bool(ledger.get("last_round_checks", 0)),
        confirmation_pending=confirmation_pending, skill_gate_passed=skill_gate_passed,
    ):
        diagnostics.append(prompts.EXIT_NOOP_HOLD % {"marker": _noop_marker(scores[-1]) or "no-op"})

    if (
        flags.get("exit_ready") and not counted_dead and not latest_noop
        and not _goal_unresolved(jinx, scores, exit_floor, rnd, ledger, run_state)
    ):
        return "exit"

    claim = bool(flags.get("deadlock"))
    strategy_signature = _deadlock_signature(scores) if rnd >= floor else ""
    previous_signature = ledger.get("deadlock_signature", "")
    new_strategy_deadlock = bool(strategy_signature) and strategy_signature != previous_signature
    if new_strategy_deadlock:
        ledger["deadlock_signature"] = strategy_signature

    claim_reference = _approach_text(scores[-1]) if scores else ""
    previous_reference = ledger.get("deadlock_reference", "")
    claim_is_new = bool(
        claim and rnd >= floor and claim_reference
        and (
            not previous_reference
            or _text_strategy_similarity(
                {"approach": previous_reference}, {"approach": claim_reference}
            ) < APPROACH_TEXT_SIMILARITY_THRESHOLD
        )
    )
    if claim_is_new:
        ledger["deadlock_reference"] = claim_reference

    if new_strategy_deadlock or claim_is_new:
        flags["deadlock"] = False
        write_jinx(jinx)
        return "deadlock"

    if claim:
        flags["deadlock"] = False
        write_jinx(jinx)
        diagnostics.append(prompts.DEADLOCK_REFUSED % {"rnd": rnd, "floor": floor})
    return ""


def _adaptive_info(
    jinx: Dict[str, Any], base: int, ledger: Dict[str, Any], floor: int,
    exit_floor: int, dead: bool, next_round: int, min_override: Optional[int],
) -> Dict[str, Any]:
    """The runner-observed facts the next prompt reports (see ``prompts.note_adaptive``)."""
    configured = _loop_of(jinx).get("min") if not _loop_of(jinx).get(AGENT_SET_KEY) else None
    return {
        "shown": ledger.get("shown"),
        "base": base,
        "dead": min(ledger["dead"], DEAD_ROUND_CAP),
        "dead_streak": ledger["dead_streak"],
        "last_dead": dead,
        # The round that just ended failed: the count moving with it is not news, the
        # fix is. Without this a run that keeps failing is told "raised" every round.
        "failing": ledger["last_fail"] == next_round - 1,
        "failed_round": ledger["last_fail"] if exit_floor > floor else 0,
        "unsized": (
            min_override is None and ledger.get("declared") is None
            and not is_count(configured) and next_round <= SIZING_ROUNDS
        ),
    }


def _inject_knowledge(run_state: Dict[str, Any], task: str = "") -> str:
    """Renders bounded, task-relevant SHARED KNOWLEDGE and records what was shown.

    Reads only: writes go through the ``--knowledge`` runtime command, so a
    malformed round block can never corrupt the project's knowledge.
    """
    try:
        rendered = knowledge.render_for_run(task)
    except Exception as e:  # never let the store break a round
        logger.error(prompts.LOG_MESSAGES['runner.knowledge_injection_s'], e, exc_info=True)
        return ""
    run_state["applied_knowledge"] = list(rendered.get("applied") or [])
    run_state["knowledge_omitted"] = int(rendered.get("omitted") or 0)
    return str(rendered.get("text") or "")


def _inject_lessons(run_state: Dict[str, Any]) -> Tuple[str, List[str]]:
    """Renders bounded LEARNED RULES plus SHARED KNOWLEDGE for the next prompt.

    Knowledge injection is independent of the self-patch switch: it reads the
    project's own store and edits no framework source. The lesson ledger keeps
    its scoped core+project+session rule; the knowledge store is already
    project-level, so every session sees the same records.
    """
    task = ""
    try:
        jinx = read_jinx()
        task = str((jinx.get("state") or {}).get("task") or "")
    except Exception:
        task = str(run_state.get("task") or "")

    knowledge_text = _inject_knowledge(run_state, task)
    if not selfpatch.SELF_PATCH_ENABLED:
        return knowledge_text, []
    try:
        rendered = memory.render_for_run(run_state, task=task)
    except Exception as e:  # never let the learning store break a round
        logger.error(prompts.LOG_MESSAGES['runner.lesson_injection_s'], e, exc_info=True)
        return knowledge_text, []
    run_state["applied_lessons"] = rendered.get("applied", [])
    run_state["memory_omitted"] = rendered.get("omitted", 0)
    lessons_text = str(rendered.get("text") or "")
    text = "\n\n".join(part for part in (lessons_text, knowledge_text) if part)
    return text, list(rendered.get("applied") or [])


def _close_lesson_bookkeeping(
    run_state: Dict[str, Any], passed: Optional[bool]
) -> None:
    """Credits or blames the lessons that were injected into the finished round."""
    applied = run_state.get("applied_lessons") or []
    if not applied:
        return
    try:
        memory.record_outcome_for_run(applied, bool(passed))
    except Exception as e:
        logger.error(prompts.LOG_MESSAGES['runner.lesson_bookkeeping_s'], e, exc_info=True)
    finally:
        run_state.pop("applied_lessons", None)


def _rollback_and_report(reason: str) -> str:
    """Rolls the self-patch back and builds the model's refusal message.

    The rollback is reported separately from the reason because the two can
    disagree: a partially failed restore leaves files on disk that the model
    believes were undone, and saying so is the only way it can find out.
    """
    try:
        restored = selfpatch.restore_baseline()
    except Exception as e:
        logger.error(prompts.LOG_MESSAGES['runner.self_patch_rollback_s'], e, exc_info=True)
        return prompts.SELF_PATCH_ROLLBACK_FAILED % (reason, type(e).__name__, e)
    logger.warning(prompts.LOG_MESSAGES['runner.self_patch_protection_gate'], len(restored))
    return prompts.SELF_PATCH_REFUSED % (reason, ", ".join(restored) or "none")


def _enforce_self_patch_gate(run_state: Dict[str, Any]) -> Optional[str]:
    """Verifies or reverts self-edits. Returns feedback for the model, or None.

    Returning the message rather than pushing it into ``history`` and a carried
    ``self_patch_feedback`` field keeps a single delivery path: the caller
    appends it once, after the tool results, so the model reads it in the order
    the protocol requires and cannot receive it twice.
    """
    if not selfpatch.SELF_PATCH_ENABLED:
        return None
    if not selfpatch.BASELINE_DIR.exists():
        return None
    if not _gate_owner():
        # Another session is running and this one does not hold the framework source: the
        # baseline is not this session's to judge against.
        return None
    # One process at a time may verify and restore. The lock is released when this process
    # ends, even if it is killed, so it cannot be left behind.
    with selfpatch.gate_lock() as held:
        if not held:
            logger.warning(
                prompts.LOG_MESSAGES['runner.another_process_running_self']
            )
            return None
        return _verify_or_revert()


def _verify_or_revert() -> Optional[str]:
    """The body of the gate, called with the gate lock held (see ``_enforce_self_patch_gate``)."""
    try:
        changed = selfpatch.baseline_changed()
    except Exception as e:
        logger.error(prompts.LOG_MESSAGES['runner.self_patch_diff_s'], e, exc_info=True)
        return None
    if not changed:
        # Keep the baseline: it is the reference for the whole run, not a
        # one-shot checkpoint. Clearing it on an unchanged round would disarm
        # the gate before any tool call had a chance to break something.
        return None

    # Re-check protection against the baseline before verifying. `guard_tool_call`
    # only ever sees `file_write`, so a brake weakened through `bash_exec` must
    # never be adopted merely because it passes a later structural check.
    try:
        baseline = selfpatch._baseline_files()
        current = selfpatch.snapshot()
        for name in changed:
            # 1. Block any edit to PROTECTED_FILES
            if name in selfpatch.PROTECTED_FILES:
                return _rollback_and_report(
                    prompts.PROTECTED_FILE_REFUSAL % name
                )

            # 2. Check for symbol violations in other files.
            # We must treat the change as a whole-file rewrite to detect
            # deletions or shadowing of protected symbols. The prior text is the
            # BASELINE's: the file under the source tree is the edited one, and
            # comparing it with itself reports nothing whatever the edit did. A
            # file the baseline does not have is new (None).
            base_path = baseline.get(name)
            old_text = (
                base_path.read_text(encoding="utf-8", errors="replace")
                if base_path is not None else None
            )
            current_text = current.get(name, "")

            violations = selfpatch._violations_against(
                name, current_text, old_text, whole_file=True
            )
            if violations:
                detail = "; ".join(violations)
                return _rollback_and_report(
                    prompts.PROTECTED_SYMBOL_REFUSAL % (name, detail)
                )
    except Exception as e:
        # Fail closed. If the check itself cannot run, this round has no evidence
        # that the brake survived, and "no evidence of a violation" is not the
        # same as "no violation": continuing would let `capture_baseline` adopt
        # whatever is on disk as the new trusted reference.
        logger.error(prompts.LOG_MESSAGES['runner.self_patch_protection_check'], e, exc_info=True)
        return _rollback_and_report(
            prompts.PROTECTION_CHECK_FAILURE % (type(e).__name__, e)
        )

    # Functional tests belong to the editor CLI and the current task. The gate
    # performs only the fast checks (compile, then import) that keep a source
    # tree which cannot be loaded from becoming the next trusted baseline.
    result = selfpatch.verify()
    if result["ok"]:
        logger.info(prompts.LOG_MESSAGES['runner.self_patch_check_passed'], result["summary"], ", ".join(changed))
        # Adopt the structurally valid edit as the new reference so the same
        # diff is not re-checked on every later round.
        selfpatch.capture_baseline()
        return None

    # Route the rollback through the shared handler. `restore_baseline` reads
    # every baseline file, and a source file that is no longer valid UTF-8 raises
    # UnicodeDecodeError -- which is a ValueError, not an OSError, so it escapes
    # the (IPCError, OSError, JinxError) guard in `run_file_ipc` and kills the run
    # with no message to the model at all. The refusal branches already prove the
    # shared path is the correct one here.
    revert_notice = prompts.SELF_PATCH_REVERTED % (
        ", ".join(changed),
        result["summary"],
        _render_check_failures(result["checks"]),
    )
    return _rollback_and_report(revert_notice)


def _elide_tail(tail: str, max_lines: int = DEFAULT_RAW_TAIL_LINES) -> str:
    """Shortens a captured tail to its head and tail, marking what was dropped.

    The tail arrives already truncated to 25 lines from the end, so the head is
    where the traceback detail lives. Keeping the first and last few lines and
    eliding the middle bounds the notice while preserving both the traceback and
    the summary line that identifies the failures.
    """
    lines = [evidence.strip_noise(l) for l in tail.rstrip().splitlines()]
    lines = [l for l in lines if l.strip()]
    if len(lines) <= max_lines:
        return "\n".join(lines)
    head = max(1, max_lines // 2)
    tail_lines = max(1, max_lines - head)
    dropped = len(lines) - head - tail_lines
    middle = [prompts.HISTORY_ELISION_MARKER % dropped]
    return "\n".join(lines[:head] + middle + lines[-tail_lines:])


def _render_check_failures(checks: List[Dict[str, Any]]) -> str:
    """Renders failed checks grouped by cause instead of as raw tails.

    A tail is a symptom list capped at 25 lines and truncated from the start, so
    one broken helper arrives as dozens of near-identical lines with the common
    cause out of view. Grouping collapses that to the file, the cause and how
    many tests share it.

    A bounded, elided tail is still kept underneath: grouping infers a cause from
    message text, and keeping the original lets the model check that inference
    instead of trusting it. It is elided rather than pasted whole because the
    grouping already covers what the repetition was used for.
    """
    lines: List[str] = []
    for check in checks:
        if check.get("ok"):
            continue
        name = str(check.get("name") or "?")
        tail = str(check.get("tail") or "")
        digest = evidence.evidence_from_check(check)
        if digest:
            lines.append(digest)
        else:
            lines.append(
                prompts.CHECK_FAILURE_LINE % (name, tail or "(no output captured)")
            )
        if tail.strip():
            lines.append(prompts.RUNTIME_NOTICES["runner.raw_tail_header"].format(name=name))
            if digest:
                lines.append(_elide_tail(tail))
            else:
                lines.append(tail)
    if not lines:
        lines.append(prompts.CHECK_FAILURE_LINE % ("?", "verification failed with no output"))
    return "\n".join(lines)


def _finish_run(status: str = "exit", *, close_children: bool = True) -> None:
    """Terminal cleanup for a run that ended on its own terms.

    The self-patch baseline is dropped here because the run is over and the next
    task recaptures it. It is intentionally NOT dropped on the error exits: a run
    that died with a half-applied self-edit should leave the baseline behind so
    the bootstrap preflight can still roll that edit back on the next invocation.

    With sessions the baseline is only dropped by the last session standing (or the one
    holding the framework source): another session may still be relying on it. ``status``
    ("exit", "deadlock", "hard_cap") is what the other sessions are told.
    """
    _clear_jinx_gate()
    if selfpatch.SELF_PATCH_ENABLED and _gate_owner():
        with selfpatch.gate_lock() as held:
            if held:
                selfpatch.clear_baseline()
    if SESSION is not None:
        exported = sessions.end(SESSION, completed=True, status=status, close_children=close_children)
        if exported:
            print(exported, flush=True)     # where the code of this run was collected, for the editor to pass on
    _remove_ipc_files()


def _round_summary(scores: List[Any]) -> str:
    """One line for the subject of the round's .mbox: what the model says the round tried."""
    last = scores[-1] if scores else None
    text = _get_val(last, "approach", "") if last is not None else ""
    return " ".join(str(text or "").split())


def _round_evidence(scores: List[Any]) -> Dict[str, Any]:
    """What the model says about how the round went, for the round's .yaml: short, and only what it actually said.

    The verdict (all requirements passed or not, which ones did not) and the three fields that make the round's
    reasoning checkable: what it predicted, whether that held, and the cause of a failure. {} when it said nothing.
    """
    last = scores[-1] if scores else None
    if last is None:
        return {}
    out: Dict[str, Any] = {}
    requirements = _get_val(last, "requirements", None)
    if isinstance(requirements, dict) and requirements:
        out["passed"] = "%d/%d" % (sum(1 for v in requirements.values() if v), len(requirements))
        failed = [" ".join(str(k).split())[:80] for k, v in requirements.items() if not v]
        if failed:
            out["failed"] = failed[:EVIDENCE_FAILED]
    if _get_val(last, "all_pass", None) is not None:
        out["all_pass"] = bool(_get_val(last, "all_pass", False))
    for key in ("hypothesis", "prediction_check", "cause"):
        text = " ".join(str(_get_val(last, key, "") or "").split())
        if text:
            out[key] = text[:EVIDENCE_CHARS]
    return out


def _touch_run_state(run_state: Dict[str, Any]) -> Dict[str, Any]:
    """Marks a run state as recently updated so stale waits can recover."""
    run_state["updated_at"] = time.time()
    return run_state


def _is_run_state_stale(run_state: Dict[str, Any], timeout_seconds: int = BACKGROUND_WAIT_TIMEOUT) -> bool:
    """Returns True only when the session is truly idle and no active file activity is detected."""
    if not isinstance(run_state, dict):
        return False

    updated_at = run_state.get("updated_at")
    if isinstance(updated_at, (int, float)):
        if (time.time() - float(updated_at)) <= timeout_seconds:
            return False

    for candidate in (RUN_STATE_PATH, REQUEST_PATH):
        try:
            if candidate.exists() and (time.time() - candidate.stat().st_mtime) <= timeout_seconds:
                return False
        except OSError:
            continue

    return True


def _host_resume_command() -> str:
    """Return the exact CLI command the editor host must run to continue this IPC session."""
    if SESSION is not None:
        return f"python .agent/jinx.py --session {SESSION.sid}"
    return "python .agent/jinx.py"


def _extract_last_tool_calls(history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extracts the latest tool_use blocks that have no result yet.

    A call that already has a ``tool_result`` further down the history was answered
    without being dispatched (refused as a protected self-patch, or malformed), so
    re-issuing it would run exactly what the guard turned down.
    """
    answered = set()
    for msg in reversed(history):
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        calls: List[Dict[str, Any]] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_result":
                answered.add(block.get("tool_use_id"))
            elif block.get("type") == "tool_use":
                tool_use_id, name, params, err = _validate_tool_use_block(block)
                if (
                    err is None and tool_use_id is not None and name is not None
                    and tool_use_id not in answered
                ):
                    calls.append({"id": tool_use_id, "name": name, "params": params})
        if calls:
            return calls
    return []


def _revalidate_retry_skill_calls(
    calls: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Re-check the skill readiness boundary before a timed-out host batch is reissued."""
    from . import skill_registry

    allowed: List[Dict[str, Any]] = []
    refusals: List[Dict[str, Any]] = []
    owner = str(getattr(SESSION, "sid", "") or "single")
    root = SESSION.root if SESSION is not None else None
    for call in calls:
        name = call.get("name")
        params = call.get("params") if isinstance(call.get("params"), dict) else {}
        reason = None
        if name in ("file_read", "file_write"):
            guard = skill_registry.guard_file_read if name == "file_read" else skill_registry.guard_file_write
            reason = guard(str(params.get("path") or ""), owner, root=root)
        elif name == "bash_exec":
            reason = skill_registry.guard_shell_command(str(params.get("script") or ""), owner, root=root)
        if reason:
            refusals.append({
                "type": "tool_result", "tool_use_id": call.get("id"),
                "content": prompts.RUNTIME_NOTICES["runner.retry_refused"].format(reason=reason),
            })
        else:
            allowed.append(call)
    return allowed, refusals


# A past tool call can carry a whole file (``file_write``), and the window ships it
# again in every request until it scrolls out. Strings in the ``tool_use`` inputs of
# the REQUEST window are cut to this many characters; 0 disables the cut. The run
# state keeps full inputs, because a call that has to be re-issued needs them.
# Bound on the memoized tool results kept in the run state. Large enough to cover
# a deep tool loop, small enough that the cache never dominates the file.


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



_ROUND_PROMPT_RE = re.compile(r"(?:^|\n)ROUND (\d+)")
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
        return bool(_ROUND_PROMPT_RE.search(content)) or content.lstrip().startswith("ROUND ")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict):
                text = block.get("text") or block.get("content") or ""
            else:
                text = str(block) if block is not None else ""
            if isinstance(text, str) and (
                _ROUND_PROMPT_RE.search(text) or text.lstrip().startswith("ROUND ")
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
    newest_match = _ROUND_PROMPT_RE.search(
        newest_content if isinstance(newest_content, str) else ""
    )
    current_rnd = int(newest_match.group(1)) if newest_match else newest + 1
    out: List[Dict[str, Any]] = []
    for index, message in enumerate(messages):
        content = message.get("content") if isinstance(message, dict) else None
        if index != newest and isinstance(content, str):
            match = _ROUND_PROMPT_RE.search(content)
            if match:
                message = dict(
                    message,
                    content=prompts.ELIDED_ROUND_PROMPT
                    % (int(match.group(1)), current_rnd),
                )
        out.append(message)
    return out


def _elide_state_echo_text(text: str) -> str:
    """Replace a previously applied JINX state fence with one short marker.

    The previous fast path required ``exit_ready`` even though the state parser
    accepts a normal update containing ``facts``/``scores``/``debt``. That left
    the largest part of many assistant replies in history, where the following
    ROUND prompt repeated it as CURRENT STATE. Only an explicitly YAML-labelled
    fence with a state wrapper or strong state key is elided; ordinary
    examples and unrelated YAML remain intact.
    """
    if not text or not ("```" in text or "~~~" in text):
        return text

    _strong = {"scores", "facts", "debt", "exit_ready", "deadlock"}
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
    merged; the next round's ``CURRENT STATE`` says the same thing with newer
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
    assistant ``tool_use`` for stale-wait retry; only leading orphan results at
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
    needs enough to recognise the call. The marker says how much was left out; the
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
    dropped: List[Dict[str, Any]], kept: List[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    """Builds a one-message digest of history that fell outside the window.

    ``kept`` is the window the model actually receives, so ``dropped`` should be
    measured against that same window — otherwise the count describes what was
    written to disk rather than what the model was shown.

    Nothing is lost: the durable record lives in ``JINX.yaml`` via the score
    history, and this note tells the model how much earlier context was elided so
    it does not assume the window is the whole session.
    """
    if not dropped:
        return None
    rounds = [d for d in dropped if isinstance(d, dict)]
    tool_msgs = sum(1 for d in rounds if _has_unanswered_tool_use(d) or _has_orphan_tool_result(d))
    notice = prompts.HISTORY_ELISION_NOTICE % (len(rounds), tool_msgs)
    if SESSION is not None:
        # The saved state of a session lives in its own manifest, not in the shared path.
        notice = notice.replace(".agent/JINX.yaml", SESSION.rel(SESSION.manifest))
    return {"role": "user", "content": notice}

def _request_messages(
    history: List[Dict[str, Any]], *, suffix_messages: Optional[List[Dict[str, Any]]] = None,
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
            prompts.LOG_MESSAGES['runner.jinx_context_compacted_d'],
            compacted.input_chars, compacted.output_chars, runtime_context.budget_chars(),
            len(compacted.dropped), compacted.shortened_blocks,
        )

    notice = summarize_dropped_history(dropped, send_window)
    if notice:
        # The elision notice is part of the actual request too. Reserve space for
        # it and compact once more; previously it was inserted after compaction,
        # making the configured budget a guaranteed undercount whenever history
        # had been dropped.
        reserve = runtime_context._message_size(notice) + 64
        target = max(512, runtime_context.budget_chars() - reserve)
        refined = runtime_context.compact_request_messages(
            send_window, budget=target, protected_tail=len(fresh),
        )
        send_window = refined.messages
        dropped.extend(refined.dropped)
        notice = summarize_dropped_history(dropped, send_window) or notice
        if runtime_context._message_size(notice) + 32 > reserve:
            reserve = runtime_context._message_size(notice) + 64
            target = max(512, runtime_context.budget_chars() - reserve)
            refined = runtime_context.compact_request_messages(
                send_window, budget=target, protected_tail=len(fresh),
            )
            send_window = refined.messages
            dropped.extend(refined.dropped)
            notice = summarize_dropped_history(dropped, send_window) or notice
        send_window.insert(0, notice)
    return send_window


def _runtime_system_prompt() -> str:
    """All JINX-managed instruction routing passes through the runtime envelope."""
    return runtime_context.system_prompt(SYSTEM_PROMPT)


def _update_tool_result_cache(
    cache: Optional[Dict[str, str]], results: List[Dict[str, Any]]
) -> Dict[str, str]:
    """Records tool results keyed by ``tool_use_id``, bounded to recent entries.

    Memoization exists so a retried ``tool_calls`` request can be answered from
    the cache instead of re-running side effects. Storing only the id (as
    ``processed_tool_use_ids`` does) is not enough: the host is told a call was
    processed but is given no way to recover what it produced, so the safe
    response is to skip the call and lose the result.

    The cache is capped because it is persisted in the run state; without a bound
    it would simply relocate the unbounded-growth problem this work removed.
    Re-recording an id moves it to the newest slot so eviction keeps live calls.
    """
    merged: Dict[str, str] = dict(cache or {})
    for r in results or []:
        if not isinstance(r, dict):
            continue
        tid = r.get("tool_use_id")
        if not isinstance(tid, str) or not tid:
            continue
        content = r.get("content")
        if content is None:
            text = ""
        elif isinstance(content, str):
            text = content
        else:
            text = Yaml.dump_to_string(content).strip()
        merged.pop(tid, None)
        merged[tid] = text
    if len(merged) > TOOL_RESULT_CACHE_CAP:
        for old in list(merged)[: len(merged) - TOOL_RESULT_CACHE_CAP]:
            merged.pop(old, None)
    return merged


def _tool_result_cache_for_calls(
    cache: Dict[str, str], tool_calls: List[Dict[str, Any]]
) -> Dict[str, str]:
    """Keep only cached results whose IDs belong to the requested tool batch."""
    call_ids = {
        call.get("id") for call in tool_calls
        if isinstance(call, dict) and isinstance(call.get("id"), str)
    }
    return {tool_id: result for tool_id, result in cache.items() if tool_id in call_ids}


def _clean_tool_execution_cache(value: Any) -> Dict[str, bool]:
    """Validate the small execution-status cache loaded from untrusted run state."""
    if not isinstance(value, dict):
        return {}
    return {key: flag for key, flag in value.items() if isinstance(key, str) and isinstance(flag, bool)}


def _update_tool_execution_cache(
    cache: Optional[Dict[str, bool]], results: List[Dict[str, Any]]
) -> Dict[str, bool]:
    """Persist whether each cached tool result came from an executed call."""
    merged = _clean_tool_execution_cache(cache)
    for result in results or []:
        if not isinstance(result, dict):
            continue
        tool_id = result.get("tool_use_id")
        if not isinstance(tool_id, str) or not tool_id:
            continue
        merged.pop(tool_id, None)
        merged[tool_id] = _tool_result_was_executed(result)
    while len(merged) > TOOL_RESULT_CACHE_CAP:
        merged.pop(next(iter(merged)))
    return merged


def _tool_execution_cache_for_calls(
    cache: Dict[str, bool], tool_calls: List[Dict[str, Any]]
) -> Dict[str, bool]:
    """Keep execution metadata only for the tool calls in this request batch."""
    call_ids = {
        call.get("id") for call in tool_calls
        if isinstance(call, dict) and isinstance(call.get("id"), str)
    }
    return {tool_id: executed for tool_id, executed in cache.items() if tool_id in call_ids}


def _clean_processed_tool_ids(value: Any) -> List[str]:
    """Return unique tool-use IDs in arrival order; history filtering bounds storage."""
    if not isinstance(value, (list, tuple)):
        return []
    cleaned: List[str] = []
    seen = set()
    for item in value:
        if not isinstance(item, str) or not item or item in seen:
            continue
        seen.add(item)
        cleaned.append(item)
    # Do not apply the result-cache cap here. The ID list is the host's fallback
    # dedupe ledger for every tool_use still visible in persisted history. It is
    # already bounded by that history window; truncating it independently could
    # re-run an older side effect whose tool_use remains in the window.
    return cleaned


def _processed_ids_for_history(value: Any, history: List[Dict[str, Any]]) -> List[str]:
    """Keep processed IDs only while their tool-use request remains in this history."""
    visible = set(_tool_calls_in(history))
    return [tool_id for tool_id in _clean_processed_tool_ids(value) if tool_id in visible]


def _compact_run_state_for_storage(run_state: Dict[str, Any]) -> Dict[str, Any]:
    """Write a compact storage view without changing the live in-memory state.

    Tool IDs/results are useful only while the matching ``tool_use`` still exists
    in the bounded persisted history. Pruning all three caches against that same
    set prevents IDs from growing for the lifetime of a long run while preserving
    the retry path for every call that can still be re-issued. The call ledger's
    internal three-value rows are encoded as a single scalar; ``_ledger_of`` reads
    both this encoding and the legacy YAML list format.
    """
    stored = dict(run_state)
    history = stored.get("history")
    if isinstance(history, list):
        visible_ids = set(_tool_calls_in(history))
        stored["processed_tool_use_ids"] = [
            tool_id for tool_id in _clean_processed_tool_ids(
                stored.get("processed_tool_use_ids")
            ) if tool_id in visible_ids
        ]
        raw_results = stored.get("tool_result_cache")
        if isinstance(raw_results, dict):
            kept_results = [
                (key, value) for key, value in raw_results.items()
                if isinstance(key, str) and key in visible_ids and isinstance(value, str)
            ]
            stored["tool_result_cache"] = dict(
                kept_results[-TOOL_RESULT_CACHE_CAP:]
                if TOOL_RESULT_CACHE_CAP > 0 else []
            )
        raw_execution = _clean_tool_execution_cache(stored.get("tool_execution_cache"))
        kept_execution = [
            (key, value) for key, value in raw_execution.items() if key in visible_ids
        ]
        stored["tool_execution_cache"] = dict(
            kept_execution[-TOOL_RESULT_CACHE_CAP:]
            if TOOL_RESULT_CACHE_CAP > 0 else []
        )

    rounds = stored.get("rounds")
    if isinstance(rounds, dict):
        compact_rounds = dict(rounds)
        raw_calls = compact_rounds.get("calls")
        if isinstance(raw_calls, dict):
            compact_calls: Dict[str, Any] = {}
            for key, entry in raw_calls.items():
                if (
                    isinstance(key, str) and isinstance(entry, list) and len(entry) == 3
                    and isinstance(entry[0], str) and bool(entry[0]) and "|" not in entry[0]
                    and is_count(entry[1]) and is_count(entry[2])
                ):
                    compact_calls[key] = "%s|%d|%d" % (entry[0], entry[1], entry[2])
                else:
                    compact_calls[key] = entry
            compact_rounds["calls"] = compact_calls
        stored["rounds"] = compact_rounds
    return stored


def write_llm_request(
        history: List[Dict[str, Any]], rnd: int, tool_depth: int, min_rounds: int,
        retry: bool = False, applied_lessons: Optional[List[str]] = None,
        applied_knowledge: Optional[List[str]] = None,
        min_override: Optional[int] = None, rounds: Optional[Dict[str, Any]] = None,
        force_team: bool = False
    ) -> None:
    """Writes the current prompt/history state and requests LLM generation.

    Only bounded history windows are sent and persisted. The full transcript is
    not written to disk, because nothing ever reads it back: the request uses the
    send window, exit and deadlock detection read the score history in
    ``JINX.yaml``, and a retry only needs the most recent tool calls.

    When messages fall outside the window a one-line notice is prepended to the
    request only. It is deliberately not persisted, so the synthetic note cannot
    accumulate one entry per round.

    ``min_override`` is the ``--min`` value from the command line. Each round is a
    new process, so the override only lasts if it is written to the run state;
    None keeps whatever the run state already holds.

    ``rounds`` is the adaptive round ledger (see ``_ledger_of``). It is rebuilt
    from an explicit key list like everything else here, so a caller that has
    updated the ledger in memory has to hand it over; None keeps the stored one.
    """
    carried: Dict[str, Any] = {}
    try:
        if RUN_STATE_PATH.exists():
            existing = Yaml.load_from_file(RUN_STATE_PATH)
            if isinstance(existing, dict):
                carried = existing
    except Exception:
        carried = {}

    processed_ids: List[str] = _clean_processed_tool_ids(
        carried.get("processed_tool_use_ids")
    )
    result_cache: Dict[str, str] = carried.get("tool_result_cache", {}) or {}
    execution_cache = _clean_tool_execution_cache(carried.get("tool_execution_cache"))
    override = min_override if min_override is not None else carried.get("min_override")

    request_payload = None
    waiting_state = "llm_generate"
    if SESSION is not None:
        request_payload = sessions.split_handoff(SESSION, force=force_team)
        if request_payload is not None:
            waiting_state = "team"

    # The notice describes what the MODEL was not shown, so it is measured against
    # the send window; the persist window is deliberately larger. A processed ID
    # needs to cross the host boundary only while its matching call is in the
    # actual request window; the wider retry cache is kept in run_state separately.
    feedback = None
    mail_msg = None
    fresh_messages: List[Dict[str, Any]] = []
    if request_payload is None:
        # A self-patch reverted by the bootstrap preflight leaves its explanation as a file in the
        # notices folder. Only consume it for an llm_generate payload: a team handoff must not lose
        # the verdict or acknowledge mail that was never shown to the model.
        feedback = carried.get("self_patch_feedback") if retry else None
        if not (isinstance(feedback, str) and feedback):
            feedback = _take_notices()
        if feedback:
            fresh_messages.append({"role": "user", "content": feedback})

        if SESSION is not None:
            if retry and isinstance(carried.get("mail_digest"), dict):
                mail_msg = carried["mail_digest"]
            else:
                mail_msg = sessions.digest_message(SESSION, round_start=(tool_depth == 0))
            if mail_msg:
                fresh_messages.append(mail_msg)

    messages = _request_messages(history, suffix_messages=fresh_messages)
    request_processed_ids = _processed_ids_for_history(processed_ids, messages)

    if request_payload is None:
        request_payload = {
            "type": "llm_generate", "system": _runtime_system_prompt(),
            "messages": messages, "tools": tool_schema(),
            "processed_tool_use_ids": request_processed_ids,
            "tool_result_cache": {}, "retry": bool(retry)
        }
    try:
        Yaml.safe_atomic_write(REQUEST_PATH, request_payload)
    except JinxError as e:
        raise IPCError(prompts.RUNNER_REQUEST_WRITE_FAILED.format(error=e)) from e
    _write_jinx_gate(waiting_state)

    run_state = {
        "rnd": rnd, "tool_depth": tool_depth, "history": _persist_window(history),
        "waiting_for": waiting_state, "min_rounds": min_rounds,
        "processed_tool_use_ids": processed_ids,
        "tool_result_cache": result_cache,
        "tool_execution_cache": execution_cache,
        # Carried, not recomputed: this function rebuilds the run state from an
        # explicit key list, so anything a caller stashed in the in-memory dict
        # (such as the lessons shown this round) would otherwise be silently
        # dropped on every persist.
        "applied_lessons": (
            applied_lessons if applied_lessons is not None
            else carried.get("applied_lessons") or []
        ),
        # Same contract as applied_lessons: knowledge ids shown this round are
        # stashed on the in-memory run_state by _inject_knowledge, then must be
        # listed here or the explicit key rebuild drops them on every persist.
        "applied_knowledge": (
            applied_knowledge if applied_knowledge is not None
            else carried.get("applied_knowledge") or []
        ),
        "skills_used": list(carried.get("skills_used") or []),
        "updated_at": time.time()
    }
    if override is not None:
        run_state["min_override"] = override
    ledger = rounds if rounds is not None else carried.get("rounds")
    if isinstance(ledger, dict):
        run_state["rounds"] = ledger
    if isinstance(carried.get("preflight"), dict):
        run_state["preflight"] = dict(carried["preflight"])
    if mail_msg:
        run_state["mail_digest"] = mail_msg
    if feedback:
        run_state["self_patch_feedback"] = feedback
    try:
        Yaml.safe_atomic_write(RUN_STATE_PATH, _compact_run_state_for_storage(run_state))
    except JinxError as e:
        raise IPCError(prompts.RUNNER_RUN_STATE_WRITE_FAILED.format(error=e)) from e

    # Only now is the digest in front of the editor: file the mail it showed as read. A crash
    # before this line means the same mail is shown again, never that it is lost.
    if SESSION is not None:
        sessions.mark_waiting(SESSION, waiting_state)
        sessions.commit_digest(SESSION)

    waiting_label = "team handoff" if waiting_state == "team" else "LLM completion"
    print(prompts.RUN_WAITING.format(label=waiting_label, round=rnd), flush=True)


def run_file_ipc(task: Optional[str], min_override: Optional[int]) -> None:
    """Orchestrates JINX loop using a stateless File-based IPC protocol."""
    _install_signal_handlers()
    # Claimed here rather than at each write site: the IPC files are written by
    # four different helpers (write_llm_request, _write_tool_request,
    # _write_llm_request_no_tools and _handle_tool_response), and a run that
    # goes through the tool-call or no-tools paths would otherwise create the
    # files without owning them, leaving nothing to clean up on Ctrl+C. Starting
    # a file-IPC session is exactly what makes this process the owner, and it is
    # the one thing a bystander process never does.
    _claim_ipc_files()
    is_resuming = RUN_STATE_PATH.exists() and not task

    if not is_resuming:
        if not task:
            logger.error(prompts.LOG_MESSAGES['runner.cannot_start_new_session'])
            sys.exit(1)

        jinx = read_jinx()
        _init_new_session(task, jinx)
        min_rounds = _resolve_min_rounds(jinx, min_override)
        # Only the files: with sessions, clean_up_ipc_files() would end the session just opened.
        _remove_ipc_files()

        # Baseline the framework source before any tool call this round can
        # modify it, and start from a fresh lesson-credit slate. With sessions
        # only a session that runs alone does so: the baseline is one copy of the
        # source tree for everybody (see _gate_owner); a session that starts later
        # takes it when it first needs to edit the framework (sessions.screen_call).
        if selfpatch.SELF_PATCH_ENABLED and _gate_owner():
            with selfpatch.gate_lock() as held:
                if held:
                    selfpatch.capture_baseline()

        run_state: Dict[str, Any] = {
            "rnd": 1, "tool_depth": 0, "history": [],
            "waiting_for": "llm_generate", "min_rounds": min_rounds,
            "skills_used": [],
        }
        # The count shown on the first label is what a later "raised from X" is
        # measured against, so it is recorded with the ledger from the start.
        ledger = _ledger_of(run_state)
        ledger["terminal_cap"] = _terminal_cap_for(min_rounds)
        ledger["shown"] = min_rounds
        lessons_text, applied = _inject_lessons(run_state)
        applied_knowledge = list(run_state.get("applied_knowledge") or [])

        state_dump = Yaml.dump_to_string(jinx["state"])
        user_msg = construct_round_prompt(
            rnd=1, min_rounds=min_rounds, state_dump=state_dump,
            lessons_text=lessons_text,
            split_capable=(SESSION is not None and sessions.enabled()),
        )
        user_msg += "\n\n" + prompts.skill_readiness_context(str(getattr(SESSION, "sid", "") or "single"))
        try:
            write_llm_request(
                [{"role": "user", "content": user_msg}], 1, 0, min_rounds,
                applied_lessons=applied, applied_knowledge=applied_knowledge,
                min_override=min_override, rounds=ledger,
            )
        except (IPCError, OSError, JinxError) as e:
            logger.error(prompts.LOG_MESSAGES['runner.write_initial_llm_request'], e, exc_info=True)
            clean_up_ipc_files()
            sys.exit(1)
        return


    # Resume path
    try:
        with open(RUN_STATE_PATH, "r", encoding="utf-8") as f:
            run_state = load_yaml_document(f) or {}
        if not isinstance(run_state, dict):
            raise ValueError(prompts.RUN_STATE_NOT_MAPPING)
    except (yaml.YAMLError, OSError, ValueError) as e:       # a file that is not UTF-8 raises UnicodeDecodeError: a ValueError
        logger.error(prompts.LOG_MESSAGES['runner.load_run_state_s'], e)
        clean_up_ipc_files()
        sys.exit(1)

    required_keys = ("rnd", "tool_depth", "history", "waiting_for", "min_rounds")
    missing = [k for k in required_keys if k not in run_state]
    if missing:
        logger.error(prompts.LOG_MESSAGES['runner.run_state_incomplete_missing'], ", ".join(missing))
        clean_up_ipc_files()
        sys.exit(1)
    rnd = run_state["rnd"]
    tool_depth = run_state["tool_depth"]
    history = run_state["history"]
    waiting_for = run_state["waiting_for"]
    min_rounds = run_state["min_rounds"]
    if SESSION is not None:
        sessions.heartbeat(SESSION, rnd)

    if not RESPONSE_PATH.exists():
        if _is_run_state_stale(run_state):
            logger.warning(
                prompts.LOG_MESSAGES['runner.jinx_host_drive_required_2'],
                waiting_for, BACKGROUND_WAIT_TIMEOUT, _host_resume_command(),
            )
            if waiting_for == "tool_calls":
                tool_calls = _extract_last_tool_calls(history)
                if tool_calls:
                    tool_calls, refusals = _revalidate_retry_skill_calls(tool_calls)
                    if refusals:
                        history.append({"role": "user", "content": refusals})
                    if tool_calls:
                        _write_tool_request(tool_calls, history, rnd, tool_depth, min_rounds, run_state, retry=True)
                    else:
                        write_llm_request(history, rnd, tool_depth, min_rounds, rounds=_ledger_of(run_state))
                    return
            write_llm_request(history, rnd, tool_depth, min_rounds, retry=True,
                              force_team=(waiting_for == "team"))
            return
        logger.error(
            prompts.LOG_MESSAGES['runner.jinx_host_drive_required'],
            waiting_for, RESPONSE_PATH, _host_resume_command(),
        )
        sys.exit(1)

    try:
        with open(RESPONSE_PATH, "r", encoding="utf-8") as f:
            response_data = load_yaml_document(f) or {}
    except (yaml.YAMLError, OSError, ValueError) as e:       # not UTF-8 (a file that Windows PowerShell wrote): UnicodeDecodeError
        logger.error(prompts.LOG_MESSAGES['runner.read_response_yaml_s'], e)
        sys.exit(1)

    RESPONSE_PATH.unlink(missing_ok=True)

    try:
        if waiting_for == "llm_generate":
            try:
                _handle_llm_response(response_data, history, rnd, tool_depth, min_rounds, run_state)
            except (IPCError, OSError, JinxError) as e:
                logger.error(prompts.LOG_MESSAGES['runner.ipc_handling_llm_response'], e, exc_info=True)
                clean_up_ipc_files()
                sys.exit(1)
        elif waiting_for == "tool_calls":
            try:
                _handle_tool_response(response_data, history, rnd, tool_depth, min_rounds, run_state)
            except (IPCError, OSError, JinxError) as e:
                logger.error(prompts.LOG_MESSAGES['runner.ipc_handling_tool_response'], e, exc_info=True)
                clean_up_ipc_files()
                sys.exit(1)
        elif waiting_for == "team":
            try:
                _handle_team_response(response_data, history, rnd, tool_depth, min_rounds, run_state)
            except (IPCError, OSError, JinxError) as e:
                logger.error(prompts.LOG_MESSAGES['runner.ipc_handling_team_response'], e, exc_info=True)
                clean_up_ipc_files()
                sys.exit(1)
        else:
            logger.error(prompts.LOG_MESSAGES['runner.unexpected_waiting_state_s'], waiting_for)
            clean_up_ipc_files()
            sys.exit(1)
    except OSError as e:
        # Handle persistence failures (e.g. write_jinx -> StateManager.persist_state)
        logger.error(prompts.LOG_MESSAGES['runner.file_ipc_persistence_error'], e, exc_info=True)
        # Ensure temporary IPC artifacts are removed so a stale RUN_STATE_PATH
        # cannot block future runs when the response file has already been removed.
        clean_up_ipc_files()
        sys.exit(1)


def _handle_llm_response(
    response_data: Dict[str, Any], history: List[Dict[str, Any]],
    rnd: int, tool_depth: int, min_rounds: int,
    run_state: Dict[str, Any]
) -> None:
    """Handles the response from an LLM generation request."""
    # The reply is a file the editor wrote by hand: a bare string or a list of blocks, with no mapping around
    # it, is still the reply, and so is a block whose text YAML read as a number, a boolean or nothing.
    raw_content = response_data.get("content") if isinstance(response_data, dict) else response_data
    if isinstance(raw_content, str):
        content_blocks = [{"type": "text", "text": raw_content}]
    elif isinstance(raw_content, list):
        content_blocks = [_clean_block(b) for b in raw_content]
    elif raw_content is not None:
        content_blocks = [{"type": "text", "text": str(raw_content)}]
    else:
        content_blocks = [{"type": "text", "text": ""}]

    if not content_blocks:
        content_blocks = [{"type": "text", "text": ""}]

    history.append({"role": "assistant", "content": content_blocks})

    # Distinct text blocks are distinct model output segments. Joining with a newline prevents a closing fence,
    # YAML key or scalar from being accidentally glued to the next segment at the IPC boundary.
    full_text = "\n".join(
        str(block.get("text", "")) for block in content_blocks if block.get("type") == "text"
    )

    tool_blocks = [b for b in content_blocks if b.get("type") == "tool_use"]
    valid_calls: List[Dict[str, Any]] = []
    malformed_results: List[Dict[str, Any]] = []
    refused_results: List[Dict[str, Any]] = []

    if SESSION is None:
        preflight = run_state.get("preflight")
        if not isinstance(preflight, dict) or preflight.get("round") != rnd:
            run_state["preflight"] = {"round": rnd, "read": False}

    for b in tool_blocks:
        tool_use_id, name, params, err = _validate_tool_use_block(b)
        if err:
            malformed_results.append(err)
            continue
        # Refuse a self-patch that would rewrite brake logic BEFORE dispatching
        # it. Undo-after-the-fact is not good enough here: the model must be told
        # it was refused, or it will keep re-attempting the same edit and read
        # the failure as "verification is broken".
        if name in ("file_read", "file_write") and isinstance(params, dict):
            from . import skill_registry
            skill_owner = str(getattr(SESSION, "sid", "") or "single")
            guard = (
                skill_registry.guard_file_read if name == "file_read"
                else skill_registry.guard_file_write
            )
            reason = guard(
                str(params.get("path") or ""), skill_owner,
                root=(SESSION.root if SESSION is not None else None),
            )
            if reason:
                refused_results.append(
                    {"type": "tool_result", "tool_use_id": tool_use_id, "content": reason}
                )
                continue
            if name == "file_write":
                reason = selfpatch.guard_tool_call(
                    str(params.get("path") or ""), str(params.get("content") or "")
                )
                if reason:
                    logger.warning(prompts.LOG_MESSAGES['runner.refused_protected_self_patch'], params.get("path"))
                    refused_results.append(
                        {"type": "tool_result", "tool_use_id": tool_use_id, "content": reason}
                    )
                    continue
        elif name == "bash_exec" and isinstance(params, dict):
            from . import skill_registry
            skill_owner = str(getattr(SESSION, "sid", "") or "single")
            reason = skill_registry.guard_shell_command(
                str(params.get("script") or ""), skill_owner,
                root=(SESSION.root if SESSION is not None else None),
            )
            if reason:
                refused_results.append(
                    {"type": "tool_result", "tool_use_id": tool_use_id, "content": reason}
                )
                continue
        # With several sessions in one project a file belongs to one writer at a time: take
        # the lease on the path before the write is dispatched, and refuse it, with the
        # holder's name, when somebody else has it (or changed the file since it was read).
        if SESSION is not None and name in ("file_read", "file_write", "bash_exec") and isinstance(params, dict):
            reason = (
                sessions.screen_shell(SESSION, params.get("script")) if name == "bash_exec"
                else sessions.screen_call(SESSION, name, params)
            )
            if reason:
                logger.info(prompts.LOG_MESSAGES['runner.refused_session_guard_s'], name, params.get("path"))
                refused_results.append(
                    {"type": "tool_result", "tool_use_id": tool_use_id, "content": reason}
                )
                continue
        elif SESSION is None and name in ("file_write", "bash_exec"):
            preflight = run_state.get("preflight")
            has_project_read = (
                isinstance(preflight, dict) and preflight.get("round") == rnd and preflight.get("read")
            )
            claim_bootstrap = False
            cache_preflight = False
            if name == "bash_exec" and isinstance(params, dict):
                from . import filecache, skill_registry
                script = str(params.get("script") or "")
                claim_bootstrap = skill_registry.is_skill_claim_command(script, "single")
                cache_root = SESSION.root if SESSION is not None else AGENT_DIR.parent
                cache_preflight = bool(filecache.cache_read_command_target(script, root=cache_root))
            if not has_project_read and not claim_bootstrap and not cache_preflight:
                refused_results.append(
                    {"type": "tool_result", "tool_use_id": tool_use_id,
                     "content": prompts.PREWRITE_INSPECTION_REQUIRED}
                )
                continue
        # Repeat throttling comes after every normal write guard. Even a paused
        # retry must re-check protected paths and the current session lease.
        repeat_ledger = _ledger_of(run_state)
        repeat_reason = _blocked_repeat_tool_call(
            repeat_ledger, {"name": name, "params": params}
        )
        if repeat_reason:
            logger.warning(prompts.LOG_MESSAGES['runner.temporarily_paused_repeated_inert'], name)
            refused_results.append(
                {"type": "tool_result", "tool_use_id": tool_use_id, "content": repeat_reason}
            )
            continue
        valid_calls.append({"id": tool_use_id, "name": name, "params": params})

    if malformed_results:
        history.append({"role": "user", "content": malformed_results})

    if refused_results:
        # Paired refusals are delivered as a normal tool_result turn so the model
        # stays in the tool-calling protocol instead of falling through to a
        # state-block parse it did not intend.
        history.append({"role": "user", "content": refused_results})
        if not valid_calls:
            # Every call was refused, but the loop still advanced: the model spent
            # a turn. Counting it against the depth cap is what stops a model that
            # keeps re-proposing the same forbidden write from spinning forever
            # without ever reaching the cap that would break it out.
            next_depth = tool_depth + 1
            if next_depth >= TOOL_DEPTH_CAP:
                logger.warning(prompts.TOOL_DEPTH_RECOVERY)
                run_state["tool_depth"] = next_depth
                history.append({
                    "role": "user",
                    "content": [{"type": "text", "text": TOOL_DEPTH_CRITICAL_MSG}],
                })
                try:
                    _write_llm_request_no_tools(history, rnd, run_state)
                except (IPCError, OSError, JinxError) as e:
                    logger.error(
                        prompts.LOG_MESSAGES['runner.ipc_after_refusing_or'], e, exc_info=True
                    )
                    clean_up_ipc_files()
                    sys.exit(1)
                return
            try:
                write_llm_request(
                    history, rnd, next_depth, min_rounds,
                    rounds=_ledger_of(run_state),
                )
            except (IPCError, OSError, JinxError) as e:
                logger.error(prompts.LOG_MESSAGES['runner.ipc_after_refusing_or'], e, exc_info=True)
                clean_up_ipc_files()
                sys.exit(1)
            return

    if valid_calls:
        if SESSION is not None:
            # A shell command may change any file: look at the tree now and again after the batch.
            sessions.before_batch(SESSION, valid_calls)
        try:
            _write_tool_request(valid_calls, history, rnd, tool_depth + 1, min_rounds, run_state)
        except (IPCError, OSError, JinxError) as e:
            logger.error(prompts.LOG_MESSAGES['runner.ipc_writing_tool_calls'], e, exc_info=True)
            clean_up_ipc_files()
            sys.exit(1)
        return

    # No tool calls — parse state block
    update = parse_state_block(full_text)
    jinx = read_jinx()
    diagnostics: List[str] = []
    force_recovery_handoff = False
    # The round count is recomputed every round, from the sized count and what the
    # runner saw this round (see _close_round). A --min override is kept in the run
    # state and still pins the sized count. Even a reply with no state block goes
    # through this: a round that ran nothing and recorded nothing is a dead round.
    min_override = run_state.get("min_override")
    round_ledger = _ledger_of(run_state)
    closed = _close_round(jinx, update, round_ledger, min_override, rnd, diagnostics)
    jinx, scores = closed["jinx"], closed["scores"]
    floor, min_rounds = closed["floor"], closed["exit_floor"]
    if SESSION is not None:
        # The round is over whatever its verdict: record what it changed as a .mbox and a .yaml, and
        # give the file leases back. A block that was rejected says nothing about this round.
        said = scores if closed["applied"] else []
        sessions.round_closed(SESSION, rnd, _round_summary(said), _round_evidence(said))
        if closed["applied"]:
            # Discard obsolete numeric scope metadata from older manifests; it no longer limits child launches.
            sessions.declare_scope(SESSION, jinx.get("protocol"))
    if update:
        outcome: Dict[str, Any] = closed["outcome"]

        # Honour exit/deadlock ONLY from state that actually passed validation. A
        # rejected block must not be able to terminate the loop or claim success
        # on the strength of scores the run state never accepted.
        if outcome.get("applied"):
            # Persist any NEW durable lessons to the cross-run ledger, and settle
            # the credit for the lessons this round was actually shown. Both are
            # best-effort: the learning store must never fail a round.
            incoming = outcome.get("lessons") or []
            if incoming:
                try:
                    memory.add_lessons_for_run(incoming)
                except Exception as e:
                    logger.error(prompts.LOG_MESSAGES['runner.not_persist_lessons_s'], e, exc_info=True)
            _close_lesson_bookkeeping(
                run_state, bool(jinx["state"].get("scores", [{}])[-1].get("all_pass")
                                if jinx["state"].get("scores") else False)
            )

            verdict = _round_verdict(
                jinx, scores, round_ledger, closed["dead"], floor, min_rounds, rnd,
                diagnostics, run_state=run_state,
            )
            if verdict == "exit":
                # Runs that this one started and that are still open keep it from ending, for a bounded number
                # of rounds: the model is told which in one line (scope.py). After that it ends, and they are
                # closed with it. Not when no round is left to read the line in: the run would end as a hard
                # cap (exit 2) although it did what it was asked, and an exit has to stay reachable.
                # Check child readiness even on the last permitted round. If a
                # child is still open, keep the parent unfinished; the terminal
                # cap must not turn a skipped wait into a false successful exit.
                held = sessions.hold_exit(SESSION) if SESSION is not None else None
                if held is None:
                    print(prompts.RUN_COMPLETE, flush=True)
                    _finish_run("exit")
                    return
                diagnostics.append(held)

            if verdict == "deadlock":
                diagnostics.append(_recover_deadlock(round_ledger, rnd))
                force_recovery_handoff = (SESSION is not None and round_ledger.get("recoveries", 0) >= 2)
        else:
            logger.warning(
                prompts.LOG_MESSAGES['runner.state_block_rejected_ignoring']
            )

    if round_ledger.get("confirmation_pending_round"):
        note = prompts.CONFIRMATION_COMMAND_REQUIRED % {
            "failed_round": round_ledger.get("last_fail", "?"),
            "pass_round": round_ledger.get("confirmation_pending_round", "?"),
        }
        if note not in diagnostics:
            diagnostics.append(note)

    # A sustained no-progress streak schedules a recovery round instead of
    # deleting the run or closing its children. The recovery ledger is persisted
    # with the next request, so each process restart resumes the same escalation.
    if _no_progress_stalled(round_ledger):
        diagnostics.append(_abort_no_progress(round_ledger, rnd))
        force_recovery_handoff = (SESSION is not None and round_ledger.get("recoveries", 0) >= 2)

    # A real successful verdict was processed above. The final cap is a safety
    # boundary shared by both transports; a checkpoint may roll forward only up
    # to that immutable limit and can never turn an unconfirmed pass into success.
    terminal_reached, terminal_notice = _advance_round_checkpoint(round_ledger, rnd)
    if terminal_reached:
        print(terminal_notice or prompts.HARD_CAP_REACHED % {"rnd": rnd}, flush=True)
        logger.error(prompts.LOG_MESSAGES['runner.final_run_limit_d'], rnd)
        _finish_run("hard_cap")
        sys.exit(2)
    if terminal_notice:
        diagnostics.append(terminal_notice)
        logger.warning(prompts.LOG_MESSAGES['runner.jinx_round_checkpoint_now'],
                       round_ledger.get("hard_cap", HARD_CAP), round_ledger.get("terminal_cap", FINAL_HARD_CAP))
    rnd += 1

    jinx = read_jinx()
    state_dump = Yaml.dump_to_string(jinx.get("state") or {})
    lessons_text, applied = _inject_lessons(run_state)
    adaptive = _adaptive_info(
        jinx, closed["base"], round_ledger, floor, min_rounds, closed["dead"], rnd,
        min_override,
    )
    user_msg = construct_round_prompt(
        rnd=rnd, min_rounds=min_rounds, state_dump=state_dump,
        missing_state=not update, lessons_text=lessons_text, adaptive=adaptive,
        split_capable=(SESSION is not None and sessions.enabled()),
        last_round_had_command=bool(round_ledger.get("last_round_checks", 0)),
        confirmation_pending=bool(round_ledger.get("confirmation_pending_round")),
        confirmation_failed_round=int(round_ledger.get("last_fail", 0) or 0),
        confirmation_pass_round=int(round_ledger.get("confirmation_pending_round", 0) or 0),
    )
    user_msg += "\n\n" + prompts.skill_readiness_context(str(getattr(SESSION, "sid", "") or "single"))
    round_ledger["shown"] = min_rounds
    if diagnostics:
        _seen_diag = set()
        _diag = []
        for d in diagnostics:
            k = " ".join(str(d).split())
            if not k or k in _seen_diag:
                continue
            _seen_diag.add(k)
            _diag.append(str(d))
        diagnostics[:] = _diag
        if diagnostics:
            user_msg = user_msg + "\n" + "\n".join(diagnostics) + "\n"
    history.append({"role": "user", "content": user_msg})
    try:
        write_llm_request(
            history, rnd, 0, min_rounds, applied_lessons=applied,
            applied_knowledge=list(run_state.get("applied_knowledge") or []),
            rounds=round_ledger, force_team=force_recovery_handoff,
        )
    except (IPCError, OSError, JinxError) as e:
        logger.error(prompts.LOG_MESSAGES['runner.ipc_writing_next_llm'], e, exc_info=True)
        clean_up_ipc_files()
        sys.exit(1)


def _handle_team_response(
    response_data: Dict[str, Any], history: List[Dict[str, Any]],
    rnd: int, tool_depth: int, min_rounds: int, run_state: Dict[str, Any]
) -> None:
    """Accept a host team handoff response and continue from the durable queue state."""
    summary = sessions.split_status(SESSION) if SESSION is not None else prompts.SESSION_SPLIT_RESULTS_UNAVAILABLE
    if isinstance(response_data, dict) and response_data.get("summary"):
        summary += "\nHost summary: " + str(response_data["summary"])[:2000]
    history.append({"role": "user", "content": summary})
    write_llm_request(history, rnd, tool_depth, min_rounds, rounds=_ledger_of(run_state))


def _handle_tool_response(
    response_data: Dict[str, Any], history: List[Dict[str, Any]],
    rnd: int, tool_depth: int, min_rounds: int,
    run_state: Dict[str, Any]
) -> None:
    """Handles the response from tool execution."""
    # Written by hand, like the reply: a list of results with no mapping around it, or a single result, is
    # understood; whatever is not a mapping cannot be matched to a call and is left out, not a reason to crash.
    raw_results = response_data.get("results") if isinstance(response_data, dict) else response_data
    if isinstance(raw_results, dict):
        raw_results = [raw_results]
    results = [r for r in raw_results if isinstance(r, dict)] if isinstance(raw_results, list) else []
    tool_results = [
        # Only a missing content is empty: a command that printed 0 (or false) did produce an output.
        {"type": "tool_result", "tool_use_id": r.get("tool_use_id"),
         "content": "" if r.get("content") is None else r.get("content")}
        for r in results
    ]

    # The model may edit JINX's own source. That is allowed and sometimes the
    # right move, but it must not be allowed to leave a broken framework behind,
    # so verify-and-revert runs before the results are handed back for a new turn.
    feedback = _enforce_self_patch_gate(run_state)
    if feedback:
        # Appended after the tool results, not before: the protocol requires every
        # tool_result first, and the model should read the verdict as a
        # conclusion on those results rather than as an instruction preceding them.
        tool_results.append({"type": "text", "text": feedback})

    all_calls_by_id = _tool_calls_in(history)
    # The model still receives every tool result, including a synthetic refusal.
    # Only explicitly executed host calls contribute command/progress evidence.
    calls_by_id = {
        r["tool_use_id"]: all_calls_by_id[r["tool_use_id"]]
        for r in results
        if _tool_result_was_executed(r)
        and isinstance(r.get("tool_use_id"), str)
        and r["tool_use_id"] in all_calls_by_id
    }
    from . import skill_registry
    raw_skills_used = run_state.get("skills_used", [])
    skills_used = (
        {name.strip().lower() for name in raw_skills_used if isinstance(name, str) and name.strip()}
        if isinstance(raw_skills_used, (list, tuple, set)) else set()
    )
    skill_root = SESSION.root if SESSION is not None else AGENT_DIR.parent
    for result in results:
        tool_id = result.get("tool_use_id")
        call = calls_by_id.get(tool_id) if isinstance(tool_id, str) else None
        params = call.get("params") if isinstance(call, dict) else None
        raw_path = params.get("path") if isinstance(params, dict) else None
        status = str(result.get("status") or "").strip().casefold()
        failed = (
            bool(result.get("error")) or result.get("blocked") is True
            or result.get("executed") is False
            or any(word in status for word in ("error", "fail", "blocked", "refused", "denied"))
        )
        if isinstance(call, dict) and call.get("name") == "file_read" and not failed:
            skill_name = skill_registry.skill_name_for_path(raw_path, root=skill_root)
            if skill_name and skill_registry.is_ready(skill_name, root=skill_root):
                full_read_skill = _complete_skill_entrypoint_read(raw_path, params, result, skill_root)
                if full_read_skill == skill_name:
                    skills_used.add(skill_name)
            # Cache only successful reads whose exact text payload matches disk;
            # filecache also enforces path, size, encoding, symlink and secret exclusions.
            from . import filecache
            filecache.capture_path(
                skill_root, str(raw_path or ""),
                observed_content=filecache.read_payload_text(result),
            )
    run_state["skills_used"] = sorted(skills_used)
    if SESSION is None:
        preflight = run_state.get("preflight")
        if not isinstance(preflight, dict) or preflight.get("round") != rnd:
            preflight = {"round": rnd, "read": False}
        if not preflight.get("read"):
            for result in results:
                tool_id = result.get("tool_use_id")
                call = calls_by_id.get(tool_id) if isinstance(tool_id, str) else None
                params = call.get("params") if isinstance(call, dict) else None
                raw_path = params.get("path") if isinstance(params, dict) else None
                status = str(result.get("status") or "").strip().casefold()
                failed_status = any(
                    word in status for word in ("error", "fail", "blocked", "refused", "denied")
                )
                executed_ok = (
                    not result.get("error") and result.get("executed") is not False
                    and result.get("blocked") is not True and result.get("synthetic") is not True
                    and not failed_status
                )
                if isinstance(call, dict) and call.get("name") == "file_read" and executed_ok and _is_project_inspection_path(raw_path):
                    preflight["read"] = True
                    break
                if isinstance(call, dict) and call.get("name") == "bash_exec" and executed_ok:
                    from . import filecache
                    script = str(params.get("script") or "") if isinstance(params, dict) else ""
                    target = filecache.cache_read_command_target(script, root=skill_root)
                    if target and filecache.result_is_cache_hit(result.get("content")):
                        preflight["read"] = True
                        break
        run_state["preflight"] = preflight
    if SESSION is not None:
        # A refused write did not touch the path and must not enter post-write lease checks.
        answered = [
            calls_by_id[r["tool_use_id"]] for r in results
            if _tool_result_was_executed(r)
            and isinstance(r.get("tool_use_id"), str) and r["tool_use_id"] in calls_by_id
        ]
        sessions.note_preflight_read(SESSION, answered, results, rnd)
        for note in sessions.check_writes(SESSION, answered) + sessions.after_batch(SESSION):
            tool_results.append({"type": "text", "text": note})

    # Measure what the batch returned against what the same calls returned before.
    # A call that keeps returning the identical result cannot change anything, and
    # the model is told so now, in the results it is about to read, rather than in
    # the next round's prompt after the loop of identical calls has been spent.
    round_ledger = _ledger_of(run_state)
    if SESSION is not None:
        # bash_exec is intentionally not assumed to be read-only. In a git
        # working tree, sessions.after_batch observes the actual before/after
        # file delta, so count a real shell mutation without misclassifying a
        # read-only test command as a write.
        _record_shell_write_generation(
            round_ledger, SESSION.round.shell_write_generation,
        )
    repeats = _record_tool_results(round_ledger, calls_by_id, results)
    if repeats:
        tool_results.append({"type": "text", "text": prompts.note_repeated_call(repeats)})

    if tool_depth >= TOOL_DEPTH_CAP:
        logger.warning(prompts.LOG_MESSAGES['runner.tool_depth_limit_reached'])
        tool_results.append({"type": "text", "text": TOOL_DEPTH_CRITICAL_MSG})
        history.append({"role": "user", "content": tool_results})
        run_state["rounds"] = round_ledger
        try:
            _write_llm_request_no_tools(history, rnd, run_state)
        except (IPCError, OSError, JinxError) as e:
            logger.error(prompts.LOG_MESSAGES['runner.ipc_writing_final_summary'], e, exc_info=True)
            clean_up_ipc_files()
            sys.exit(1)
        return

    history.append({"role": "user", "content": tool_results})

    # Persist processed ids AND the results themselves. Ids alone tell a host that
    # a call ran but not what it produced, so a retry could only skip it and lose
    # the output; with the cache the retry can be answered from memory.
    try:
        processed = _clean_processed_tool_ids(run_state.get("processed_tool_use_ids"))
        for r in results:
            tid = r.get("tool_use_id")
            if isinstance(tid, str) and tid not in processed:
                processed.append(tid)
        # The persisted-history window bounds this ledger. Do not cap it to the
        # result-cache size: IDs without cached output are still needed by hosts
        # that fall back to processed_tool_use_ids to prevent duplicate effects.
        run_state["processed_tool_use_ids"] = processed
        run_state["tool_result_cache"] = _update_tool_result_cache(
            run_state.get("tool_result_cache"), results
        )
        run_state["tool_execution_cache"] = _update_tool_execution_cache(
            run_state.get("tool_execution_cache"), results
        )
        try:
            Yaml.safe_atomic_write(RUN_STATE_PATH, _compact_run_state_for_storage(run_state))
        except JinxError:
            logger.warning(prompts.LOG_MESSAGES['runner.persist_tool_result_cache'])
    except Exception:
        logger.debug(prompts.LOG_MESSAGES['runner.unable_update_tool_result'], exc_info=True)

    try:
        write_llm_request(history, rnd, tool_depth, min_rounds, rounds=round_ledger)
    except (IPCError, OSError, JinxError) as e:
        logger.error(prompts.LOG_MESSAGES['runner.ipc_writing_llm_request'], e, exc_info=True)
        clean_up_ipc_files()
        sys.exit(1)


def _write_tool_request(
    tool_calls: List[Dict[str, Any]], history: List[Dict[str, Any]],
    rnd: int, tool_depth: int, min_rounds: int, run_state: Dict[str, Any],
    retry: bool = False
) -> None:
    """Writes a tool_calls request and updates run state."""
    persisted_history = _persist_window(history)
    processed_ids: List[str] = _processed_ids_for_history(
        run_state.get("processed_tool_use_ids"), persisted_history
    )
    result_cache: Dict[str, str] = _update_tool_result_cache(
        run_state.get("tool_result_cache"), []
    )
    result_cache = _tool_result_cache_for_calls(result_cache, tool_calls)
    execution_cache = _tool_execution_cache_for_calls(
        _clean_tool_execution_cache(run_state.get("tool_execution_cache")), tool_calls
    )

    request_payload = {
        "type": "tool_calls", "calls": tool_calls,
        "processed_tool_use_ids": processed_ids,
        "tool_result_cache": result_cache,
        "tool_execution_cache": execution_cache,
        "retry": bool(retry)
    }
    try:
        Yaml.safe_atomic_write(REQUEST_PATH, request_payload)
    except JinxError as e:
        # Propagate as IPCError so callers can clean up IPC files.
        raise IPCError(prompts.RUNNER_TOOL_REQUEST_WRITE_FAILED.format(error=e)) from e
    _write_jinx_gate("tool_calls")

    run_state.update({
        "tool_depth": tool_depth,
        "history": persisted_history,
        "processed_tool_use_ids": processed_ids,
        "waiting_for": "tool_calls", "updated_at": time.time(),
        "tool_result_cache": result_cache,
        "tool_execution_cache": execution_cache,
    })
    try:
        Yaml.safe_atomic_write(RUN_STATE_PATH, _compact_run_state_for_storage(run_state))
    except JinxError as e:
        raise IPCError(prompts.RUNNER_RUN_STATE_WRITE_FAILED.format(error=e)) from e

    if SESSION is not None:
        sessions.mark_waiting(SESSION, "tool_calls")        # a run can be started inside this one from now on

    print(prompts.RUN_WAITING_TOOLS.format(round=rnd), flush=True)


def _write_llm_request_no_tools(
    history: List[Dict[str, Any]], rnd: int, run_state: Dict[str, Any]
) -> None:
    """Writes an LLM request with empty tools list (for final summary)."""
    request_payload = {
        "type": "llm_generate", "system": _runtime_system_prompt(),
        "messages": _request_messages(history), "tools": []
    }
    try:
        Yaml.safe_atomic_write(REQUEST_PATH, request_payload)
    except JinxError as e:
        raise IPCError(prompts.RUNNER_FINAL_REQUEST_WRITE_FAILED.format(error=e)) from e
    _write_jinx_gate("llm_generate")

    run_state.update({
        "waiting_for": "llm_generate",
        "history": _persist_window(history),
        "updated_at": time.time()
    })
    try:
        Yaml.safe_atomic_write(RUN_STATE_PATH, _compact_run_state_for_storage(run_state))
    except JinxError as e:
        raise IPCError(prompts.RUNNER_RUN_STATE_WRITE_FAILED.format(error=e)) from e

    if SESSION is not None:
        sessions.mark_waiting(SESSION, "llm_generate")

    print(prompts.RUN_WAITING_SUMMARY.format(round=rnd), flush=True)


def run(task: Optional[str], min_override: Optional[int]) -> None:
    """Run one transition of the durable YAML file-IPC state machine."""
    _install_signal_handlers()
    run_file_ipc(task, min_override)


def _is_project_inspection_path(raw_path: Any) -> bool:
    """Whether a file_read target is inside the project and outside JINX's IPC inbox."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        return False
    try:
        root = Path(os.path.realpath(sessions.project_root()))
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = root / candidate
        resolved = Path(os.path.realpath(candidate))
        resolved.relative_to(root)
        ipc_raw = Path(sessions.ipc_dir())
        ipc = Path(os.path.realpath(ipc_raw if ipc_raw.is_absolute() else root / ipc_raw))
        if resolved == ipc or ipc in resolved.parents:
            return False
        # The host protocol files are control-plane state, not project-source
        # inspection. Reading one must never unlock writes in sessionless mode.
        control_files = {Path(os.path.realpath(path)) for path in (REQUEST_PATH, RESPONSE_PATH, RUN_STATE_PATH)}
        if resolved in control_files:
            return False
        return True
    except (OSError, ValueError, TypeError):
        return False
