# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX End User License Agreement (EULA): the LICENSE.md file
# at the root of the JINX repository (https://github.com/machinegpt/agent), and in the `.agent` folder of
# a project where JINX is installed. It is free for personal, educational and non-commercial use,
# including non-commercial research; commercial use needs a commercial license (section 2 of the EULA).
# ==============================================================================
"""State management and file-system serialization layer for JINX."""

import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Union
import yaml

from .yamlutil import load_yaml_document
from pydantic import BaseModel, Field, field_validator

from . import prompts

logger = logging.getLogger("jinx.state")

AGENT_DIR: Path = Path(__file__).resolve().parent.parent.parent

# Hard ceiling on how many prose facts are carried in the state block. Facts are
# re-sent every round, so an uncapped list is the dominant per-round cost once a
# task runs long. Oldest entries are dropped first.
FACTS_CAP: int = int(os.environ.get("JINX_FACTS_CAP", "60"))
TEXT_ITEM_CHARS: int = int(os.environ.get("JINX_TEXT_ITEM_CHARS", "400"))
OBLIGATION_ITEM_CHARS: int = 1200
SKILL_CHARS: int = int(os.environ.get("JINX_SKILL_CHARS", "200"))


def one_line_skill(value: Any) -> Optional[str]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, dict):
        text = ": ".join(str(v).strip() for v in value.values() if str(v).strip())
    elif isinstance(value, (list, tuple)):
        text = "; ".join(str(v).strip() for v in value if str(v).strip())
    else:
        text = str(value)
    text = " ".join(text.split()).strip()
    if not text:
        return None
    if SKILL_CHARS > 0 and len(text) > SKILL_CHARS:
        text = text[:SKILL_CHARS] + "…"
    return text


def _safe_approach_text(value: Any, default: str = "unspecified") -> str:
    """Coerce LLM-produced values to a short, safe string for state summaries."""
    if value is None:
        return default
    text = value if isinstance(value, str) else str(value)
    text = text.strip()
    if not text:
        return default
    return text[:80]


def _resolve_jinx_path() -> Path:
    """Resolves the JINX.yaml path dynamically."""
    env_path = os.environ.get("JINX_PATH")
    if env_path:
        return Path(env_path).resolve()

    dev_jinx_path = AGENT_DIR / "JINX.yaml"
    if dev_jinx_path.exists() and dev_jinx_path.is_file():
        return dev_jinx_path

    curr = Path.cwd().resolve()
    for parent in [curr] + list(curr.parents):
        candidate = parent / ".agent" / "JINX.yaml"
        if candidate.exists() and candidate.is_file():
            return candidate

    return Path.cwd() / ".agent" / "JINX.yaml"


# Module-level constant — replaces the fragile __getattr__ pattern.
JINX_PATH: Path = _resolve_jinx_path()


def replace_file(src: Path, dst: Path) -> None:
    """``os.replace`` that waits where Windows says no for a moment.

    A virus scanner, an indexer or an editor that has ``dst`` open for a few milliseconds makes Windows refuse the
    replacement with PermissionError (WinError 5 or 32); a second try a moment later goes through. On other systems a
    PermissionError is a real one and is raised at once. (``mail.atomic_write`` does the same for its files.)
    """
    for attempt in range(25):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if os.name != "nt" or attempt >= 24:
                raise
            time.sleep(0.01 * (attempt + 1))


def atomic_write_yaml(path: Path, data: Any, width: int = sys.maxsize) -> None:
    """Atomically writes data to a YAML file via a temporary staging file.

    This is the single source of truth for atomic YAML writes. Both
    ``StateManager.persist_state`` and runner's ``Yaml.safe_atomic_write``
    delegate here to avoid duplicating the temp-file-replace pattern.

    The write goes to ``<path>.tmp`` and is then moved into place with
    ``Path.replace``, so a reader never observes a half-written file and a crash
    mid-write cannot corrupt the previous contents.
    """
    temp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        import io
        buf = io.StringIO()
        # safe_dump, like the runner's own dumper: the plain ``yaml.dump`` writes a tuple or a set the model's
        # protocol update carried in as ``!!python/tuple`` & co., which ``safe_load`` (how every reader here loads
        # the file) refuses, so the whole manifest then read back as empty.
        yaml.safe_dump(
            data, buf, allow_unicode=True,
            default_flow_style=False, sort_keys=False, width=width,
        )
        clean_yaml = buf.getvalue()
        if clean_yaml and not clean_yaml.endswith('\n'):
            clean_yaml += '\n'
        with open(temp_path, "w", encoding="utf-8", newline="\n") as f:      # newline: no CR added on Windows
            f.write(clean_yaml)
        replace_file(temp_path, path)
    except Exception as e:
        logger.error("Atomic write failed on %s: %s", path, e, exc_info=True)
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise OSError(prompts.RUNNER_ATOMIC_WRITE_FAILED.format(name=path.name, error=e)) from e


class GraphNode(BaseModel):
    """A node in the strategy approach graph."""
    id: str
    type: str


class GraphEdge(BaseModel):
    """A semantic relationship edge in the strategy approach graph."""
    source: str
    target: str
    relation: str


class ApproachGraph(BaseModel):
    """Knowledge graph representing the agent's strategy approach."""
    nodes: List[GraphNode] = Field(default_factory=list)
    edges: List[GraphEdge] = Field(default_factory=list)


class ScoreEntry(BaseModel):
    """Evaluation metrics and requirements score entry for a single strategy round.

    Accepts two formats:
    - Full:    {round, approach, requirements: {name: bool}, pass_count, all_pass}
    - Simplified: {round, verdict: "pass"|"fail", detail: <string>}

    The simplified format is auto-normalized to the full format on load.
    """
    round: int = 0
    approach: str = "unspecified"
    prior_failure: Optional[str] = None
    requirements: Dict[str, bool] = Field(default_factory=dict)
    pass_count: int = 0
    all_pass: bool = False
    approach_graph: Optional[ApproachGraph] = None
    # Optional reasoning fields. The state keeps only pass/fail per requirement,
    # so a wrong belief and a wrong implementation look identical after the fact.
    # These make the round's reasoning checkable: what it predicted, whether the
    # prediction held, which class of failure it hit, and the plan it ran. All
    # optional, so a state file written before they existed still validates.
    hypothesis: Optional[str] = None
    prediction_check: Optional[str] = None
    cause: Optional[str] = None
    plan: Optional[str] = None
    skill: Optional[str] = None
    abridged: Optional[bool] = None
    @field_validator("skill", mode="before")
    @classmethod
    def validate_skill(cls, value: Any) -> Optional[str]:
        return one_line_skill(value)
    # Simplified format fields (optional, auto-converted)
    verdict: Optional[str] = None
    detail: Optional[str] = None

    def model_post_init(self, __context: Any) -> None:
        """Normalize simplified verdict format to full format."""
        if self.verdict is not None and not self.requirements:
            is_pass = str(self.verdict).lower().strip() in ("pass", "passed", "ok", "true", "1")
            self.all_pass = is_pass
            self.pass_count = 1 if is_pass else 0
            self.requirements = {"task_complete": is_pass}
            if self.approach == "unspecified":
                self.approach = _safe_approach_text(self.detail)


class StateBlock(BaseModel):
    """The structured state data preserved across agent cognitive rounds."""
    task: Optional[str] = None
    facts: List[str] = Field(default_factory=list)
    scores: List[ScoreEntry] = Field(default_factory=list)
    debt: List[str] = Field(default_factory=list)
    open: List[str] = Field(default_factory=list)
    # Explicit closure acknowledgements for the sticky open/debt registers.
    # Entries are matched using the same normalized text used for deduplication.
    resolved: List[str] = Field(default_factory=list)
    # A genuine user-owned input that cannot be inferred. The runner surfaces
    # this explicitly instead of silently looping with an unanswerable blocker.
    user_question: Optional[str] = Field(default=None, max_length=1200)
    # Durable, cross-run rules. Unlike facts/debt/open these are ADDITIVE and are
    # written to a separate ledger, so a new session does not erase them.
    lessons: List[Any] = Field(default_factory=list)
    exit_ready: bool = False
    deadlock: bool = False


class StateManager:
    """State management service with atomic disk persistence."""

    @classmethod
    def load_state(cls) -> Dict[str, Any]:
        """Loads and parses the master JINX.yaml configuration state."""
        jinx_path = _resolve_jinx_path()
        if not jinx_path.exists():
            return {}
        try:
            with open(jinx_path, "r", encoding="utf-8") as f:
                data = load_yaml_document(f, allow_flow=True)
                return data if isinstance(data, dict) else {}
        except (yaml.YAMLError, OSError, ValueError) as e:      # ValueError: not UTF-8, or a date that cannot exist
            logger.error("Failed to read JINX.yaml at %s: %s", jinx_path, e)
            return {}

    @classmethod
    def persist_state(cls, data: Dict[str, Any]) -> None:
        """Persists the master state to JINX.yaml atomically."""
        atomic_write_yaml(_resolve_jinx_path(), data)


def _normalize_score_entry(entry: Any) -> Dict[str, Any]:
    """Normalizes a single score entry to the full ScoreEntry format.

    Handles both:
    - Full format:    {round, approach, requirements: {name: bool}, pass_count, all_pass}
    - Simplified:     {round, verdict: "pass"|"fail", detail: <string>}
    """
    if not isinstance(entry, dict):
        return entry
    entry = dict(entry)
    if "skill" in entry:
        entry["skill"] = one_line_skill(entry.get("skill"))
        if entry["skill"] is None:
            entry.pop("skill", None)

    round_number = entry.get("round")
    skill_value = entry.get("skill")
    skill_label = (
        skill_value.strip().casefold().split(" - ", 1)[0].strip()
        if isinstance(skill_value, str) else ""
    )
    closes_ladder = skill_label == "none"
    verdict_pass = str(entry.get("verdict") or "").strip().casefold() in (
        "pass", "passed", "ok", "true", "1",
    )
    stated_all_pass = entry.get("all_pass")
    all_pass = stated_all_pass if isinstance(stated_all_pass, bool) else verdict_pass
    if isinstance(round_number, int) and not isinstance(round_number, bool):
        if round_number == 1 and (not skill_value or closes_ladder):
            entry["skill"] = "task-audit - mandatory first-round task and scope audit"
        elif closes_ladder and not all_pass:
            entry["skill"] = "task-audit - requirements or verification remain unresolved"

    # Already in full format with requirements
    if entry.get("requirements") and isinstance(entry["requirements"], dict):
        return entry

    # Simplified verdict format
    verdict = entry.get("verdict")
    if verdict is not None:
        # An explicit all_pass flag is stronger than the shorthand verdict;
        # otherwise a contradictory simplified entry could close the skill
        # audit while one or more requirements are still marked as failing.
        is_pass = all_pass if isinstance(stated_all_pass, bool) else verdict_pass
        detail_value = entry.get("detail")
        approach_value = entry.get("approach")
        normalized = {
            "round": entry.get("round", 0),
            "approach": _safe_approach_text(detail_value if detail_value is not None else approach_value),
            "requirements": {"task_complete": is_pass},
            "pass_count": 1 if is_pass else 0,
            "all_pass": is_pass,
        }
        if entry.get("prior_failure"):
            normalized["prior_failure"] = entry["prior_failure"]
        if entry.get("approach_graph"):
            normalized["approach_graph"] = entry["approach_graph"]
        for field in ("hypothesis", "prediction_check", "cause", "plan", "skill"):
            value = entry.get(field)
            if value is not None and str(value).strip():
                normalized[field] = value
        return normalized

    return entry


def _normalize_state_update(update: Dict[str, Any]) -> Dict[str, Any]:
    """Normalizes the entire state update block before validation.

    Ensures all score entries are in the full ScoreEntry format so
    pydantic model_validate does not reject them.

    None-valued fields are ignored intentionally so partial updates can
    preserve existing state while still allowing explicit boolean flags like
    ``deadlock`` or ``exit_ready`` to be applied.
    """
    clean_update = {k: v for k, v in update.items() if v is not None}
    if "scores" in clean_update and isinstance(clean_update["scores"], list):
        clean_update["scores"] = [_normalize_score_entry(e) for e in clean_update["scores"]]
    return clean_update


def merge_scores(
    existing: List[Dict[str, Any]], incoming: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Merge score entries by round number instead of replacing the whole list.

    The model is asked to re-send its full score history, but it is no longer
    required to: any entry whose ``round`` already exists replaces that stored
    entry, and rounds missing from ``incoming`` are preserved. That makes a
    delta-only reply safe and removes the silent-data-loss mode where omitting a
    round permanently deleted it from disk.

    Abridged entries in the incoming model echo are read-only and never promoted
    into stored history. Entries lacking an integer ``round`` are keyed
    positionally so they survive round-trips without colliding with numbered
    entries. Unnumbered entries are emitted BEFORE the numbered history:
    ``check_exit`` reads ``scores[-1]`` as the current round, so a legacy entry
    sitting last would be mistaken for it.
    """
    merged: Dict[Any, Dict[str, Any]] = {}
    anon = 0
    for is_incoming, entries in ((False, existing or []), (True, incoming or [])):
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            if is_incoming and entry.get("abridged"):
                continue
            rnd = entry.get("round")
            if isinstance(rnd, int) and not isinstance(rnd, bool):
                key: Any = rnd
            else:
                key = ("anon", anon)
                anon += 1
            entry = dict(entry)
            entry.pop("abridged", None)
            merged[key] = entry

    numbered = sorted((k, v) for k, v in merged.items() if isinstance(k, int))
    unnumbered = [v for k, v in merged.items() if not isinstance(k, int)]
    ordered = unnumbered + [v for _, v in numbered]

    # Requirement keys are acceptance criteria for the whole task, not a menu
    # from which a later round may silently select an easier subset. Carry every
    # previously seen key forward when the current score omits it. Explicitly
    # re-scoring a key is still allowed and updates its verdict. This also makes
    # delta-only score updates safe.
    known_requirements: Dict[str, bool] = {}
    for entry in ordered:
        requirements = entry.get("requirements")
        if not isinstance(requirements, dict):
            continue
        combined = dict(known_requirements)
        combined.update(requirements)
        entry["requirements"] = combined
        if combined:
            entry["pass_count"] = sum(1 for value in combined.values() if bool(value))
            entry["all_pass"] = all(bool(value) for value in combined.values())
        else:
            entry["pass_count"] = 0
            entry["all_pass"] = False
        known_requirements = combined
    return ordered


def normalize_text_list(items: List[str], cap: int = 0, item_chars: Optional[int] = None) -> List[str]:
    """Deduplicate a prose list, preserving order, then apply an optional cap.

    ``facts`` is curated working memory and is replaced by the model's list.
    ``open`` and ``debt`` are merged as sticky obligation registers by
    :func:`merge_state`; they are not replaced here. Near-duplicate entries
    collapse to one, and ``facts`` is capped, oldest dropped first.

    Duplicate detection ignores case and punctuation and normalizes runs of
    whitespace, but preserves word boundaries ("deploy key" != "deploykey").
    """
    out: List[str] = []
    seen = set()
    for raw in items or []:
        if not isinstance(raw, str):
            raw = str(raw)
        text = raw.strip()
        if not text:
            continue
        limit = TEXT_ITEM_CHARS if item_chars is None else item_chars
        marker_prefix, marker_suffix = prompts.TEXT_ITEM_TRUNCATED.split("%d", 1)
        marker_head, marker_found, marker_tail = text.rpartition(marker_prefix)
        already_truncated = bool(
            marker_found and marker_tail.endswith(marker_suffix)
            and marker_tail[:-len(marker_suffix)].isdigit()
        )
        if limit > 0 and len(text) > limit and not already_truncated:
            cut = len(text) - limit
            text = text[:limit] + prompts.TEXT_ITEM_TRUNCATED % cut
        # Normalize the stored representation, not the pre-truncation input.
        # Otherwise a long item changes identity each time it is merged and can
        # reappear as a duplicate on every subsequent round.
        norm = _normalize_fact(text)
        if norm in seen:
            continue
        seen.add(norm)
        out.append(text)
    if cap and len(out) > cap:
        logger.debug("text list cap %d dropped %d oldest entries", cap, len(out) - cap)
        out = out[-cap:]
    return out


def _normalize_fact(text: str) -> str:
    """Normalizes a fact for near-duplicate detection.

    Case and punctuation are ignored and whitespace is collapsed, but
    whitespace between words remains significant.
    """
    lowered = text.lower()
    stripped = "".join(ch for ch in lowered if ch.isalnum() or ch.isspace())
    return " ".join(stripped.split())


def read_jinx() -> Dict[str, Any]:
    """Reads and parses the JINX state manifest file."""
    return StateManager.load_state()


def write_jinx(data: Dict[str, Any]) -> None:
    """Serializes the configuration dictionary to JINX.yaml on disk.

    Raises OSError if persistence fails.
    """
    StateManager.persist_state(data)


# A rejection reason names at most this many failing fields and quotes at most
# this many characters of each received value, so one bad block cannot make the
# diagnostic larger than the state it is about.
REASON_MAX_FIELDS: int = 3
REASON_INPUT_CHARS: int = 40


def _error_path(loc: Any, prefix: str = "") -> str:
    """Renders a pydantic location the way the model wrote it: state.scores[0].all_pass."""
    path = prefix
    for part in loc or ():
        if isinstance(part, int):
            path += "[%d]" % part
        else:
            path += ("." if path else "") + str(part)
    return path or "state"


def _describe_validation_error(exc: Exception, prefix: str = "") -> str:
    """Names the failing fields of a rejected block, for the model.

    ``str(exc)`` of a pydantic error is a multi-line report whose first line is
    only a count ("2 validation errors for StateBlock"). Reporting that line told
    the model its block was wrong but never where, so the next attempt could only
    guess. This names up to ``REASON_MAX_FIELDS`` fields with what was wrong and a
    clipped quote of what was received. Anything that is not a pydantic error
    falls back to the exception's first line.
    """
    try:
        errors = exc.errors()  # type: ignore[attr-defined]
    except Exception:
        errors = []
    if not errors:
        lines = str(exc).strip().splitlines()
        return (lines[0] if lines else prompts.STATE_REASON_UNKNOWN)[:200]

    parts: List[str] = []
    for err in errors[:REASON_MAX_FIELDS]:
        got = repr(err.get("input"))
        if len(got) > REASON_INPUT_CHARS:
            got = got[:REASON_INPUT_CHARS] + "..."
        parts.append(
            prompts.STATE_FIELD_ERROR
            % (_error_path(err.get("loc"), prefix), err.get("msg") or "invalid", got)
        )
    if len(errors) > REASON_MAX_FIELDS:
        parts.append(prompts.STATE_FIELD_ERRORS_MORE % (len(errors) - REASON_MAX_FIELDS))
    return "; ".join(parts)


# Keys the runner keeps inside ``protocol.loop`` next to the model's own ``min``.
# ``agent_set`` marks a ``min`` that came from the model, not from a person, and
# ``config_min`` remembers the configured value that sizing replaced. They are
# written only by ``_apply_protocol``; a block that names them is not believed.
AGENT_SET_KEY: str = "agent_set"
CONFIG_MIN_KEY: str = "config_min"


def is_count(value: Any) -> bool:
    """True for a plain integer. ``bool`` is an ``int`` in Python and is not a count."""
    return isinstance(value, int) and not isinstance(value, bool)


def _apply_protocol(jinx: Dict[str, Any], update: Dict[str, Any]) -> None:
    """Merges the model's ``protocol`` section into the manifest, one level deep.

    ``loop`` is merged key by key: a plain ``dict.update`` replaced the whole
    mapping, so a block that sent only ``loop.min`` erased every other loop
    setting, and a ``protocol`` that was not a mapping raised in the middle of a
    round. A section that is the wrong shape is ignored rather than trusted.

    A ``loop.min`` written here is marked ``agent_set``. That is what lets the
    runner tell the model's sizing from a value a person configured: sizing is
    ratcheted so it can only grow, and it is discarded when the next task starts
    instead of leaking into it. A configured value it replaces is kept as
    ``config_min`` so that discarding it restores the configuration.
    """
    protocol = jinx.get("protocol")
    if not isinstance(protocol, dict):
        protocol = {}
        jinx["protocol"] = protocol
    for key, value in update.items():
        if key != "loop":
            protocol[key] = value
            continue
        if not isinstance(value, dict):
            continue
        loop = protocol.get("loop")
        if not isinstance(loop, dict):
            loop = {}
            protocol["loop"] = loop
        sent = {k: v for k, v in value.items() if k not in (AGENT_SET_KEY, CONFIG_MIN_KEY)}
        other = {k: v for k, v in sent.items() if k != "min"}
        loop.update(other)
        if "min" in sent:
            sent_min = sent.get("min")
            # `bool` is a Python `int`, but not a count. An invalid `min` is
            # ignored atomically: it cannot overwrite a valid value, mark
            # sizing as agent-set, or leave a `config_min` restore key behind.
            if is_count(sent_min):
                if not loop.get(AGENT_SET_KEY) and is_count(loop.get("min")):
                    loop[CONFIG_MIN_KEY] = loop["min"]
                loop[AGENT_SET_KEY] = True
                loop["min"] = sent_min


def merge_state(
    jinx: Dict[str, Any], update: Dict[str, Any],
    diagnostics: Optional[List[str]] = None,
    outcome: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Merges a parsed update block back into the JINX manifest state.

    Automatically normalizes simplified score formats (verdict/detail)
    to the full ScoreEntry format before validation.

    Scores are merged by round number, facts are curated and the open/debt
    obligation registers are sticky unless explicitly resolved, so a reply
    carrying only the current round cannot erase unfinished work. When
    validation fails the previous state is kept AND the reason is appended to
    ``diagnostics`` so the caller can tell the model why its block was dropped —
    previously the rejection was logged and then invisible.

    ``outcome``, when supplied, receives ``{"applied": bool}``. Callers that act
    on ``exit_ready``/``deadlock`` MUST consult it: those flags are only
    trustworthy once the whole block has passed validation, and honouring them
    from a rejected block would let a malformed response terminate the loop or
    claim success on stale state.
    """
    path_prefix = ""
    protocol_update: Optional[Dict[str, Any]] = None
    if "state" in update and isinstance(update["state"], dict):
        path_prefix = "state"
        # The protocol section is merged into the jinx top-level so that
        # _resolve_min_rounds can read it, but only AFTER the block has been
        # validated (below). Merging it here let a block that was then rejected
        # still change the round count, although everything else in it was dropped.
        if isinstance(update.get("protocol"), dict):
            protocol_update = update["protocol"]
        update = update["state"]

    # Normalize before validation — handles verdict/detail -> all_pass/requirements
    update = _normalize_state_update(update)

    try:
        validated_block = StateBlock.model_validate(update)
        validated_dict = validated_block.model_dump(exclude_none=True)
    except Exception as e:
        logger.error("State validation failed: %s. Rejecting update.", e)
        if diagnostics is not None:
            diagnostics.append(
                prompts.STATE_BLOCK_REJECTED
                % (type(e).__name__, _describe_validation_error(e, path_prefix))
            )
        if outcome is not None:
            outcome["applied"] = False
            outcome["error"] = str(e)
        return jinx

    if outcome is not None:
        outcome["applied"] = True

    if protocol_update:
        _apply_protocol(jinx, protocol_update)

    s: Dict[str, Any] = jinx.setdefault("state", {})

    # Lessons are durable and cross-run, so they are deliberately NOT written
    # into the state block: ``_init_new_session`` resets this dict when a new
    # task starts, and re-sending them here would cost tokens every round for
    # no reason. They are handed to the caller to persist in the ledger.
    if "lessons" in update:
        if outcome is not None:
            outcome["lessons"] = update.get("lessons")
        else:
            update = {k: v for k, v in update.items() if k != "lessons"}

    for key in ("task",):
        if key in update and key in validated_dict:
            s[key] = validated_dict[key]

    if "scores" in update and "scores" in validated_dict:
        merged = merge_scores(s.get("scores") or [], validated_dict["scores"])
        s["scores"] = merged
        if diagnostics is not None:
            stored = len(s.get("scores") or [])
            sent = len(validated_dict["scores"] or [])
            if stored > sent:
                diagnostics.append(
                    prompts.STATE_SCORES_MERGED
                    % (stored, "y" if stored == 1 else "ies", sent, stored - sent)
                )

    # `facts` remains curated working memory, but `open` and `debt` are
    # obligation registers: omissions and empty lists must not erase unfinished
    # work. A model can close an item only by repeating its exact text in
    # `resolved`; this keeps forgotten work visible without making it permanent.
    if "facts" in update and "facts" in validated_dict:
        s["facts"] = normalize_text_list(validated_dict["facts"] or [], cap=FACTS_CAP)
    if "user_question" in update:
        s["user_question"] = str(validated_dict.get("user_question") or "").strip() or None

    resolved = set()
    if "resolved" in update:
        raw_resolved = validated_dict.get("resolved") or []
        for item in normalize_text_list(
            raw_resolved, item_chars=OBLIGATION_ITEM_CHARS,
        ):
            resolved.add(_normalize_fact(item))
        # Older releases truncated open/debt entries at TEXT_ITEM_CHARS. Build
        # that legacy fingerprint from the untruncated acknowledgement so the
        # original removed-character count is preserved even for very long items.
        for raw in raw_resolved:
            original = str(raw or "").strip()
            if len(original) > TEXT_ITEM_CHARS:
                legacy = (
                    original[:TEXT_ITEM_CHARS]
                    + prompts.TEXT_ITEM_TRUNCATED % (len(original) - TEXT_ITEM_CHARS)
                )
                resolved.add(_normalize_fact(legacy))
    for key in ("debt", "open"):
        if key not in update and not resolved:
            continue
        prior = s.get(key) if isinstance(s.get(key), list) else []
        incoming = validated_dict.get(key) if key in update else []
        combined = normalize_text_list(
            list(prior) + list(incoming or []), item_chars=OBLIGATION_ITEM_CHARS,
        )
        s[key] = [item for item in combined if _normalize_fact(item) not in resolved]

    if "scores" in s and isinstance(s["scores"], list) and len(s["scores"]) > 5:
        for entry in s["scores"][:-5]:
            if isinstance(entry, dict):
                entry.pop("prior_failure", None)
                entry.pop("hypothesis", None)
                entry.pop("plan", None)

    if "exit_ready" in update:
        s["exit_ready"] = validated_block.exit_ready
    if "deadlock" in update:
        s["deadlock"] = validated_block.deadlock
    return jinx
