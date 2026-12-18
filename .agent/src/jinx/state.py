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
import re
from pathlib import Path
import sys
from typing import Any, Dict, List, Literal, Optional
import yaml

from .yamlutil import load_yaml_document
from .fileops import replace_file, staging_path
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from . import prompts
from .config import (
    AGENT_DIR, FACTS_CAP, TEXT_ITEM_CHARS,
    STATE_REASON_MAX_FIELDS as REASON_MAX_FIELDS,
    STATE_REASON_INPUT_CHARS as REASON_INPUT_CHARS,
    STATE_MAX_TASK_PHASES,
)

logger = logging.getLogger("jinx.state")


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



def atomic_write_yaml(path: Path, data: Any, width: int = sys.maxsize) -> None:
    """Atomically writes data to a YAML file via a temporary staging file.

    Used for state, knowledge, and lesson documents.
    The runner keeps its specialized Dumper for model-facing IPC formatting, but
    shares the same low-level Windows-safe replace operation through ``fileops``.

    The write goes to ``<path>.tmp`` and is then atomically replaced into place,
    so a reader never observes a half-written document.
    """
    temp_path = staging_path(path)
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
        logger.error(prompts.LOG_MESSAGES['runner.atomic_write_s_s'], path, e, exc_info=True)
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
    # Score rounds are protocol counters, not coercible labels: bool and numeric
    # strings can otherwise masquerade as real prior rounds in check_exit().
    round: int = Field(default=0, ge=0, strict=True)
    approach: str = "unspecified"
    prior_failure: Optional[str] = None
    requirements: Dict[str, bool] = Field(default_factory=dict)

    @field_validator("requirements", mode="before")
    @classmethod
    def _requirements_literal_bools(cls, value: Any) -> Any:
        """Keep score evidence literal; bool coercion would turn 1/"yes" into a pass."""
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise ValueError(prompts.ERROR_MESSAGES['state.requirement_names_must_be_strings'])
            if any(type(result) is not bool for result in value.values()):
                raise ValueError(prompts.ERROR_MESSAGES['state.requirement_results_must_be_literal_booleans'])
        return value

    pass_count: int = 0
    # This flag participates directly in the exit gate. Pydantic's normal bool
    # coercion would accept 1 and "yes" as a successful verdict.
    all_pass: bool = Field(default=False, strict=True)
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
    abridged: Optional[bool] = None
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


class TaskPhase(BaseModel):
    """One verifiable phase in a single-session task plan.

    This is deliberately part of the existing run state, rather than a second
    filesystem queue. The editor/runner still drives one session; the model
    advances at most one phase at a time and records direct evidence on closure.
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=32, pattern=r"^[a-z][a-z0-9_-]*$")
    title: str = Field(min_length=1, max_length=180)
    acceptance: List[str] = Field(min_length=1, max_length=5)
    depends_on: List[str] = Field(default_factory=list, max_length=STATE_MAX_TASK_PHASES - 1)
    status: Literal["pending", "in_progress", "completed", "blocked", "cancelled"] = "pending"
    evidence: str = Field(default="", max_length=1000)

    @field_validator("title")
    @classmethod
    def nonblank_title(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError(prompts.ERROR_MESSAGES["state.phase_title_blank"])
        return value

    @field_validator("acceptance")
    @classmethod
    def valid_acceptance(cls, value: List[str]) -> List[str]:
        normalized = []
        for item in value:
            if not isinstance(item, str) or not item.strip() or len(item) > 240:
                raise ValueError(prompts.ERROR_MESSAGES["state.phase_acceptance_invalid"])
            normalized.append(item.strip())
        if len({item.casefold() for item in normalized}) != len(normalized):
            raise ValueError(prompts.ERROR_MESSAGES["state.phase_acceptance_duplicate"])
        return normalized

    @field_validator("depends_on")
    @classmethod
    def valid_dependencies(cls, value: List[str]) -> List[str]:
        if any(not isinstance(item, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", item) for item in value):
            raise ValueError(prompts.ERROR_MESSAGES["state.phase_dependencies_invalid"])
        if len(set(value)) != len(value):
            raise ValueError(prompts.ERROR_MESSAGES["state.phase_dependencies_duplicate"])
        return value

    @field_validator("evidence")
    @classmethod
    def normalize_evidence(cls, value: str) -> str:
        return value.strip()


class StateBlock(BaseModel):
    """The structured state data preserved across agent cognitive rounds."""
    task: Optional[str] = None
    # Ordered, bounded work plan for a single agent. Swarm work uses the shared
    # protocol.split DAG instead, so one task is never represented in two queues.
    phases: List[TaskPhase] = Field(
        default_factory=list, min_length=2, max_length=STATE_MAX_TASK_PHASES
    )
    facts: List[str] = Field(default_factory=list)
    scores: List[ScoreEntry] = Field(default_factory=list)
    debt: List[str] = Field(default_factory=list)
    open: List[str] = Field(default_factory=list)
    # Durable, cross-run rules. Unlike facts/debt/open these are ADDITIVE and are
    # written to a separate ledger, so a new session does not erase them.
    lessons: List[Any] = Field(default_factory=list)
    exit_ready: bool = False
    deadlock: bool = False

    @field_validator("exit_ready", "deadlock", mode="before")
    @classmethod
    def strict_control_flag(cls, value: Any) -> Any:
        """Reject quoted or numeric flags instead of coercing them to True.

        Pydantic's bool coercion accepts ``"yes"``, ``"on"`` and ``1``, so a typo
        in a hand-written terminal block could mark a run ready to exit while the
        rest of the block looked valid. These two flags alone decide termination;
        an ambiguous value must invalidate the whole block and surface a diagnostic.
        """
        if value is None or isinstance(value, bool):
            return value
        raise ValueError(
            prompts.ERROR_MESSAGES["state.control_flag_must_be_bool"]
        )

    @model_validator(mode="after")
    def validate_phase_graph(self) -> "StateBlock":
        phases = self.phases
        if not phases:
            return self
        by_id = {phase.id: phase for phase in phases}
        if len(by_id) != len(phases):
            raise ValueError(prompts.ERROR_MESSAGES["state.phase_ids_duplicate"])
        dependents: Dict[str, List[str]] = {phase.id: [] for phase in phases}
        indegree = {phase.id: len(phase.depends_on) for phase in phases}
        for phase in phases:
            for dependency in phase.depends_on:
                if dependency not in by_id:
                    raise ValueError(
                        prompts.ERROR_MESSAGES["state.phase_dependency_missing"].format(
                            phase_id=phase.id, dependency=dependency
                        )
                    )
                if dependency == phase.id:
                    raise ValueError(prompts.ERROR_MESSAGES["state.phase_dependency_self"].format(phase_id=phase.id))
                dependents[dependency].append(phase.id)
        ready = [phase.id for phase in phases if indegree[phase.id] == 0]
        visited = 0
        while ready:
            current = ready.pop()
            visited += 1
            for child in dependents[current]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
        if visited != len(phases):
            raise ValueError(prompts.ERROR_MESSAGES["state.phase_dependency_cycle"])

        active = [phase for phase in phases if phase.status == "in_progress"]
        if len(active) > 1:
            raise ValueError(prompts.ERROR_MESSAGES["state.phase_concurrent_active"])
        for phase in phases:
            dependency_states = [by_id[dep].status for dep in phase.depends_on]
            if phase.status in ("in_progress", "completed") and any(
                status != "completed" for status in dependency_states
            ):
                raise ValueError(
                    prompts.ERROR_MESSAGES["state.phase_dependency_incomplete"].format(
                        phase_id=phase.id
                    )
                )
            if phase.status in ("completed", "blocked", "cancelled") and not phase.evidence:
                raise ValueError(
                    prompts.ERROR_MESSAGES["state.phase_evidence_required"].format(
                        status=phase.status, phase_id=phase.id
                    )
                )
        return self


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
            logger.error(prompts.LOG_MESSAGES['state.read_jinx_yaml_at'], jinx_path, e)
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
    # Already in full format with requirements. Keep pass_count/all_pass truthful
    # before validation: an entry that claims all requirements passed while one of
    # them is false used to be stored verbatim, leaving contradictory state on disk
    # even though ``check_exit`` would refuse to terminate on it. Recomputing the
    # count and forcing ``all_pass`` down for a failed requirement makes the stored
    # entry match the requirement map without ever upgrading a ``False`` to a pass
    # (a model may still mark the round failed for work outside the named map).
    if entry.get("requirements") and isinstance(entry["requirements"], dict):
        requirements = entry["requirements"]
        passed = sum(value is True for value in requirements.values())
        entry["pass_count"] = passed
        if passed != len(requirements):
            entry["all_pass"] = False
        return entry

    # Simplified verdict format
    verdict = entry.get("verdict")
    if verdict is not None:
        is_pass = str(entry.get("verdict") or "").strip().casefold() in (
            "pass", "passed", "ok", "true", "1",
        )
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
        for field in ("hypothesis", "prediction_check", "cause", "plan"):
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
    return unnumbered + [v for _, v in numbered]


def normalize_text_list(items: List[str], cap: int = 0, item_chars: Optional[int] = None) -> List[str]:
    """Deduplicate a prose list, preserving order, then apply an optional cap.

    ``facts``, ``debt`` and ``open`` are curated working memory: the model sends
    the list it wants to keep, so they are replaced rather than accumulated —
    otherwise a wrong belief could never be retracted. What this fixes is the
    growth problem, not the ownership problem: near-duplicate entries collapse to
    one, and ``facts`` (re-sent every round, so the dominant per-round cost in a
    long task) is capped, oldest dropped first.

    Duplicate detection ignores case, punctuation and whitespace, so
    "Doesn't work." and "doesnt work" collapse into a single entry.
    """
    out: List[str] = []
    seen = set()
    for raw in items or []:
        if not isinstance(raw, str):
            raw = str(raw)
        text = raw.strip()
        if not text:
            continue
        norm = _normalize_fact(text)
        if norm in seen:
            continue
        limit = TEXT_ITEM_CHARS if item_chars is None else item_chars
        if limit > 0 and len(text) > limit:
            cut = len(text) - limit
            text = text[:limit] + prompts.TEXT_ITEM_TRUNCATED % cut
        seen.add(norm)
        out.append(text)
    if cap and len(out) > cap:
        logger.debug(prompts.LOG_MESSAGES['state.text_list_cap_d'], cap, len(out) - cap)
        out = out[-cap:]
    return out


def _normalize_fact(text: str) -> str:
    """Normalizes a fact for near-duplicate detection.

    Case, punctuation and whitespace are ignored, so "Doesn't work." and
    "doesnt work" collapse to one entry.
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


def _validate_phase_progression(existing: Any, proposed: List[TaskPhase]) -> None:
    """Validate state transitions for the durable, append-only single-agent plan.

    A phase is a small work contract, not free-form progress prose. Once a plan
    exists every phase remains represented until the run ends; obsolete work is
    explicitly cancelled with a reason instead of disappearing from history.
    The acceptance contract becomes immutable when work starts.
    """
    if existing is None or existing == []:
        return
    if not isinstance(existing, list):
        raise ValueError(prompts.ERROR_MESSAGES["state.phase_plan_malformed"])
    try:
        previous_block = StateBlock.model_validate({"phases": existing})
    except Exception as exc:
        raise ValueError(prompts.ERROR_MESSAGES["state.phase_plan_malformed"]) from exc
    previous: Dict[str, Dict[str, Any]] = {
        phase.id: phase.model_dump() for phase in previous_block.phases
    }
    current = {phase.id: phase for phase in proposed}
    if set(previous) - set(current):
        missing = sorted(set(previous) - set(current))
        raise ValueError(
            prompts.ERROR_MESSAGES["state.phase_plan_remove_forbidden"].format(
                phase_ids=", ".join(missing)
            )
        )

    terminal = {"completed", "cancelled"}
    for phase_id, old in previous.items():
        new = current[phase_id]
        old_status = old.get("status", "pending")
        old_contract = (old.get("title"), old.get("acceptance"), old.get("depends_on", []))
        new_contract = (new.title, new.acceptance, new.depends_on)

        if old_status in terminal:
            if new.status != old_status or new_contract != old_contract or new.evidence != old.get("evidence", ""):
                raise ValueError(prompts.ERROR_MESSAGES["state.phase_terminal_immutable"].format(phase_id=phase_id))
            continue

        if old_status == "in_progress" and new.status == "pending":
            raise ValueError(prompts.ERROR_MESSAGES["state.phase_started_reset"].format(phase_id=phase_id))
        if old_status == "pending" and new.status == "completed":
            raise ValueError(prompts.ERROR_MESSAGES["state.phase_pending_complete"].format(phase_id=phase_id))
        if old_status == "blocked" and new.status == "pending":
            raise ValueError(prompts.ERROR_MESSAGES["state.phase_blocked_reset"].format(phase_id=phase_id))
        if old_status == "blocked" and new.status == "completed":
            raise ValueError(prompts.ERROR_MESSAGES["state.phase_blocked_complete"].format(phase_id=phase_id))

        if old_status in ("in_progress", "blocked") and new_contract != old_contract:
            raise ValueError(prompts.ERROR_MESSAGES["state.phase_contract_immutable"].format(phase_id=phase_id))

    for phase in proposed:
        if phase.id not in previous and phase.status != "pending":
            raise ValueError(prompts.ERROR_MESSAGES["state.phase_new_not_pending"].format(phase_id=phase.id))


def merge_state(
    jinx: Dict[str, Any], update: Dict[str, Any],
    diagnostics: Optional[List[str]] = None,
    outcome: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Merges a parsed update block back into the JINX manifest state.

    Automatically normalizes simplified score formats (verdict/detail)
    to the full ScoreEntry format before validation.

    Scores are merged by round number and prose lists are deduplicated, so a
    reply that carries only the current round cannot destroy history. When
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

    if outcome is not None:
        outcome.pop("phase_gate_blocked", None)
        outcome.pop("phase_state_invalid", None)
        outcome.pop("applied", None)
        outcome.pop("error", None)

    try:
        validated_block = StateBlock.model_validate(update)
        existing_state = jinx.get("state") if isinstance(jinx.get("state"), dict) else {}
        stored_protocol = jinx.get("protocol") if isinstance(jinx.get("protocol"), dict) else {}
        effective_split = (
            protocol_update.get("split")
            if isinstance(protocol_update, dict) and "split" in protocol_update
            else stored_protocol.get("split")
        )
        effective_phases = update.get("phases", existing_state.get("phases"))
        if effective_split is not None and effective_phases:
            raise ValueError(prompts.ERROR_MESSAGES["state.phase_split_conflict"])
        if "phases" in update:
            _validate_phase_progression(existing_state.get("phases"), validated_block.phases)
        validated_dict = validated_block.model_dump(exclude_none=True)
    except Exception as e:
        logger.error(prompts.LOG_MESSAGES['state.state_validation_s_rejecting'], e)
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

    # A parsed manifest may contain a non-mapping state value. The incoming
    # block is now fully validated, so recover the state container before
    # applying it instead of letting setdefault return the malformed value.
    s = jinx.get("state")
    if not isinstance(s, dict):
        s = {}
        jinx["state"] = s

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

    if "phases" in update and "phases" in validated_dict:
        s["phases"] = validated_dict["phases"]

    # facts/debt/open are curated working memory: the model's list wins, but
    # duplicates collapse and facts are capped so the per-round cost stays flat.
    for key, cap in (("facts", FACTS_CAP), ("debt", 0), ("open", 0)):
        if key in update and key in validated_dict:
            s[key] = normalize_text_list(validated_dict[key] or [], cap=cap)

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

    # An explicit phase plan is also an exit invariant. Enforce it after the
    # model's flags are merged so no caller can accept exit_ready while required
    # phases remain pending, active or blocked. Swarm runs use protocol.split
    # and do not duplicate that queue in this state field.
    if "phases" in s:
        effective_phases = s.get("phases")
        if not isinstance(effective_phases, list):
            s["exit_ready"] = False
            if diagnostics is not None:
                diagnostics.append(prompts.PHASES_STATE_INVALID)
            if outcome is not None:
                outcome["phase_state_invalid"] = True
        elif effective_phases:
            try:
                checked_phases = StateBlock.model_validate({"phases": effective_phases}).phases
            except Exception:
                s["exit_ready"] = False
                if diagnostics is not None:
                    diagnostics.append(prompts.PHASES_STATE_INVALID)
                if outcome is not None:
                    outcome["phase_state_invalid"] = True
            else:
                unfinished = [
                    phase.id for phase in checked_phases
                    if phase.status not in ("completed", "cancelled")
                ]
                if unfinished:
                    s["exit_ready"] = False
                    if diagnostics is not None:
                        diagnostics.append(
                            prompts.PHASES_NOT_FINISHED % ", ".join(unfinished[:8])
                        )
                    if outcome is not None:
                        outcome["phase_gate_blocked"] = True
    return jinx
