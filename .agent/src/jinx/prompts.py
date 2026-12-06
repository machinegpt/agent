# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# Use of this software is governed by the JINX End User License Agreement.
"""Runtime prompt catalog loader and small rendering helpers.

All model-facing instructions, CLI wording, alerts, errors, skill text and
message templates are defined in the adjacent ``prompts.yaml``. This Python
module preserves the existing import API while keeping executable rendering
logic separate from editable text data.
"""

from copy import deepcopy
from pathlib import Path
from string import Formatter
from typing import Any, Dict, List, Optional, Tuple

from .config import REPEAT_CALL_HARD
from .package_data import PackageDataError, _reject_recursive_aliases, load_package_yaml

PROMPTS_PATH = Path(__file__).with_name("prompts.yaml")
_PROMPT_DOCUMENT = load_package_yaml(PROMPTS_PATH, expected_format="jinx-prompts")


# These exports are public compatibility names, but their YAML ownership is
# intentional: keeping errors out of the CLI catalog and operational notices out
# of generic runtime templates makes the source tree navigable for maintainers.
_CATALOG_EXPORT_GROUPS = {
    "LOG_MESSAGES": "logging",
    "CLI_TEXT": "cli",
    "CLI_PROGRAMS": "cli",
    "ERROR_MESSAGES": "errors",
    "BUILTIN_SKILLS": "skills",
    "DOCTOR_TEXT": "doctor",
    "RUNTIME_NOTICES": "alerts",
    "INSTALL_TEXT": "install",
}


def _validate_catalog_ownership(catalogs: Dict[str, Any]) -> None:
    """Reject message catalogs placed under the wrong domain in prompts.yaml."""
    locations: Dict[str, List[str]] = {}
    for group, entries in catalogs.items():
        if not isinstance(entries, dict):
            continue
        for export_name in entries:
            locations.setdefault(export_name, []).append(group)

    for export_name, expected_group in _CATALOG_EXPORT_GROUPS.items():
        actual = locations.get(export_name, [])
        if actual != [expected_group]:
            rendered = ", ".join(actual) if actual else "missing"
            raise PackageDataError(
                "prompt catalog %s must be defined exactly once under catalogs.%s (found %s)"
                % (export_name, expected_group, rendered)
            )


def validate_prompt_document(document: Dict[str, Any]) -> None:
    """Validate prompt catalog structure before exposing any runtime exports."""
    _reject_recursive_aliases(document, source="prompts.yaml")
    expected_root = {"schema_version", "format", "description", "templates", "catalogs"}
    if not isinstance(document, dict) or set(document) != expected_root:
        raise PackageDataError("prompts.yaml has an invalid root schema")
    if document.get("format") != "jinx-prompts" or type(document.get("schema_version")) is not int or document["schema_version"] != 1:
        raise PackageDataError("prompts.yaml has an unsupported format or schema")
    description = document.get("description")
    if not isinstance(description, str) or not description.strip():
        raise PackageDataError("prompts.yaml needs a description")

    exported: set[str] = set()

    def validate_template(value: Any, path: str, format_depth: int = 0) -> None:
        if format_depth > 8:
            raise PackageDataError("prompt template %s exceeds nested format-spec depth" % path)
        if isinstance(value, str):
            if "\x00" in value:
                raise PackageDataError("prompt template %s contains a NUL character" % path)
            try:
                for _literal, _field, format_spec, conversion in Formatter().parse(value):
                    if conversion not in (None, "s", "r", "a"):
                        raise PackageDataError("prompt template %s uses an invalid format conversion" % path)
                    if format_spec:
                        validate_template(format_spec, path + ".format_spec", format_depth + 1)
            except PackageDataError:
                raise
            except ValueError as exc:
                raise PackageDataError("prompt template %s has invalid format syntax: %s" % (path, exc)) from exc
            return
        if isinstance(value, dict):
            for key, child in value.items():
                if not isinstance(key, (str, int)) or isinstance(key, bool):
                    raise PackageDataError("prompt template %s has an invalid mapping key" % path)
                validate_template(child, "%s.%s" % (path, key), format_depth)
            return
        raise PackageDataError("prompt template %s must contain text or a text mapping" % path)

    catalogs = document.get("catalogs")
    if isinstance(catalogs, dict):
        _validate_catalog_ownership(catalogs)

    for section in ("templates", "catalogs"):
        groups = document.get(section)
        if not isinstance(groups, dict) or not groups:
            raise PackageDataError("prompts.yaml section %s must be a non-empty mapping" % section)
        for group_name, entries in groups.items():
            if not isinstance(group_name, str) or not group_name.isidentifier() or group_name.lower() != group_name:
                raise PackageDataError("invalid prompt group name in %s" % section)
            if not isinstance(entries, dict) or not entries:
                raise PackageDataError("prompts.yaml %s group %s must be a non-empty mapping" % (section, group_name))
            for name, value in entries.items():
                if not isinstance(name, str) or not name.isidentifier() or not name.isupper():
                    raise PackageDataError("invalid prompt export name in %s.%s" % (section, group_name))
                if name in exported:
                    raise PackageDataError("duplicate prompt export %s" % name)
                exported.add(name)
                if section == "templates":
                    validate_template(value, "%s.%s.%s" % (section, group_name, name))
                else:
                    if not isinstance(value, dict) or not value:
                        raise PackageDataError("prompt catalog %s must be a non-empty string mapping" % name)
                    if not all(
                        isinstance(key, str) and isinstance(item, str)
                        and "\x00" not in key and "\x00" not in item
                        for key, item in value.items()
                    ):
                        raise PackageDataError(
                            "prompt catalog %s must map NUL-free string keys to NUL-free string values"
                            % name
                        )
                    for key, item in value.items():
                        validate_template(item, "%s.%s.%s.%s" % (section, group_name, name, key))


validate_prompt_document(_PROMPT_DOCUMENT)


def _publish_prompt_groups(section: str) -> None:
    groups = _PROMPT_DOCUMENT[section]
    for entries in groups.values():
        for name, value in entries.items():
            if name in globals():
                raise PackageDataError("duplicate prompt export %s" % name)
            globals()[name] = deepcopy(value)


_publish_prompt_groups("templates")
_publish_prompt_groups("catalogs")

def project_instruction_block() -> str:
    """Return the canonical editor-host contract installed into CLAUDE/AGENTS/GEMINI."""
    return PROJECT_RULES_BLOCK

def claude_skill(python: str = "python", shell: str = "bash") -> str:
    """Render the Claude Code /jinx skill from canonical YAML fragments."""
    head = RENDER_CLAUDE_HEADER % JINX_SKILL_DESCRIPTION
    if shell == "powershell":
        return (
            head
            + RENDER_CLAUDE_POWERSHELL_FRONTMATTER % python
            + RENDER_CLAUDE_POWERSHELL_BODY % python
            + HOST_SWARM_GUIDANCE
        )
    return (
        head
        + RENDER_CLAUDE_BASH_FRONTMATTER % python
        + RENDER_CLAUDE_BASH_BODY % python
        + HOST_SWARM_GUIDANCE
    )

def agents_skill(python: str = "python", shell: str = "bash") -> str:
    """Render the shell-driven /jinx skill from canonical YAML fragments."""
    command_template = RENDER_AGENTS_COMMAND_POWERSHELL if shell == "powershell" else RENDER_AGENTS_COMMAND_BASH
    return (
        RENDER_AGENTS_HEADER % JINX_SKILL_DESCRIPTION
        + command_template % python
        + RENDER_AGENTS_ARGS
        + RENDER_AGENTS_LOOP
        + HOST_SWARM_GUIDANCE
    )

def skill_readiness_context(agent: str) -> str:
    """Render the shared skill gate context without defining wording in runtime modules."""
    owner = str(agent or "single").strip() or "single"
    return SKILL_READINESS_CONTEXT.format(owner=owner)

def note_name_list(names: List[str], limit: int) -> str:
    """Up to ``limit`` quoted names, saying so when the list was cut.

    Used where the note is the only place the model learns the list is partial.
    """
    shown = ", ".join("'%s'" % name for name in names[:limit])
    if len(names) > limit:
        shown += NOTE_MORE_ITEMS % (len(names) - limit)
    return shown

def note_name_list_plain(names: List[str], limit: int) -> str:
    """Up to ``limit`` quoted names, with no mention of what was left out.

    Kept separate from ``note_name_list`` because the notes that use this one
    already name a count or a bound in the same sentence, so announcing the cut
    would double-count; the behaviour is preserved rather than unified.
    """
    return ", ".join("'%s'" % name for name in names[:limit])

def note_calibration(hit: int, miss: int, partial: int, checked: int, rate: int) -> str:
    """Render the model's calibration record using centrally defined wording."""
    note = RENDER_NOTE_CALIBRATION_RECORD % (hit, miss, partial, checked, rate)
    return note + (RENDER_NOTE_CALIBRATION_MISS if miss > hit else RENDER_NOTE_CALIBRATION_HIT)

def note_deadlock_risk(items: List[Tuple[str, int]]) -> str:
    """Render imminent deadlock clusters."""
    body = "; ".join(RENDER_NOTE_DEADLOCK_ITEM % (req, clusters) for req, clusters in items)
    return RENDER_NOTE_DEADLOCK_HEAD + body + "."

def note_repeated_cause(rounds_text: str, label: str, repeats: int) -> str:
    """Render consecutive failing rounds classified with the same cause."""
    note = RENDER_NOTE_REPEATED_CAUSE_HEAD % (label, rounds_text)
    if repeats >= 3:
        note += RENDER_NOTE_REPEATED_CAUSE_REPEAT % repeats
    return note + RENDER_NOTE_REPEATED_CAUSE_TAIL

def note_regression(parts: List[str]) -> str:
    """Render previously achieved work that the latest round lost."""
    return RENDER_NOTE_REGRESSION % "; ".join(parts)

def regression_part_broken(named: str) -> str:
    """Describe a requirement that passed earlier and fails now."""
    return RENDER_REGRESSION_PART_BROKEN % named

def regression_part_count(latest: int, best: int) -> str:
    """Describe a lower pass count on the same requirement set."""
    return RENDER_REGRESSION_PART_COUNT % (latest, best)

def note_attribution(items: List[Tuple[str, int, str]]) -> str:
    """Explain where approach graph clusters and prose disagree."""
    parts = []
    for req, count, kind in items:
        template = (
            RENDER_NOTE_ATTRIBUTION_ONE_CLUSTER
            if kind == "one_cluster"
            else RENDER_NOTE_ATTRIBUTION_MANY_CLUSTERS
        )
        parts.append(template % (req, count))
    return RENDER_NOTE_ATTRIBUTION_HEAD + "; ".join(parts) + "."

def note_requirement_keys(dropped: str, flickering: str) -> str:
    """Report requirement keys that were measured and then dropped."""
    parts = [RENDER_NOTE_REQUIREMENT_KEYS_MISSING % dropped]
    if flickering:
        parts.append(RENDER_NOTE_REQUIREMENT_KEYS_FLICKER % flickering)
    return RENDER_NOTE_REQUIREMENT_KEYS_HEAD % "; ".join(parts)

def exit_blocker_min_rounds(min_rounds: int, rnd: int) -> str:
    """Describe the minimum-round exit blocker."""
    return RENDER_EXIT_BLOCKER_MIN_ROUNDS % (min_rounds, rnd)

def exit_blocker_evidence(count: int) -> str:
    """Describe a missing scored round."""
    return RENDER_EXIT_BLOCKER_EVIDENCE % count

def exit_blocker_not_all_pass() -> str:
    """Describe a latest round that did not pass all requirements."""
    return RENDER_EXIT_BLOCKER_NOT_ALL_PASS

def exit_blocker_confirmation_command() -> str:
    """Describe the missing fresh command after a failure."""
    return RENDER_EXIT_BLOCKER_CONFIRMATION_COMMAND

def exit_blocker_confirmation_pending(failed_round: int, pass_round: int) -> str:
    """Describe a pass that still needs a later verification round."""
    return RENDER_EXIT_BLOCKER_CONFIRMATION_PENDING % (pass_round, failed_round)

def exit_blocker_rung_open(rung: str) -> str:
    """Describe the still-open skill ladder."""
    return RENDER_EXIT_BLOCKER_RUNG_OPEN % rung

def note_skill_ladder(
    rung: int,
    climbed: List[str],
    hidden: int = 0,
    facts: Optional[Tuple[int, int]] = None,
    budget: Tuple[int, int] = (24, 2400),
) -> str:
    """Render bounded skill-ladder guidance."""
    head = RENDER_NOTE_SKILL_LADDER_HEAD % rung
    if climbed:
        hidden_text = RENDER_NOTE_SKILL_LADDER_HIDDEN % hidden if hidden else ""
        head += RENDER_NOTE_SKILL_LADDER_CLIMBED % (", ".join(climbed), hidden_text)
    body = RENDER_NOTE_SKILL_LADDER_BODY
    if facts:
        body += " " + (RENDER_NOTE_SKILL_LADDER_FACTS % (facts[0], facts[1], budget[0], budget[1]))
    return "%s %s" % (head, body)

def exit_blocker_plateau(last3: int, prior_best: int) -> str:
    """Describe a rising pass count that has not plateaued."""
    return RENDER_EXIT_BLOCKER_PLATEAU % (last3, prior_best)

def note_exit(blockers: List[str]) -> str:
    """Render reasons why an apparently finished run cannot exit."""
    return RENDER_NOTE_EXIT % "; ".join(blockers)

def note_confirm() -> str:
    """Render the fresh-verification requirement after a failure."""
    return RENDER_NOTE_CONFIRM

def note_repeat_attempt(rounds: List[str], approach: str, streak: int) -> str:
    """Render escalating guidance for consecutive rounds repeating one attempt."""
    if len(rounds) <= 4:
        rounds_text = ", ".join(rounds[:-1]) + " and " + rounds[-1]
    else:
        rounds_text = "%s to %s" % (rounds[0], rounds[-1])
    head = RENDER_NOTE_REPEAT_ATTEMPT_HEAD % (rounds_text, approach)
    if streak <= 2:
        return head + RENDER_NOTE_REPEAT_ATTEMPT_SHORT
    if streak == 3:
        return head + RENDER_NOTE_REPEAT_ATTEMPT_MEDIUM
    return head + " " + (RENDER_NOTE_REPEAT_ATTEMPT_LONG % streak)

def citation_unreadable(path_text: str) -> str:
    """Describe a cited file that cannot be located."""
    return RENDER_CITATION_UNREADABLE % path_text

def citation_past_end(path_text: str, cited: int, length: int) -> str:
    """Describe a citation beyond the current end of a file."""
    return RENDER_CITATION_PAST_END % (path_text, cited, length)

def citation_symbol_moved(path_text: str, cited: int, symbol: str, start: int) -> str:
    """Describe a cited symbol that moved to another line."""
    return RENDER_CITATION_SYMBOL_MOVED % (path_text, cited, symbol, start)

def note_citation(problems: List[str]) -> str:
    """Render the stale citations found in the model's facts."""
    return RENDER_NOTE_CITATION % "; ".join(problems)

def note_plan(named: str, all_pass: bool) -> str:
    """Describe a planned path that is absent from the project tree."""
    template = RENDER_NOTE_PLAN_PASS if all_pass else RENDER_NOTE_PLAN_FAIL
    return template % (named, PLAN_PROBE_ROOTS)

def contradiction_non_bool(named: str, plural: bool) -> str:
    """Describe verdicts that are not strict booleans."""
    return RENDER_CONTRADICTION_NON_BOOL % ("s" if plural else "", named, "are" if plural else "is")

def contradiction_pass_count(claimed: int, actual: int) -> str:
    """Describe a mismatch between pass_count and true requirement verdicts."""
    return RENDER_CONTRADICTION_PASS_COUNT % (claimed, actual)

def contradiction_all_pass_true(named: str, plural: bool) -> str:
    """Describe all_pass=true with false requirements."""
    return RENDER_CONTRADICTION_ALL_PASS_TRUE % (named, "are" if plural else "is")

def contradiction_all_pass_false(total: int) -> str:
    """Describe all_pass=false when every requirement is true."""
    return RENDER_CONTRADICTION_ALL_PASS_FALSE % total

def note_score_contradiction(problems: List[str]) -> str:
    """Render score contradictions and the required correction."""
    return RENDER_NOTE_SCORE_CONTRADICTION % "; ".join(problems)

def round_problem(round_number: Any, problem: str) -> str:
    """Attribute a validation problem to the round containing it."""
    return RENDER_ROUND_PROBLEM % (round_number, problem)

def note_mirror_drift(keys: List[str]) -> str:
    """Render advisory notes withheld because their mirror diverged."""
    lost = [MIRROR_LOST_LABELS[key] for key in keys if key in MIRROR_LOST_LABELS]
    return RENDER_NOTE_MIRROR_DRIFT % ", ".join(lost)

def note_repeated_call(items: List[Tuple[str, int]]) -> str:
    """Render identical tool-call results and bounded retry guidance."""
    body = "; ".join(RENDER_NOTE_REPEATED_CALL_ITEM % (label, count) for label, count in items[:3])
    note = RENDER_NOTE_REPEATED_CALL % body
    if any(count >= REPEAT_CALL_HARD for _, count in items):
        note += RENDER_NOTE_REPEATED_CALL_HARD
    return note

def note_dead_round(streak: int) -> str:
    """Render escalating guidance after a round that made no progress."""
    head = RENDER_NOTE_DEAD_ROUND_HEAD
    if streak <= 1:
        return head + RENDER_NOTE_DEAD_ROUND_FIRST
    if streak == 2:
        return head + RENDER_NOTE_DEAD_ROUND_SECOND
    return head + " " + (RENDER_NOTE_DEAD_ROUND_MANY % streak)

def note_round_count(
    old: int, new: int, base: int, dead: int, failed_round: int
) -> str:
    """Explain why the minimum required round count increased."""
    parts = [RENDER_NOTE_ROUND_COUNT_BASE % base]
    if dead:
        parts.append(RENDER_NOTE_ROUND_COUNT_DEAD % dead)
    if failed_round:
        parts.append(RENDER_NOTE_ROUND_COUNT_FAILED % failed_round)
    return RENDER_NOTE_ROUND_COUNT % (old, new, "; ".join(parts))

def note_unsized(default: int) -> str:
    """Render the deadline reminder to choose a task-sized round count."""
    return RENDER_NOTE_UNSIZED % default

def note_adaptive(min_rounds: int, info: Dict[str, Any]) -> str:
    """The runner-observed notices for the round about to start, or ''.

    ``info`` carries plain numbers computed by the runner: ``last_dead`` and
    ``dead_streak`` (was the round that just ended dead, and how many in a row),
    ``shown`` (the count the previous prompt displayed), ``base``, ``dead`` (rounds
    charged), ``failing`` (the round that just ended failed), ``failed_round`` and
    ``unsized``. Missing keys read as "does not apply", so a caller that knows
    nothing about them gets an empty string.

    The count is reported as raised only after a round that did not fail. After a
    failure the count moves with every round (a pass has to be re-verified after it),
    the job is the fix, and a "raised" line on every failing round would be noise.
    """
    lines: List[str] = []
    if info.get("last_dead"):
        lines.append(note_dead_round(int(info.get("dead_streak") or 1)))
    shown = info.get("shown")
    if (
        isinstance(shown, int) and not isinstance(shown, bool) and min_rounds > shown
        and not info.get("failing")
    ):
        lines.append(note_round_count(
            shown, min_rounds, int(info.get("base") or 0),
            int(info.get("dead") or 0), int(info.get("failed_round") or 0),
        ))
    if info.get("unsized"):
        lines.append(note_unsized(int(info.get("base") or min_rounds)))
    return "\n".join(lines)

def assemble_notes(header: str, parts: List[str], max_chars: int) -> str:
    """Joins the notes that fit the budget, in the order they were produced.

    An over-budget note is dropped rather than truncated, so a late note can never
    cost an urgent one its space, and an empty part never reaches the block: a
    header with no body reads as a truncated message and spends tokens saying
    nothing. The caller owns the order, because priority is a decision about what
    the model should read first.
    """
    kept: List[str] = []
    for part in parts:
        if not part:
            continue
        projected = len(header) + 1 + sum(len(p) + 1 for p in kept) + len(part)
        if projected > max_chars:
            continue
        kept.append(part)
    if not kept:
        return ""
    return "%s\n%s" % (header, "\n".join(kept))

def construct_round_prompt(
    rnd: int, min_rounds: int, state_dump: str, missing_state: bool = False,
    lessons_text: str = "", adaptive: Optional[Dict[str, Any]] = None,
    split_capable: bool = False,
    last_round_had_command: Optional[bool] = None,
    confirmation_pending: bool = False,
    confirmation_failed_round: int = 0,
    confirmation_pass_round: int = 0,
) -> str:
    """Build the structured execution-round prompt from canonical YAML fragments.

    This function owns conditional composition only. Instruction text and labels
    are stored in prompts.yaml so the editor and model inspect one source.
    """
    from . import reasoning

    warning_prefix = MISSING_STATE_WARNING if missing_state else ""
    round_label = RENDER_ROUND_LABEL % (rnd, min_rounds)
    compact_state = reasoning.compact_dump(state_dump)
    sections = [RENDER_CURRENT_STATE % (warning_prefix + round_label, compact_state)]
    if rnd == 1:
        sections.append(FIRST_ROUND_BRIEF)
        if split_capable:
            sections.append(SPLIT_GUIDANCE)
    try:
        from .knowledge import ENABLED as _KNOWLEDGE_ENABLED
    except Exception:
        _KNOWLEDGE_ENABLED = True
    if _KNOWLEDGE_ENABLED:
        sections.append(KNOWLEDGE_PROTOCOL if rnd == 1 else RENDER_SHARED_KNOWLEDGE)
    ladder = reasoning.render_skill_ladder(state_dump, rnd)
    if ladder:
        sections.append(ladder)
    notes = reasoning.render_notes(
        state_dump, REASONING_NOTES_HEADER, min_rounds=min_rounds, rnd=rnd,
        last_round_had_command=last_round_had_command,
        confirmation_pending=confirmation_pending,
        confirmation_failed_round=confirmation_failed_round,
        confirmation_pass_round=confirmation_pass_round,
    )
    if notes:
        sections.append(notes)
    if adaptive:
        observed = note_adaptive(min_rounds, adaptive)
        if observed:
            sections.append(observed)
    scores = reasoning.scores_from_dump(state_dump)
    if scores:
        latest = scores[-1]
        if not (isinstance(latest, dict) and latest.get("all_pass") is True):
            sections.append(REASONING_PROTOCOL)
    if lessons_text:
        sections.append(lessons_text)
    return "\n\n".join(sections)
