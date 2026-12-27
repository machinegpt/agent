# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Reasoning signals derived from the score history.

The loop protocol tells the model to deduce structure from the previous rounds'
approach graphs, but everything the state block keeps is a pass/fail flag. Eleven
questions a reasoning loop has to answer are therefore unanswerable from the
state as it stands:

* Was this round's prediction about the code right, or only its outcome? A
  requirement that fails after an edit looks identical whether the model guessed
  wrong about how the code works or implemented the right idea badly.
* Did the previous round fail the same way as the one before it? A model can
  rename its approach while repeating the identical mistake, and a name is the
  one thing the deadlock check is least able to see.
* Why is a run that looks finished not being allowed to stop? The protected exit
  gates and the advisory blocker note must agree, or the model can be left guessing
  about a stale score, an invalid requirement map, or a required confirmation.
* Which requirement keys changed? Scoring and deadlock clustering both match keys
  literally, so a renamed requirement leaves both without anything noticing.
* Did the change break something an earlier round had already fixed? Nothing
  compares a requirement's history against its latest value.
* Do the model's two descriptions of its own attempt agree? The approach graph
  and the approach sentence are written together and read by different code, and
  the deadlock check believes the graph unconditionally.
* And do the advisory notes still describe the brakes they mirror? Two of them
  re-implement protected logic, and nothing in the framework compares the two
  copies.
* Is the thing the last round said it would change actually there? The plan field
  is mandated by the protocol and read by nothing, and it is the only claim in the
  state block that can be checked against anything outside it.
* Do a round's own three claims about itself agree? A score entry carries a
  requirements map, a pass_count and an all_pass, and the two protected brakes
  read them separately, so an entry can stop the run and fail a requirement at the
  same time.
* Do the facts still say something true? They are the largest thing in the state
  block, they are written from memory, and a fact that cites a file and a line is
  the only claim here the code itself can refute.
* Is the model retrying the same attempt? Deadlock detection counts structurally
  *different* approaches, so one approach repeated round after round is a single
  cluster and never trips it, and a pass that arrives right after a failure is
  indistinguishable from one that has been verified.

This module computes all eleven from the state the model itself wrote and renders
them as a bounded block for the round prompt. It adds no state, decides nothing,
and imports nothing from the rest of the package: ``runner`` imports the prompt
module, so importing the runner from here would be circular.
``check_exit`` validates readiness, ``runner._round_verdict`` owns the final exit/deadlock decision.

The note renderers are pure functions over score dictionaries, with two bounded
filesystem/runtime probes described below.
The module reaches the runner through a lazy, failure-safe probe that checks the
advisory mirrors still agree with the protected logic they describe: a mirror
nobody compares is a mirror nobody maintains, and the one place a comparison can
survive a runtime check is here. And ``render_plan_note`` looks at the
filesystem, because the plan field is the only claim in the state block that can
be checked against anything outside it, and a loop that only reads what the model
wrote about itself cannot tell a real edit from a described one. Both probes are
written so that any failure means no note rather than no notes.
"""

from __future__ import annotations

import copy
import difflib
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml

from .yamlutil import load_yaml_document
from .reasoning_metrics import (
    CAUSE_LABELS, HIT_WORDS, MISS_WORDS, PARTIAL_WORDS, SIMILARITY_THRESHOLD,
    TEXT_SIMILARITY_THRESHOLD, HISTORY_REQUIREMENTS, HISTORY_ENTRIES_PER_REQUIREMENT,
    _APPROACH_RESULT_NOISE, _approach_fingerprint, _approach_text, _edge_keys,
    _failing_by_requirement, _graph_of, _key_set, _node_ids, _pass_count,
    _requirement_history, _requirements, _same_attempt, approaches_similar,
    cause_label, classify_prediction, cluster_count, prediction_stats, repeat_streak,
)
from .reasoning_probe import (
    CITATION_PATTERN, PLAN_NEW_FILE_PHRASES, PLAN_PATH_SUFFIXES,
    _citation_problems, _cited_symbol, _missing_paths, _plan_candidates,
    _probe_roots, _read_lines, render_citation_note, render_plan_note,
)
from .config import (
    REASONING_COMPACT_KEEP_SCORES as COMPACT_KEEP_SCORES,
    REASONING_DEADLOCK_ABORT_CLUSTERS as DEADLOCK_ABORT_CLUSTERS,
    APPROACH_GRAPH_SIMILARITY_THRESHOLD as SIMILARITY_THRESHOLD,
    APPROACH_TEXT_SIMILARITY_THRESHOLD as TEXT_SIMILARITY_THRESHOLD,
    REASONING_MIN_CHECKS_FOR_RECORD as MIN_CHECKS_FOR_RECORD,
    REASONING_MAX_NAMES_IN_NOTE as MAX_NAMES_IN_NOTE,
    REASONING_HISTORY_REQUIREMENTS as HISTORY_REQUIREMENTS,
    REASONING_HISTORY_ENTRIES_PER_REQUIREMENT as HISTORY_ENTRIES_PER_REQUIREMENT,
    REASONING_PLAN_MAX_PATHS as PLAN_MAX_PATHS,
    REASONING_CITATION_MAX_FILES as CITATION_MAX_FILES,
    REASONING_CITATION_MAX_CITATIONS as CITATION_MAX_CITATIONS,
    REASONING_MAX_NOTE_CHARS as MAX_NOTE_CHARS,
    REASONING_SCORE_CONTRADICTION_WINDOW as SCORE_CONTRADICTION_WINDOW,
)

# Words a model may use for a prediction verdict. Matching looks at the first
# token, so "missed - the guard runs before the write" reads as a miss instead of
# being ignored for carrying a reason along with the verdict.

# The failure classes REASONING_PROTOCOL asks the model to classify with. Kept
# here as well so a note can name the label it is complaining about.

# Deadlock and similarity thresholds are shared with runner.py and live in
# config.py so both implementations always use the same values.

# Bounded diagnostic and history budgets are loaded from config.py.
# Phrases, not words. An earlier version excused any plan containing "add", which
# also excused "add a note in missing.py" - the plan said it was going to add
# something to the file, not that the file was going to appear. Each phrase below
# takes a file as its object, which is the only way a path that does not exist is
# the expected state rather than a false alarm.


# Score contradiction notes use this configured rolling history window. Exit
# readiness is independent of score improvement: a newly verified result is not
# held back merely because its pass_count is still rising.


def _val(entry: Any, key: str, default: Any = None) -> Any:
    """Reads a field from a score entry given as a dict or as a model."""
    if isinstance(entry, dict):
        return entry.get(key, default)
    return getattr(entry, key, default)



























def render_calibration_note(scores: List[Any]) -> str:
    """Tells the model how well its own predictions about this code have held.

    Silent below two checked rounds on purpose: a single hit is as likely to be
    luck as understanding, and announcing luck as calibration is worse than
    saying nothing. The counts are computed here. The sentence is prompts'.
    """
    stats = prediction_stats(scores)
    checked = stats["checked"]
    if checked < MIN_CHECKS_FOR_RECORD:
        return ""
    text = _prompts()
    if text is None:
        return ""
    return text.note_calibration(
        stats["hit"], stats["miss"], stats["partial"], checked,
        int(round(100.0 * stats["hit"] / checked)),
    )


def render_deadlock_risk_note(scores: List[Any]) -> str:
    """Warns one cluster before _round_verdict aborts the run.

    The abort needs three structurally distinct approaches to have failed on the
    same requirement, and says nothing at two. This is the warning for the round
    where changing category is still free, and it names the requirement so the
    advice is attached to the thing that is stuck.
    """
    text = _prompts()
    if text is None:
        return ""
    items: List[Tuple[str, int]] = []
    for req, entries in _failing_by_requirement(scores).items():
        clusters = cluster_count(entries)
        if clusters == DEADLOCK_ABORT_CLUSTERS - 1:
            items.append((req, clusters))
    if not items:
        return ""
    return text.note_deadlock_risk(items)


def render_cause_note(scores: List[Any]) -> str:
    """Catches a repeated failure class, which a reworded approach name hides.

    Deadlock detection compares structure, and a model that fails the same way
    twice while renaming its approach can look structurally new. The cause label
    is the one place the class of the mistake is recorded, so the same label in
    two consecutive failing rounds is the signal that the class did not change.
    """
    history = scores or []
    if len(history) < 2:
        return ""

    trail: List[Any] = []
    last_label = None
    for entry in reversed(history):
        label = cause_label(_val(entry, "cause"))
        if not label:
            break
        if last_label is None:
            last_label = label
            trail.append(entry)
            continue
        if label != last_label:
            break
        trail.append(entry)
    if len(trail) < 2:
        return ""

    run = list(reversed(trail))
    pair = run[-2:]
    if any(_val(e, "all_pass", False) for e in pair):
        return ""
    label = cause_label(_val(pair[-1], "cause"))
    if not label or cause_label(_val(pair[0], "cause")) != label:
        return ""
    text = _prompts()
    if text is None:
        return ""
    repeats = len(run)
    return text.note_repeated_cause(
        " and ".join(str(_val(e, "round", "?")) for e in pair), label, repeats
    )


def render_regression_note(scores: List[Any]) -> str:
    """Names work that an earlier round had already achieved and this one lost.

    Two signals, because the loop checks neither. ``check_exit`` reads
    ``all_pass`` of the latest entry and ``_round_verdict`` counts failing
    clusters, so a requirement that went from true to false moves no number the
    model can see, and a lower ``pass_count`` is only a regression when the round
    measured the same requirement set as the round it is being compared against.
    """
    entries = [e for e in scores or [] if _requirements(e)]
    if len(entries) < 2:
        return ""
    latest = entries[-1]
    latest_reqs = _requirements(latest)
    latest_keys = {str(k) for k in latest_reqs}
    text = _prompts()
    if text is None:
        return ""
    parts: List[str] = []

    broken = [
        req for req, obs in sorted(_requirement_history(entries[:-1]).items())
        if req in latest_reqs and any(p for _, p in obs) and latest_reqs[req] is False
    ]
    if broken:
        parts.append(text.regression_part_broken(
            text.note_name_list_plain(broken, MAX_NAMES_IN_NOTE)))

    # pass_count is only comparable against a round that measured the same keys.
    same_set = [_pass_count(e) for e in entries[:-1] if _key_set(e) == latest_keys]
    if same_set:
        best = max(same_set)
        if _pass_count(latest) < best:
            parts.append(text.regression_part_count(_pass_count(latest), best))
    if not parts:
        return ""
    return text.note_regression(parts)






def render_attribution_note(scores: List[Any]) -> str:
    """Catches the model's two descriptions of its own approach disagreeing.

    The approach graph and the approach sentence are written in the same response
    and are meant to describe the same attempt. ``_round_verdict`` clusters on the
    graph alone, so when the graph claims more variety than the sentences do, the
    abort is counting attempts the model itself cannot tell apart, and three
    rewrites of one idea will abort the run as a deadlock, when the graph claims
    less, a genuinely different third attempt is folded into the first cluster and
    the abort never fires. Agreement is the normal case and stays silent.
    """
    text = _prompts()
    if text is None:
        return ""
    items: List[Tuple[str, int, str]] = []
    for req, entries in sorted(_failing_by_requirement(scores).items()):
        if len(entries) < 2:
            continue
        prints = {_approach_fingerprint(e) for e in entries}
        prints.discard("")
        if not prints:
            continue
        clusters = cluster_count(entries)
        if clusters == 1 and len(prints) > 1:
            items.append((req, len(prints), "one_cluster"))
        elif clusters > 1 and len(prints) == 1:
            items.append((req, clusters, "many_clusters"))
    if not items:
        return ""
    return text.note_attribution(items)








def render_repeat_note(scores: List[Any]) -> str:
    """Tells the model it is retrying the same attempt, and that this cannot work.

    Neither brake sees this. ``_round_verdict`` aborts on three structurally
    *different* failed approaches, so one approach repeated for thirty rounds is a
    single cluster and burns the whole round budget without a word being said. The
    repeated-cause note needs the model to have labelled each failure the same way.
    What is observable without either is the history itself: the same approach, no
    more requirements passing than before, round after round.

    The note escalates with the length of the streak (see the prompt module).
    It applies only while some outcome requirement remains unmet, verified completion
    is governed by the exit gates, not by repeated-attempt guidance.
    """
    streak = repeat_streak(scores)
    if not streak:
        return ""
    text = _prompts()
    if text is None:
        return ""
    return text.note_repeat_attempt(
        [str(_val(e, "round", "?")) for e in streak],
        _approach_text(streak[-1])[:60],
        len(streak),
    )


def render_confirm_note(scores: List[Any]) -> str:
    """Says that a pass which followed a failure is not trusted until re-verified.

    The runner enforces the extra round (see ``runner._round_floors``). This tells
    the model what that round is for, so it does not spend it re-stamping the pass.
    Derived from the score list alone: the latest entry passes and the one before it
    did not.
    """
    entries = list(scores or [])
    if len(entries) < 2:
        return ""
    if not _val(entries[-1], "all_pass", False) or _val(entries[-2], "all_pass", False):
        return ""
    text = _prompts()
    return text.note_confirm() if text is not None else ""


def render_requirement_note(scores: List[Any]) -> str:
    """Reports requirement keys that were being measured and then were not.

    Scoring compares literal keys and _round_verdict clusters failures by literal
    key, so a key that disappears silently leaves both: its earlier passes stop
    counting toward exit and its earlier failures stop feeding the abort check.

    A key seen once and gone is reported never. An improving round is *expected*
    to introduce requirement keys the previous round never had, so a note that
    complained about every addition would fire on nearly every round and be
    ignored within a few. The two patterns that are not expected are a key that
    was measured across several rounds and then dropped, and a key whose recorded
    verdicts flip between rounds - the second splits one requirement's failure
    history into two clusters that neither the exit check nor the deadlock check
    will ever add back together.
    """
    entries = [e for e in scores or [] if _requirements(e)]
    if len(entries) < 2:
        return ""
    latest_keys = _key_set(entries[-1])
    dropped: List[str] = []
    flickering: List[str] = []
    for req, obs in sorted(_requirement_history(entries[:-1]).items()):
        if req in latest_keys or len(obs) < 2:
            continue
        dropped.append(req)
        verdicts = [p for _, p in obs]
        if any(verdicts) and not all(verdicts):
            flickering.append(req)
    if not dropped:
        return ""
    text = _prompts()
    if text is None:
        return ""
    return text.note_requirement_keys(
        text.note_name_list_plain(dropped, MAX_NAMES_IN_NOTE),
        text.note_name_list_plain(flickering, MAX_NAMES_IN_NOTE) if flickering else "",
    )












def compact_dump(state_dump: Any, keep: int = COMPACT_KEEP_SCORES) -> str:
    """Render a bounded state view without exposing historical cycle counters.

    Runtime score rows retain their numeric linkage in persisted state, but all
    score/review identifiers are removed from the model-facing view. Their order
    remains chronological. The runner attaches trusted identifiers on merge.
    """
    keep = max(0, keep)
    if isinstance(state_dump, dict):
        data = copy.deepcopy(state_dump)
    else:
        try:
            data = load_yaml_document(state_dump)
        except Exception:
            return str(state_dump)
    if not isinstance(data, dict):
        return str(state_dump)
    state = data["state"] if isinstance(data.get("state"), dict) else data
    scores = state.get("scores")
    if isinstance(scores, list):
        visible_scores = copy.deepcopy(scores[-keep:]) if keep else []
        for entry in visible_scores:
            if isinstance(entry, dict):
                entry.pop("round", None)
        state["scores"] = visible_scores
    review = state.get("quality_review")
    if isinstance(review, dict):
        review = dict(review)
        for key in ("iteration", "basis_round", "reviewed_round"):
            review.pop(key, None)
        state["quality_review"] = review
    return yaml.dump(
        data, allow_unicode=True, sort_keys=False, width=1000, default_flow_style=False
    ).strip()




def exit_blockers(
    scores: List[Any], min_rounds: int, rnd: int,
    last_round_had_command: Optional[bool] = None,
    confirmation_pending: bool = False,
    confirmation_failed_round: int = 0,
    confirmation_pass_round: int = 0,
) -> List[str]:
    """Every condition runner.check_exit applies, phrased as what is missing.

    Advisory only: ``check_exit`` is protected exit logic and stays the only
    thing consulted. This mirror explains the exact gates that block exit, so an
    invalid or stale score does not leave the model guessing. The mirror is
    asserted to agree with the protected rule rather than trusted.

    Each condition is named here and phrased in the prompt module, so the rule
    stays reviewable in one place. If that module cannot be reached the list comes
    back empty, which the exit probe reads as "no blockers" and the table then
    reports as drift - the safe direction, since a note that cannot be worded
    should not be presented as advice.
    """
    text = _prompts()
    if text is None:
        return []
    blockers: List[str] = []
    # The protected runtime floor is deliberately private. It is user/runtime
    # policy, not a target for the model to plan toward or manipulate.
    if confirmation_pending:
        blockers.append(text.exit_blocker_confirmation_pending(
            confirmation_failed_round, confirmation_pass_round,
        ))
    if not scores or len(scores) < 2:
        blockers.append(text.exit_blocker_evidence(len(scores or [])))
    elif _val(scores[-1], "round", None) != rnd:
        blockers.append(text.exit_blocker_current_round(rnd, _val(scores[-1], "round", None)))
    if scores:
        latest = scores[-1]
        reqs = _val(latest, "requirements", None)
        pass_count = _val(latest, "pass_count", None)
        valid_requirements = (
            isinstance(reqs, dict)
            and bool(reqs)
            and all(isinstance(key, str) and key.strip() for key in reqs)
        )
        passed = (sum(value is True for value in reqs.values())
                  if valid_requirements else 0)
        valid_score = (
            valid_requirements
            and all(value is True for value in reqs.values())
            and _val(latest, "all_pass", False) is True
            and isinstance(pass_count, int)
            and not isinstance(pass_count, bool)
            and pass_count == passed
        )
        if not valid_score:
            blockers.append(text.exit_blocker_not_all_pass())
        elif (
            not confirmation_pending and last_round_had_command is False
            and len(scores) >= 2
            and not bool(_val(scores[-2], "all_pass", False))
        ):
            blockers.append(text.exit_blocker_confirmation_command())
    return blockers


def render_exit_note(
    scores: List[Any], state: Dict[str, Any], min_rounds: int, rnd: int,
    last_round_had_command: Optional[bool] = None,
    confirmation_pending: bool = False,
    confirmation_failed_round: int = 0,
    confirmation_pass_round: int = 0,
) -> str:
    """Says why a run that looks finished will not be allowed to stop.

    Only for a round that claims completion (all_pass) or asks to exit, so an
    ordinary mid-task round pays nothing for this.
    """
    looks_done = bool(scores) and bool(_val(scores[-1], "all_pass", False))
    if not (looks_done or bool(state.get("exit_ready"))):
        return ""
    blockers = exit_blockers(
        scores, min_rounds, rnd, last_round_had_command,
        confirmation_pending, confirmation_failed_round, confirmation_pass_round,
    )
    text = _prompts()
    if text is None or not blockers:
        return ""
    return text.note_exit(blockers)


def state_from_dump(state_dump: str) -> Dict[str, Any]:
    """Best-effort read of the state the round prompt already serializes.

    The dump is data the model can see, so reading it costs no new plumbing at
    the call site. Any failure yields an empty dict: these notes are an aid, and
    an aid that breaks the round prompt is worse than no aid.
    """
    try:
        data = load_yaml_document(state_dump)
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    if isinstance(data.get("state"), dict):
        data = data["state"]
    return data


def scores_from_dump(state_dump: str) -> List[Any]:
    """The score list out of the serialized state, or [] when there is none."""
    scores = state_from_dump(state_dump).get("scores")
    return scores if isinstance(scores, list) else []


















def _name_list(names: List[str], limit: int = MAX_NAMES_IN_NOTE) -> str:
    """Up to ``limit`` quoted names, saying so when the list was cut.

    A truncated list that reads as a complete one is its own small lie, and this
    note is read by a model deciding which requirement to look at. The wording is
    the prompt module's. This stays as the name it has always had because the
    contradiction note reaches for it by that name.
    """
    text = _prompts()
    if text is None:
        return ""
    return text.note_name_list(names, limit)


def _contradictions(entry: Any) -> List[str]:
    """Ways one score entry disagrees with itself. Empty when it is consistent.

    Three claims live in an entry - the requirements map, ``pass_count`` and
    ``all_pass``. The protected exit check now validates them together, but this
    note still helps the model repair an internally inconsistent score before it
    tries to finish. Each field can be individually well typed while the combined
    claim is false.

    An empty map is not valid completion evidence. The exit blocker explains that
    contract directly, so this note focuses on contradictions within non-empty maps.
    """
    reqs = _val(entry, "requirements")
    if not isinstance(reqs, dict) or not reqs:
        return []
    text = _prompts()
    if text is None:
        return []
    found: List[str] = []
    non_bool = sorted(str(k) for k, v in reqs.items() if not isinstance(v, bool))
    if non_bool:
        found.append(text.contradiction_non_bool(
            _name_list(non_bool), len(non_bool) > 1))
    actual = sum(1 for v in reqs.values() if v is True)
    claimed = _val(entry, "pass_count")
    if isinstance(claimed, int) and not isinstance(claimed, bool) and claimed != actual:
        found.append(text.contradiction_pass_count(claimed, actual))
    stated = _val(entry, "all_pass")
    if isinstance(stated, bool):
        failing = sorted(str(k) for k, v in reqs.items() if v is False)
        if stated and failing:
            found.append(text.contradiction_all_pass_true(
                _name_list(failing), len(failing) > 1))
        elif not stated and actual == len(reqs):
            found.append(text.contradiction_all_pass_false(len(reqs)))
    return found


def contradiction_window() -> int:
    """Return the configured score-history window for contradiction notes."""
    return max(1, SCORE_CONTRADICTION_WINDOW)


def render_score_contradiction_note(scores: List[Any]) -> str:
    """Reports score entries that contradict themselves, over the configured window.

    The window is a separate diagnostic setting, score improvement no longer
    participates in the protected exit decision.

    This sits high in the block because it is a data-integrity failure rather
    than a pattern: the regression note and the repeated-cause note both read
    ``pass_count``, so every advisory conclusion drawn from a contradictory entry
    is drawn from a number the same entry refutes.
    """
    text = _prompts()
    if text is None:
        return ""
    problems: List[str] = []
    for entry in list(scores)[-contradiction_window():]:
        for problem in _contradictions(entry):
            problems.append(text.round_problem(_val(entry, "round", "?"), problem))
    if not problems:
        return ""
    return text.note_score_contradiction(problems[:MAX_NAMES_IN_NOTE])


def _runner() -> Any:
    """The runner module, imported lazily, or None when it cannot be reached.

    A module-level import would be circular: ``runner`` imports ``prompts`` and
    ``prompts`` imports this module. By the time any note renders, both are fully
    imported, so importing the runner inside a function body is safe and costs
    nothing at import time. Every failure returns None, because an aid that can
    raise while building the round prompt would break the loop it exists to help.
    """
    try:
        from jinx import runner
        return runner
    except Exception:
        return None


def _prompts() -> Any:
    """The prompt module, imported lazily, or None when it cannot be reached.

    Same shape and the same reason as ``_runner``: ``prompts`` imports this module
    at import time, so importing it back at module level would be circular. Every
    string the model reads is owned by that module - this one decides which note
    fires and with which numbers, and the wording is assembled there - so a note
    whose text cannot be reached returns '' rather than inventing English here.
    """
    try:
        from jinx import prompts
        return prompts
    except Exception:
        return None


def _exit_probe() -> List[Tuple[List[Dict[str, Any]], int, int]]:
    """Score histories covering the protected exit gates and score integrity."""
    def one(passed: bool, count: int, rnd: int) -> Dict[str, Any]:
        return {"round": rnd, "all_pass": passed, "pass_count": count,
                "requirements": {"a": passed}}

    def many(rounds: Any, counts: Any) -> List[Dict[str, Any]]:
        return [{"round": r, "all_pass": True, "pass_count": c,
                 "requirements": {f"req{i}": True for i in range(c)}}
                for r, c in zip(rounds, counts)]

    return [
        ([], 2, 2),
        ([one(True, 1, 1)], 2, 2),
        ([one(True, 1, 1), one(True, 1, 2)], 2, 2),
        # Rising scores are not an exit blocker once the latest result is verified.
        (many((1, 2, 3, 4, 5), (1, 2, 3, 4, 5)), 2, 5),
        (many((1, 2, 3, 4), (3, 3, 3, 3)), 2, 4),
        ([one(False, 0, 2)], 2, 2),
        # A stale score must not authorize exit in a newer round.
        ([one(True, 1, 1), one(True, 1, 1)], 2, 2),
        # Empty and internally inconsistent requirement contracts must be rejected.
        ([{"round": 2, "all_pass": True, "pass_count": 0, "requirements": {}}], 2, 2),
        ([{"round": 2, "all_pass": True, "pass_count": 0, "requirements": {"a": True}}], 2, 2),
    ]

def _confirmation_probe() -> List[Tuple[List[Dict[str, Any]], int, int, bool]]:
    """A pass after a failure must distinguish a real check from state-only edits."""
    scores = [
        {"round": 1, "all_pass": False, "pass_count": 0, "requirements": {"a": False}},
        {"round": 2, "all_pass": True, "pass_count": 1, "requirements": {"a": True}},
    ]
    return [(scores, 2, 2, False), (scores, 2, 2, True)]


def _similarity_probe() -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Approach pairs that separate every branch of the similarity rule."""
    def g(nodes: Any, edges: Any = ()) -> Dict[str, Any]:
        return {"approach_graph": {
            "nodes": [{"id": n} for n in nodes],
            "edges": [{"source": s, "relation": "r", "target": t} for s, t in edges],
        }}

    return [
        (g(["a"], [("a", "b")]), g(["a", "b"], [("a", "b")])),
        (g(["a"]), g(["z"])),
        (g(["a", "b", "c"]), g(["a", "b", "d"])),
        (g(["a", "b", "c", "d"]), g(["x", "y", "z", "w"])),
        ({"approach": "same name"}, {"approach": "same name"}),
        ({"approach": "one"}, {"approach": "two"}),
        # SequenceMatcher used to put this pair on opposite sides of the
        # threshold when its arguments were swapped.
        ({"approach": "check parser tide"}, {"approach": "check parser diet"}),
        # One-sided containment must not merge a genuinely expanded method.
        ({"approach": "inspect parser"},
         {"approach": "inspect parser then replace it with a streaming parser"}),
        # Close paraphrases should still share a cluster despite minor wording.
        ({"approach": "inspect the parser implementation"},
         {"approach": "inspect parser implementation"}),
    ]


def _compare_exit(
    check_exit: Any, scores: List[Any], min_rounds: int, rnd: int,
    last_round_had_command: Optional[bool] = None,
    confirmation_pending: bool = False,
    confirmation_failed_round: int = 0,
    confirmation_pass_round: int = 0,
) -> bool:
    """True when the protected exit rule and the advisory mirror still agree.

    Any failure to compare - a raised exception, a changed signature, a return
    value that is not a verdict at all - counts as disagreement, because the
    alternative is to keep reporting an exit blocker computed from a rule nobody
    can confirm.
    """
    try:
        # The advisory mirror explains task evidence, not the private user-configured
        # floor. Protected runner.check_exit still enforces that floor separately.
        allowed = bool(check_exit(
            scores, 0, rnd, last_round_had_command=last_round_had_command,
            confirmation_pending=confirmation_pending,
        ))
        mirrored = not bool(exit_blockers(
            scores, 0, rnd, last_round_had_command,
            confirmation_pending, confirmation_failed_round, confirmation_pass_round,
        ))
    except Exception:
        return False
    return allowed is mirrored


def _compare_similarity(similar: Any, left: Any, right: Any) -> bool:
    """True when both implementations agree and are order-independent."""
    try:
        forward = bool(similar(left, right))
        reverse = bool(similar(right, left))
        expected_forward = approaches_similar(left, right)
        expected_reverse = approaches_similar(right, left)
        return (
            forward is expected_forward
            and reverse is expected_reverse
            and forward is reverse
            and expected_forward is expected_reverse
        )
    except Exception:
        return False


def _table_status(runner_mod: Any) -> Dict[str, bool]:
    """Mirror agreement over the fixed probe tables, which cover every branch."""
    status = {"exit": True, "similarity": True}
    check_exit = getattr(runner_mod, "check_exit", None)
    if not callable(check_exit):
        status["exit"] = False
    else:
        for probe, p_min, p_rnd in _exit_probe():
            if not _compare_exit(check_exit, probe, p_min, p_rnd):
                status["exit"] = False
                break
        if status["exit"]:
            for probe, p_min, p_rnd, had_command in _confirmation_probe():
                if not _compare_exit(check_exit, probe, p_min, p_rnd, had_command):
                    status["exit"] = False
                    break
        if status["exit"]:
            probe, p_min, p_rnd, _had_command = _confirmation_probe()[0]
            if not _compare_exit(
                check_exit, probe, p_min, p_rnd, last_round_had_command=True,
                confirmation_pending=True, confirmation_failed_round=1,
                confirmation_pass_round=2,
            ):
                status["exit"] = False
    similar = getattr(runner_mod, "_are_approaches_similar", None)
    if not callable(similar):
        status["similarity"] = False
    else:
        for left, right in _similarity_probe():
            if not _compare_similarity(similar, left, right):
                status["similarity"] = False
                break
    return status


def _history_status(
    runner_mod: Any, scores: List[Any], min_rounds: int, rnd: int,
    confirmation_pending: bool = False,
    confirmation_failed_round: int = 0,
    confirmation_pass_round: int = 0,
) -> Dict[str, bool]:
    """Mirror agreement on the score history that actually exists.

    The tables cover the branches of the rules. They cannot cover the region a
    real run happens to be sitting in, because a table is chosen in advance and a
    run is not. Comparing the mirrors on the history costs one exit call and a
    handful of pairs, and a disagreement found here is a real one - the advisory
    would have reported a verdict about this run's own data from a rule that no
    longer matches the brake.

    Bounded on purpose: the widest few requirements, and only the most recent
    entries of each, since that is where the abort would be counting clusters.
    """
    status = {"exit": True, "similarity": True}
    check_exit = getattr(runner_mod, "check_exit", None)
    if not callable(check_exit):
        status["exit"] = False
    elif not _compare_exit(
        check_exit, scores, min_rounds, rnd,
        confirmation_pending=confirmation_pending,
        confirmation_failed_round=confirmation_failed_round,
        confirmation_pass_round=confirmation_pass_round,
    ):
        status["exit"] = False

    similar = getattr(runner_mod, "_are_approaches_similar", None)
    if not callable(similar):
        status["similarity"] = False
        return status
    widest = sorted(
        _failing_by_requirement(scores).items(), key=lambda kv: (-len(kv[1]), kv[0])
    )[:HISTORY_REQUIREMENTS]
    for _req, entries in widest:
        recent = entries[-HISTORY_ENTRIES_PER_REQUIREMENT:]
        for index, left in enumerate(recent):
            for right in recent[index + 1:]:
                if not _compare_similarity(similar, left, right):
                    status["similarity"] = False
                    return status
    return status


def _mirror_status(
    scores: List[Any], min_rounds: int, rnd: int,
    confirmation_pending: bool = False,
    confirmation_failed_round: int = 0,
    confirmation_pass_round: int = 0,
) -> Dict[str, bool]:
    """Whether each advisory mirror still agrees with the brake logic it mirrors.

    A mirror is only as good as the last time somebody compared it, and the only
    place a comparison can live is here: the test tree is restored to the baseline
    before verification runs, so a test added there is deleted, and an
    import-time assertion in this module would be a side effect in production.
    A drift here is not a crash and not a wrong note - the dependent notes are
    withheld and the model is told why, because an advisory computed from a rule
    that has changed underneath it is worse than no advisory.
    """
    runner_mod = _runner()
    if runner_mod is None:
        return {"exit": True, "similarity": True}
    table = _table_status(runner_mod)
    history = _history_status(
        runner_mod, scores or [], min_rounds, rnd, confirmation_pending,
        confirmation_failed_round, confirmation_pass_round,
    )
    return {key: table[key] and history[key] for key in table}


def render_mirror_note(status: Dict[str, bool]) -> str:
    """Says which advisory notes are being withheld, and why."""
    text = _prompts()
    if text is None:
        return ""
    lost = [key for key in ("exit", "similarity") if not status.get(key, True)]
    if not lost:
        return ""
    return text.note_mirror_drift(lost)


def render_notes(
    state_dump: str, header: str, min_rounds: int = 0, rnd: int = 0,
    max_chars: int = MAX_NOTE_CHARS,
    last_round_had_command: Optional[bool] = None,
    confirmation_pending: bool = False,
    confirmation_failed_round: int = 0,
    confirmation_pass_round: int = 0,
) -> str:
    """The bounded reasoning-note block, or '' when there is nothing to say.

    ``header`` is passed in rather than defined here, and so is every string the
    model reads: the prompt module is the single home for model-facing prose.
    What stays here is the decision of which notes apply and in what order -
    priority is a judgement about what the model should read first, and it belongs
    with the detection that produces each note. The joining and the character
    budget are the prompt module's, so a note can never be handed over cut off
    mid-sentence, and an over-budget one is dropped rather than truncated.
    """
    state = state_from_dump(state_dump)
    scores = state.get("scores")
    if not isinstance(scores, list) or not scores:
        return ""
    text = _prompts()
    if text is None:
        return ""
    status = _mirror_status(
        scores, min_rounds, rnd, confirmation_pending,
        confirmation_failed_round, confirmation_pass_round,
    )
    parts = (
        render_mirror_note(status),
        render_exit_note(
            scores, state, min_rounds, rnd, last_round_had_command,
            confirmation_pending, confirmation_failed_round, confirmation_pass_round,
        ) if status["exit"] else "",
        render_confirm_note(scores),
        render_score_contradiction_note(scores),
        render_citation_note(state),
        render_deadlock_risk_note(scores) if status["similarity"] else "",
        render_repeat_note(scores) if status["similarity"] else "",
        render_regression_note(scores),
        render_plan_note(scores),
        render_attribution_note(scores) if status["similarity"] else "",
        render_cause_note(scores),
        render_requirement_note(scores),
        render_calibration_note(scores),
    )
    return text.assemble_notes(header, list(parts), max_chars)
