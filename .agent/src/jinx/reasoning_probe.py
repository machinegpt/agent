# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Bounded filesystem probes for model-authored plan and citation claims.

The reasoning core decides when a note matters; this module performs the two
read-only checks that compare claims in the state block with repository files.
Every probe is bounded and failure-tolerant so an advisory note cannot stop a run.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from .config import (
    REASONING_CITATION_MAX_CITATIONS as CITATION_MAX_CITATIONS,
    REASONING_CITATION_MAX_FILES as CITATION_MAX_FILES,
    REASONING_MAX_NAMES_IN_NOTE as MAX_NAMES_IN_NOTE,
    REASONING_PLAN_MAX_PATHS as PLAN_MAX_PATHS,
)


PLAN_PATH_SUFFIXES = (
    ".py", ".md", ".yaml", ".yml", ".toml", ".cfg", ".ini",
    ".txt", ".sh", ".cmd", ".ps1", ".json",
)
PLAN_NEW_FILE_PHRASES = (
    "create ", "creating ", "add a new", "add the file", "add a file", "add a module",
    "add the module", "new file", "new module", "new package", "introduce ",
    "scaffold", "generate ", "from scratch", "placeholder", "stub out",
    "empty file", "empty module", "does not exist", "doesn't exist", "not exist",
    "not there", "no such file", "absent",
)
CITATION_PATTERN = re.compile(r"([A-Za-z0-9_./\\-]+\.py):(\d+)")


def _val(entry: Any, key: str, default: Any = None) -> Any:
    """Read one key from a score mapping or model-like mapping."""
    return entry.get(key, default) if isinstance(entry, dict) else getattr(entry, key, default)


def _prompts() -> Any:
    """Resolve prompt wording lazily to avoid the prompts/reasoning import cycle."""
    try:
        from jinx import prompts
        return prompts
    except Exception:
        return None


def _plan_candidates(text: Any) -> List[str]:
    """Path-looking tokens from a plan sentence, capped and filtered.

    The protocol asks for the file or function to be changed, so a plan usually
    carries one path and often a bare identifier beside it. Only tokens that look
    like paths are considered, and the ones that cannot be a path - a URL, a glob,
    a traversal, an absolute path, a two-character bare name - are dropped rather
    than checked, because a path reported missing when it was never a path is
    worse than no path reported at all.
    """
    if not text:
        return []
    body = str(text)
    # A URL is not a path this probe can check, and the part after "://" reads
    # exactly like one, so URLs go before tokenizing rather than after. A glob
    # goes too, and for the same reason with a second symptom: "*" is not in the
    # character class below, so "src/**/*.py" would otherwise arrive as the two
    # candidates "src" and ".py" and be reported as two missing files.
    body = re.sub(r"[A-Za-z][A-Za-z0-9+.-]*://\S*", " ", body)
    body = re.sub(r"[\w.\\/]*[*?][\w.\\/*?]*", " ", body)
    roots = _probe_roots()
    found: List[str] = []
    seen: Set[str] = set()
    for raw in re.findall(r"[A-Za-z0-9_./\\-]+", body):
        # A leading dot is part of the name, not noise: ".agent/src/..." is a real
        # path in this repo, and stripping it would report a file that is sitting
        # right there as missing. Only a "./" prefix and trailing separators go.
        token = raw.rstrip("./\\-")
        if token[:2] in ("./", ".\\"):
            token = token[2:].rstrip("./\\-")
        if not token or token in seen or len(token) < 3:
            continue
        if ".." in token:
            continue
        if raw[0] in "/\\" or re.match(r"^[A-Za-z]:", raw):
            continue

        suffix = next((s for s in PLAN_PATH_SUFFIXES if token.lower().endswith(s)), "")
        has_known_suffix = bool(suffix and len(token) > len(suffix))
        has_path_separator = "/" in token or "\\" in token

        if not has_known_suffix:
            if not has_path_separator:
                continue
            first = re.split(r"[/\\]", token, maxsplit=1)[0]
            if not first:
                continue
            if not any((root / first).is_dir() for root in roots):
                continue

        seen.add(token)
        found.append(token)
        if len(found) >= PLAN_MAX_PATHS:
            break
    return found

def _probe_roots() -> List[Any]:
    """Directories a repo-relative path is looked up under, best first.

    The working directory because that is where a repo-relative path resolves, the
    package root because the loop can be started from anywhere, the module's own
    directory because a bare name in a plan or a fact - 'runner.py' - means the
    module of ours with that name and nothing else resolves it, and the system
    temp directory because a plan may legitimately name a scratch file. This is
    where the probe stops: a path that exists somewhere else on the machine is
    invisible to it, which is why the note says where it looked rather than
    claiming the file does not exist.
    """
    roots: List[Any] = []
    for candidate in (lambda: Path.cwd(),
                      lambda: Path(__file__).resolve().parents[3],
                      lambda: Path(__file__).resolve().parent,
                      lambda: Path(tempfile.gettempdir())):
        try:
            root = candidate()
        except Exception:
            continue
        if root and root not in roots:
            roots.append(root)
    return roots

def _missing_paths(text: Any) -> List[str]:
    """Plan-named paths absent from every probe root. Empty list on any failure."""
    lowered = " ".join(str(text or "").lower().split())
    if any(phrase in lowered for phrase in PLAN_NEW_FILE_PHRASES):
        return []
    try:
        roots = _probe_roots()
    except Exception:
        return []
    if not roots:
        return []
    missing: List[str] = []
    for name in _plan_candidates(text):
        try:
            if any((root / name).exists() for root in roots):
                continue
        except Exception:
            continue
        missing.append(name)
    return missing

def _read_lines(path_text: str) -> Optional[List[str]]:
    """Lines of a file named by the state, or None when no root holds it.

    Reuses the plan probe's roots, so a fact and a plan are looked for in the same
    places and the two notes cannot disagree about where the code lives.
    Any failure is None: a citation that cannot be checked is not a stale
    citation.
    """
    try:
        for root in _probe_roots():
            target = root / path_text
            if not target.is_file():
                continue
            with target.open("r", encoding="utf-8", errors="replace") as handle:
                return handle.read().splitlines()
    except Exception:
        return None
    return None

def _cited_symbol(prefix: str) -> str:
    """The identifier a citation points at, from text like 'check_exit (runner.py'.

    Empty when the citation is not preceded by a name, which is the common case
    for a bare 'see runner.py:202' - there is no symbol to compare a line against,
    so there is nothing to report beyond the file's length.
    """
    match = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(?\s*$", prefix)
    return match.group(1) if match else ""

def _citation_problems(state: Dict[str, Any]) -> List[str]:
    """Claims in the state's facts that the code no longer backs, in order.

    Facts are the only place this loop stores what it knows, they are read in
    every round, and they are written by the model from memory. A fact that
    cites runner.py:202 is a falsifiable claim about a file, and it is the one
    kind of claim in the state that can be checked without the model.

    Bounded on both sides: at most CITATION_MAX_FILES files are opened and at most
    CITATION_MAX_CITATIONS problems are reported, and the first file that cannot
    be read ends the walk rather than producing a guess.
    """
    facts = state.get("facts")
    if not isinstance(facts, list):
        return []
    text = _prompts()
    if text is None:
        return []
    problems: List[str] = []
    seen: Set[str] = set()
    cache: Dict[str, Optional[List[str]]] = {}
    spent: Set[str] = set()

    def add(message: str) -> None:
        if message not in seen:
            seen.add(message)
            problems.append(message)

    for fact in facts:
        if not isinstance(fact, str) or len(problems) >= CITATION_MAX_CITATIONS:
            continue
        for path_text, digits in CITATION_PATTERN.findall(fact):
            if len(problems) >= CITATION_MAX_CITATIONS:
                break
            if ".." in path_text or path_text[0] in "/\\" or \
                    re.match(r"^[A-Za-z]:", path_text):
                # A citation that climbs out of the roots is not a citation this
                # loop will follow, whatever the file behind it is. Same rule as
                # the plan probe, so the two walks cannot disagree about it.
                continue
            if path_text in spent:
                continue
            if path_text not in cache:
                if len(cache) >= CITATION_MAX_FILES:
                    break
                cache[path_text] = _read_lines(path_text)
            lines = cache[path_text]
            prefix = fact[:fact.index("%s:%s" % (path_text, digits))]
            if lines is None:
                # Nothing else can be learned about a file that cannot be read, so
                # the rest of this round's citations of it are not walked.
                spent.add(path_text)
                add(text.citation_unreadable(path_text))
                continue
            number = _cited_symbol(prefix)
            start = 0
            if number:
                for offset, line in enumerate(lines, 1):
                    if "def %s(" % number in line:
                        start = offset
                        break
                else:
                    number = ""
            cited = int(digits)
            if cited > len(lines):
                add(text.citation_past_end(path_text, cited, len(lines)))
            elif number and start and start != cited:
                add(text.citation_symbol_moved(path_text, cited, number, start))
    return problems

def render_citation_note(state: Dict[str, Any]) -> str:
    """Reports the state's own file-and-line claims that the code contradicts.

    Round 9's finding: the facts are the largest thing in the state block and the
    only part of it that makes checkable claims about the code, and every one of
    those claims was true only because the round that wrote it had just looked.
    A fact pointing at the wrong line teaches the model to trust a pointer that
    was never checked, which is worse than having no pointer at all.
    """
    text = _prompts()
    if text is None:
        return ""
    problems = _citation_problems(state)
    if not problems:
        return ""
    return text.note_citation(problems)

def render_plan_note(scores: List[Any]) -> str:
    """Reports a path the previous round's plan named that the loop cannot see.

    The one observation of the code this module makes, and the only one the plan
    field is fit for: REASONING_PROTOCOL requires the plan to name the file or
    function to be changed, every round writes one, and until this nothing read
    it. A plan naming a file that is not where the loop can see it means the round
    did something other than what it said, and if that round also claimed every
    requirement was fixed, the claim and the tree disagree.

    Plans that say they are creating the path are skipped - a file that does not
    exist yet is the expected state there - and every failure of the probe means
    no note rather than no notes, because this is the first thing in the module
    that touches the filesystem.
    """
    if not scores:
        return ""
    last = scores[-1]
    missing = _missing_paths(_val(last, "plan"))
    if not missing:
        return ""
    text = _prompts()
    if text is None:
        return ""
    return text.note_plan(text.note_name_list_plain(missing, MAX_NAMES_IN_NOTE),
                          bool(_val(last, "all_pass", False)))
