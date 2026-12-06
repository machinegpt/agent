# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX End User License Agreement (EULA): the LICENSE.md file
# at the root of the JINX repository (https://github.com/machinegpt/agent), and in the `.agent` folder of
# a project where JINX is installed. It is free for personal, educational and non-commercial use,
# including non-commercial research; commercial use needs a commercial license (section 2 of the EULA).
# ==============================================================================
"""Installs JINX into a project: ``jinx install`` and ``jinx doctor``.

    python -m pip install git+https://github.com/machinegpt/agent  # 1. the `jinx` command
    jinx install                                              # 2. in the project folder: set JINX up there

``install`` puts the runtime into ``.agent/`` (``jinx.py`` and ``src/jinx/``, and with them the text of the license, ``LICENSE.md``
and its translations: a copy of JINX does not go anywhere without it), the JINX rules into the instruction file of
every editor (``CLAUDE.md`` for Claude Code, ``AGENTS.md`` for Codex CLI, OpenCode, Grok Build and Kimi Code CLI, ``GEMINI.md``
for Gemini CLI), the ``/jinx`` command into the skill folders the editors read (``.claude/skills/jinx/`` and ``.agents/skills/jinx/``),
every other skill shipped with the release (``find-skills``, ``skill-creator``, ``skill-preparer``) into both of those folders, and the lines that
keep the runtime state out of git into ``.gitignore``, then runs ``doctor``. Run it again after
``pip install -U`` and it brings the runtime up to date: a file that was changed since it was installed (by a person, or
by JINX improving its own source) is left alone, and the new version is written beside it as ``<name>.new``.

The instruction files and .gitignore are not owned by JINX: only the text between its markers is ever written, and a
project's own text around it is kept as it is, line endings included. Installation uses the declared runtime dependencies
(PyYAML, Pydantic and filelock); build-time YAML parsing is declared separately in pyproject.toml.

``/jinx`` is a skill: the model of the editor calls it by name and gets back what JINX printed. In Claude Code the skill
runs the runtime itself (the shell command is in the skill, not in the rules, and not in what the model reads); the other
editors have no way to run a command for a skill, so theirs tells the model which command to run.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import shutil
import shlex
import subprocess
import sys
from pathlib import Path

import yaml
from typing import Dict, List, Optional, Sequence, Tuple

from . import prompts
from .config import INSTALL_COMMAND_TIMEOUT_S, INSTALL_LOCK_TIMEOUT_S
from .fileops import replace_file
from .locking import process_lock
from .yamlutil import load_yaml_document

PKG = Path(__file__).resolve().parent               # the jinx package this code belongs to
AGENT_DIR = ".agent"
MANIFEST = ".installed.yaml"                        # under .agent/: what an install wrote, to tell a changed file from an untouched one
BASELINE = ".selfpatch_baseline"                    # under .agent/: the source a run is judged against (selfpatch.BASELINE_DIR)
# The text a project gets in its instruction files / .gitignore is the text between these markers in the repository's own files.
_RULES = re.compile(r"<!--\s*JINX:BEGIN\b.*?-->.*?<!--\s*JINX:END\s*-->", re.S)
_IGNORE = re.compile(r"# >>> JINX >>>.*?# <<< JINX <<<", re.S)
_LEGACY_RULES = re.compile(r"route absolutely every single user message")     # the rules of a copy made without `jinx install`
_VERSION = re.compile(r"""__version__\s*=\s*["']([^"']+)["']""")
_PYTHON_MIN = (3, 11)

# The instruction file each editor reads (always, for the whole session), and the editors that read it. OpenCode reads
# AGENTS.md and falls back to CLAUDE.md only where there is no AGENTS.md; Grok Build reads both files; Kimi Code CLI reads
# AGENTS.md and no other of the three.
INSTRUCTION_FILES = (("CLAUDE.md", "Claude Code"),
                     ("AGENTS.md", "Codex CLI, OpenCode, Grok Build and Kimi Code CLI"),
                     ("GEMINI.md", "Gemini CLI"))
# The skill that is `/jinx`, in the folder each group of editors reads. A skill is a SKILL.md that the model of the editor
# loads by its name when the rules (or the person) tell it to. OpenCode reads both folders and takes the second; so does
# Grok Build (its search tries `.agents` before `.claude`, and the first skill of a name is the one it keeps). Kimi Code CLI
# reads `.agents/skills` (and its own `.kimi-code/skills`), not `.claude/skills`.
CLAUDE_SKILL = ".claude/skills/jinx/SKILL.md"
AGENTS_SKILL = ".agents/skills/jinx/SKILL.md"
SKILLS = ((CLAUDE_SKILL, "Claude Code"), (AGENTS_SKILL, "Gemini CLI, Codex CLI, OpenCode, Grok Build and Kimi Code CLI"))
# The skill folders of both editor groups. Skills other than /jinx are written to both: an editor can read either one.
SKILL_FOLDERS = (".claude/skills", ".agents/skills")
# Where the release's text is left when the file in the project is the person's by now (a file of the project is never replaced then).
_NEW_NAME = {".gitignore": "gitignore.new", CLAUDE_SKILL: "jinx-skill-claude.md.new", AGENTS_SKILL: "jinx-skill-agents.md.new"}
_SKIP_SKILL_FILES = ("__pycache__", "*.pyc", ".DS_Store")
_EDITORS = ("claude", "codex", "opencode", "gemini", "grok", "kimi")        # how the editors are started
# The text of the license, English first (it is the one that governs). A project that is given the runtime is given it with this.
LICENSE_FILES = ("LICENSE.md", "LICENSE_RU.md", "LICENSE_ZH.md")


class InstallError(Exception):
    """Something the person has to fix; the message says what."""


class Kit:
    """Release payload: runtime entry, .gitignore template, license files and shipped skills.

    All instruction, skill, alert and error text is generated from prompts.yaml.
    """

    def __init__(self, entry: Path, ignore: Path, package: Path, licenses: Optional[Dict[str, Path]] = None,
                 skill_folders: Optional[Sequence[Path]] = None):
        """``entry``: jinx.py. ``ignore``: the source of the .gitignore lines. Prompt/rule text is generated from prompts.yaml.
        ``package``: the folder of the jinx package. ``licenses``: license files by name. ``skill_folders``: shipped skills."""
        self.entry, self.ignore, self.package = entry, ignore, package
        self.licenses: Dict[str, Path] = licenses or {}
        self.skill_folders: Sequence[Path] = tuple(skill_folders or ())

    @property
    def version(self) -> str:
        """The version of this release (``unknown`` where it cannot be read)."""
        return read_version(self.package / "__init__.py") or "unknown"


def _licenses(folder: Path) -> Dict[str, Path]:
    """The files of the license text that are in ``folder``, by name."""
    return {name: folder / name for name in LICENSE_FILES if (folder / name).is_file()}


def find_kit() -> Kit:
    """The kit of this copy of JINX: packed next to the package by the build (``pip install``), or the checkout itself."""
    packed = PKG / "_kit"
    if (packed / "jinx.py").is_file():
        kit = Kit(packed / "jinx.py", packed / "gitignore", PKG, _licenses(packed),
                  tuple(packed / "skills" / folder for folder in SKILL_FOLDERS))
    else:
        agent = PKG.parent.parent                   # a checkout: .agent/src/jinx
        root = agent.parent
        kit = Kit(agent / "jinx.py", root / ".gitignore", PKG, _licenses(root),
                  tuple(root / folder for folder in SKILL_FOLDERS))
    missing = [p.name for p in (kit.entry, kit.ignore) if not p.is_file()]
    if LICENSE_FILES[0] not in kit.licenses:
        missing.append(LICENSE_FILES[0])
    if missing:
        raise InstallError(prompts.INSTALL_KIT_INCOMPLETE.format(missing=", ".join(missing)))
    return kit


def read_version(init: Path) -> Optional[str]:
    """The ``__version__`` that ``init`` (the ``__init__.py`` of a jinx package) declares; None where it cannot be read."""
    try:
        m = _VERSION.search(init.read_text(encoding="utf-8"))
    except OSError:
        return None
    return m.group(1) if m else None


# --------------------------------------------------------------------------- the /jinx skill
def claude_skill(python: str = "python", shell: str = "bash") -> str:
    """Backward-compatible installer wrapper; prompt text lives in prompts.yaml."""
    return prompts.claude_skill(python, shell)


def agents_skill(python: str = "python", shell: str = "bash") -> str:
    """Backward-compatible installer wrapper; prompt text lives in prompts.yaml."""
    return prompts.agents_skill(python, shell)


def _python_command(executable: str, shell: str) -> str:
    """Quote an interpreter path for the exact shell that executes an editor skill."""
    executable = os.path.abspath(executable)
    if shell == "powershell":
        return "'" + executable.replace("'", "''") + "'"
    if os.name == "nt":
        drive, tail = os.path.splitdrive(executable)
        if drive:
            executable = "/%s%s" % (drive[0].lower(), tail.replace("\\", "/"))
    return shlex.quote(executable)


def skill_text(name: str, python: str, shell: str) -> str:
    """The text this release writes to the skill file ``name``."""
    command = _python_command(python, shell)
    return claude_skill(command, shell) if name == CLAUDE_SKILL else agents_skill(command, shell)


def default_shell() -> str:
    """The shell Claude Code runs the skill's command in: PowerShell on Windows (where it is there without Git Bash), else bash."""
    return "powershell" if os.name == "nt" else "bash"


_SKILL_COMMAND = re.compile(r"^\s*(?P<command>.+?)\s+\.agent/jinx\.py(?:\s|$)")


def _skill_command(text: str) -> Optional[Tuple[str, str]]:
    """Return (interpreter, shell) from the executable command in a generated skill."""
    for line in text.splitlines():
        if "allowed-tools:" in line:
            continue
        match = _SKILL_COMMAND.search(line)
        if not match:
            continue
        command = match.group("command").strip()
        if command.startswith("&"):
            # PowerShell single-quoted strings escape an apostrophe by doubling it (''),
            # unlike POSIX shlex. Parse this generated form explicitly so a Windows
            # user profile such as O'Neil is preserved by `jinx doctor`.
            executable_text = command[1:].strip()
            if executable_text.startswith("'"):
                chars: List[str] = []
                index = 1
                while index < len(executable_text):
                    char = executable_text[index]
                    if char == "'":
                        if index + 1 < len(executable_text) and executable_text[index + 1] == "'":
                            chars.append("'")
                            index += 2
                            continue
                        if executable_text[index + 1:].strip():
                            return None
                        return "".join(chars), "powershell"
                    chars.append(char)
                    index += 1
                return None
            try:
                words = shlex.split(executable_text, posix=False)
            except ValueError:
                return None
            return (words[0], "powershell") if len(words) == 1 else None
        try:
            words = shlex.split(command, posix=True)
        except ValueError:
            return None
        if words:
            executable = words[0]
            if os.name == "nt":
                match = re.match(r"^/([a-zA-Z])/(.*)$", executable)
                if match:
                    executable = match.group(1).upper() + ":\\" + match.group(2).replace("/", "\\")
            return executable, "bash"
    return None


def _skill_python(text: str) -> Optional[str]:
    parsed = _skill_command(text)
    return parsed[0] if parsed else None


def _skill_shell(text: str) -> str:
    """The shell encoded by the command body or Claude frontmatter."""
    if re.search(r"^shell:\s*powershell\s*$", text, re.M):
        return "powershell"
    parsed = _skill_command(text)
    return parsed[1] if parsed else default_shell()


def _chosen_shell(root: Path) -> str:
    """The shell the skill of Claude Code in the project is written for, so that `--claude-shell` is asked for once, not on every update."""
    try:
        return _skill_shell((root / CLAUDE_SKILL).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        return default_shell()


def _skill_tree(source: Path) -> Dict[str, bytes]:
    """{path inside a skill folder: content} of every file of one skill."""
    files: Dict[str, bytes] = {}
    for path in sorted(source.rglob("*")):
        if not path.is_file() or any(fnmatch.fnmatch(path.name, pat) for pat in _SKIP_SKILL_FILES):
            continue
        files[path.relative_to(source).as_posix()] = path.read_bytes()
    return files


def release_skills(kit: Kit) -> Dict[str, bytes]:
    """Build both editor skill trees; bundled model prompts are sourced only from prompts.yaml."""
    sources: Dict[str, Path] = {}
    for folder in kit.skill_folders:
        if not folder.is_dir():
            continue
        for skill in sorted(folder.iterdir()):
            if skill.is_dir() and skill.name not in ("jinx", *prompts.BUILTIN_SKILLS):
                sources.setdefault(skill.name, skill)
    files: Dict[str, bytes] = {}
    for name, text in prompts.BUILTIN_SKILLS.items():
        data = text.encode("utf-8")
        for folder in SKILL_FOLDERS:
            files[f"{folder}/{name}/SKILL.md"] = data
    for name, source in sorted(sources.items()):
        for rel, data in _skill_tree(source).items():
            for folder in SKILL_FOLDERS:
                files[f"{folder}/{name}/{rel}"] = data
    return files


def _is_support_skill(rel: str) -> bool:
    """``rel`` is a file of a skill other than /jinx in one of the editor skill folders."""
    parts = rel.split("/")
    return len(parts) > 3 and "/".join(parts[:2]) in SKILL_FOLDERS and parts[2] != "jinx"


def install_skills(root: Path, files: Dict[str, bytes], known: Dict[str, str], force: bool = False,
                   record: Optional[Dict[str, str]] = None) -> Tuple[List[Tuple[str, str]], Dict[str, str]]:
    """Writes the skills of the release into the project's skill folders. Returns (what happened, path) per file and
    the digests to record, in the same shape as ``install_runtime``: a file changed by hand is kept, not overwritten."""
    done: List[Tuple[str, str]] = []
    record = {} if record is None else record
    for rel, data in sorted(files.items()):
        target, note = _write_target(root, rel)
        if target is None:
            _write(root / AGENT_DIR / _new_name(rel), data)
            done.append(("kept", rel))
            continue
        status, want = put_file(target, data.decode("utf-8"), known.get(rel), force)
        if want is not None:
            record[rel] = want
        elif rel in known:
            record[rel] = known[rel]
        release_copy = root / AGENT_DIR / _new_name(rel)
        if status == "kept":
            _write(release_copy, data)
        elif release_copy.exists():
            release_copy.unlink()
        done.append((status, rel + (f" ({note})" if note else "")))
    for rel, old in sorted(known.items()):             # a skill file of an earlier release, not part of this one
        if not _is_support_skill(rel) or rel in files:
            continue
        target, _note = _write_target(root, rel)
        if target is None or not target.is_file():
            continue
        if digest(target.read_bytes()) == old or force:
            target.unlink()
            done.append(("removed", rel))
        else:
            record[rel] = old
            done.append(("kept", rel))
    return done, record


# --------------------------------------------------------------------------- files
def digest(data: bytes) -> str:
    """Line endings do not count: a checkout that converts them (``core.autocrlf``) has not changed a file."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _write(path: Path, data: bytes) -> None:
    """Writes ``data`` to ``path`` whole or not at all: into a temporary file beside it, which then takes its place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".jinx-tmp")
    tmp.write_bytes(data)
    replace_file(tmp, path)


def runtime_files(kit: Kit) -> Dict[str, bytes]:
    """{path under .agent/: content} of the runtime of this release, and of the text of the license that goes with it."""
    files = {"jinx.py": kit.entry.read_bytes()}
    for pattern in ("*.py", "*.yaml"):
        for p in sorted(kit.package.glob(pattern)):
            files[f"src/jinx/{p.name}"] = p.read_bytes()
    for name, path in sorted(kit.licenses.items()):
        files[name] = path.read_bytes()
    return files


def _save_manifest(agent: Path, version: str, files: Dict[str, str], blocks: Dict[str, str]) -> None:
    """Records what an install wrote, for the next one (see ``_load_manifest``)."""
    _write(agent / MANIFEST, (yaml.safe_dump({"jinx": version, "files": files, "blocks": blocks}, allow_unicode=True,
                                        sort_keys=True, default_flow_style=False) + "\n").encode("utf-8"))


def _reject_duplicate_json_keys(pairs):
    """JSON object hook used only to import the pre-YAML install manifest without data loss."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(prompts.ERROR_MESSAGES['install.duplicate_manifest_key'].format(key=key))
        result[key] = value
    return result


def _load_manifest(agent: Path) -> Dict[str, Dict[str, str]]:
    """Load the current YAML manifest, or import the pre-YAML JSON manifest once.

    ``blocks`` holds both kinds of project file: instruction files/.gitignore, where JINX owns only a marked block,
    and complete skills written by JINX. The legacy JSON file is read-only compatibility input; the next successful
    install writes the canonical block-style ``.installed.yaml`` manifest and never creates JSON.
    """
    out: Dict[str, Dict[str, str]] = {"files": {}, "blocks": {}}
    manifest = agent / MANIFEST
    if manifest.exists():
        try:
            data = load_yaml_document(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeError, yaml.YAMLError, RecursionError):
            return out
    else:
        legacy = agent / ".installed.json"
        if not legacy.exists():
            return out
        try:
            raw = legacy.read_text(encoding="utf-8-sig")
            if len(raw.encode("utf-8")) > 2_000_000:
                return out
            data = json.loads(raw, object_pairs_hook=_reject_duplicate_json_keys)
        except (OSError, UnicodeError, ValueError, json.JSONDecodeError, RecursionError):
            return out
    for key in out:
        part = data.get(key) if isinstance(data, dict) else None
        if isinstance(part, dict):
            out[key] = {
                str(k): str(v) for k, v in part.items()
                if isinstance(k, str) and isinstance(v, str) and k and v
            }
    # The manifest is a file of the project, and a project is not always one's own. An install deletes the files
    # it lists that a release no longer has, so a path that leads out of .agent/ (``../..``, absolute, or through
    # a link such as ``.agent/link`` to a folder elsewhere) is never one that it wrote: it is dropped here, before
    # anything is done with it.
    out["files"] = {rel: digest_ for rel, digest_ in out["files"].items()
                    if _stays_under_agent(rel) and _real_inside(agent, rel)}
    out["blocks"] = {rel: digest_ for rel, digest_ in out["blocks"].items()
                     if _stays_under_agent(rel)}
    return out


def _stays_under_agent(rel: str) -> bool:
    """``rel`` is a relative path that stays below the folder it is taken from: no ``..``, no root, no drive."""
    path = Path(rel.replace("\\", "/"))
    return bool(path.parts) and not path.is_absolute() and ".." not in path.parts and ":" not in path.parts[0]


def _real_inside(agent: Path, rel: str) -> bool:
    """The folder that holds ``rel`` is really below ``agent``: no folder on the way to it is a link that leads out.

    ``_stays_under_agent`` reads the path as written; this one asks the file system, because ``.agent/link`` can be
    a link to a folder elsewhere, and ``link/file`` then names a file that is not under ``.agent/`` at all.
    (``agent`` itself may be a link: both sides are resolved. A file that is a link is another matter: removing it
    removes the link, and the file it points to stays.)
    """
    try:
        (agent / rel).parent.resolve().relative_to(agent.resolve())
    except (OSError, ValueError, RuntimeError):                 # not below it, or a chain of links that loops
        return False
    return True


def _active_runs(agent: Path) -> List[str]:
    """Runs that have not ended: the run state is their flag. Their source is not to change under them.

    So is a self-patch baseline: it is dropped when a run ends cleanly and left when one died with an edit of JINX's
    own source in flight, for the next start to judge. A runtime replaced under it would be rolled back to it.
    """
    found = [p for p in [agent / "jinx_run_state.yaml", *sorted((agent / "ipc" / "sessions").glob("*/jinx_run_state.yaml"))]
             if p.is_file()]
    names = [p.parent.name if p.parent != agent else "the shared run" for p in found]
    if (agent / BASELINE).exists():
        names.append("a self-patch check that did not finish")
    return names


def install_runtime(agent: Path, files: Dict[str, bytes], known: Dict[str, str], force: bool = False,
                    record: Optional[Dict[str, str]] = None) -> Tuple[List[Tuple[str, str]], Dict[str, str]]:
    """Writes the runtime into ``agent``. Returns (what happened, path) per file (added, updated, same, kept, removed)
    and the digests to record.

    A file that differs from the release is replaced only when it is what the last install wrote (nobody changed
    it since) or with ``force``; otherwise it stays, and the release's version is written beside it as ``.new``.
    The digests go into ``record`` as the files are written (the dict is handed back), so that a caller whose install
    fails half way still has the ones of the files that were written.
    """
    done: List[Tuple[str, str]] = []
    record = {} if record is None else record
    for rel, data in sorted(files.items()):
        target, want = agent / rel, digest(data)
        leftover = target.with_name(target.name + ".new")
        if not target.exists():
            _write(target, data)
            record[rel] = want
            done.append(("added", rel))
            continue
        have = digest(target.read_bytes())
        if have == want or force or known.get(rel) == have:
            if have != want:
                _write(target, data)
            leftover.unlink(missing_ok=True)
            record[rel] = want
            done.append(("same" if have == want else "updated", rel))
        else:
            _write(leftover, data)
            if rel in known:
                record[rel] = known[rel]
            done.append(("kept", rel))
    for rel, old in sorted(known.items()):               # written by an earlier release, not part of this one
        if rel in files or not (agent / rel).is_file():
            continue
        if digest((agent / rel).read_bytes()) == old or force:
            (agent / rel).unlink()
            done.append(("removed", rel))
        else:
            record[rel] = old
            done.append(("kept", rel))
    return done, record


def merge_block(path: Path, block: str, pattern: "re.Pattern[str]", what: str, recorded: Optional[str],
                force: bool = False) -> Tuple[str, Optional[str]]:
    """Puts ``block`` into the text file at ``path``: in place of the block that is there, else at the end.

    Returns (what happened, the digest to record): created, added, updated, same or kept. A block that is there and
    is not what the last install wrote is the person's by now (the README lets them restrict the rules, say): it is
    kept unless ``force``. Everything outside the block stays as it was, and so do the line endings of the file.
    """
    try:
        raw: Optional[bytes] = path.read_bytes()
    except FileNotFoundError:
        raw = None
    if raw is None:
        _write(path, (block + "\n").encode("utf-8"))
        return "created", digest(block.encode("utf-8"))
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise InstallError(prompts.INSTALL_TEXT_NOT_UTF8.format(name=path.name, reason=e.reason, what=what)) from e
    bom = "﻿" if text.startswith("﻿") else ""
    plain = text[len(bom):].replace("\r\n", "\n")
    found = pattern.search(plain)
    if found:
        current = found.group(0)
        if current == block:
            return "same", digest(block.encode("utf-8"))
        if not force and digest(current.encode("utf-8")) != recorded:
            return "kept", recorded
        merged, status = pattern.sub(lambda _m: block, plain, count=1), "updated"
    else:
        merged, status = (plain.rstrip("\n") + "\n\n" if plain.strip() else "") + block + "\n", "added"
    out = merged.replace("\n", "\r\n") if "\r\n" in text else merged
    _write(path, (bom + out).encode("utf-8"))
    return status, digest(block.encode("utf-8"))


def put_file(path: Path, text: str, recorded: Optional[str], force: bool = False) -> Tuple[str, Optional[str]]:
    """Writes a file that is JINX's from the first line to the last (a skill). Returns (what happened, the digest to record):
    created, updated, same or kept. A file that is there and is not what the last install wrote is the person's by now:
    it is kept unless ``force``."""
    data = text.encode("utf-8")
    want = digest(data)
    try:
        have: Optional[str] = digest(path.read_bytes())
    except FileNotFoundError:
        have = None
    if have is None:
        _write(path, data)
        return "created", want
    if have == want:
        return "same", want
    if force or have == recorded:
        _write(path, data)
        return "updated", want
    return "kept", recorded


def _rules_state(path: Path) -> str:
    """``ok``: the JINX rules are in the file, between their markers. ``legacy``: they are there without the markers (an
    install by hand, before ``jinx install`` existed). ``none``: they are not (or the file is not there, or not text)."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return "none"
    if _RULES.search(text):
        return "ok"
    return "legacy" if _LEGACY_RULES.search(text) else "none"


def _has_legacy_rules(path: Path) -> bool:
    """The JINX rules are in the file without their markers (see ``_rules_state``)."""
    return _rules_state(path) == "legacy"


def _has_own_text(path: Path) -> bool:
    """The file holds text of the project's own, besides the JINX rules."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    return bool(_RULES.sub("", text.replace("\r\n", "\n")).strip())


def _write_target(root: Path, name: str) -> Tuple[Optional[Path], str]:
    """(the file ``name`` of the project is written to, what to say about it). ``None``: it is not written.

    A link that leads into the project is followed (CLAUDE.md -> AGENTS.md is a usual way to keep one file of rules), so
    that writing does not replace the link by a file of its own. A link that leads out of the project is not: the file
    it names is shared with other projects, and what JINX writes does not belong in it.
    """
    path = root / name
    real = Path(os.path.realpath(path))
    if real == path:
        return path, ""
    if real != root and root not in real.parents:
        return None, prompts.INSTALL_LINK_OUTSIDE_PROJECT.format(target=real)
    return real, prompts.INSTALL_LINK_INSIDE_PROJECT.format(
        target=real.relative_to(root).as_posix())


def _block(source: Path, pattern: "re.Pattern[str]", what: str) -> str:
    """The block of ``source`` that ``pattern`` finds between its markers: the text a project is given (``what`` names it)."""
    try:
        m = pattern.search(source.read_text(encoding="utf-8").replace("\r\n", "\n"))
    except OSError as e:
        raise InstallError(prompts.INSTALL_SOURCE_READ_FAILED.format(what=what, error=e)) from e
    if not m:
        raise InstallError(prompts.INSTALL_SOURCE_MARKERS_MISSING.format(source=source, what=what))
    return m.group(0)


def _new_name(name: str) -> str:
    """The name, under .agent/, that this release's version of the project's file ``name`` is left under when the file stays."""
    return _NEW_NAME.get(name, f"{name}.new")


# --------------------------------------------------------------------------- install
def _install_unlocked(root: Path, force: bool = False, shell: Optional[str] = None, out=print,
                      agents_shell: Optional[str] = None) -> int:
    """Installs JINX into the project at ``root`` (``jinx install``), then runs ``check``. Returns the exit code: 0 when the
    project is ready for JINX.

    ``force`` replaces changed files; ``shell`` selects Claude Code's command shell; ``agents_shell`` selects the shell
    used by the AGENTS.md editor group; ``out`` prints the report. Both shells default to the platform default.
    """
    root = root.resolve()
    if not root.is_dir():
        out(prompts.ERROR_MESSAGES["install.root_not_folder"].format(root=root))
        return 1
    if not force and root in (Path.home().resolve(), Path(root.anchor)):
        out(prompts.ERROR_MESSAGES["install.root_unsafe"].format(root=root))
        return 1
    try:
        kit = find_kit()
        rules = prompts.project_instruction_block()
        ignore = _block(kit.ignore, _IGNORE, ".gitignore lines")
    except InstallError as e:
        out(prompts.ERROR_MESSAGES["install.error_prefix"].format(error=e))
        return 1
    agent = root / AGENT_DIR
    out(prompts.INSTALL_TEXT["header"].format(version=kit.version, root=root))
    files: Dict[str, str] = {}
    blocks: Dict[str, str] = {}
    progress: Dict[str, str] = {}
    skill_progress: Dict[str, str] = {}
    own_tree, written = True, False             # a manifest is kept only where the runtime is written (not in JINX's own tree)
    try:
        known = _load_manifest(agent)
        files, blocks = dict(known["files"]), dict(known["blocks"])
        own_tree = (agent / "src" / "jinx").resolve() == kit.package.resolve()
        if own_tree:
            out(prompts.INSTALL_TEXT["own_tree"])
        else:
            busy = _active_runs(agent)
            if busy and (agent / "jinx.py").exists() and not force:
                out(prompts.ERROR_MESSAGES["install.active_run"].format(sessions=", ".join(busy[:4])))
                return 1
            written = True
            try:
                done, files = install_runtime(agent, runtime_files(kit), known["files"], force, progress)
            except OSError:
                files = {**files, **progress}           # the files it wrote before it failed are on record all the same
                raise
            _save_manifest(agent, kit.version, files, blocks)       # at once: a failure below must not leave the runtime unrecorded
            if (agent / BASELINE).exists():             # --force: the baseline is the old release, it would undo this one
                shutil.rmtree(agent / BASELINE, ignore_errors=True)
                out(prompts.INSTALL_TEXT["baseline_dropped"].format(baseline=BASELINE))
            tally: Dict[str, int] = {}
            for status, _rel in done:
                tally[status] = tally.get(status, 0) + 1
            out(prompts.INSTALL_TEXT["runtime_tally"].format(
                tally=", ".join(f"{n} {s}" for s, n in sorted(tally.items()))))
            for _status, rel in (d for d in done if d[0] == "kept"):
                out(prompts.INSTALL_TEXT["kept_runtime"].format(
                    agent=AGENT_DIR, rel=rel, new_name=rel + ".new",
                    force_note="" if force else prompts.INSTALL_TEXT["force_note"]))
        wanted = [(name, rules, _RULES, "rules") for name, _editor in INSTRUCTION_FILES]
        wanted.append((".gitignore", ignore, _IGNORE, ".gitignore lines"))
        created: List[str] = []
        for name, block, pattern, what in wanted:
            label = "JINX rules" if name != ".gitignore" else "JINX lines"
            new_name = _new_name(name)
            target, note = _write_target(root, name)
            if target is None:
                _write(agent / new_name, (block + "\n").encode("utf-8"))
                out(prompts.INSTALL_TEXT["shared_file"].format(
                    name=name, note=note, what=what, agent=AGENT_DIR, new_name=new_name))
                continue
            if name != ".gitignore" and _has_legacy_rules(target):
                _write(agent / new_name, (block + "\n").encode("utf-8"))
                out(prompts.INSTALL_TEXT["legacy_rules"].format(
                    name=name, label=label, agent=AGENT_DIR, new_name=new_name))
                continue
            status, blocks_digest = merge_block(target, block, pattern, what, blocks.get(name), force)
            if blocks_digest:
                blocks[name] = blocks_digest
            out(prompts.INSTALL_TEXT["file_status"].format(
                name=name, label=label, status=status, note=f" ({note})" if note else ""))
            if status == "created":
                created.append(name)
            if status == "kept":
                _write(agent / new_name, (block + "\n").encode("utf-8"))
                out(prompts.INSTALL_TEXT["kept_block"].format(
                    name=name, agent=AGENT_DIR, new_name=new_name,
                    force_note="" if force else prompts.INSTALL_TEXT["force_note"]))
            elif (agent / new_name).exists():
                (agent / new_name).unlink()
        if "AGENTS.md" in created and _has_own_text(root / "CLAUDE.md"):
            out(prompts.INSTALL_TEXT["editor_rules_note"])
        # Use the interpreter that ran `jinx install`, not the first `python` on PATH. This keeps the skill
        # bound to the exact environment where pip installed JINX and its dependencies (including pipx/venv).
        python = os.path.abspath(sys.executable)
        shell = shell or _chosen_shell(root)
        agents_shell = agents_shell or default_shell()
        for name, editors in SKILLS:
            new_name = _new_name(name)
            target, note = _write_target(root, name)
            skill_shell = shell if name == CLAUDE_SKILL else agents_shell
            text = skill_text(name, python, skill_shell)
            if target is None:
                _write(agent / new_name, text.encode("utf-8"))
                out(prompts.INSTALL_TEXT["shared_skill"].format(
                    name=name, note=note, agent=AGENT_DIR, new_name=new_name))
                continue
            status, skill_digest = put_file(target, text, blocks.get(name), force)
            if skill_digest:
                blocks[name] = skill_digest
            out(prompts.INSTALL_TEXT["jinx_skill_status"].format(
                command="/jinx", status=status, name=name, editors=editors,
                note=f" ({note})" if note else ""))
            if status == "kept":
                _write(agent / new_name, text.encode("utf-8"))
                out(prompts.INSTALL_TEXT["kept_skill"].format(
                    name=name, agent=AGENT_DIR, new_name=new_name,
                    force_note="" if force else prompts.INSTALL_TEXT["force_note"]))
            elif (agent / new_name).exists():
                (agent / new_name).unlink()
        done_skills, skill_progress = install_skills(root, release_skills(kit), blocks, force, skill_progress)
        # Keep the short settings skill and its canonical source immediately
        # available through the fingerprint-verified project file cache.
        from . import filecache
        for rel in (
            ".agents/skills/jinx-config/SKILL.md",
            ".claude/skills/jinx-config/SKILL.md",
            ".agent/src/jinx/config.py",
            ".agent/src/jinx/config.yaml",
            ".agent/src/jinx/prompts.py",
            ".agent/src/jinx/prompts.yaml",
        ):
            filecache.seed_path(root, rel)
        for rel in [rel for rel in blocks if _is_support_skill(rel)]:
            del blocks[rel]
        blocks.update(skill_progress)
        skill_tally: Dict[str, int] = {}
        for status, _rel in done_skills:
            skill_tally[status] = skill_tally.get(status, 0) + 1
        if skill_tally:
            out(prompts.INSTALL_TEXT["support_skill_tally"].format(
                tally=", ".join(f"{n} {s}" for s, n in sorted(skill_tally.items()))))
        for status, rel in (d for d in done_skills if d[0] == "kept"):
            out(prompts.INSTALL_TEXT["kept_support_skill"].format(
                rel=rel, agent=AGENT_DIR, new_name=_new_name(rel),
                force_note="" if force else prompts.INSTALL_TEXT["force_note"]))
        if not own_tree:
            _save_manifest(agent, kit.version, files, blocks)
    except (OSError, InstallError) as e:
        if written:                                     # what was written before the failure is on record, as far as it got
            try:
                blocks.update(skill_progress)
                _save_manifest(agent, kit.version, files, blocks)
            except OSError:
                pass
        out(prompts.ERROR_MESSAGES["install.error_prefix"].format(error=e))
        return 1
    return 0 if report(check(root, kit), out) else 1


def install(root: Path, force: bool = False, shell: Optional[str] = None, out=print,
            agents_shell: Optional[str] = None) -> int:
    """Install JINX under one project-wide process lock.

    Serializing the complete update prevents concurrent installers from racing
    over shared temporary filenames, manifests, instruction blocks and skills.
    """
    root = Path(root).resolve()
    # Let the implementation report the canonical validation error without
    # creating an .agent directory for a path that cannot be installed.
    if not root.is_dir() or (not force and root in (Path.home().resolve(), Path(root.anchor))):
        return _install_unlocked(root, force, shell, out, agents_shell)

    lock_path = root / AGENT_DIR / ".install.lock"
    with process_lock(lock_path, timeout=INSTALL_LOCK_TIMEOUT_S) as acquired:
        if not acquired:
            out(prompts.ERROR_MESSAGES["install.lock_busy"].format(lock=lock_path))
            return 1
        return _install_unlocked(root, force, shell, out, agents_shell)


# --------------------------------------------------------------------------- doctor
Check = Tuple[str, str, str]            # (ok | warn | FAIL, what, hint)


def _run_full(cmd: Sequence[str], cwd: Path, timeout: int = INSTALL_COMMAND_TIMEOUT_S) -> Tuple[int, str, str]:
    """Runs a command in ``cwd``: (its exit code, what it printed, what it printed as an error). 127 where it does not start."""
    try:
        r = subprocess.run(list(cmd), cwd=str(cwd), capture_output=True, text=True, errors="replace", timeout=timeout)
    except (OSError, subprocess.SubprocessError) as e:
        return 127, "", str(e)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def _run(cmd: Sequence[str], cwd: Path, timeout: int = INSTALL_COMMAND_TIMEOUT_S) -> Tuple[int, str]:
    """Runs a command in ``cwd``: (its exit code, what it said: the error text if there is one, else the output)."""
    code, stdout, stderr = _run_full(cmd, cwd, timeout)
    return code, (stderr or stdout)


def _interpreters(cwd: Path) -> List[str]:
    """Supported interpreters, preferring the exact interpreter running this installer."""
    probe = "import sys; sys.exit(0 if sys.version_info >= %r else 1)" % (_PYTHON_MIN,)
    candidates = [os.path.abspath(sys.executable)]
    candidates.extend(path for name in ("python", "python3", "py") if (path := shutil.which(name)))
    found: List[str] = []
    seen = set()
    for candidate in candidates:
        key = os.path.normcase(os.path.abspath(candidate))
        if key in seen:
            continue
        seen.add(key)
        if _run([candidate, "-c", probe], cwd, 30)[0] == 0:
            found.append(candidate)
    return found


def _doctor(key: str, **values: object) -> str:
    """Render a doctor diagnostic from the canonical prompt catalog."""
    return prompts.DOCTOR_TEXT[key].format(**values)


def check(root: Path, kit: Optional[Kit] = None) -> List[Check]:
    """Everything that decides whether JINX runs in ``root``, one line each."""
    out: List[Check] = []
    agent = root / AGENT_DIR
    runtime = (agent / "jinx.py").is_file() and (agent / "src" / "jinx" / "cli.py").is_file()
    out.append(("ok" if runtime else "FAIL", _doctor("runtime.label"),
                "" if runtime else _doctor("runtime.missing")))
    if runtime:
        have = read_version(agent / "src" / "jinx" / "__init__.py") or "unknown"
        latest = kit.version if kit else have
        out.append(("ok" if have == latest else "warn", _doctor("runtime.version", version=have),
                    "" if have == latest else _doctor("runtime.update", latest=latest)))
        own = (agent / "src" / "jinx").resolve() == PKG.resolve()
        licensed = (agent / LICENSE_FILES[0]).is_file() or (own and (root / LICENSE_FILES[0]).is_file())
        out.append(("ok" if licensed else "warn", _doctor("license.label"),
                    "" if licensed else _doctor("license.missing", license=LICENSE_FILES[0], agent=AGENT_DIR)))
    works = _interpreters(root)
    usable = works[0] if works else None
    out.extend(_check_editors(root, kit, usable))
    out.extend(_check_skills(root, kit))
    ignore_ok = False
    try:
        ignore_ok = bool(_IGNORE.search((root / ".gitignore").read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError):
        pass
    out.append(("ok" if ignore_ok else "warn", _doctor("gitignore.label"),
                "" if ignore_ok else _doctor("gitignore.missing")))
    if usable is None:
        out.append(("FAIL", _doctor("python.minimum", major=_PYTHON_MIN[0], minor=_PYTHON_MIN[1]),
                    _doctor("python.install")))
    else:
        out.append(("ok", _doctor("python.available", python=usable, major=_PYTHON_MIN[0], minor=_PYTHON_MIN[1]), ""))
        probe = (
            "from importlib.metadata import version; import re; "
            "v=lambda name: tuple(int(n) for n in re.findall(r'\\d+', version(name))[:3]); "
            "assert v('pyyaml') >= (6, 0, 4) and v('pydantic') >= (2, 14, 4) and v('filelock') >= (4, 3, 3)"
        )
        code, why = _run([usable, "-c", probe], root, 60)
        out.append(("ok" if code == 0 else "FAIL", _doctor("dependencies.label"),
                    "" if code == 0 else _doctor("dependencies.repair", python=usable)))
        if runtime and code == 0:
            code, why = _run([usable, "-c", "import sys; sys.path.insert(0, '.agent/src'); "
                                            "import jinx.cli, jinx.runner, jinx.sessions"], root, 60)
            out.append(("ok" if code == 0 else "FAIL", _doctor("runtime.loads"),
                        "" if code == 0 else (why.splitlines() or [_doctor("runtime.no_output")])[-1][:200]))
            code, stdout, stderr = _run_full([usable, f"{AGENT_DIR}/jinx.py", "--via", "/jinx", "--args", "--peek"], root, 60)
            reached = code == 0 and not re.search(r"^\[JINX_EXIT\]", stdout, re.M)
            said = [line for line in (stderr or stdout).splitlines() if line.strip()]
            out.append(("ok" if reached else "FAIL", _doctor("runtime.reaches"),
                        "" if reached else (said or [_doctor("runtime.no_output")])[-1][:200]))
    code, top = _run(["git", "rev-parse", "--show-toplevel"], root, 30)
    if code != 0:
        out.append(("warn", _doctor("git.label"), _doctor("git.unavailable")))
    elif Path(top).resolve() != root.resolve():
        out.append(("warn", _doctor("git.label"), _doctor("git.nested", top=top)))
    else:
        out.append(("ok", _doctor("git.label"), ""))
    editors = [e for e in _EDITORS if shutil.which(e)]
    out.append(("ok" if editors else "warn", _doctor("editor.label"),
                ", ".join(editors) if editors else _doctor("editor.required")))
    return out


def _check_editors(root: Path, kit: Optional[Kit], usable: Optional[str]) -> List[Check]:
    """Check editor instruction blocks and the matching /jinx skill."""
    current: Optional[str] = prompts.project_instruction_block() if kit else None
    states = [(name, editor, _rules_state(root / name)) for name, editor in INSTRUCTION_FILES]
    told = any(state != "none" for _name, _editor, state in states)
    out: List[Check] = []
    for name, editor, state in states:
        target, note = _write_target(root, name)
        shared = target is None
        if state == "ok":
            block = _RULES.search((root / name).read_text(encoding="utf-8").replace("\r\n", "\n"))
            if current is not None and block is not None and block.group(0) != current:
                path = f"{AGENT_DIR}/{_new_name(name)}"
                fix = (_doctor("rules.outdated.shared", name=name, note=note, path=path) if shared
                       else _doctor("rules.outdated.local", path=path))
                out.append(("warn", _doctor("rules.outdated.label", name=name), f"{editor}: {fix}"))
            else:
                out.append(("ok", _doctor("rules.current", name=name), editor))
        elif state == "legacy":
            out.append(("warn", _doctor("rules.legacy.label", name=name),
                        _doctor("rules.legacy.hint", path=f"{AGENT_DIR}/{_new_name(name)}")))
        else:
            path = f"{AGENT_DIR}/{_new_name(name)}"
            fix = (_doctor("rules.missing.shared", name=name, note=note, path=path) if shared
                   else _doctor("rules.missing.local"))
            out.append(("warn" if told else "FAIL", _doctor("rules.missing.label", name=name),
                        _doctor("rules.missing.hint", editor=editor, fix=fix)))
    wants_claude = states[0][2] != "none"
    wants_agents = any(state != "none" for _name, _editor, state in states[1:])
    for name, editors in SKILLS:
        needed = wants_claude if name == CLAUDE_SKILL else wants_agents
        path = root / name
        try:
            text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        except (OSError, UnicodeDecodeError):
            target, note = _write_target(root, name)
            fix = (_doctor("skill.missing.shared", name=name, note=note) if target is None
                   else _doctor("skill.missing.local"))
            hint_key = "skill.missing.needed" if needed else "skill.missing.optional"
            out.append(("FAIL" if needed else "warn", _doctor("skill.missing.label", name=name),
                        _doctor(hint_key, editors=editors, fix=fix)))
            continue
        python = _skill_python(text)
        shell = _skill_shell(text)
        release_path = f"{AGENT_DIR}/{_new_name(name)}"
        if python is None:
            out.append(("warn", _doctor("skill.no_command.label", name=name),
                        _doctor("skill.no_command.hint", path=release_path)))
        elif text != skill_text(name, python, shell):
            out.append(("warn", _doctor("skill.outdated.label", name=name),
                        _doctor("skill.outdated.hint", editors=editors, path=release_path)))
        elif shutil.which(python) is None:
            out.append(("FAIL", _doctor("skill.python_missing.label", name=name, python=python),
                        _doctor("skill.python_missing.hint", usable=usable or "no Python 3.11+ found")))
        else:
            label = _doctor("skill.ready.label", name=name)
            out.append(("ok", label, editors + (" (runs in PowerShell)" if name == CLAUDE_SKILL and shell == "powershell" else "")))
    return out


def _check_skills(root: Path, kit: Optional[Kit]) -> List[Check]:
    """Check bundled skill snapshots against their canonical release text.

    Presence alone is not enough: a stale copy would keep feeding an old prompt to
    the editor even after prompts.yaml changed. Built-in prompt skills are compared
    byte-for-byte after newline normalization. Locally edited copies are reported
    but never overwritten by doctor; install writes the new release beside them.
    """
    names = set(prompts.BUILTIN_SKILLS)
    names.update(path.name for folder in (kit.skill_folders if kit else ()) if folder.is_dir()
                 for path in folder.iterdir() if path.is_dir() and path.name not in ("jinx", *prompts.BUILTIN_SKILLS))
    if not names:
        return []
    out: List[Check] = []
    for folder in SKILL_FOLDERS:
        for name in sorted(names):
            target = root / folder / name / "SKILL.md"
            if not target.is_file():
                out.append(("warn", _doctor("support_skills.missing.label", folder=folder, name=name),
                            _doctor("support_skills.missing", names=name)))
                continue
            canonical = prompts.BUILTIN_SKILLS.get(name)
            if canonical is not None:
                try:
                    actual = target.read_bytes()
                except OSError as e:
                    out.append(("warn", _doctor("support_skills.unreadable.label", folder=folder, name=name),
                                _doctor("support_skills.unreadable", error=e)))
                    continue
                if digest(actual) != digest(canonical.encode("utf-8")):
                    rel = f"{folder}/{name}/SKILL.md"
                    release_copy = f"{AGENT_DIR}/{_new_name(rel)}"
                    out.append(("warn", _doctor("support_skills.outdated.label", folder=folder, name=name),
                                _doctor("support_skills.outdated", path=release_copy)))
                    continue
            ready_key = "support_skills.ready" if canonical is not None else "support_skills.present"
            out.append(("ok", _doctor(ready_key, folder=folder, name=name), ""))
    return out


def report(checks: Sequence[Check], out=print) -> bool:
    """Prints the checks, then one line for the person. True when nothing failed."""
    for level, what, hint in checks:
        out(prompts.INSTALL_TEXT["doctor_line"].format(
            level=level, what=what, hint=f": {hint}" if hint else ""))
    failed = [c for c in checks if c[0] == "FAIL"]
    if failed:
        out(prompts.ERROR_MESSAGES["install.problems"].format(count=len(failed)))
        return False
    out(prompts.DOCTOR_TEXT["report.ready"])
    return True


# --------------------------------------------------------------------------- command line
def main(argv: Optional[Sequence[str]] = None) -> int:
    """The ``jinx`` command (``install``, ``doctor``). Returns the exit code."""
    for stream in (sys.stdout, sys.stderr):                 # a pipe is cp1251 or cp1252 on Windows: a name must not end the run
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass
    args_in = list(sys.argv[1:] if argv is None else argv)
    if args_in and args_in[0].lower() in ("install", "init", "doctor"):       # `jinx Install` is `jinx install`; `init` is its old name
        args_in[0] = {"init": "install"}.get(args_in[0].lower(), args_in[0].lower())
    kit_version = read_version(PKG / "__init__.py") or "unknown"
    from .cli import parse_install_args
    args = parse_install_args(args_in, kit_version)
    if args is None:
        return 2
    if args.cmd == "install":
        return install(Path(args.dir), force=args.force, shell=args.claude_shell, agents_shell=args.agents_shell)
    if args.cmd == "doctor":
        root = Path(args.dir).resolve()
        try:
            kit: Optional[Kit] = find_kit()
        except InstallError:
            kit = None
        if not root.is_dir():
            return 0 if report(check(root, kit)) else 1

        agent = root / AGENT_DIR
        if not agent.exists():
            # Keep doctor read-only for a project that has never been installed.
            # If an installer creates .agent while this snapshot is checked,
            # repeat under the same lock used by install().
            initial = check(root, kit)
            if not agent.exists():
                return 0 if report(initial) else 1

        lock_path = agent / ".install.lock"
        with process_lock(lock_path, timeout=INSTALL_LOCK_TIMEOUT_S) as acquired:
            if not acquired:
                print(prompts.ERROR_MESSAGES["install.lock_busy"].format(lock=lock_path))
                return 1
            return 0 if report(check(root, kit)) else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
