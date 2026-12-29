# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Installs JINX and exposes the portable ``jinx drive`` YAML host adapter.

    uv tool install --managed-python --python 3.15 git+https://github.com/machinegpt/agent
    uv tool update-shell  # add the tool directory to the persistent shell PATH
    uv tool run --python 3.15 jinx install  # first call, does not depend on shell PATH

``install`` puts the runtime into ``.agent/`` (``jinx.py`` and ``src/jinx/``, and with them the text of the license, ``LICENSE.md``
and its translations: a copy of JINX does not go anywhere without it), the JINX rules into the instruction file of
every editor (``CLAUDE.md`` for Claude Code, ``AGENTS.md`` for Codex CLI, OpenCode, Grok Build, Kimi Code CLI and Antigravity CLI, ``GEMINI.md``
for Gemini CLI and Antigravity CLI), the ``/jinx`` command into the skill folders the editors read (``.claude/skills/jinx/`` and ``.agents/skills/jinx/``), and the lines that
keep JINX's runtime payload and local state out of git into ``.gitignore``. In other projects, the installed runtime, copied licenses and JINX-only
skill folders and instruction files created solely by JINX are ignored. Mixed instruction files that also contain project text stay trackable. In JINX's own source repository all source files remain trackable. The installer then runs ``doctor``. To update the global CLI, use
``uv tool upgrade jinx --python 3.15``, then run ``jinx install`` in a project when its copied runtime or skills need updating.
The project-local runtime is a deployment copy of the current release: every managed runtime file is replaced
from the verified source payload, unlisted modules and stale ``.new`` copies are removed, and doctor fails on any
drift. Managed instruction blocks and generated skills are refreshed from the release too; project text outside
marked instruction blocks is preserved. Never reinstall or run ``jinx install`` before every task/resume.

The instruction files and .gitignore are not owned by JINX: only the text between its markers is ever written, and a
project's own text around it is kept as it is, line endings included. Installation uses the declared runtime dependencies
(PyYAML, Pydantic and filelock). Build-time YAML parsing is declared separately in pyproject.toml.

``/jinx`` is a skill: the model of the editor calls it by name and gets back what JINX printed. In Claude Code the skill
runs the runtime itself (the shell command is in the skill, not in the rules, and not in what the model reads). The other
editors have no way to run a command for a skill, so theirs tells the model which command to run.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import yaml

from . import errors, prompts
from .config import INSTALL_COMMAND_TIMEOUT_S, INSTALL_LOCK_TIMEOUT_S
from .fileops import replace_file
from .locking import process_lock
from .yamlutil import dump_yaml_document, load_yaml_document

PKG = Path(__file__).resolve().parent               # the jinx package this code belongs to
AGENT_DIR = ".agent"
MANIFEST = ".installed.yaml"                        # under .agent/: what an install wrote, to tell a changed file from an untouched one
RELEASE_RUNTIME_MANIFEST = "runtime-manifest.yaml"  # in jinx/_kit/: exact files and hashes shipped in this release
# The text a project gets in its instruction files / .gitignore is the text between these markers in the repository's own files.
_RULES = re.compile(r"<!--\s*JINX:BEGIN\b.*?-->.*?<!--\s*JINX:END\s*-->", re.S)
_IGNORE = re.compile(r"# >>> JINX >>>.*?# <<< JINX <<<", re.S)
_RUNTIME_IGNORE = re.compile(r"# >>> JINX RUNTIME >>>.*?# <<< JINX RUNTIME <<<", re.S)
_RUNTIME_IGNORE_KEY = ".gitignore.runtime"  # digest key in .agent/.installed.yaml, not a filesystem path
_RUNTIME_IGNORE_NEW = "gitignore-runtime.new"
_RUNTIME_TRACKED_PATHS = (
    ".agent/jinx.py", ".agent/src/jinx",
    ".agent/LICENSE.md", ".agent/LICENSE_RU.md", ".agent/LICENSE_ZH.md",
    ".claude/skills/jinx", ".agents/skills/jinx",
)
# These files are a local editor runtime, not part of the application being edited. Keep this
# separate from the normal JINX block so hand-edited project/runtime rules do not disable it.
_RUNTIME_IGNORE_LINES = (
    "# >>> JINX RUNTIME >>>",
    "# The editor runtime is installed locally. Do not ship it with the application.",
    "/.agent/jinx.py",
    "/.agent/src/jinx/",
    "/.agent/LICENSE.md",
    "/.agent/LICENSE_RU.md",
    "/.agent/LICENSE_ZH.md",
    "/.claude/skills/jinx/",
    "/.agents/skills/jinx/",
    "# <<< JINX RUNTIME <<<",
)
_LEGACY_RULES = re.compile(r"route absolutely every single user message")     # the rules of a copy made without `jinx install`
_VERSION = re.compile(r"""__version__\s*=\s*["']([^"']+)["']""")
_PYTHON_MIN = (3, 15)
_UV_MIN = (0, 13, 15)

# The instruction file each editor reads (always, for the whole session), and the editors that read it. OpenCode reads
# AGENTS.md and falls back to CLAUDE.md only where there is no AGENTS.md. Grok Build reads both files. Kimi Code CLI reads
# AGENTS.md and no other of the three. Antigravity CLI reads both AGENTS.md and GEMINI.md. JINX uses the shared
# always-on contract in AGENTS.md and the shared reusable skill in .agents/skills.
INSTRUCTION_FILES = (("CLAUDE.md", "Claude Code"),
                     ("AGENTS.md", "Codex CLI, OpenCode, Grok Build, Kimi Code CLI and Antigravity CLI"),
                     ("GEMINI.md", "Gemini CLI and Antigravity CLI"))
# The skill that is `/jinx`, in the folder each group of editors reads. A skill is a SKILL.md that the model of the editor
# loads by its name when the rules (or the person) tell it to. OpenCode reads both folders and takes the second, so does
# Grok Build (its search tries `.agents` before `.claude`, and the first skill of a name is the one it keeps). Kimi Code CLI
# and Antigravity CLI read `.agents/skills` (and Antigravity also reads additional Gemini-specific global paths).
CLAUDE_SKILL = ".claude/skills/jinx/SKILL.md"
AGENTS_SKILL = ".agents/skills/jinx/SKILL.md"
SKILLS = ((CLAUDE_SKILL, "Claude Code"), (AGENTS_SKILL, "Gemini CLI, Codex CLI, OpenCode, Grok Build, Kimi Code CLI and Antigravity CLI"))
LEGACY_BUILTIN_SKILLS = frozenset(("find-skills", "jinx-config", "skill-creator", "skill-preparer"))
# The skill folders of both editor groups. Skills other than /jinx are written to both: an editor can read either one.
# Staging names are used only when a destination is shared/outside the project or contains unmarked legacy rules.
_NEW_NAME = {".gitignore": "gitignore.new", CLAUDE_SKILL: "jinx-skill-claude.md.new", AGENTS_SKILL: "jinx-skill-agents.md.new"}
_EDITORS = ("claude", "codex", "opencode", "gemini", "agy", "grok", "kimi")        # how the editors are started
# The text of the license, English first (it is the one that governs). A project that is given the runtime is given it with this.
LICENSE_FILES = ("LICENSE.md", "LICENSE_RU.md", "LICENSE_ZH.md")
_REQUIRED_RUNTIME_FILES = (
    "__init__.py", "prompts.py", "errors.py", "cli.py", "config.py", "install.py",
    "runner.py", "hostdrive.py", "tools.py", "state.py", "split.py", "sessions.py",
    "recovery.py", "package_data.py", "supervision.py", "config.yaml", "prompts.yaml",
)


class InstallError(Exception):
    """Something the person has to fix. The message says what."""


class Kit:
    """Release payload: runtime entry, .gitignore template and license files."""

    def __init__(self, entry: Path, ignore: Path, package: Path, licenses: Optional[Dict[str, Path]] = None,
                 runtime_manifest: Optional[Path] = None, manifest_required: bool = False):
        self.entry, self.ignore, self.package = entry, ignore, package
        self.licenses: Dict[str, Path] = licenses or {}
        self.runtime_manifest = runtime_manifest
        self.manifest_required = manifest_required

    @property
    def version(self) -> str:
        """The version of this release (``unknown`` where it cannot be read)."""
        return read_version(self.package / "__init__.py") or "unknown"


def _licenses(folder: Path) -> Dict[str, Path]:
    """The files of the license text that are in ``folder``, by name."""
    return {name: folder / name for name in LICENSE_FILES if (folder / name).is_file()}


def find_kit() -> Kit:
    """Resolve the release kit without allowing generated/stale assets to shadow source files.

    A real repository checkout is the canonical source of truth. Wheels use the
    build-generated, hash-verified ``_kit`` beside the installed package. In
    particular, a leftover ``_kit`` directory in a checkout must never win over
    the files currently tracked by that repository.
    """
    checkout_agent = PKG.parent.parent          # .agent/src/jinx -> .agent
    checkout_root = checkout_agent.parent
    is_checkout = (
        PKG.resolve() == (checkout_root / ".agent" / "src" / "jinx").resolve()
        and _is_jinx_project(checkout_root)
    )
    packed = PKG / "_kit"
    if is_checkout:
        kit = Kit(checkout_agent / "jinx.py", checkout_root / ".gitignore", PKG,
                  _licenses(checkout_root))
    elif (packed / "jinx.py").is_file():
        kit = Kit(packed / "jinx.py", packed / "gitignore", PKG, _licenses(packed),
                  packed / RELEASE_RUNTIME_MANIFEST, manifest_required=True)
    else:
        kit = Kit(checkout_agent / "jinx.py", checkout_root / ".gitignore", PKG, _licenses(checkout_root))
    missing = [p.name for p in (kit.entry, kit.ignore) if not p.is_file()]
    missing.extend(name for name in LICENSE_FILES if name not in kit.licenses)
    if kit.manifest_required and (kit.runtime_manifest is None or not kit.runtime_manifest.is_file()):
        missing.append(f"_kit/{RELEASE_RUNTIME_MANIFEST}")
    missing.extend(
        f"src/jinx/{name}" for name in _REQUIRED_RUNTIME_FILES
        if not (kit.package / name).is_file()
    )
    if missing:
        raise InstallError(prompts.INSTALL_KIT_INCOMPLETE.format(missing=", ".join(missing)))
    # Validate the complete payload now, before either install or doctor can trust this kit.
    runtime_files(kit)
    return kit


def _is_jinx_project(root: Path) -> bool:
    """True for the JINX source repository, not an unrelated project named ``jinx``."""
    try:
        text = (root / "pyproject.toml").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    if not re.search(r"(?m)^\s*name\s*=\s*['\"]jinx['\"]\s*$", text):
        return False
    # The package name alone is not enough: a user may have an unrelated project
    # with the same distribution name. These files identify the JINX source tree,
    # including source archives without a configured Git remote.
    return all((root / rel).is_file() for rel in (
        ".agent/jinx.py", ".agent/src/jinx/install.py", "setup.py", "MANIFEST.in", "LICENSE.md",
    ))


def read_version(init: Path) -> Optional[str]:
    """The ``__version__`` that ``init`` (the ``__init__.py`` of a jinx package) declares. None where it cannot be read."""
    try:
        m = _VERSION.search(init.read_text(encoding="utf-8"))
    except OSError:
        return None
    return m.group(1) if m else None


# --------------------------------------------------------------------------- the /jinx skill
def claude_skill(python: str, shell: str = "bash") -> str:
    """Backward-compatible installer wrapper for the built-in Claude skill renderer."""
    return prompts.claude_skill(python, shell)


def agents_skill(python: str, shell: str = "bash") -> str:
    """Backward-compatible installer wrapper for the built-in Agents skill renderer."""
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


def _source_skill_text(name: str) -> str:
    """The portable skill checked into the source repository, before `jinx install` pins Python."""
    command = "uv run --managed-python --python 3.15 python"
    return claude_skill(command) if name == CLAUDE_SKILL else agents_skill(command)


def default_shell() -> str:
    """The shell Claude Code runs the skill's command in: PowerShell on Windows (where it is there without Git Bash), else bash."""
    return "powershell" if os.name == "nt" else "bash"


_SKILL_COMMAND = re.compile(r"^\s*(?P<command>.+?)\s+\.agent/jinx\.py(?:\s|$)")
PythonCommand = Tuple[str, ...]


def _absolute_interpreter(executable: str, shell: str) -> Optional[str]:
    """Normalize an installed skill's interpreter path and reject PATH lookups."""
    if os.name == "nt" and shell == "bash":
        match = re.match(r"^/([a-zA-Z])/(.*)$", executable)
        if match:
            executable = match.group(1).upper() + ":\\" + match.group(2).replace("/", "\\")
    if os.path.isabs(executable) or re.match(r"^[a-zA-Z]:[\\/]", executable):
        return executable
    return None


def _skill_command(text: str) -> Optional[Tuple[PythonCommand, str]]:
    """Return the exact executable prefix and shell used by an installed /jinx skill.

    Installed skills call their pinned interpreter directly. Skills in a source checkout
    use ``uv run --managed-python --python 3.15 python``. Preserve that whole prefix so
    doctor tests the same environment the editor will actually execute.
    """
    for line in text.splitlines():
        if "allowed-tools:" in line:
            continue
        match = _SKILL_COMMAND.search(line)
        if not match:
            continue
        command = match.group("command").strip()
        if command.startswith("&"):
            # PowerShell single-quoted strings escape apostrophes by doubling them.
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
                        executable = _absolute_interpreter("".join(chars), "powershell")
                        return ((executable,), "powershell") if executable else None
                    chars.append(char)
                    index += 1
                return None
            try:
                words = shlex.split(executable_text, posix=False)
            except ValueError:
                return None
            if (len(words) >= 2 and Path(words[0]).name.lower() == "uv"
                    and words[1] == "run" and "--managed-python" in words
                    and "--python" in words and words[-1] == "python"):
                try:
                    requested = words[words.index("--python") + 1]
                except (ValueError, IndexError):
                    return None
                return (tuple(words), "powershell") if requested == "3.15" else None
            if len(words) != 1:
                return None
            executable = _absolute_interpreter(words[0], "powershell")
            return ((executable,), "powershell") if executable else None

        try:
            words = shlex.split(command, posix=True)
        except ValueError:
            return None
        if not words:
            return None

        # A checked-in source skill is intentionally portable: uv selects the exact
        # managed CPython version from the command itself. Do not mistake `uv` for Python.
        if Path(words[0]).name.lower() == "uv" and len(words) >= 2 and words[1] == "run":
            if "--managed-python" not in words or "--python" not in words:
                return None
            try:
                python_index = words.index("--python")
                requested = words[python_index + 1]
            except (ValueError, IndexError):
                return None
            if requested != "3.15" or words[-1] != "python":
                return None
            shell = "bash"
            if "--host-shell" in words:
                shell_index = words.index("--host-shell")
                if shell_index + 1 >= len(words):
                    return None
                shell = words[shell_index + 1]
                if shell not in ("bash", "powershell"):
                    return None
            return tuple(words), shell

        executable = words[0]
        # Installed skills pin an absolute interpreter path. A bare `python` would
        # silently depend on PATH and could differ from the environment JINX owns.
        executable = _absolute_interpreter(executable, "bash")
        return ((executable,), "bash") if executable else None
    return None


def _skill_python(text: str) -> Optional[PythonCommand]:
    parsed = _skill_command(text)
    return parsed[0] if parsed else None


def _skill_shell(text: str) -> str:
    """The shell encoded by the command body or Claude frontmatter."""
    if re.search(r"^shell:\s*powershell\s*$", text, re.M):
        return "powershell"
    parsed = _skill_command(text)
    return parsed[1] if parsed else default_shell()


def _chosen_shell(root: Path) -> str:
    """The shell the Claude Code skill is written for, so it is not re-detected on every update."""
    try:
        return _skill_shell((root / CLAUDE_SKILL).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        return default_shell()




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


def _runtime_package_paths(package: Path) -> Dict[str, Path]:
    """All importable Python modules and YAML resources in the installed ``jinx`` package.

    The release kit is deliberately excluded: its launcher and manifest are installer
    inputs, not files that belong inside the project's ``src/jinx`` runtime.
    """
    found: Dict[str, Path] = {}
    for path in sorted(package.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(package).as_posix()
        parts = relative.split("/")
        if parts[0] == "_kit" or "__pycache__" in parts or any(part.endswith(".egg-info") for part in parts):
            continue
        if path.suffix.lower() not in {".py", ".yaml"}:
            continue
        found[relative] = path
    return found


def _release_runtime_inventory(kit: Kit) -> Dict[str, str]:
    """Return the build-generated inventory and verify it against the packaged bytes."""
    actual = _runtime_package_paths(kit.package)
    if kit.runtime_manifest is None:
        if kit.manifest_required:
            raise InstallError(prompts.INSTALL_KIT_INCOMPLETE.format(
                missing=f"_kit/{RELEASE_RUNTIME_MANIFEST}"))
        try:
            inventory = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in actual.items()}
        except OSError as exc:
            raise InstallError(prompts.INSTALL_KIT_INCOMPLETE.format(
                missing=f"cannot read source runtime package: {exc}")) from exc
    else:
        try:
            raw = kit.runtime_manifest.read_text(encoding="utf-8")
            document = load_yaml_document(raw)
        except (OSError, UnicodeError, ValueError, TypeError, yaml.YAMLError, RecursionError) as exc:
            raise InstallError(prompts.INSTALL_KIT_INCOMPLETE.format(
                missing=f"invalid _kit/{RELEASE_RUNTIME_MANIFEST}: {exc}")) from exc
        inventory = document.get("files") if isinstance(document, dict) else None
        kit_inventory = document.get("kit_files") if isinstance(document, dict) else None
        if (not isinstance(document, dict) or type(document.get("schema_version")) is not int or
                document.get("schema_version") != 1 or not isinstance(inventory, dict) or
                not isinstance(kit_inventory, dict)):
            raise InstallError(prompts.INSTALL_KIT_INCOMPLETE.format(
                missing=f"unsupported _kit/{RELEASE_RUNTIME_MANIFEST} schema"))
        expected_kit = {"jinx.py": kit.entry, "gitignore": kit.ignore}
        expected_kit.update({name: path for name, path in kit.licenses.items()})
        if set(kit_inventory) != set(expected_kit):
            raise InstallError(prompts.INSTALL_KIT_INCOMPLETE.format(
                missing="release kit manifest does not list the complete launcher/gitignore/license payload"))
        bad_kit = []
        for name, path in expected_kit.items():
            expected_hash = kit_inventory.get(name)
            try:
                actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError:
                actual_hash = None
            if (not isinstance(expected_hash, str) or re.fullmatch(r"[0-9a-fA-F]{64}", expected_hash) is None or
                    actual_hash != expected_hash.lower()):
                bad_kit.append(name)
        if bad_kit:
            raise InstallError(prompts.INSTALL_KIT_INCOMPLETE.format(
                missing="release kit asset hashes differ: " + ", ".join(sorted(bad_kit))))
        normalized: Dict[str, str] = {}
        for name, expected in inventory.items():
            if not isinstance(name, str) or not isinstance(expected, str) or len(expected) != 64:
                raise InstallError(prompts.INSTALL_KIT_INCOMPLETE.format(
                    missing=f"invalid runtime manifest entry: {name!r}"))
            relative = Path(name.replace("\\", "/"))
            if (not name or "\\" in name or not relative.parts or relative.is_absolute() or
                    relative.as_posix() != name or ".." in relative.parts or "." in relative.parts or
                    ":" in relative.parts[0] or relative.parts[0] in {"_kit", "__pycache__"} or
                    relative.suffix.lower() not in {".py", ".yaml"} or
                    re.fullmatch(r"[0-9a-fA-F]{64}", expected) is None):
                raise InstallError(prompts.INSTALL_KIT_INCOMPLETE.format(
                    missing=f"unsafe runtime manifest entry: {name!r}"))
            normalized[relative.as_posix()] = expected.lower()
        if len(normalized) != len(inventory):
            raise InstallError(prompts.INSTALL_KIT_INCOMPLETE.format(
                missing="duplicate runtime manifest paths"))
        inventory = normalized

    required = {Path(name).as_posix() for name in _REQUIRED_RUNTIME_FILES}
    missing_required = sorted(required - set(inventory))
    missing_files = sorted(set(inventory) - set(actual))
    unlisted_files = sorted(set(actual) - set(inventory))
    wrong_hashes = []
    for name, expected in inventory.items():
        if name not in actual:
            continue
        try:
            actual_hash = hashlib.sha256(actual[name].read_bytes()).hexdigest()
        except OSError:
            actual_hash = None
        if actual_hash != expected:
            wrong_hashes.append(name)
    wrong_hashes.sort()
    problems = []
    if missing_required:
        problems.append("required modules not declared: " + ", ".join(missing_required))
    if missing_files:
        problems.append("runtime files missing: " + ", ".join(missing_files))
    if unlisted_files:
        problems.append("runtime files absent from manifest: " + ", ".join(unlisted_files))
    if wrong_hashes:
        problems.append("runtime file hashes differ: " + ", ".join(wrong_hashes))
    if problems:
        raise InstallError(prompts.INSTALL_KIT_INCOMPLETE.format(missing=", ".join(problems)))
    return inventory


def runtime_files(kit: Kit) -> Dict[str, bytes]:
    """{path under .agent/: content} of every release module/resource and its license text."""
    inventory = _release_runtime_inventory(kit)
    package_paths = _runtime_package_paths(kit.package)
    files = {"jinx.py": kit.entry.read_bytes()}
    for relative in sorted(inventory):
        files[f"src/jinx/{relative}"] = package_paths[relative].read_bytes()
    for name, path in sorted(kit.licenses.items()):
        files[name] = path.read_bytes()
    return files


def _save_manifest(agent: Path, version: str, files: Dict[str, str], blocks: Dict[str, str]) -> None:
    """Records what an install wrote, for the next one (see ``_load_manifest``)."""
    _write(
        agent / MANIFEST,
        dump_yaml_document({"jinx": version, "files": files, "blocks": blocks}, sort_keys=True).encode("utf-8"),
    )


def _reject_duplicate_json_keys(pairs):
    """JSON object hook used only to import the pre-YAML install manifest without data loss."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(errors.ERROR_MESSAGES['install.duplicate_manifest_key'].format(key=key))
        result[key] = value
    return result


def _load_manifest(agent: Path) -> Dict[str, Dict[str, str]]:
    """Load the current YAML manifest, or import the pre-YAML JSON manifest once.

    ``blocks`` holds both kinds of project file: instruction files/.gitignore, where JINX owns only a marked block,
    and complete skills written by JINX. The legacy JSON file is read-only compatibility input. The next successful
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
            import json  # Read-only migration support for pre-YAML install manifests.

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

    ``_stays_under_agent`` reads the path as written. This one asks the file system, because ``.agent/link`` can be
    a link to a folder elsewhere, and ``link/file`` then names a file that is not under ``.agent/`` at all.
    (``agent`` itself may be a link: both sides are resolved. A file that is a link is another matter: removing it
    removes the link, and the file it points to stays.)
    """
    try:
        (agent / rel).parent.resolve().relative_to(agent.resolve())
    except (OSError, ValueError, RuntimeError):                 # not below it, or a chain of links that loops
        return False
    return True


def _remove_legacy_builtin_skills(root: Path, agent: Path, recorded: Dict[str, str], force: bool) -> None:
    """Remove only unmodified copies of the old built-in helper skills.

    User-edited files are preserved. Their manifest entries are intentionally
    retired so future installs no longer manage them.
    """
    folders = {".agents/skills", ".claude/skills"}
    for rel, old_digest in list(recorded.items()):
        parts = rel.replace("\\", "/").split("/")
        if len(parts) < 4 or "/".join(parts[:2]) not in folders or parts[2] not in LEGACY_BUILTIN_SKILLS:
            continue
        target = root.joinpath(*parts)
        try:
            target.parent.resolve().relative_to(root.resolve())
            safe = True
        except (OSError, ValueError, RuntimeError):
            safe = False
        try:
            if safe and target.is_file() and (force or digest(target.read_bytes()) == old_digest):
                target.unlink()
                parent = target.parent
                while parent != root and parent != root.parent:
                    try:
                        parent.rmdir()
                    except OSError:
                        break
                    parent = parent.parent
        except OSError:
            pass
        release_copy = agent / _new_name(rel)
        try:
            release_copy.unlink(missing_ok=True)
        except OSError:
            pass
        recorded.pop(rel, None)


def _active_runs(agent: Path) -> List[str]:
    """Runs that have not ended: the run state is their flag."""
    found = [p for p in [agent / "jinx_run_state.yaml", *sorted((agent / "ipc" / "sessions").glob("*/jinx_run_state.yaml"))]
             if p.is_file()]
    names = [p.parent.name if p.parent != agent else "the shared run" for p in found]
    return names


def _prune_runtime_package(agent: Path, files: Dict[str, bytes]) -> List[str]:
    """Remove every non-release file from the project-local runtime package.

    ``.agent/src/jinx`` is an installed copy of the package, not an extension
    directory. Keeping unlisted modules, bytecode or old ``.new`` candidates
    beside the current release lets Python/editor integrations discover stale
    code. The release manifest is the complete allow-list for this tree.
    """
    source_root = agent / "src"
    package = source_root / "jinx"
    if (source_root.is_symlink() or package.is_symlink()
            or not _real_inside(agent, "src/jinx/__init__.py")):
        raise InstallError(errors.ERROR_MESSAGES["install.runtime_path_unsafe"].format(
            path="src/jinx"))
    if source_root.exists() and not source_root.is_dir():
        if not source_root.is_file():
            raise InstallError(errors.ERROR_MESSAGES["install.runtime_path_unsafe"].format(
                path="src"))
        source_root.unlink()
    if package.exists() and not package.is_dir():
        if not package.is_file():
            raise InstallError(errors.ERROR_MESSAGES["install.runtime_path_unsafe"].format(
                path="src/jinx"))
        package.unlink()
    if not package.exists():
        return []
    expected = {
        Path(rel).relative_to(Path("src/jinx")).as_posix()
        for rel in files
        if Path(rel).parts[:2] == ("src", "jinx")
    }
    expected_dirs = set()
    for relative in expected:
        parent = Path(relative).parent
        while parent != Path("."):
            expected_dirs.add(parent.as_posix())
            parent = parent.parent

    removed: List[str] = []
    paths = sorted(package.rglob("*"), key=lambda item: len(item.parts), reverse=True)
    for path in paths:
        relative = path.relative_to(package).as_posix()
        if path.is_symlink():
            # Never follow a symlink in the package tree. Expected file
            # symlinks are recreated as regular files by install_runtime.
            path.unlink(missing_ok=True)
            removed.append(f"src/jinx/{relative}")
        elif path.is_file():
            if relative not in expected:
                path.unlink()
                removed.append(f"src/jinx/{relative}")
        elif path.is_dir():
            if relative == "__pycache__" or relative not in expected_dirs:
                shutil.rmtree(path)
                removed.append(f"src/jinx/{relative}/")
    return removed


def install_runtime(agent: Path, files: Dict[str, bytes], known: Dict[str, str], force: bool = False,
                    record: Optional[Dict[str, str]] = None) -> Tuple[List[Tuple[str, str]], Dict[str, str]]:
    """Synchronize the managed runtime to the exact release payload.

    Runtime code, YAML resources, the launcher and licenses are repository-
    owned files. They are always replaced by the verified release bytes; local
    edits must live outside this reserved runtime tree. Obsolete manifest
    entries are removed, not retained as importable historical modules.

    ``force`` remains in the signature for compatibility with older callers;
    it no longer controls runtime-file freshness. It is still used by the
    higher-level installer for the project-root safety override.
    """
    done: List[Tuple[str, str]] = []
    record = {} if record is None else record
    for rel, data in sorted(files.items()):
        if not _stays_under_agent(rel) or not _real_inside(agent, rel):
            raise InstallError(errors.ERROR_MESSAGES["install.runtime_path_unsafe"].format(path=rel))
        target, want = agent / rel, digest(data)
        leftover = target.with_name(target.name + ".new")
        leftover_rel = str(Path(rel).with_name(Path(rel).name + ".new"))
        if not _real_inside(agent, leftover_rel):
            raise InstallError(errors.ERROR_MESSAGES["install.runtime_path_unsafe"].format(path=rel + ".new"))

        existed = target.exists() or target.is_symlink()
        have: Optional[str] = None
        if target.is_file() and not target.is_symlink():
            try:
                have = digest(target.read_bytes())
            except OSError:
                have = None
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
        if have != want:
            _write(target, data)
        leftover.unlink(missing_ok=True)
        record[rel] = want
        done.append(("same" if have == want else "updated" if existed else "added", rel))

    for rel, _old in sorted(known.items()):
        if rel in files:
            continue
        if not _stays_under_agent(rel) or not _real_inside(agent, rel):
            raise InstallError(errors.ERROR_MESSAGES["install.runtime_path_unsafe"].format(path=rel))
        target = agent / rel
        leftover = target.with_name(target.name + ".new")
        leftover_rel = str(Path(rel).with_name(Path(rel).name + ".new"))
        if not _real_inside(agent, leftover_rel):
            raise InstallError(errors.ERROR_MESSAGES["install.runtime_path_unsafe"].format(path=rel + ".new"))
        if target.is_symlink() or target.is_file():
            target.unlink(missing_ok=True)
            done.append(("removed", rel))
        elif target.is_dir():
            shutil.rmtree(target)
            done.append(("removed", rel))
        leftover.unlink(missing_ok=True)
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


def _runtime_ignore_block(root: Path) -> Optional[str]:
    """Return the separate runtime-ignore block for consuming projects only.

    The JINX source checkout is exempt: its source tree is identified by the
    project metadata and checked-in build/runtime files, not by the location of
    the Python package that happens to execute the installer. A consuming
    project may itself run the copied installer module from ``.agent/src/jinx``,
    that must not accidentally exempt its JINX runtime from Git ignores.
    """
    if _is_jinx_project(root):
        return None
    lines = list(_RUNTIME_IGNORE_LINES)
    # An instruction file created by JINX alone is also a local editor asset,
    # not application source. If it contains any text outside the managed JINX
    # block, it belongs to the project and must remain visible to Git.
    for name, _editor in INSTRUCTION_FILES:
        target, _note = _write_target(root, name)
        if target is not None and target.is_file() and not _has_own_text(target):
            lines.insert(-1, f"/{name}")
    return "\n".join(lines)


def _new_name(name: str) -> str:
    """The staging name under .agent/ when a destination cannot safely be updated in place."""
    return _NEW_NAME.get(name, f"{name}.new")




def _install_unlocked(root: Path, force: bool = False, shell: Optional[str] = None, out=print,
                      agents_shell: Optional[str] = None) -> int:
    """Installs JINX into the project at ``root`` (``jinx install``), then runs ``check``. Returns the exit code: 0 when the
    project is ready for JINX.

    Runtime files and generated skill/rule content are always refreshed from the verified release. ``force`` only
    overrides the project-root safety guard, ``shell`` selects Claude Code's command shell, ``agents_shell`` selects
    the shell used by the AGENTS.md editor group, and ``out`` prints the report.
    """
    root = root.resolve()
    if not root.is_dir():
        out(errors.ERROR_MESSAGES["install.root_not_folder"].format(root=root))
        return 1
    if not force and root in (Path.home().resolve(), Path(root.anchor)):
        out(errors.ERROR_MESSAGES["install.root_unsafe"].format(root=root))
        return 1
    try:
        kit = find_kit()
        ignore = _block(kit.ignore, _IGNORE, ".gitignore lines")
    except InstallError as e:
        out(errors.ERROR_MESSAGES["install.error_prefix"].format(error=e))
        return 1
    agent = root / AGENT_DIR
    out(prompts.INSTALL_TEXT["header"].format(version=kit.version, root=root))
    files: Dict[str, str] = {}
    blocks: Dict[str, str] = {}
    progress: Dict[str, str] = {}
    own_tree, written = True, False             # a manifest is kept only where the runtime is written (not in JINX's own tree)
    try:
        known = _load_manifest(agent)
        files, blocks = dict(known["files"]), dict(known["blocks"])
        _remove_legacy_builtin_skills(root, agent, blocks, force)
        blocks = {rel: value for rel, value in blocks.items()
                  if not (rel.startswith((".agents/skills/", ".claude/skills/"))
                          and "/jinx/" not in rel)}
        own_tree = (agent / "src" / "jinx").resolve() == kit.package.resolve()
        if own_tree:
            out(prompts.INSTALL_TEXT["own_tree"])
        else:
            busy = _active_runs(agent)
            if busy:
                out(errors.ERROR_MESSAGES["install.active_run"].format(sessions=", ".join(busy[:4])))
                return 1
            written = True
            try:
                release_files = runtime_files(kit)
                _prune_runtime_package(agent, release_files)
                done, files = install_runtime(agent, release_files, known["files"], force, progress)
            except OSError:
                files = {**files, **progress}           # the files it wrote before it failed are on record all the same
                raise
            _save_manifest(agent, kit.version, files, blocks)       # at once: a failure below must not leave the runtime unrecorded
            tally: Dict[str, int] = {}
            for status, _rel in done:
                tally[status] = tally.get(status, 0) + 1
            out(prompts.INSTALL_TEXT["runtime_tally"].format(
                tally=", ".join(f"{n} {s}" for s, n in sorted(tally.items()))))
        wanted = [(name, prompts.project_instruction_block(name), _RULES, "rules")
                  for name, _editor in INSTRUCTION_FILES]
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
            status, blocks_digest = merge_block(target, block, pattern, what, blocks.get(name), force=True)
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
        runtime_ignore = _runtime_ignore_block(root)
        if runtime_ignore is not None:
            target, note = _write_target(root, ".gitignore")
            if target is None:
                _write(agent / _RUNTIME_IGNORE_NEW, (runtime_ignore + "\n").encode("utf-8"))
                out(prompts.INSTALL_TEXT["runtime_ignore_shared"].format(
                    note=note, agent=AGENT_DIR, new_name=_RUNTIME_IGNORE_NEW))
            else:
                status, runtime_digest = merge_block(
                    target, runtime_ignore, _RUNTIME_IGNORE, "JINX runtime exclusions",
                    blocks.get(_RUNTIME_IGNORE_KEY), force=True)
                if runtime_digest:
                    blocks[_RUNTIME_IGNORE_KEY] = runtime_digest
                out(prompts.INSTALL_TEXT["runtime_ignore_status"].format(
                    status=status, note=f" ({note})" if note else ""))
                if status == "kept":
                    _write(agent / _RUNTIME_IGNORE_NEW, (runtime_ignore + "\n").encode("utf-8"))
                    out(prompts.INSTALL_TEXT["runtime_ignore_kept"].format(
                        agent=AGENT_DIR, new_name=_RUNTIME_IGNORE_NEW,
                        force_note="" if force else prompts.INSTALL_TEXT["force_note"]))
                elif (agent / _RUNTIME_IGNORE_NEW).exists():
                    (agent / _RUNTIME_IGNORE_NEW).unlink()
        if "AGENTS.md" in created and _has_own_text(root / "CLAUDE.md"):
            out(prompts.INSTALL_TEXT["editor_rules_note"])
        # Use the interpreter that ran `jinx install`, not the first `python` on PATH. The uv-managed
        # tool environment owns both the runtime and its dependencies. The skill must launch that exact Python.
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
            status, skill_digest = put_file(target, text, blocks.get(name), force=True)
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
        if not own_tree:
            _save_manifest(agent, kit.version, files, blocks)
    except (OSError, InstallError) as e:
        if written:                                     # what was written before the failure is on record, as far as it got
            try:
                _save_manifest(agent, kit.version, files, blocks)
            except OSError:
                pass
        out(errors.ERROR_MESSAGES["install.error_prefix"].format(error=e))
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
            out(errors.ERROR_MESSAGES["install.lock_busy"].format(lock=lock_path))
            return 1
        return _install_unlocked(root, force, shell, out, agents_shell)


# --------------------------------------------------------------------------- doctor
Check = Tuple[str, str, str]            # (ok | warn | FAIL, what, hint)
_TOOL_PATH_CHECK: Optional[Check] = None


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


def _uv_executable() -> Optional[Path]:
    """Find an absolute uv executable on PATH or in its per-user install locations."""
    binary = "uv.exe" if os.name == "nt" else "uv"
    candidates = []
    on_path = shutil.which("uv")
    if on_path:
        try:
            return Path(on_path).expanduser().resolve()
        except OSError:
            pass

    install_dir = os.environ.get("UV_INSTALL_DIR", "").strip()
    if install_dir:
        candidates.append(Path(install_dir).expanduser() / binary)
    candidates.extend((
        Path.home() / ".local" / "bin" / binary,
        Path.home() / ".cargo" / "bin" / binary,
    ))

    for candidate in candidates:
        try:
            executable = candidate.expanduser().resolve()
        except OSError:
            continue
        if executable.is_file() and (os.name == "nt" or os.access(executable, os.X_OK)):
            return executable
    return None


def _tool_bin_dir(cwd: Path) -> Optional[Path]:
    """Return uv's executable directory for installed tools."""
    uv = _uv_executable()
    if uv is None:
        return None
    code, stdout, _stderr = _run_full([str(uv), "tool", "dir", "--bin"], cwd, 15)
    if code or not stdout:
        return None
    return Path(stdout.strip()).expanduser()


def _path_has(directory: Path) -> bool:
    """Compare PATH entries using the platform's path rules."""
    wanted = os.path.normcase(os.path.abspath(str(directory)))
    return any(
        os.path.normcase(os.path.abspath(entry or os.curdir)) == wanted
        for entry in os.environ.get("PATH", "").split(os.pathsep)
    )


def _tool_launcher(directory: Path) -> Optional[Path]:
    """Find a runnable JINX console-script launcher in uv's tool bin directory."""
    names = ("jinx.exe", "jinx.cmd", "jinx.bat", "jinx") if os.name == "nt" else ("jinx",)
    for name in names:
        launcher = directory / name
        if launcher.is_file() and (os.name == "nt" or os.access(launcher, os.X_OK)):
            return launcher
    return None


def _cli_path_check(cwd: Path) -> Tuple[Optional[Path], Optional[Check]]:
    """Inspect the globally installed JINX command. Source-checkout runs have no global PATH requirement."""
    directory = _tool_bin_dir(cwd)
    if directory is None or _tool_launcher(directory) is None:
        return None, None
    if _path_has(directory):
        return directory, ("ok", _doctor("path.label"), str(directory))
    return directory, ("warn", _doctor("path.label"), _doctor("path.missing", path=directory))


def ensure_cli_path(cwd: Path, out=print) -> Optional[Check]:
    """Repair uv's persistent tool PATH and expose its binaries to child processes."""
    global _TOOL_PATH_CHECK
    directory, status = _cli_path_check(cwd)
    uv = _uv_executable()

    # A child cannot rewrite the already-running editor's environment. It can,
    # however, pass both uv and JINX to subprocesses started during this invocation.
    current_entries = []
    if directory is not None:
        current_entries.append(str(directory))
    if uv is not None:
        current_entries.append(str(uv.parent))
    current_entries.extend(os.environ.get("PATH", "").split(os.pathsep))
    os.environ["PATH"] = os.pathsep.join(dict.fromkeys(entry for entry in current_entries if entry))

    if status is None or status[0] == "ok":
        _TOOL_PATH_CHECK = status
        return status

    if uv is None:
        _TOOL_PATH_CHECK = ("FAIL", _doctor("path.label"), _doctor("path.uv_missing", path=directory))
    else:
        code, stdout, stderr = _run_full([str(uv), "tool", "update-shell"], cwd, 30)
        if code == 0:
            _TOOL_PATH_CHECK = ("warn", _doctor("path.label"), _doctor("path.repaired", path=directory))
        else:
            detail = (stderr or stdout or "uv tool update-shell failed").splitlines()[-1][:240]
            _TOOL_PATH_CHECK = ("FAIL", _doctor("path.label"), _doctor("path.repair_failed", path=directory, error=detail))

    if out and _TOOL_PATH_CHECK:
        out(f"{_TOOL_PATH_CHECK[1]}: {_TOOL_PATH_CHECK[2]}")
    return _TOOL_PATH_CHECK


def _skill_interpreters(root: Path) -> List[PythonCommand]:
    """Return runtime commands embedded in installed editor skills, in host priority order."""
    found: List[PythonCommand] = []
    for name, _editors in SKILLS:
        try:
            text = (root / name).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        command = _skill_python(text)
        if command and command not in found:
            found.append(command)
    return found


def _python_version(command: Sequence[str], cwd: Path) -> Optional[Tuple[int, int, int]]:
    """Return a version only when the exact skill command starts a working CPython."""
    probe = (
        "import platform, sys\n"
        "print(platform.python_implementation())\n"
        "print('.'.join(str(part) for part in sys.version_info[:3]))\n"
    )
    code, stdout, _stderr = _run_full([*command, "-c", probe], cwd, 30)
    if code != 0:
        return None
    lines = stdout.strip().splitlines()
    if len(lines) != 2 or lines[0].strip() != "CPython":
        return None
    parts = lines[1].strip().split(".")
    if len(parts) != 3 or any(not part.isdecimal() for part in parts):
        return None
    return (int(parts[0]), int(parts[1]), int(parts[2]))


def _interpreters(cwd: Path, preferred: Sequence[PythonCommand] = (), *, include_fallback: bool = True) -> List[PythonCommand]:
    """Find CPython 3.15+ commands. Include this CLI only before a skill is installed."""
    candidates = list(preferred)
    if include_fallback:
        candidates.append((os.path.abspath(sys.executable),))
    found: List[PythonCommand] = []
    seen = set()
    for command in candidates:
        # Keep the venv executable path itself: venv/bin/python is often a symlink to
        # the base CPython, but its sys.prefix and installed dependencies are different.
        key = tuple(os.path.normcase(os.path.abspath(part))
                    if index == 0 and len(command) == 1 and os.path.isabs(part) else part
                    for index, part in enumerate(command))
        if key in seen:
            continue
        seen.add(key)
        version = _python_version(command, cwd)
        if version is not None and version >= _PYTHON_MIN:
            found.append(command)
    return found


def _uv_version(cwd: Path) -> Optional[Tuple[int, int, int]]:
    """Return the installed uv version, including standard user install locations."""
    executable = _uv_executable()
    if executable is None:
        return None
    code, stdout, stderr = _run_full([str(executable), "--version"], cwd, 15)
    if code:
        return None
    match = re.search(r"\b(\d+)\.(\d+)\.(\d+)(?![A-Za-z0-9.-])", stdout or stderr)
    return tuple(int(part) for part in match.groups()) if match else None


def _dependency_probe() -> str:
    """Check imports and minimum versions without optimizable assertions."""
    return (
        "import importlib.metadata as m, re, sys, yaml, pydantic, filelock; "
        "v=lambda n: tuple(int(x) for x in re.findall(r'\\d+', m.version(n))[:3]); "
        "required={'PyYAML':(6,0,5),'pydantic':(2,14,4),'filelock':(4,3,3)}; "
        "bad=[(name,minimum,v(name)) for name,minimum in required.items() if v(name)<minimum]; "
        "print('Dependencies below minimum: '+', '.join(name+' '+'.'.join(map(str,got))+' < '+'.'.join(map(str,want)) for name,want,got in bad), file=sys.stderr) if bad else None; "
        "sys.exit(1 if bad else 0)"
    )


def _command_label(command: Sequence[str]) -> str:
    """A readable shell-safe form of a runtime command for doctor output."""
    return shlex.join(list(command))


def _dependency_check(command: Sequence[str], cwd: Path) -> Check:
    """Check imports and minimum versions inside the exact interpreter used by /jinx."""
    code, detail = _run([*command, "-c", _dependency_probe()], cwd, 60)
    if code == 0:
        return "ok", _doctor("dependencies.label", python=_command_label(command)), ""

    reason = (detail.splitlines() or ["dependency check failed"])[-1][:200]
    repair = _doctor("dependencies.repair")
    return "FAIL", _doctor("dependencies.label", python=_command_label(command)), f"{reason}. {repair}"

def _doctor(key: str, **values: object) -> str:
    """Render a doctor diagnostic from the canonical error catalog."""
    return errors.DOCTOR_TEXT[key].format(**values)


def _runtime_payload_check(root: Path, kit: Optional[Kit]) -> Check:
    """Require the installed runtime to match the verified release byte-for-byte.

    The project-local package is a deployment copy, not a customization point.
    Any modified, missing or unlisted runtime file is a hard failure: an older
    module must never be allowed to remain importable beside the current kit.
    """
    label = _doctor("runtime.payload.label")
    agent = root / AGENT_DIR
    if (agent / "src" / "jinx").resolve() == PKG.resolve() and _is_jinx_project(root):
        return "ok", label, ""
    if kit is None:
        return "FAIL", label, _doctor("runtime.payload.unavailable")

    try:
        expected = runtime_files(kit)
    except (OSError, InstallError) as exc:
        return "FAIL", label, _doctor("runtime.payload.unavailable") + ": " + str(exc)

    missing: List[str] = []
    changed: List[str] = []
    for rel, release_bytes in sorted(expected.items()):
        if not _stays_under_agent(rel) or not _real_inside(agent, rel):
            missing.append(rel + " (unsafe path)")
            continue
        path = agent / rel
        if path.is_symlink():
            changed.append(rel + " (symbolic link; canonical file required)")
            continue
        try:
            actual = path.read_bytes()
        except FileNotFoundError:
            missing.append(rel)
            continue
        except OSError:
            missing.append(rel + " (unreadable)")
            continue
        if digest(actual) != digest(release_bytes):
            changed.append(rel + " (not from the current release)")

    package = agent / "src" / "jinx"
    if package.is_symlink() or not _real_inside(agent, "src/jinx/__init__.py"):
        changed.append("src/jinx (unsafe package path)")
    elif package.is_dir():
        expected_package = {
            Path(rel).relative_to(Path("src/jinx")).as_posix()
            for rel in expected
            if Path(rel).parts[:2] == ("src", "jinx")
        }
        for path in package.rglob("*"):
            relative_path = path.relative_to(package)
            relative = relative_path.as_posix()
            if path.is_symlink():
                changed.append(f"src/jinx/{relative} (unlisted runtime file)")
                continue
            if "__pycache__" in relative_path.parts and (path.is_dir() or path.suffix == ".pyc"):
                continue  # Ignore only CPython-generated cache artifacts.
            if path.is_file() and relative not in expected_package:
                changed.append(f"src/jinx/{relative} (unlisted runtime file)")

    if missing:
        shown = ", ".join(missing[:8])
        if len(missing) > 8:
            shown += f", +{len(missing) - 8} more"
        return "FAIL", label, _doctor("runtime.payload.missing", files=shown)
    if changed:
        shown = ", ".join(changed[:8])
        if len(changed) > 8:
            shown += f", +{len(changed) - 8} more"
        return "FAIL", label, _doctor("runtime.payload.drift", files=shown)
    return "ok", label, ""


def _gitignore_check(root: Path, kit: Optional[Kit]) -> Check:
    """Verify that the base JINX run-state ignore block is present and current.

    This block is separate from the required runtime-code block checked by
    ``_runtime_gitignore_check``. The installer refreshes its managed block;
    doctor fails closed if the installed block still differs from the release.
    """
    label = _doctor("gitignore.label")
    try:
        text = (root / ".gitignore").read_text(encoding="utf-8").replace("\r\n", "\n")
    except (OSError, UnicodeDecodeError):
        return "warn", label, _doctor("gitignore.missing")

    actual = _IGNORE.search(text)
    if actual is None:
        return "warn", label, _doctor("gitignore.missing")

    if kit is not None:
        try:
            expected = _block(kit.ignore, _IGNORE, ".gitignore lines")
        except InstallError:
            expected = ""
        if expected and actual.group(0).strip() != expected.replace("\r\n", "\n").strip():
            return "FAIL", label, _doctor("gitignore.outdated", path=f"{AGENT_DIR}/gitignore.new")

    return "ok", label, ""


def _runtime_gitignore_check(root: Path, kit: Optional[Kit]) -> Check:
    """Require a separate, intact ignore block for JINX-owned editor assets in consumers."""
    label = _doctor("gitignore.runtime.label")
    expected = _runtime_ignore_block(root)
    if expected is None:
        return "ok", label, _doctor("gitignore.runtime.source")
    try:
        text = (root / ".gitignore").read_text(encoding="utf-8").replace("\r\n", "\n")
    except (OSError, UnicodeDecodeError):
        return "FAIL", label, _doctor("gitignore.runtime.missing", path=f"{AGENT_DIR}/{_RUNTIME_IGNORE_NEW}")
    actual = _RUNTIME_IGNORE.search(text)
    if actual is None:
        return "FAIL", label, _doctor("gitignore.runtime.missing", path=f"{AGENT_DIR}/{_RUNTIME_IGNORE_NEW}")
    if actual.group(0).strip() != expected.strip():
        return "FAIL", label, _doctor("gitignore.runtime.outdated", path=f"{AGENT_DIR}/{_RUNTIME_IGNORE_NEW}")

    # .gitignore cannot untrack files already present in the index. Report those
    # separately instead of claiming the runtime is safe to keep out of releases.
    tracked_candidates = list(_RUNTIME_TRACKED_PATHS)
    for name, _editor in INSTRUCTION_FILES:
        target, _note = _write_target(root, name)
        if target is not None and target.is_file() and not _has_own_text(target):
            tracked_candidates.append(name)
    code, tracked, _error = _run_full(
        ["git", "ls-files", "-z", "--", *tracked_candidates], root, 30)
    if code == 0:
        paths = [item for item in tracked.split("\0") if item]
        if paths:
            shown = ", ".join(paths[:5])
            if len(paths) > 5:
                shown += f", +{len(paths) - 5} more"
            command = " ".join(shlex.quote(path) for path in tracked_candidates)
            return "FAIL", label, _doctor("gitignore.runtime.tracked", paths=shown, command=command)
    return "ok", label, ""


def check(root: Path, kit: Optional[Kit] = None, kit_error: Optional[str] = None) -> List[Check]:
    """Check the project against the exact Python environment that its editor skill launches."""
    out: List[Check] = []
    if kit_error:
        out.append(("FAIL", _doctor("runtime.payload.label"),
                    _doctor("runtime.payload.unavailable") + ": " + kit_error))
    _directory, path_status = _cli_path_check(root)
    if _TOOL_PATH_CHECK is not None:
        path_status = _TOOL_PATH_CHECK
    if path_status is not None:
        out.append(path_status)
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
        # A source checkout keeps the license at the repository root even when
        # the `jinx` command runs from a globally installed tool: do not warn.
        checkout = (agent / "src" / "jinx" / "__init__.py").is_file() and _is_jinx_project(root)
        licensed = ((agent / LICENSE_FILES[0]).is_file()
                    or ((own or checkout) and (root / LICENSE_FILES[0]).is_file()))
        out.append(("ok" if licensed else "warn", _doctor("license.label"),
                    "" if licensed else _doctor("license.missing", license=LICENSE_FILES[0], agent=AGENT_DIR)))
        if kit is not None:
            out.append(_runtime_payload_check(root, kit))
        elif not kit_error:
            out.append(_runtime_payload_check(root, kit))

    # The skill's interpreter is authoritative. Testing an arbitrary `python` from PATH can
    # report green while the editor launches a different, broken environment.
    bound = _skill_interpreters(root)
    # When skills exist, only their embedded interpreters can prove the editor runtime works.
    # The running CLI is a fallback only before a skill has been installed.
    targets = _interpreters(root, bound, include_fallback=not bool(bound))
    usable = _command_label(targets[0]) if targets else None
    out.extend(_check_editors(root, kit, usable))

    uv_version = _uv_version(root)
    if uv_version is None:
        out.append(("FAIL", _doctor("uv.minimum", major=_UV_MIN[0], minor=_UV_MIN[1], patch=_UV_MIN[2]),
                    _doctor("uv.install")))
    elif uv_version < _UV_MIN:
        out.append(("FAIL", _doctor("uv.available", version=".".join(map(str, uv_version))),
                    _doctor("uv.update", major=_UV_MIN[0], minor=_UV_MIN[1], patch=_UV_MIN[2])))
    else:
        out.append(("ok", _doctor("uv.available", version=".".join(map(str, uv_version))), ""))

    out.append(_gitignore_check(root, kit))
    out.append(_runtime_gitignore_check(root, kit))

    if not targets:
        out.append(("FAIL", _doctor("python.minimum", major=_PYTHON_MIN[0], minor=_PYTHON_MIN[1]),
                    _doctor("python.install")))
    for python in targets:
        version = _python_version(python, root)
        if version is None:
            out.append(("FAIL", _doctor("python.available", python=_command_label(python), version="unknown"),
                        _doctor("python.probe_failed")))
            continue
        if version < _PYTHON_MIN:
            out.append(("FAIL", _doctor("python.available", python=_command_label(python),
                                         version=".".join(map(str, version))),
                        _doctor("python.minimum", major=_PYTHON_MIN[0], minor=_PYTHON_MIN[1])))
            continue
        out.append(("ok", _doctor("python.available", python=_command_label(python),
                                  version=".".join(map(str, version))), ""))
        dependency = _dependency_check(python, root)
        out.append(dependency)
        if runtime and dependency[0] == "ok":
            code, runtime_error = _run([*python, "-c", "import sys; sys.path.insert(0, '.agent/src'); "
                                                       "import jinx.cli, jinx.runner, jinx.sessions, jinx.mail"], root, 60)
            out.append(("ok" if code == 0 else "FAIL", _doctor("runtime.loads"),
                        "" if code == 0 else (runtime_error.splitlines() or [_doctor("runtime.no_output")])[-1][:200]))
            code, stdout, stderr = _run_full([*python, f"{AGENT_DIR}/jinx.py", "--via", "/jinx", "--args", "--peek"], root, 60)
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
    """Check editor instruction blocks and the matching /jinx entrypoint."""
    states = [(name, editor, _rules_state(root / name)) for name, editor in INSTRUCTION_FILES]
    told = any(state != "none" for _name, _editor, state in states)
    out: List[Check] = []
    for name, editor, state in states:
        target, note = _write_target(root, name)
        shared = target is None
        if state == "ok":
            block = _RULES.search((root / name).read_text(encoding="utf-8").replace("\r\n", "\n"))
            expected = prompts.project_instruction_block(name) if kit else None
            if expected is not None and block is not None and block.group(0) != expected:
                path = f"{AGENT_DIR}/{_new_name(name)}"
                fix = (_doctor("rules.outdated.shared", name=name, note=note, path=path) if shared
                       else _doctor("rules.outdated.local", path=path))
                out.append(("FAIL", _doctor("rules.outdated.label", name=name), f"{editor}: {fix}"))
            else:
                out.append(("ok", _doctor("rules.current", name=name), editor))
        elif state == "legacy":
            out.append(("FAIL", _doctor("rules.legacy.label", name=name),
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
        runtime_command = _skill_python(text)
        shell = _skill_shell(text)
        release_path = f"{AGENT_DIR}/{_new_name(name)}"
        if runtime_command is None:
            out.append(("FAIL" if needed else "warn", _doctor("skill.no_command.label", name=name),
                        _doctor("skill.no_command.hint", path=release_path)))
        else:
            version = _python_version(runtime_command, root)
            if version is None:
                out.append(("FAIL", _doctor("skill.python_missing.label", name=name, python=_command_label(runtime_command)),
                            _doctor("skill.python_missing.hint", usable=usable or "no CPython 3.15+ found")))
            elif version < _PYTHON_MIN:
                out.append(("FAIL", _doctor("skill.python_old.label", name=name,
                                             version=".".join(map(str, version))),
                            _doctor("skill.python_old.hint", major=_PYTHON_MIN[0], minor=_PYTHON_MIN[1])))
            else:
                expected = skill_text(name, runtime_command[0], shell) if len(runtime_command) == 1 else _source_skill_text(name)
                if text != expected:
                    out.append(("FAIL", _doctor("skill.outdated.label", name=name),
                                _doctor("skill.outdated.hint", editors=editors, path=release_path)))
                else:
                    label = _doctor("skill.ready.label", name=name)
                    out.append(("ok", label, editors + (" (runs in PowerShell)" if name == CLAUDE_SKILL and shell == "powershell" else "")))
    return out




def report(checks: Sequence[Check], out=print) -> bool:
    """Prints the checks, then one line for the person. True when nothing failed."""
    for level, what, hint in checks:
        out(prompts.INSTALL_TEXT["doctor_line"].format(
            level=level, what=what, hint=f": {hint}" if hint else ""))
    failed = [c for c in checks if c[0] == "FAIL"]
    if failed:
        out(errors.ERROR_MESSAGES["install.problems"].format(count=len(failed)))
        return False
    out(errors.DOCTOR_TEXT["report.ready"])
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
    if args_in and args_in[0].lower() == "knowledge":
        # argparse treats -h as the parent command's help even after a subcommand
        # with REMAINDER, dispatch the knowledge parser before parsing installer args.
        ensure_cli_path(Path.cwd(), out=lambda message: print(message, file=sys.stderr))
        from .knowledge import main as knowledge_main
        return knowledge_main(args_in[1:])
    if args_in and args_in[0].lower() in ("install", "init", "doctor"):       # `jinx Install` is `jinx install`, `init` is its old name
        args_in[0] = {"init": "install"}.get(args_in[0].lower(), args_in[0].lower())
    kit_version = read_version(PKG / "__init__.py") or "unknown"
    from .cli import parse_install_args
    args = parse_install_args(args_in, kit_version)
    if args is None:
        return 2
    if args.cmd == "drive":
        from .hostdrive import drive_tool_calls
        return drive_tool_calls(Path(args.project), args.session, args.shell, timeout_seconds=args.timeout)
    if args.cmd == "recover":
        from .recovery import RecoveryError, RecoveryStore
        root = Path(args.project).resolve()
        if not root.is_dir():
            print(errors.ERROR_MESSAGES["recovery.project_missing"].format(root=root), file=sys.stderr)
            return 2
        store = RecoveryStore(project_root=root)
        try:
            if args.list_records:
                records = store.records()
                if not records:
                    print(errors.ERROR_MESSAGES["recovery.empty"])
                    return 0
                for item in records:
                    print("{artifact_id}  {status:14}  {target_path}".format(
                        artifact_id=item.get("artifact_id", "?"),
                        status=item.get("status", "unknown"),
                        target_path=item.get("target_path", "?"),
                    ))
                return 0
            restored = store.restore(args.restore)
            print(errors.ERROR_MESSAGES["recovery.restored"].format(
                artifact_id=restored.get("artifact_id"), target_path=restored.get("target_path"),
            ))
            return 0
        except (OSError, ValueError, RecoveryError) as exc:
            print(errors.ERROR_MESSAGES["recovery.failed"].format(error=exc), file=sys.stderr)
            return 1
    if args.cmd in ("install", "doctor"):
        # report() prints this status once, together with the other checks.
        ensure_cli_path(Path.cwd(), out=None)
    if args.cmd == "install":
        return install(Path(args.dir), force=args.force, shell=args.claude_shell, agents_shell=args.agents_shell)
    if args.cmd == "doctor":
        root = Path(args.dir).resolve()
        kit_error: Optional[str] = None
        try:
            kit: Optional[Kit] = find_kit()
        except InstallError as exc:
            kit = None
            kit_error = str(exc)
        if not root.is_dir():
            return 0 if report(check(root, kit, kit_error)) else 1

        agent = root / AGENT_DIR
        if not agent.exists():
            # Keep doctor read-only for a project that has never been installed.
            # If an installer creates .agent while this snapshot is checked,
            # repeat under the same lock used by install().
            initial = check(root, kit, kit_error)
            if not agent.exists():
                return 0 if report(initial) else 1

        lock_path = agent / ".install.lock"
        with process_lock(lock_path, timeout=INSTALL_LOCK_TIMEOUT_S) as acquired:
            if not acquired:
                print(errors.ERROR_MESSAGES["install.lock_busy"].format(lock=lock_path))
                return 1
            return 0 if report(check(root, kit, kit_error)) else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
