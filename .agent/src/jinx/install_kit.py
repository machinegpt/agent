# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Release-kit discovery, integrity checks and runtime payload assembly.

The release layer validates bytes shipped in a wheel/source checkout and
constructs the exact file inventory copied into a project. Project mutation,
editor integration and doctor diagnostics remain in :mod:`jinx.install`.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from . import prompts
from .yamlutil import load_yaml_document

PKG = Path(__file__).resolve().parent
RELEASE_RUNTIME_MANIFEST = "runtime-manifest.yaml"
LICENSE_FILES = ("LICENSE.md", "LICENSE_RU.md", "LICENSE_ZH.md")
_REQUIRED_RUNTIME_FILES = (
    "__init__.py", "prompts.py", "prompt_document.py", "errors.py", "error_catalog.py",
    "cli.py", "editor_args.py", "yamlcore.py", "config.py", "config_defaults.py", "install.py",
    "cli_parser.py", "install_kit.py", "knowledge_models.py", "knowledge_search.py", "knowledge_text.py",
    "split_validation.py", "state_models.py", "state_validation.py", "team_context.py", "tool_validation.py",
    "runner.py", "runner_host.py", "runner_yaml.py", "runner_quality.py", "runner_history.py", "mail_protocol.py", "mail_fs.py", "mail_rounds.py", "tools.py", "state.py", "split.py", "sessions.py",
    "recovery.py", "package_data.py", "supervision.py", "process_identity.py",
    "supervision_snapshots.py", "supervision_daemon.py", "session_observation.py",
    "session_split.py", "reasoning_probe.py", "reasoning_metrics.py", "config.yaml", "prompts.yaml",
)
_VERSION = re.compile(r"""__version__\s*=\s*[\"']([^\"']+)[\"']""")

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
    """The kit of this copy of JINX: packed next to the package by the build (``uv tool install``), or the checkout itself."""
    packed = PKG / "_kit"
    if (packed / "jinx.py").is_file():
        kit = Kit(packed / "jinx.py", packed / "gitignore", PKG, _licenses(packed),
                  packed / RELEASE_RUNTIME_MANIFEST, manifest_required=True)
    else:
        agent = PKG.parent.parent                   # a checkout: .agent/src/jinx
        root = agent.parent
        kit = Kit(agent / "jinx.py", root / ".gitignore", PKG, _licenses(root))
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


def read_version(init: Path) -> Optional[str]:
    """The ``__version__`` that ``init`` (the ``__init__.py`` of a jinx package) declares. None where it cannot be read."""
    try:
        m = _VERSION.search(init.read_text(encoding="utf-8"))
    except OSError:
        return None
    return m.group(1) if m else None


# --------------------------------------------------------------------------- release inventory
def digest(data: bytes) -> str:
    """Line endings do not count: a checkout that converts them (``core.autocrlf``) has not changed a file."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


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
        if (not isinstance(document, dict) or document.get("schema_version") != 1 or
                not isinstance(inventory, dict) or not isinstance(kit_inventory, dict)):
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
