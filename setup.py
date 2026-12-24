# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Build hook: put the files installed into a project next to the package inside the wheel.

Everything else comes from ``pyproject.toml``. ``.agent/jinx.py`` is the entry point,
``.gitignore`` supplies runtime-state rules, and the license files are copied into
``jinx/_kit/`` so the published package includes the runtime kit. A build-generated
runtime manifest records every packaged Python/YAML module and its SHA-256.
"""
import hashlib
import shutil
from pathlib import Path

import yaml

from setuptools import setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent

KIT = {
    ".agent/jinx.py": "jinx.py",
    ".gitignore": "gitignore",
    "LICENSE.md": "LICENSE.md",
    "LICENSE_RU.md": "LICENSE_RU.md",
    "LICENSE_ZH.md": "LICENSE_ZH.md",
}


class BuildPy(build_py):
    """Copy the project-install kit into ``jinx/_kit/`` of the build."""

    def run(self):
        # Do not let a removed source module survive from a previous incremental
        # build and get recorded as if it were part of this release.
        package = Path(self.build_lib) / "jinx"
        if package.exists():
            shutil.rmtree(package)
        super().run()
        kit = Path(self.build_lib) / "jinx" / "_kit"
        kit.mkdir(parents=True, exist_ok=True)
        for source, name in KIT.items():
            shutil.copyfile(ROOT / source, kit / name)

        # The installer must be able to detect a wheel with a missing or altered
        # runtime module. Record the complete release inventory in the wheel,
        # generated from the exact build_lib bytes rather than a hand-maintained list.
        package = Path(self.build_lib) / "jinx"
        runtime = {}
        for path in sorted(package.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(package).as_posix()
            parts = relative.split("/")
            if parts[0] == "_kit" or "__pycache__" in parts or any(part.endswith(".egg-info") for part in parts):
                continue
            if path.suffix.lower() in {".py", ".yaml"}:
                runtime[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        kit_hashes = {
            name: hashlib.sha256((kit / name).read_bytes()).hexdigest()
            for name in sorted(path.name for path in kit.iterdir() if path.is_file())
            if name != "runtime-manifest.yaml"
        }
        manifest = {"schema_version": 1, "files": runtime, "kit_files": kit_hashes}
        manifest_path = kit / "runtime-manifest.yaml"
        manifest_path.write_text(
            yaml.safe_dump(manifest, allow_unicode=True, sort_keys=True, default_flow_style=False),
            encoding="utf-8",
        )

    def get_outputs(self, include_bytecode=1):
        outputs = list(super().get_outputs(include_bytecode))
        kit = Path(self.build_lib) / "jinx" / "_kit"
        if kit.is_dir():
            outputs.extend(str(path) for path in sorted(kit.iterdir()) if path.is_file())
        return outputs


setup(cmdclass={"build_py": BuildPy})
