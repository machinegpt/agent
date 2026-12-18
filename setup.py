# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
#
# Use of this software is governed by the JINX End User License Agreement (EULA): the LICENSE.md file
# at the root of the JINX repository (https://github.com/machinegpt/agent), and in the `.agent` folder of
# a project where JINX is installed. It is free for personal, educational and non-commercial use,
# including non-commercial research; commercial use needs a commercial license (section 2 of the EULA).
# ================================================================================
"""Build hook: put the files installed into a project next to the package inside the wheel.

Everything else comes from ``pyproject.toml``. ``.agent/jinx.py`` is the entry point,
``.gitignore`` supplies runtime-state rules, and the license files are copied into
``jinx/_kit/`` so the published package includes the runtime kit.
"""
import shutil
from pathlib import Path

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
        super().run()
        kit = Path(self.build_lib) / "jinx" / "_kit"
        kit.mkdir(parents=True, exist_ok=True)
        for source, name in KIT.items():
            shutil.copyfile(ROOT / source, kit / name)


setup(cmdclass={"build_py": BuildPy})
