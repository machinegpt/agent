"""Build hook: puts the files a project is given (``jinx install``) next to the package inside the wheel.

Everything else comes from ``pyproject.toml``. ``.agent/jinx.py`` is the entry point; ``.gitignore`` supplies runtime-state
rules; and ``jinx.prompts`` is the canonical source for all prompt, rule, skill, alert and error text. Editor-facing Markdown
files are generated snapshots, not sources. The license files are copied into ``jinx/_kit/`` so ``pip install`` carries them.
Additional non-built-in skills, when present, are copied as release assets; the bundled ``find-skills``, ``skill-creator`` and
``skill-preparer`` prompts are loaded directly from ``jinx.prompts``. In a checkout ``jinx install`` reads the same sources.
"""
import shutil
import sys
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".agent" / "src"))
from jinx.prompts import BUILTIN_SKILLS  # noqa: E402

KIT = {                                                    # source -> name in jinx/_kit/
    ".agent/jinx.py": "jinx.py", ".gitignore": "gitignore",
    "LICENSE.md": "LICENSE.md", "LICENSE_RU.md": "LICENSE_RU.md", "LICENSE_ZH.md": "LICENSE_ZH.md",
}
SKILL_FOLDERS = (".claude/skills", ".agents/skills")       # copied to jinx/_kit/skills/ for the install


class BuildPy(build_py):
    """``build_py`` that also copies the kit (``KIT``) into ``jinx/_kit/`` of the build."""

    def run(self):
        """Builds as usual, then copies the files of the kit next to the package."""
        super().run()
        kit = Path(self.build_lib) / "jinx" / "_kit"
        kit.mkdir(parents=True, exist_ok=True)
        for source, name in KIT.items():
            shutil.copyfile(ROOT / source, kit / name)
        ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store")
        sources = {}
        for folder in SKILL_FOLDERS:
            source_root = ROOT / folder
            if not source_root.is_dir():
                continue
            for skill in sorted(source_root.iterdir()):
                if skill.is_dir() and skill.name not in ("jinx", *BUILTIN_SKILLS):
                    sources.setdefault(skill.name, skill)
        for folder in SKILL_FOLDERS:
            for name, source in sorted(sources.items()):
                shutil.copytree(source, kit / "skills" / folder / name, ignore=ignore, dirs_exist_ok=True)


setup(cmdclass={"build_py": BuildPy})
