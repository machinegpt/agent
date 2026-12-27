# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""YAML serialization and Markdown state-block protocol for the runner.

This module owns the wire format and its bounded parser. The runner imports
these public compatibility names but remains focused on execution lifecycle.
"""

from __future__ import annotations

import logging
import re
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from . import errors, prompts
from .config import MAX_YAML_DOCUMENT_BYTES
from .fileops import durable_atomic_write_bytes, read_bytes
from .pathutil import is_link_or_reparse_point
from .yamlutil import load_yaml_document

logger = logging.getLogger("jinx.runner")


class Dumper(yaml.SafeDumper):
    """Isolated PyYAML dumper class for JINX serialization."""
    pass


def str_presenter(dumper: Dumper, data: str) -> Any:
    """Writes a string with line breaks as a YAML block scalar (``|``), so that it stays readable in the files
    the editor reads."""
    if '\n' in data:
        return dumper.represent_scalar('tag:yaml.org,2002:str', data, style='|')
    return dumper.represent_scalar('tag:yaml.org,2002:str', data)


Dumper.add_representer(str, str_presenter)


class JinxError(Exception):
    """Base exception for all JINX Framework errors."""
    pass


class SerializationError(JinxError):
    """Raised when serialization or deserialization fails."""
    pass


class IPCError(JinxError):
    """Raised during YAML file-IPC operations."""
    pass


class Yaml:
    """YAML serialization engine with atomic writes for JINX operations."""

    @staticmethod
    def dump_to_string(data: Any, width: int = sys.maxsize) -> str:
        """Serializes structures to YAML strings using the isolated dumper.

        Blank lines are preserved verbatim: they occur inside literal block
        scalars (``str_presenter`` renders multi-line strings with ``style='|'``)
        where removing them would change the value, so no blank-line rewriting
        is attempted. Compaction of the state block happens upstream in
        ``state.merge_scores`` / ``state.merge_text_list``, where it is lossless.
        """
        try:
            raw = yaml.dump(
                data, Dumper=Dumper, allow_unicode=True,
                default_flow_style=False, sort_keys=False, width=width
            )
            return raw if raw.endswith('\n') or not raw else raw + '\n'
        except Exception as e:
            raise SerializationError(prompts.RUNNER_YAML_SERIALIZE_FAILED.format(error=e)) from e

    @staticmethod
    def safe_atomic_write(path: Path, data: Any, width: int = sys.maxsize) -> None:
        """Writes data to files atomically via temporary staging files.

        Post-processes YAML to remove blank lines for compact output.
        """
        try:
            # Serialize and fsync the complete replacement before atomically
            # publishing it. Critical manifests and IPC state keep one last-good
            # copy so a torn/failed process never destroys the previous record.
            clean_yaml = Yaml.dump_to_string(data, width=width)
            critical_names = {"JINX.yaml", "jinx_run_state.yaml", "jinx_request.yaml", "jinx_response.yaml"}
            durable_atomic_write_bytes(
                path, clean_yaml.encode("utf-8"), keep_backup=Path(path).name in critical_names,
            )
        except Exception as e:
            logger.error(errors.LOG_MESSAGES['runner.atomic_write_s_s'], path, e, exc_info=True)
            raise IPCError(prompts.RUNNER_ATOMIC_WRITE_FAILED.format(name=path.name, error=e)) from e

    @staticmethod
    def load_from_file(path: Path) -> Any:
        """Safely loads and parses YAML structures from disk."""
        try:
            target = Path(path)
            if is_link_or_reparse_point(target) or not target.is_file():
                raise ValueError(errors.ERROR_MESSAGES['runner.yaml_path_must_be_a_regular_non_symlink_file'])
            raw = read_bytes(target, MAX_YAML_DOCUMENT_BYTES)
            return load_yaml_document(raw, max_bytes=MAX_YAML_DOCUMENT_BYTES)
        except Exception as e:
            raise SerializationError(prompts.RUNNER_YAML_LOAD_FAILED.format(path=path, error=e)) from e


def _yaml_fenced_blocks(text: str) -> List[str]:
    """Return Markdown YAML (or unlabeled) fenced blocks, newest last.

    The editor gateway can split one assistant message into several text blocks, and models do not always use the
    exact three-backtick/lowercase spelling shown in the prompt. Recognize CommonMark-style backtick/tilde fences,
    case-insensitive YAML labels and a final YAML fence whose closing delimiter was truncated at end-of-message.
    A fence with another language label is never treated as protocol state.
    """
    lines = str(text or "").splitlines(keepends=True)
    found: List[str] = []
    index = 0
    while index < len(lines):
        opening = lines[index].rstrip("\r\n")
        match = re.match(r"^[ \t]{0,3}(`{3,}|~{3,})(.*)$", opening)
        if not match:
            index += 1
            continue
        fence, info = match.group(1), match.group(2).strip()
        first_info = info.split(None, 1)[0].casefold() if info else ""
        accepts_yaml = first_info in ("", "yaml", "yml")
        if "`" in info and fence.startswith("`"):
            accepts_yaml = False
        close = None
        cursor = index + 1
        while cursor < len(lines):
            candidate = lines[cursor].rstrip("\r\n")
            closing = re.match(r"^[ \t]{0,3}([`~]+)[ \t]*$", candidate)
            if (closing and closing.group(1)[0] == fence[0]
                    and len(closing.group(1)) >= len(fence)):
                close = cursor
                break
            cursor += 1
        end = close if close is not None else len(lines)
        # Only an explicitly YAML-labelled final fence may be recovered without its closing delimiter. An
        # unlabelled unterminated code sample is too ambiguous to trust as protocol state.
        if close is None and first_info not in ("yaml", "yml"):
            accepts_yaml = False
        if accepts_yaml:
            found.append("".join(lines[index + 1:end]))
        index = (close + 1) if close is not None else len(lines)
    return found


def parse_state_block(text: str) -> Optional[Dict[str, Any]]:
    """Extract the latest valid JINX state update from Markdown YAML fences."""
    code_matches = _yaml_fenced_blocks(text)

    state_keys = {"task", "preflight", "quality_review", "phases", "facts", "scores", "debt", "open", "lessons", "exit_ready", "deadlock"}
    # Strong markers: these rarely appear in prose so any one of them is a
    # reliable signal that the block is a real state update. We deliberately
    # exclude "task" and "open" from this set because they are common English
    # words and would cause false positives when LLMs embed explanatory YAML.
    strong_marker_keys = {"phases", "quality_review", "lessons", "scores", "facts", "debt", "exit_ready", "deadlock"}

    def _looks_like_state(d: Dict[str, Any]) -> bool:
        """Whether ``d`` reads as a state block: it has the ``state:`` wrapper or one of the strong marker keys."""
        keys = set(d.keys()) & state_keys
        # Either has the canonical "state:" wrapper, or contains at least one
        # strongly identifying marker. Bare "task" / "open" alone is not enough
        # because they appear in normal prose.
        return bool(d.get("state") or (keys & strong_marker_keys))

    if code_matches:
        for body in reversed(code_matches):
            raw = textwrap.dedent(body).strip()
            try:
                data = load_yaml_document(raw)
                if isinstance(data, dict):
                    nested = data.get("state")
                    if _looks_like_state(data):
                        return data
                    if isinstance(nested, dict) and _looks_like_state(nested):
                        return data
            except (yaml.YAMLError, ValueError, RecursionError):
                # Not only malformed YAML: a date that cannot exist (2026-02-30), an integer past Python's digit
                # limit, nesting deeper than the parser can follow. A block like that is skipped, as the others are,
                # an earlier fence that holds the real state must not be lost to a later one that does not parse.
                continue

    logger.debug(errors.LOG_MESSAGES['runner.no_valid_state_block'])
    return None
