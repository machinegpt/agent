# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Bridge pending model requests and drive validated JINX tool batches."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import yaml

DEFAULT_TIMEOUT_SECONDS = 300


def _document(
    path: Path, read_bytes: Any, load_yaml_document: Any, limit: Optional[int]
) -> Any:
    """Load one IPC document, with ``None`` reserved for tool payload batches.

    A request may contain the complete contents of a large file_write call, so
    it must not inherit the smaller metadata-document byte limit.
    """
    return load_yaml_document(read_bytes(path, limit), allow_flow=True, max_bytes=limit)


def _session_context(project: Path, session_id: str) -> Tuple[Path, Path, Path, Path, Path]:
    root = project.expanduser().resolve()
    if not root.is_dir():
        raise ValueError("project root does not exist")
    ipc_candidate = Path(
        os.environ.get("JINX_IPC_DIR") or root / ".agent" / "ipc"
    ).expanduser()
    if not ipc_candidate.is_absolute():
        ipc_candidate = root / ipc_candidate
    from . import mail
    from .pathutil import is_link_or_reparse_point

    if is_link_or_reparse_point(root / ".agent") or is_link_or_reparse_point(
        ipc_candidate
    ):
        raise ValueError("project or IPC path is a link or reparse point")
    ipc_root = ipc_candidate.resolve()
    sessions_dir = ipc_root / "sessions"
    session_dir = sessions_dir / session_id
    try:
        lock_path = mail.session_step_lock_path(sessions_dir, session_id)
    except (TypeError, ValueError) as exc:
        raise ValueError(str(exc)) from exc
    for path in (ipc_root, sessions_dir, session_dir, lock_path):
        if is_link_or_reparse_point(path):
            raise ValueError(f"unsafe session path: {path}")
    if not session_dir.is_dir():
        raise ValueError("session directory does not exist")

    os.environ["JINX_PROJECT_ROOT"] = str(root)
    os.environ["JINX_IPC_DIR"] = str(ipc_root)
    os.environ["JINX_PATH"] = str(session_dir / "JINX.yaml")
    return root, ipc_root, sessions_dir, session_dir, lock_path


def _load_pending_llm_request(session_dir: Path) -> Dict[str, Any]:
    from . import fileops, sessions
    from .config import CONFIG_VALUES
    from .pathutil import is_link_or_reparse_point
    from .yamlutil import load_yaml_document

    max_document_bytes = CONFIG_VALUES["MAX_YAML_DOCUMENT_BYTES"]
    request_path = session_dir / sessions.REQUEST_NAME
    response_path = session_dir / sessions.RESPONSE_NAME
    run_state_path = session_dir / sessions.RUN_STATE_NAME
    manifest_path = session_dir / sessions.MANIFEST_NAME
    if any(
        is_link_or_reparse_point(path)
        for path in (request_path, response_path, run_state_path, manifest_path)
    ):
        raise ValueError("session control file is a link or reparse point")
    if response_path.exists():
        raise ValueError("a response already exists; refusing to replay the request")
    request = _document(request_path, fileops.read_bytes, load_yaml_document, None)
    run_state = _document(
        run_state_path,
        fileops.read_bytes,
        load_yaml_document,
        max_document_bytes,
    )
    if not isinstance(request, dict) or not isinstance(run_state, dict):
        raise ValueError("request and run state must be YAML mappings")
    if (
        request.get("type") != "llm_generate"
        or run_state.get("waiting_for") != "llm_generate"
        or not isinstance(request.get("system"), str)
        or not isinstance(request.get("messages"), list)
        or not isinstance(request.get("tools"), list)
    ):
        raise ValueError("request is stale or is not a pending llm_generate request")
    return request


def _adapter_status(status: str, **details: Any) -> None:
    print(json.dumps({"status": status, **details}, ensure_ascii=False))


def read_pending_request(project: Path, session_id: str) -> int:
    """Print the exact active model request without modifying session state."""
    from .locking import process_lock

    try:
        _, _, _, session_dir, lock_path = _session_context(project, session_id)
    except (OSError, TypeError, ValueError) as exc:
        _adapter_status("blocked", error=str(exc))
        return 2

    with process_lock(lock_path, timeout=0) as acquired:
        if not acquired:
            _adapter_status("blocked", error="session is active in another process")
            return 2
        try:
            request = _load_pending_llm_request(session_dir)
            _adapter_status("pending", request=request)
        except (OSError, UnicodeError, TypeError, ValueError, yaml.YAMLError) as exc:
            _adapter_status("blocked", error=f"could not load current JINX request: {exc}")
            return 2
    return 0


def submit_model_response(
    project: Path, session_id: str, response_data: Any
) -> int:
    """Write only a model's content for the exact active llm_generate request."""
    from . import fileops
    from .locking import process_lock
    from . import sessions
    from .yamlutil import dump_yaml_document

    if (
        not isinstance(response_data, dict)
        or set(response_data) != {"content"}
        or not isinstance(response_data["content"], (str, list))
    ):
        _adapter_status(
            "blocked",
            error="model response must contain only string or list content",
        )
        return 2
    try:
        root, _, _, session_dir, lock_path = _session_context(project, session_id)
    except (OSError, TypeError, ValueError) as exc:
        _adapter_status("blocked", error=str(exc))
        return 2

    response_path = session_dir / sessions.RESPONSE_NAME
    with process_lock(lock_path, timeout=0) as acquired:
        if not acquired:
            _adapter_status("blocked", error="session is active in another process")
            return 2
        try:
            _load_pending_llm_request(session_dir)
            response_bytes = dump_yaml_document(
                {"content": response_data["content"]}, include_index=False
            ).encode("utf-8")
            fileops.durable_atomic_write_bytes(response_path, response_bytes)
            if fileops.read_bytes(response_path, len(response_bytes) + 1) != response_bytes:
                raise OSError("response byte read-back failed")
        except (OSError, UnicodeError, ValueError, yaml.YAMLError) as exc:
            _adapter_status("blocked", error=f"could not submit JINX response: {exc}")
            return 1
    _adapter_status("submitted", project=str(root), session=session_id)
    return 0


def _blocked(call_id: str, reason: str) -> Dict[str, Any]:
    return {
        "tool_use_id": call_id,
        "content": reason,
        "executed": False,
        "blocked": True,
    }


def _validate_params(call: Mapping[str, Any]) -> Optional[str]:
    name, params = call.get("name"), call.get("params")
    if not isinstance(params, dict):
        return "tool input must be a YAML mapping"
    if name == "bash_exec":
        return (
            None
            if isinstance(params.get("script"), str)
            else "bash_exec requires a string script"
        )
    if name == "file_read":
        path = params.get("path")
        if not isinstance(path, str) or not path.strip():
            return "file_read requires a non-empty path"
        for field in ("start_line", "end_line"):
            value = params.get(field)
            if value is not None and (type(value) is not int or value < 1):
                return f"file_read {field} must be a positive integer"
        if (
            params.get("start_line")
            and params.get("end_line")
            and params["end_line"] < params["start_line"]
        ):
            return "file_read end_line must be greater than or equal to start_line"
        return None
    if name == "file_write":
        path = params.get("path")
        if (
            not isinstance(path, str)
            or not path.strip()
            or not isinstance(params.get("content"), str)
        ):
            return "file_write requires a path and complete string content"
        return None
    return f"unsupported tool: {name}"


def _shell_executable(shell: str) -> Optional[str]:
    if shell == "bash":
        if os.name != "nt":
            return shutil.which("bash")
        candidates = []
        git_executable = shutil.which("git")
        if git_executable:
            git_root = Path(git_executable).resolve().parent.parent
            candidates.extend(
                (
                    git_root / "bin" / "bash.exe",
                    git_root / "usr" / "bin" / "bash.exe",
                )
            )
        candidates.extend(
            Path(entry) / "bash.exe"
            for entry in os.environ.get("PATH", "").split(os.pathsep)
            if entry
        )
        system32 = (
            Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
        ).resolve()
        for candidate in candidates:
            try:
                resolved = candidate.resolve()
            except OSError:
                continue
            if not resolved.is_file():
                continue
            try:
                resolved.relative_to(system32)
            except ValueError:
                return str(resolved)
        return None
    return (
        shutil.which("pwsh")
        or shutil.which("powershell.exe")
        or shutil.which("powershell")
    )


def _execute_shell(script: str, shell: str, root: Path, timeout: int) -> Dict[str, Any]:
    executable = _shell_executable(shell)
    if executable is None:
        return {
            "executed": False,
            "error": f"the selected {shell} executable is unavailable",
        }
    temp_root = root / ".agent" / "tmp"
    from .pathutil import is_link_or_reparse_point

    if is_link_or_reparse_point(root / ".agent") or is_link_or_reparse_point(temp_root):
        return {"executed": False, "error": "the JINX temporary directory is unsafe"}
    temp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="jinx-drive-", dir=temp_root) as temp_dir:
        temp_path = Path(temp_dir)
        script_path = temp_path / ("command.sh" if shell == "bash" else "command.ps1")
        # Passing the complete script as an argv element hits OS command-line
        # limits on Windows and POSIX. A temporary script keeps argv short.
        # The UTF-8 BOM keeps Windows PowerShell 5.1 from decoding non-ASCII
        # source through the active ANSI code page.
        script_path.write_text(
            script, encoding="utf-8" if shell == "bash" else "utf-8-sig"
        )
        command = (
            [executable, "-lc", 'source "$1"', "jinx-drive", str(script_path)]
            if shell == "bash"
            else [
                executable,
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-File",
                str(script_path),
            ]
        )
        out_path, err_path = temp_path / "stdout", temp_path / "stderr"
        with out_path.open("wb") as out_stream, err_path.open("wb") as err_stream:
            try:
                process = subprocess.Popen(
                    command,
                    cwd=root,
                    env=os.environ.copy(),
                    stdin=subprocess.DEVNULL,
                    stdout=out_stream,
                    stderr=err_stream,
                    shell=False,
                )
            except OSError as exc:
                return {
                    "executed": False,
                    "error": f"could not start selected shell: {exc}",
                }
            timed_out = False
            try:
                exit_code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                process.kill()
                exit_code = process.wait()
        stdout = out_path.read_bytes().decode("utf-8", errors="replace")
        stderr = err_path.read_bytes().decode("utf-8", errors="replace")
    combined = "\n".join(part for part in (stdout, stderr) if part)
    return {
        "executed": True,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "stdout": stdout,
        "stderr": stderr,
        "stdout_truncated": False,
        "stderr_truncated": False,
        "content": combined,
        "content_truncated": False,
    }


def _run_call(
    call: Mapping[str, Any],
    *,
    shell: str,
    root: Path,
    timeout: int,
    fileops: Any,
    recovery: Any,
) -> Dict[str, Any]:
    call_id, name, params = str(call["id"]), str(call["name"]), call["params"]
    if name == "bash_exec":
        execution = _execute_shell(params["script"], shell, root, timeout)
        if execution.get("executed") is not True:
            return _blocked(
                call_id, str(execution.get("error", "shell was not started"))
            )
        return {
            "tool_use_id": call_id,
            "content": execution["content"]
            or f"Command exited with code {execution['exit_code']}.",
            "executed": True,
            "structured_content": {
                "execution": {
                    key: execution[key]
                    for key in (
                        "executed",
                        "exit_code",
                        "timed_out",
                        "stdout",
                        "stderr",
                        "stdout_truncated",
                        "stderr_truncated",
                    )
                }
            },
        }
    if name == "file_read":
        path = params["path"]
        try:
            target = Path(path) if Path(path).is_absolute() else root / path
            raw = fileops.read_bytes(target)
            text = raw.decode("utf-8")
            lines = text.splitlines(keepends=True)
            start_line = params.get("start_line")
            start_line = 1 if start_line is None else start_line
            selected = "".join(lines[start_line - 1 : params.get("end_line")])
        except (OSError, UnicodeError, ValueError) as exc:
            return {
                "tool_use_id": call_id,
                "content": f"file_read failed: {exc}",
                "executed": True,
                "structured_content": {"file": {"path": path, "read_success": False}},
            }
        return {
            "tool_use_id": call_id,
            "content": selected,
            "executed": True,
            "structured_content": {
                "file": {
                    "path": path,
                    "read_success": True,
                    "byte_length": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
            },
        }

    path, data = params["path"], params["content"].encode("utf-8")
    try:
        label, target = recovery._normalize_path(path, root)
        if target is None:
            return _blocked(call_id, "file_write target is outside the project root")
    except (ValueError, recovery.RecoveryError) as exc:
        return _blocked(call_id, f"file_write path rejected: {exc}")
    try:
        fileops.durable_atomic_write_bytes(target, data)
        success = fileops.read_bytes(target, len(data) + 1) == data
    except (OSError, ValueError, recovery.RecoveryError) as exc:
        return {
            "tool_use_id": call_id,
            "content": f"file_write failed: {exc}",
            "executed": True,
            "structured_content": {"file": {"path": path, "write_success": False}},
        }
    return {
        "tool_use_id": call_id,
        "content": f"Wrote {label}; exact byte read-back {'passed' if success else 'failed'}.",
        "executed": True,
        "structured_content": {
            "file": {
                "path": path,
                "write_success": success,
                "byte_length": len(data),
                "content_sha256": hashlib.sha256(data).hexdigest(),
                "atomic_replace": True,
                "fsync": True,
            }
        },
    }


def drive_tool_calls(
    project: Path,
    session_id: str,
    shell: str,
    *,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> int:
    """Execute the exact active session batch and atomically write its YAML response."""
    from .yamlutil import dump_yaml_document

    if (
        shell not in ("bash", "powershell")
        or type(timeout_seconds) is not int
        or not 1 <= timeout_seconds <= 86_400
    ):
        print("status: blocked\nerror: invalid project, shell or timeout")
        return 2
    try:
        root, _, _, session_dir, lock_path = _session_context(project, session_id)
    except (OSError, TypeError, ValueError) as exc:
        print(
            dump_yaml_document(
                {"status": "blocked", "error": str(exc)}, include_index=False
            ),
            end="",
        )
        return 2

    from . import fileops, recovery, runner, sessions
    from .config import CONFIG_VALUES
    from .locking import process_lock
    from .pathutil import is_link_or_reparse_point
    from .state import StateBlock
    from .yamlutil import dump_yaml_document, load_yaml_document
    max_document_bytes = CONFIG_VALUES["MAX_YAML_DOCUMENT_BYTES"]

    with process_lock(lock_path, timeout=0) as acquired:
        if not acquired:
            print(
                dump_yaml_document(
                    {
                        "status": "blocked",
                        "error": "session is active in another process",
                    },
                    include_index=False,
                ),
                end="",
            )
            return 2
        request_path, response_path = (
            session_dir / sessions.REQUEST_NAME,
            session_dir / sessions.RESPONSE_NAME,
        )
        run_state_path, manifest_path = (
            session_dir / sessions.RUN_STATE_NAME,
            session_dir / sessions.MANIFEST_NAME,
        )
        if any(
            is_link_or_reparse_point(path)
            for path in (request_path, response_path, run_state_path, manifest_path)
        ):
            print(
                dump_yaml_document(
                    {
                        "status": "blocked",
                        "error": "session control file is a link or reparse point",
                    },
                    include_index=False,
                ),
                end="",
            )
            return 2
        try:
            if response_path.exists():
                raise ValueError(
                    "a response already exists; refusing to replay the batch"
                )
            request = _document(
                request_path,
                fileops.read_bytes,
                load_yaml_document,
                None,
            )
            run_state = _document(
                run_state_path,
                fileops.read_bytes,
                load_yaml_document,
                max_document_bytes,
            )
            manifest = _document(
                manifest_path,
                fileops.read_bytes,
                load_yaml_document,
                max_document_bytes,
            )
        except (OSError, UnicodeError, ValueError, yaml.YAMLError) as exc:
            print(
                dump_yaml_document(
                    {
                        "status": "blocked",
                        "error": f"could not load current JINX YAML: {exc}",
                    },
                    include_index=False,
                ),
                end="",
            )
            return 2
        if not all(isinstance(item, dict) for item in (request, run_state, manifest)):
            print(
                dump_yaml_document(
                    {
                        "status": "blocked",
                        "error": "request, run state and manifest must be YAML mappings",
                    },
                    include_index=False,
                ),
                end="",
            )
            return 2
        calls, history = request.get("calls"), run_state.get("history")
        pending = (
            runner._extract_last_tool_calls(history)
            if isinstance(history, list)
            else []
        )
        if (
            request.get("type") != "tool_calls"
            or run_state.get("waiting_for") != "tool_calls"
            or not isinstance(calls, list)
            or not calls
            or calls != pending
        ):
            print(
                dump_yaml_document(
                    {
                        "status": "blocked",
                        "error": "request is stale or does not match the latest unanswered tool calls",
                    },
                    include_index=False,
                ),
                end="",
            )
            return 2
        request_processed, state_processed = (
            request.get("processed_tool_use_ids", []),
            run_state.get("processed_tool_use_ids", []),
        )
        if request_processed != state_processed or any(
            not isinstance(call, dict)
            or not isinstance(call.get("id"), str)
            or not call["id"]
            for call in calls
        ):
            print(
                dump_yaml_document(
                    {
                        "status": "blocked",
                        "error": "pending IDs are malformed or stale",
                    },
                    include_index=False,
                ),
                end="",
            )
            return 2
        blocks = [
            {
                "type": "tool_use",
                "id": call.get("id"),
                "name": call.get("name"),
                "input": call.get("params"),
            }
            for call in calls
        ]
        state = manifest.get("state") if isinstance(manifest.get("state"), dict) else {}
        preflight = StateBlock.model_validate(
            {"preflight": state.get("preflight")}
        ).preflight
        write_allowed = runner._task_preflight_ready(
            manifest,
            required=run_state.get("preflight_required") is True,
            required_version=run_state.get("preflight_schema_required"),
        )
        capabilities = (
            run_state.get("host_capabilities")
            if run_state.get("host_capabilities_confirmed") is True
            else []
        )
        valid, rejected = runner._validated_tool_calls(
            blocks,
            file_write_allowed=write_allowed,
            host_capabilities=capabilities,
            preflight=preflight,
            used_tool_ids=set(request_processed)
            if isinstance(request_processed, list)
            else set(),
        )
        rejected_by_id = {
            item.get("tool_use_id"): item.get("content", "tool call rejected")
            for item in rejected
            if isinstance(item, dict)
        }
        invalid = (
            bool(rejected)
            or len(valid) != len(calls)
            or any(_validate_params(call) for call in valid)
        )
        invalid = invalid or (
            run_state.get("recovery_blocked") is True
            and any(call.get("name") == "file_write" for call in valid)
        )
        if invalid:
            results = [
                _blocked(
                    str(call["id"]),
                    str(
                        rejected_by_id.get(call["id"])
                        or "batch rejected; nothing was executed"
                    ),
                )
                for call in calls
            ]
        else:
            store = recovery.RecoveryStore(project_root=root)
            try:
                store.prepare_file_writes(valid, session_id=session_id)
            except (OSError, ValueError, recovery.RecoveryError) as exc:
                results = [
                    _blocked(
                        str(call["id"]),
                        f"write recovery checkpoint failed; nothing was executed: {exc}",
                    )
                    for call in calls
                ]
            else:
                results = [
                    _run_call(
                        call,
                        shell=shell,
                        root=root,
                        timeout=timeout_seconds,
                        fileops=fileops,
                        recovery=recovery,
                    )
                    for call in valid
                ]
        response_bytes = dump_yaml_document(
            {"results": results}, include_index=False
        ).encode("utf-8")
        try:
            fileops.durable_atomic_write_bytes(response_path, response_bytes)
        except (OSError, ValueError) as exc:
            print(
                dump_yaml_document(
                    {
                        "status": "blocked",
                        "error": f"could not write JINX YAML response: {exc}",
                    },
                    include_index=False,
                ),
                end="",
            )
            return 1
        print(response_bytes.decode("utf-8"), end="")
        return 0
