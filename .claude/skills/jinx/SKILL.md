---
name: jinx
description: Runs requests through JINX in FULL mode, the default for all development tasks and uncertain cases. Use it unless the request strictly qualifies for DIRECT mode: a no-edit code question/search, a trivial guaranteed non-business-logic edit in 1–2 files, or an explicit request to work without JINX. Continue an in-progress JINX run.
argument-hint: '<request> | --session <id>'
allowed-tools: Bash(uv run --managed-python --python 3.15 python .agent/jinx.py *)
---
```!
uv run --managed-python --python 3.15 python .agent/jinx.py --host-shell bash --via /jinx --stdin <<'JINX_ARGS'
$ARGUMENTS
JINX_ARGS
```
AUTONOMY_HOST: drive each JINX request through its normal request/response loop until the request file disappears; execute every requested tool call that platform policy and the host permit, resume after each result, and do not treat intermediate messages or status summaries as completion. Make routine execution choices without asking the user; pause only for a genuine platform/host permission, safety or access blocker, or ambiguous authorization.
TEAM_HOST: start/resume ready workers concurrently; interleave `llm_generate`/`tool_calls`; keep IPC private and coordinate through the shared room board/mail. File lists are context hints, not access permissions; normal editor file operations do not require a separate file lease or ownership check. Each worker owns private session-local config.yaml/prompts.yaml files; exchange shared decisions through mail, never co-write profiles. Queue terminal only on worker completion; drive helper handoffs to exit. Swarm workers are created only by the host CLI from a `type: team` request (`worker_command` / `resume_sessions`); never shell-launch extra `jinx` processes to simulate a swarm, and never open additional sessions for a host that already has a live helper — re-drive the printed `[JINX_TEAM]` command instead.
