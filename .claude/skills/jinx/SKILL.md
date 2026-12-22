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
TEAM_HOST: obey the durable split DAG. Start/resume only workers requested by `type: team`; interleave `llm_generate`/`tool_calls` and re-drive the parent handoff after each worker exits so idle sessions can atomically claim the next ready task instead of waiting for fixed waves. Keep private IPC/transcripts isolated; use shared room board/mail for concise coordination. Treat `reads` as context and `writes` as cooperative reservations: do not intentionally edit outside declared writes or run concurrent tasks with overlapping read/write or write/write paths. This is not an OS security boundary; keep native host permissions enabled. A worker result is `submitted`, not accepted: root inspects the diff, independently verifies every acceptance criterion and records `protocol.split_review` with the submitted generation, `accept`/`revise` and criterion-level evidence. Only accepted tasks unlock dependants. In worktree mode, use a unique persistent Git worktree under `.agent/worktrees/`, set `JINX_PROJECT_ROOT` to that worktree and `JINX_IPC_DIR` to the shared absolute IPC directory, resume the exact stored workspace, and integrate accepted commits before dispatching dependants; otherwise use shared mode. Preserve private session-local config.yaml/prompts.yaml files and share decisions through mail. Continue until the durable queue is terminal and perform independent end-to-end verification. Workers are created only by the host CLI from `type: team`; never shell-launch extra `jinx` processes to simulate a swarm.

LEGACY_SPLIT_SCOPE: if a replayed assignment sets `write_scope_declared: false`, it belongs to a previously published v1 plan. Preserve its historical write behavior; do not interpret the absent `writes` field as an empty allowlist. Report every changed file so the coordinator can review it.
SAFETY_CONFIRMATION: normal, scoped repository edits and tests requested by the user may proceed under native host permissions. Before destructive or irreversible actions (including bulk deletion/overwrite, permission or security changes, deployment, or external data transfer), explain the impact and obtain explicit user confirmation. Never bypass host permission prompts or security controls.

<!-- SPDX-License-Identifier: LicenseRef-JINX-EULA -->
