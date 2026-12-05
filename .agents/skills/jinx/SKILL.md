---
name: jinx
description: Runs a request through JINX. Use for every user message, greeting or task, and to go on with a JINX run in progress.
---
RUN=project-root
COMMAND:
python .agent/jinx.py <arguments>
ARGS: pass JINX options unchanged (`--session`, `--peek`, `--join`, `--export`, `--wait`); otherwise pass the exact user request as one quoted shell argument. Prefix `--` when it starts with `-`.
LOOP: use the `resume` command printed by `[JINX_SESSION]`; repeat until its request file disappears. For `llm_generate`, follow YAML system/messages/tools and write the response YAML. For `tool_calls`, execute each call and write matching tool results. A non-zero result is reported as `[JINX_EXIT]`.
TEAM_HOST: concurrent ready-worker start/resume; interleave `llm_generate`/`tool_calls`; private IPC, shared room board/mail; enforce DAG/files/leases; queue terminal only on worker completion; drive helper handoffs to exit.