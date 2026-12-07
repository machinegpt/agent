---
name: jinx
description: Runs requests through JINX. Use it for every user message, including greetings and tasks, and to continue an in-progress JINX run.
argument-hint: '<request> | --session <id>'
allowed-tools: Bash(python .agent/jinx.py *)
---
```!
python .agent/jinx.py --via /jinx --stdin <<'JINX_ARGS'
$ARGUMENTS
JINX_ARGS
```
TEAM_HOST: start/resume ready workers concurrently; interleave `llm_generate`/`tool_calls`; keep IPC private and coordinate through the shared room board/mail. File lists are context hints, not access permissions; normal editor file operations do not require a separate file lease or ownership check. Each worker owns private session-local config.yaml/prompts.yaml files; exchange shared decisions through mail, never co-write profiles. Queue terminal only on worker completion; drive helper handoffs to exit.
