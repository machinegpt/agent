---
name: jinx
description: Runs a request through JINX. Use for every user message, greeting or task, and to go on with a JINX run in progress.
argument-hint: '<request> | --session <id>'
allowed-tools: Bash(python .agent/jinx.py *)
---
```bash
python .agent/jinx.py --via /jinx --stdin <<'JINX_ARGS'
$ARGUMENTS
JINX_ARGS
```

## Host handling for split requests

When a file-IPC request has type: team, run or resume exactly the requested worker sessions using worker_command and resume_sessions. Drive every child request through its normal llm_generate and tool_calls cycle until that child exits; only then write the parent response, optionally with a concise summary. Queue state is authoritative, so do not mark tasks complete from host output. Requests without type: team keep the existing flow.
