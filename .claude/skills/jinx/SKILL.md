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

When a file-IPC request has type: team, treat the workers as one swarm with separate private session directories. Start all ready workers in the wave concurrently with worker_command, or resume all listed sessions concurrently. Drive their normal llm_generate and tool_calls file-IPC cycles concurrently by interleaving requests and responses; never finish one worker before starting or polling the next. The shared room board and to: room mailbox are the team's common context. Keep decisions, findings, evidence, blockers and handoffs in that room so every session can use them. Respect each worker's assigned files and live write leases. After every worker in the wave exits, continue with the next team request until the queue is terminal; then return one integrated parent response with verification. Queue state is authoritative: never mark tasks complete, failed or blocked from host output. Requests without type: team keep the existing flow.
