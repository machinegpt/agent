---
name: jinx
description: Runs a request through JINX. Use for every user message, greeting or task, and to go on with a JINX run in progress.
---
`/jinx <arguments>` means running this in the project folder, with your shell tool:

    python .agent/jinx.py <arguments>

The arguments are options of JINX (`--session <id>`, `--peek <id>`, `--join <id>`, `--export`: pass them as they are) or the user's message. Give the message as ONE argument, exactly as written: in single quotes, so that the shell reads nothing in it (a `'` inside it is written `'\''` in bash and `''` in PowerShell), and after `--` when it begins with `-`. What the command prints is what `/jinx` returns: its `[JINX_SESSION]` line has the `resume` command, which you run again and again until the run ends. Where the rules of the project say `[JINX_EXIT] <code>`, that is the exit code of this command when it is not 0 (1: the launch or the run failed; 2: the run reached its limit of rounds). The instruction file of the project says what to do with what JINX prints.


## Host handling for split requests

When a file-IPC request has type: team, treat every requested worker as part of one swarm while preserving its private session directory and transcript. Start all ready workers in the wave concurrently with worker_command, or resume every listed session concurrently. Interleave their normal llm_generate and tool_calls file-IPC cycles; do not wait for one worker to exit before starting or polling another. The shared room board and to: room mailbox are the coordination channel for decisions, findings, evidence, blockers and handoffs. Respect each worker's assigned files and live write leases. Continue with the next team request until the queue is terminal, then return one integrated parent response with verification. Queue state is authoritative: never mark tasks complete, failed or blocked from host output.
