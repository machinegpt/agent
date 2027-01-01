![Screenshot](images/agent.jpg)

[English](README.md) | [Русский](README_RU.md) | [中文](README_ZH.md)

<p align="center">
  <img src="https://img.shields.io/badge/JINX-Enterprise_Agent_Runtime-0F172A?style=for-the-badge&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PHBhdGggZmlsbD0id2hpdGUiIGQ9Ik0xMiAyTDIgN2wxMCA1IDEwLTV6TTIgMTdsOCA0IDgtNE0yIDEybDggNCA4LTQiLz48L3N2Zz4=" alt="JINX Badge" />
  <img src="https://img.shields.io/badge/version-1.5.0--enterprise-2563EB?style=for-the-badge" alt="Version Badge" />
  <img src="https://img.shields.io/badge/architecture-File_Based_IPC_State_Machine-0D9488?style=for-the-badge" alt="Architecture Badge" />
  <img src="https://img.shields.io/badge/integration-ReEntrant_Single_Step_Process-059669?style=for-the-badge" alt="Integration Badge" />
  <img src="https://img.shields.io/badge/license-JINX_EULA-DC2626?style=for-the-badge" alt="License Badge" />
</p>

<p align="center"><strong>License:</strong> <a href="LICENSE.md">JINX End User License Agreement</a> · <a href="LICENSE_RU.md">Русский</a> · <a href="LICENSE_ZH.md">中文</a></p>

<h1 align="center">JINX – Enterprise Sovereign Agent Runtime Specification</h1>

<p align="center">
  <strong>Technical specification for JINX, an isolated, stateful, protocol-driven cognitive loop designed to operate as a child process inside software engineering host environments.</strong>
</p>

---

## Install with managed CPython 3.15

JINX requires **CPython 3.15 or newer**. It does not support older Python releases. You do not need to install Python, create a virtual environment, or use `pip` yourself: [uv](https://docs.astral.sh/uv/) downloads and manages the latest available CPython 3.15 patch release and an isolated JINX tool environment. Use uv 0.13.15 or newer.

Install uv once from the editor's native terminal/CLI. Skip this step when `uv --version` already reports 0.13.15 or newer.

macOS / Linux:

```bash
curl --proto '=https' --tlsv1.2 -LsSf https://astral.sh/uv/install.sh | sh
```

Windows PowerShell:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
```

Then install JINX, update the persistent command PATH, and run its project installer. `uv tool install` installs the CLI into a persistent isolated tool environment and automatically provisions managed CPython 3.15 when needed. For the first project setup, use `uv tool run --python 3.15`, because JINX was installed in the previous step, uv reuses that installed tool. This first call works even before the current shell has reloaded PATH:

```bash
uv tool install --managed-python --python 3.15 git+https://github.com/machinegpt/agent
uv tool update-shell
cd /path/to/your/project
uv tool run --python 3.15 jinx install
```
### Containers and Docker

The repository does **not** ship a Dockerfile, Compose file, Containerfile, or prebuilt image. This procedure installs JINX inside an existing Debian/Ubuntu-based Linux container. It is not a JINX image build. For another base image, install equivalent `ca-certificates`, `curl`, and `git` packages using its package manager.

**1. Install OS packages as root** (for example, in the image build or an administrative container shell):

```bash
apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
  ca-certificates curl git \
  && rm -rf /var/lib/apt/lists/*
```

**2. Switch to the same non-root OS user that runs JINX from the editor CLI inside the container**, and ensure the project volume is mounted at a stable, writable path owned by or writable to that user. Install `uv` and the JINX CLI under this user's `HOME`. Do not install them as root and then run JINX as another user:

```bash
# Run as the editor/JINX runtime user, not as root.
set -euo pipefail
curl --proto '=https' --tlsv1.2 -LsSf -o /tmp/uv-install.sh https://astral.sh/uv/install.sh
sh /tmp/uv-install.sh
rm /tmp/uv-install.sh
export PATH="$HOME/.local/bin:$PATH"
command -v uv
uv --version  # must be 0.13.15 or newer

# Install the CLI and its managed CPython 3.15 environment for this user.
uv tool install --managed-python --python 3.15 git+https://github.com/machinegpt/agent
command -v jinx
jinx --help

# Run only after the writable project volume is mounted at this stable path.
cd /workspace/project  # replace with the actual mounted project path
jinx install
jinx doctor
```

Keep `$HOME/.local/bin` on the runtime user's `PATH` (persist it in the image environment when installation is done in a Dockerfile). Keep the project workspace, `.agent/` runtime state, session IPC and host-managed worker worktrees on writable persistent storage. Keep the project mounted at the same absolute path after container restarts, changing it can invalidate stored project/worktree paths and make existing sessions difficult to resume. Ensure the container runtime user's UID/GID can write to the mounted project. A read-only volume or a volume owned by an unrelated UID will make `jinx install` fail. Do not run `jinx install` in a Docker build stage before the target project volume exists: the installer writes runtime and editor integration files into that project.

A container shell, `docker exec`, terminal, tmux pane or background process is **not** an editor-native subagent API. The host may advertise `host_team.available: true` only when the actual editor running the task exposes a callable native spawn/resume API and can run each child context against the same mounted project and shared IPC root. Otherwise it must report the capability unavailable and JINX uses the documented single-session `state.phases` path. This repository has no Docker build definition, so it does not provide an image-build workflow to validate here.
**FULL is mandatory for every request about the project or its codebase**: implementation, debugging, tests, builds, architecture, code questions, explanations, searches and even apparently trivial edits. There are no automatic read-only or small-edit exceptions. The light preflight depth keeps intake, repository discovery and design proportionate without skipping them. **DIRECT is allowed only when the user explicitly instructs the editor to work directly/without JINX**. Unrelated general conversation that does not involve this project does not need project routing. An explicit `/jinx` invocation always uses FULL.

**Installing from a source checkout.** The repository's `.python-version` selects CPython 3.15. After cloning, run `uv tool install --managed-python --python 3.15 .` (omit `--force` for a first install) and `uv tool update-shell`. uv provisions managed Python 3.15 automatically when needed. For the first install into another project, run `uv tool run --python 3.15 jinx install /path/to/your/project`. After reopening the terminal/editor, `jinx install /path/to/your/project` works directly. This creates the same persistent, isolated tool environment as a Git installation and does not bind the target project's `/jinx` skill to the checkout's temporary `.venv`. For development inside the checkout, use `uv sync --managed-python --python 3.15` and `uv run --managed-python --python 3.15 ...` for local commands.

`jinx install` sets up these things, then runs `jinx doctor`:

| Where | What |
| :--- | :--- |
| `.agent/` | the runtime (`jinx.py` and `src/jinx/`) and the text of the JINX license (`LICENSE.md` and its translations). JINX's run state, round files and lessons appear here as it works |
| `CLAUDE.md`, `AGENTS.md`, `GEMINI.md` | the JINX rules, one instruction file per editor (Claude Code reads `CLAUDE.md`. Codex CLI, OpenCode, Grok Build and Kimi Code CLI read `AGENTS.md`. Gemini CLI reads `GEMINI.md`), between `<!-- JINX:BEGIN … -->` and `<!-- JINX:END -->`. The text around them stays yours |
| `.claude/skills/`, `.agents/skills/` | only the `/jinx` command (`jinx/SKILL.md`) in each editor's skill folder. Claude Code reads the first folder. Gemini CLI, Codex CLI, OpenCode, Grok Build and Kimi Code CLI read the second |
| `.gitignore` | the managed JINX blocks that exclude the installed runtime, dedicated skills, JINX-only instruction files and run state from git in consuming projects. Instruction files containing project text remain trackable. The runtime block is not added to JINX’s own source repository |

**What `/jinx` is.** `/jinx` is the editor's own command: the editor invokes it for you. It passes your message through unchanged and returns JINX's output. In Claude Code, the skill invokes the runtime directly, so the model does not need to write a shell command and your message needs no shell quoting: quotes, `$`, backticks and text in any language are passed as-is. Codex CLI, OpenCode, Gemini CLI, Grok Build and Kimi Code CLI cannot run a command on a skill's behalf, so their skills tell the model which command to run and how to pass your message safely to bash or PowerShell.

The release wheel also carries a build-generated `runtime-manifest.yaml` with the complete Python/YAML module inventory and SHA-256 hashes. The installer validates this manifest against the actual packaged bytes before installation or diagnosis, so a missing, extra or altered runtime module makes the release kit incomplete instead of silently producing a partial project runtime.

`jinx doctor` can be run at any time. It locates uv through `PATH`, `UV_INSTALL_DIR` and the standard per-user install directories, checks uv 0.13.15+, the CPython 3.15 interpreter embedded in every installed `/jinx` skill, imports and minimum versions of the runtime dependencies in those exact environments, runtime imports, and an end-to-end `/jinx --peek` launch. It also checks editor rules/skills, Git and supported editor commands on `PATH`. The doctor compares every installed runtime module/resource and all three license files byte-for-byte with the current release payload: missing, modified, unsafe or unlisted runtime files are `FAIL`, never a warning. It also fails on outdated marked instruction blocks and generated skills. `jinx install` refreshes these JINX-owned files from the current release, while text outside marked instruction blocks remains untouched. Both managed JINX blocks in `.gitignore` are refreshed from the current source. JINX also reports runtime files already tracked by Git, because ignore rules do not untrack existing index entries. If the installed JINX launcher directory is missing from `PATH`, the CLI adds it to child-process `PATH` and invokes `uv tool update-shell` to repair persistent shell configuration. A successful persistent update is reported as a warning until the editor is restarted, because a child process cannot change its already-running parent's environment. If uv cannot persist the repair, `doctor` reports `FAIL`. A healthy system interpreter elsewhere on `PATH` cannot hide a broken skill-bound environment. `jinx install` finishes with the same report (`JINX is ready`).
Concurrent `jinx install` and `jinx doctor` calls for the same project are serialized by `.agent/.install.lock`. This prevents partially overlapping runtime, manifest and skill updates. The default lock wait is 180 seconds (`JINX_INSTALL_LOCK_TIMEOUT_S`). If it expires, the command fails closed with a retry message.

**Update.** Upgrade the installed global CLI with `uv tool upgrade jinx --python 3.15`, then run `jinx install` in each project whose copied runtime or skills need updating. Run `uv python upgrade 3.15` only when you intentionally want the latest CPython 3.15 patch. It is not part of every JINX launch. The project-local runtime is an exact deployment copy of the verified current release: `jinx install` replaces modified managed modules, removes obsolete/unlisted modules and stale `.new` copies, and refreshes generated `/jinx` skills plus marked JINX instruction blocks. Put custom code outside `.agent/src/jinx/`; project-specific text outside JINX markers is preserved. An unmarked legacy instruction file is not overwritten blindly: `doctor` reports it as `FAIL` and provides the current block for manual migration. An update is refused while any JINX run is active, even with `--force`. `--force` only bypasses the safety guard against installing into a home or filesystem-root directory. When running from a source checkout, the tracked repository files are authoritative; for installed wheels, the build-generated, hash-verified release kit is used.

**Windows.** By default, `jinx install` writes PowerShell commands into both editor skill groups. If Claude Code runs commands in Git Bash, use `jinx install --claude-shell bash`. If the AGENTS.md editor group uses Git Bash, use `jinx install --agents-shell bash`.

**If it does not work**
- *`uv` or `jinx` is not found:* before reinstalling, check `UV_INSTALL_DIR`, `~/.local/bin/uv` and the legacy `~/.cargo/bin/uv` (Windows: `uv.exe` in those directories). If uv is found outside PATH, invoke uv by its absolute path. JINX also discovers these locations and adds them to child-process PATH. If uv is absent, install it with the official installer above. Install the global CLI if it is missing (`uv tool install --managed-python --python 3.15 git+https://github.com/machinegpt/agent`) or upgrade it if needed (`uv tool upgrade jinx --python 3.15`), then run `uv tool update-shell` and `uv tool run --python 3.15 jinx install` from the project folder. Restart the editor once if it has not inherited the repaired PATH. No system Python, `pip`, `venv`, or OS Python packages are required.
- *`jinx` is installed but its tool directory is not on `PATH` (common on Windows):* run `uv tool update-shell`, reopen the editor terminal, and retry `jinx install`.
- *Installing from a source clone:* `git clone https://github.com/machinegpt/agent`, `cd agent`, `uv tool install --managed-python --python 3.15 .`, `uv tool update-shell`, then `uv tool run --python 3.15 jinx install /path/to/your/project`. Do not install a tool from the clone's temporary development `.venv`. For development commands, `uv sync --managed-python --python 3.15` creates the checkout's development environment.

**Or let the editor bootstrap it.** Tell it: *“Use your native terminal/CLI to check `uv --version`. If uv is missing or older than 0.13.15, install/update it with the official OS-specific installer: macOS/Linux `curl --proto '=https' --tlsv1.2 -LsSf https://astral.sh/uv/install.sh | sh`. Windows PowerShell `powershell -NoProfile -ExecutionPolicy Bypass -Command \"irm https://astral.sh/uv/install.ps1 | iex\"`. Install the global tool only if `jinx` is absent (`uv tool install --managed-python --python 3.15 git+https://github.com/machinegpt/agent`), otherwise upgrade it when needed (`uv tool upgrade jinx --python 3.15`). Run `uv tool update-shell` if the tool bin directory is not on PATH. From the project folder, run `uv tool run --python 3.15 jinx install`. This uses the installed JINX tool and does not require the current shell to have reloaded PATH. Run `jinx install` directly only when PATH is available. Run `jinx doctor` only to diagnose or verify setup. Restart the editor once if its parent process has not inherited the repaired PATH. Resolve every actionable doctor failure. Never use system Python or pip.”* The editor performs setup through its own CLI. Pause only for a real host permission or network blocker.

---

## 1. Core Architecture & Inter-Process Communication (IPC)

JINX is an agent runtime designed to run inside a host environment (such as an IDE, command-line editor, or corporate orchestrator). The JINX runtime operates without independent network access or direct external service integrations. All external model invocation, file manipulation, and console execution requests are delegated to the host editor.

The runtime uses a **single file-based YAML IPC transport**. Each `/jinx` invocation that enters the cognitive loop performs one state-machine transition and exchanges block-style YAML request, response, and run-state files inside `.agent/`. The administrative commands in §1.4 are dispatched separately and do not advance a session.

**Concurrency and locks.** The shared lock layer coordinates session transitions and durable queue state. Split tasks may declare `reads` and `writes`. The scheduler defers overlapping read/write assignments and holds those reservations until coordinator review. These are cooperative scheduling claims, not a security boundary: editor-native file operations remain governed by host permissions, and JINX cannot intercept or reject a write made outside the declared set.

**One swarm, isolated sessions.** Every nested launch inherits its parent's collaboration room. Each agent has its own transcript, run state, inbox and IPC files. The room board and `to: room` mailbox are shared. Accepted dependency reports and artifacts are passed to downstream workers without copying private transcripts. Worker completion is `submitted` until the root reviews evidence and accepts it. For a new session-backed root task, any positive verified native child-agent capacity enables native dispatch. The root coordinator designs the task graph around meaningful independent work. The runtime dispatches ready, non-conflicting assignments up to the verified capacity and schedules later waves as needed. The plan uses host-managed Git worktrees. There is no fixed five-role roster or minimum worker count. When native capability is absent or unverified, JINX uses the single-session `state.phases` fallback instead of simulating workers.


### 1.1 File-Based IPC (default)

Each `/jinx` invocation that enters the runner performs **exactly one transition** of the state machine and then exits. The administrative commands in §1.4 (`--peek`, `--export`, `--close` and `--wait`) are handled before the runner and do not advance a session. The entire loop is re-entered by the host calling it again with no task argument. All continuity lives on disk, so the runtime survives host restarts, editor crashes, and arbitrary process exit codes.

Three files make up the transport. By default, each session has its own copies under `.agent/ipc/sessions/<sid>/`, with `JINX_SESSIONS=0`, the shared copies live directly under `.agent/`:

| File | Written by | Purpose |
| :--- | :--- | :--- |
| `jinx_request.yaml` | JINX | The action JINX wants the host to perform |
| `jinx_response.yaml` | Host | The result of that action |
| `jinx_run_state.yaml` | JINX | Round counter, tool depth, message history, and the `waiting_for` pointer |

> **Several editors at once.** By default each run lives in a *session* with its own copy of these files (and of `JINX.yaml`) under `.agent/ipc/sessions/<sid>/`, so two editors in one project no longer overwrite each other's request and response. Every invocation that opens or resumes a run prints a `[JINX_SESSION] id=… request=… response=… resume="…" [others=N]` line with the exact paths, the exact command to run next and how many other sessions are running. Set `JINX_SESSIONS=0` to use the single shared files in `.agent/` exactly as described in this section (the line is printed then too, with `id=-`). A run/resume invocation that prints no such line did not start a run: the reason is on stderr, or on a `[JINX_REFUSED]`, `[JINX_BUSY]` or `[JINX_CLOSED]` line of stdout when JINX turned the launch down (exit `3`, `3` and `1`, §1.3, *Runs inside runs*). See §1.3.

`stdout` carries run markers such as `[JINX_WAITING]`, `[JINX_COMPLETE]` and `[JINX_INCOMPLETE]`, plus session / launch markers such as `[JINX_SESSION]`, `[JINX_REFUSED]`, `[JINX_BUSY]` and `[JINX_CLOSED]`. Structured diagnostics from `jinx.cli` / `jinx.runner` go to `stderr`.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#0d1117", "primaryColor": "#21262d", "primaryTextColor": "#e6edf3", "primaryBorderColor": "#8b949e", "lineColor": "#8b949e", "textColor": "#e6edf3", "edgeLabelBackground": "#161b22", "mainBkg": "#21262d", "nodeBorder": "#8b949e", "nodeTextColor": "#e6edf3"}}}%%
flowchart LR
    classDef runtime fill:#21262d,stroke:#8b949e,stroke-width:2px,color:#e6edf3;
    classDef ipc fill:#161b22,stroke:#30363d,stroke-width:2px,color:#c9d1d9;
    classDef host fill:#161b22,stroke:#8b949e,stroke-dasharray:3 3,color:#e6edf3;
    classDef native fill:#1f3b23,stroke:#56d364,stroke-width:2px,color:#85e89d;
    classDef fallback fill:#442326,stroke:#f85149,color:#ff7b72;

    subgraph JINX["JINX runtime: one state transition per run/resume invocation"]
        direction TB
        RUNNER["runner.py / run_file_ipc()"]:::runtime
        WAIT["run_state.waiting_for<br/>llm_generate | tool_calls | team"]:::runtime
        SPLIT["Validated split DAG<br/>queue, assignments, reviews"]:::runtime
        GATE{"Preflight ready, root session, pending split handoff,<br/>native capacity ≥ 1?"}:::runtime
        RUNNER <--> WAIT
        RUNNER <--> SPLIT
        RUNNER --> GATE
    end
    style JINX fill:#0d1117,stroke:#30363d,color:#e6edf3

    subgraph IPC["File-based IPC: separate directory per session"]
        direction TB
        REQ["jinx_request.yaml<br/>written by JINX"]:::ipc
        RESP["jinx_response.yaml<br/>written by host"]:::ipc
        STATE["jinx_run_state.yaml<br/>continuation pointer and bounded history"]:::ipc
        MANIFEST[("Session JINX.yaml<br/>accepted manifest state")]:::ipc
        ROOM["Shared room board and to: room mail"]:::ipc
        QUEUE["Durable split queue"]:::ipc
    end
    style IPC fill:#0d1117,stroke:#30363d,color:#e6edf3

    subgraph HOST["Editor / CLI host: model, tools and native-agent orchestrator"]
        direction TB
        DISPATCH["Read and dispatch request type"]:::host
        MODEL["llm_generate<br/>model response"]:::host
        TOOLS["tool_calls<br/>approved host tools"]:::host
        TEAM["type: team<br/>control-plane handoff"]:::host
        CAP["Inspect actual editor capabilities<br/>from this CLI context"]:::host
        NATIVE["Exact native spawn / resume API"]:::native
        CHILD["One native child context per worker<br/>each drives its own JINX IPC loop"]:::native
        PHASES["state.phases<br/>single-session fallback"]:::fallback
        HELPER["barrier.py / [JINX_TEAM] helper<br/>separate best-effort session handoff"]:::host
        DISPATCH --> MODEL
        DISPATCH --> TOOLS
        DISPATCH --> TEAM
        DISPATCH --> CAP
        TEAM --> NATIVE --> CHILD
        ENV["JINX_HOST_METADATA_JSON<br/>trusted adapter-only process environment"]:::host
    end
    style HOST fill:#0d1117,stroke:#30363d,color:#e6edf3

    RUNNER -->|"Write typed request"| REQ
    REQ -->|"Host reads and dispatches"| DISPATCH
    MODEL -->|"content only"| RESP
    CAP -->|"trusted host_team metadata"| ENV
    ENV -->|"process environment, never response YAML"| GATE
    TOOLS -->|"tool results + execution metadata"| RESP
    CHILD -->|"private worker session IPC"| IPC
    RESP -->|"Runner consumes matching response"| RUNNER
    RUNNER <--> STATE
    RUNNER <--> MANIFEST
    ROOM -.->|"coordination messages only"| SPLIT
    SPLIT <--> QUEUE
    GATE -->|"yes: issue type: team"| TEAM
    GATE -->|"no: keep llm_generate / phases"| PHASES
    RUNNER -.-> HELPER
```



<a id="request-contract--type-llm_generate"></a>
#### Request Contract: `type: llm_generate`

```yaml
type: llm_generate
system: "You are JINX, a single-agent cognitive loop..."   # prompts.SYSTEM_PROMPT
messages:                                                   # compacted history, see below
  - role: user
    content: "WORK PASS: advance the task with purposeful work and evidence\nCURRENT STATE:\n..."
tools:                                                      # depth-cap recovery sends an empty tool list
  - name: file_read
    description: Read the contents of a file.
    input_schema:
      type: object
      properties:
        path:
          type: string
          description: Path to the file
        start_line:
          type: integer
          description: Optional 1-indexed starting line to read (inclusive)
        end_line:
          type: integer
          description: Optional 1-indexed ending line to read (inclusive)
      required:
        - path
  - name: bash_exec
    description: Execute a bash or shell script in the environment.
    input_schema:
      type: object
      properties:
        script:
          type: string
          description: The script to execute
      required:
        - script
  - name: file_write
    description: Write or overwrite a file with new content.
    input_schema:
      type: object
      properties:
        path:
          type: string
          description: Path to the file
        content:
          type: string
          description: The full content to write
      required:
        - path
        - content
processed_tool_use_ids:  # already-executed calls, for editor-side dedupe
  - call_00
  - call_01
tool_result_cache: {}                        # llm_generate does not dispatch/replay tool results
retry: false                                  # true when reissued after a stale wait
host_capability_request:                         # sent with every llm_generate request
  trusted_metadata_transport:
    environment_variable: JINX_HOST_METADATA_JSON
    producer: "trusted CLI host adapter outside model-generated response YAML"
    model_may_author: false
    cryptographic_signature: false
    adapter_must_protect_from_model_and_worker: true
    fields: [host_capabilities, host_facilities, host_team]
    missing_or_invalid: fail_closed, no native team, no native memory, no optional host capabilities
  team_orchestration:
    response_field: JINX_HOST_METADATA_JSON.host_team
    native_only: true
    minimum_concurrency: 1
```

**Expected host behavior:** the trusted CLI adapter injects verified capability metadata into the JINX process environment through `JINX_HOST_METADATA_JSON` and protects it from both model-generated content and worker contexts. It must never ask the model to author this metadata or accept a positive capability claim from response YAML. The adapter reports `context_role: root_coordinator` for the root and `leaf_worker` for every child process. When available, `host_team` must verify the exact native spawn tool, child capacity (at least one), identical coordinator/worker model settings, leaf-worker spawn and control-plane-write restrictions, and the coordinator shell re-entry restriction. If any requirement is not verified, inject `available: false` with a concrete reason. The `llm_generate` model response contains `content` only:

```yaml
content:
  - type: text
    text: "Analyzing codebase structure."
  - type: tool_use
    id: call_123
    name: bash_exec
    input:
      script: python -c "print('hello')"
```

`content` may also be supplied as a plain string. JINX normalizes it into a single `text` block. Any `tool_use` block that is missing `id`/`name`, or whose `input` is not an object, is rejected and fed back to the model as a `tool_result` error instead of aborting the round.

<a id="request-contract--type-tool_calls"></a>
#### Request Contract: `type: tool_calls`

```yaml
type: tool_calls
calls:
  - id: call_123
    name: bash_exec
    params:
      script: python -c "print('hello')"
processed_tool_use_ids:  # earlier executed calls remain in the run ledger
  - call_00
  - call_01
tool_result_cache: {}
tool_execution_cache: {}
retry: false
```

`processed_tool_use_ids` is carried forward for host-side deduplication. The result and execution caches in a `tool_calls` request are filtered to the IDs in that request's `calls[]`, so the new `call_123` has empty caches on its first dispatch even though earlier IDs remain processed. After its result is durably recorded, a stale retry of the same request can carry `call_123` in both caches. The host must replay that result instead of running the side effect again. `llm_generate` requests carry an empty `tool_result_cache` and do not include `tool_execution_cache`.

**Expected host response:**

```yaml
results:
  - tool_use_id: call_123
    content: "hello"
    executed: true
    success: true
    structured_content:
      execution:
        executed: true
        exit_code: 0
```

Every host tool result must include an explicit boolean `executed` field. Set it to `true` only when the exact call ran. Missing or invalid metadata is unverified and never counts as execution evidence. For `bash_exec`, include `structured_content.execution` with `executed: true` and the actual integer `exit_code`. A command that ran and returned a nonzero exit code is still executed. Refusals and synthetic results must use `executed: false`.

<a id="run-state-contract--jinx_run_stateyaml"></a>
#### Run State Contract: `jinx_run_state.yaml`

```yaml
rnd: 7
tool_depth: 2
waiting_for: llm_generate      # llm_generate | tool_calls | team
min_rounds: 0       # legacy compatibility field. Never gates task completion
rounds:  # optional progress/recovery ledger
  declared: 0
  dead: 1
  last_fail: 3
updated_at: 1758901234.5       # epoch seconds, written on every state change
processed_tool_use_ids:  # optional, see below
  - call_00
  - call_01
history:                       # bounded window of recent messages
  - role: user
    content: "WORK PASS: continue with evidence-backed task work ..."
  - role: assistant
    content:
      - type: text
        text: "..."
```

On resume the runner requires exactly five compatibility keys: `rnd`, `tool_depth`, `history`,
`waiting_for` and `min_rounds`. Missing any of them makes the state invalid. `min_rounds` is
always normalized to `0`, older values are migrated and no fixed cycle count gates completion.
`updated_at` is stamped on every write and drives stale-wait detection. `rounds` is an optional
progress/recovery ledger with bounded call memory, so the run state stays flat however long the task
runs. It is validated on read: an older, truncated or hand-edited run state simply yields an empty
ledger instead of a crash.

`processed_tool_use_ids` is **optional and transient**. The runner appends each executed `tool_use_id`
to it after a tool response is processed, and reads it back when building the next request, but a
fresh `llm_generate` request rewrites the run state without the field. Hosts should therefore treat
the request's `processed_tool_use_ids` as the authoritative signal, and only use the run-state copy to
recover context for a stale retry.

`history` is a **bounded window**, not the whole transcript. The loop survives process boundaries
because each round reloads this window, and the window is advanced past a leading `tool_result` block
and trimmed of a trailing dangling `tool_use` block so the model never receives an orphan tool result
(`compact_history_for_request`). Two independent sizes apply: the run state keeps the newest
`JINX_HISTORY_PERSIST_WINDOW` messages (default **16**), while each `llm_generate` request ships the
newest `JINX_HISTORY_WINDOW` messages (default **10**). If the newest `ROUND` / `CURRENT STATE` anchor
falls before that tail, the anchor is retained as one additional message. The recent tail remains bounded,
so each window may contain at most one extra anchor. This prevents a tool-heavy round from continuing
with results but no task that gives them meaning. Nothing ever reads discarded messages back. Exit and
deadlock detection read the score history in `JINX.yaml`, while tool dispatch only needs recent calls.
The run state therefore stays bounded instead of growing with every round. When a window is truncated, the prompt
carries a one-line note saying how many messages were elided, so the model does not mistake the window
for the whole session. A second bound, `JINX_CONTEXT_BUDGET_CHARS` (default **28,000**), limits the
serialized message payload in each request, including the fresh runtime swarm/mail packet. The runtime
preserves the newest round anchor, drops the oldest complete exchanges first, then compacts oversized
tool inputs/results and narrative blocks. Compaction covers structured lists/maps (including numeric or
short-string arrays), retaining a bounded head/tail sample with an explicit `__jinx_omitted_*` marker.
Such a sample is not exhaustive evidence: inspect the source or rerun the tool when omitted details matter.
A `tool_result` is never sent without its matching `tool_use`, durable task state, source files and retry
cache are not rewritten by model-facing compaction.

#### Stale-Wait Recovery

If `jinx_run_state.yaml` exists but `jinx_response.yaml` does not, the host failed to answer. JINX then calls `_is_run_state_stale()`: a run is stale only when **both** `updated_at` and the mtimes of `jinx_run_state.yaml` / `jinx_request.yaml` are older than `JINX_BACKGROUND_WAIT_TIMEOUT` (default `30` s). A stale run reissues the same request with `retry: true` and an expanded `processed_tool_use_ids` list so the host can return stored results instead of re-executing side effects. A non-stale run exits `1` and waits for the host to retry.

#### Cleanup and Signals

`SIGINT`, `SIGTERM`, and `SIGHUP` are trapped at import time. The handler removes all three IPC files and terminates via `os._exit(1)`. `clean_up_ipc_files()` removes transient IPC state on successful completion and terminal-cap paths, so an ended run cannot be mistaken for a resumable one.

### 1.2 YAML-Only Runtime

Only the file-based transport is supported. The host reads `jinx_request.yaml`, performs the requested operation, and writes `jinx_response.yaml`. JINX persists its continuation state in `jinx_run_state.yaml`. With sessions enabled, each session has its own copies under `.agent/ipc/sessions/<sid>/`. New IPC documents and normal runtime writes use block-style YAML, and the strict loader rejects duplicate mapping keys and non-empty flow-style collections. Large YAML documents include a generated comment-only section index with RFC 6901 paths and inclusive file line ranges; it is ignored when the YAML is parsed. A small number of explicitly designated legacy readers accept older flow-style YAML for compatibility. That exception does not change the write format. The installer also has a narrow migration rule: if `.agent/.installed.yaml` is absent, it may read a prior `.agent/.installed.json` as legacy input and write the YAML manifest, but it never writes JSON. There is no alternate stream protocol, JSON-RPC transport or `--ipc` transport switch.

### 1.3 Several Sessions in One Project

Several editors can drive JINX in the same project at the same time (two windows/instances of any supported editor, or an orchestrator that starts one editor per task). Without coordination they would share one request file, one response file and one `JINX.yaml`, and the second editor would destroy the first one's run. With sessions (the default for file-based YAML IPC) every run gets a directory of its own and the sessions coordinate through plain files: **no database, no daemon, no network. Only `.yaml` files and `.mbox` mail files**, written atomically, built on the standard library, PyYAML, Pydantic and `filelock` (the round files are made with `git`, which the project uses anyway). The editors run on one computer, so the files live in one directory tree and a rename or a hard link is nearly all the synchronisation that is needed (the exceptions are listed under *Synchronisation* below).

| Path under `.agent/ipc/` | Purpose |
| :--- | :--- |
| `sessions/<sid>/jinx_request.yaml`, `jinx_response.yaml`, `jinx_run_state.yaml`, `JINX.yaml` | The files of §1.1 and §3, one set per session. A new session starts from `.agent/JINX.yaml` when that file exists |
| `sessions/<sid>/card.yaml` | Presence card: task, room (the team), round, state, heartbeat, active coordination claims, what the last round tried (`doing`), the files the last rounds changed (`touched`), the fingerprint of the editor that calls it (`who`), optional `JINX_EDITOR` label, whether a shell batch is out (`shell`, `shell_ended`), what the session waits for (`waiting`), the run it was started in (`parent`, `root`, `depth`, `via`) and how it ended (`ended`, `closed_by`, `closed_at`) |
| `sessions/<sid>/.step.lock` | An operating-system lock that a call holds while it advances the session, so that two calls cannot do it at the same moment (*Runs inside runs*) |
| `sessions/.admit.lock` | An operating-system lock that serializes concurrent session-card creation, so a fan-out publishes each new card atomically before the next launcher reads the session roster (*Runs inside runs*) |
| `sessions/<sid>/mail.yaml` | What the model has been told so far (mail already shown, the board as it was last shown) and the drafts that are under way |
| `sessions/<sid>/round.yaml` | The round in progress: file snapshots used for best-effort round attribution (this is what `--peek` compares with), and the state of its shell batches |
| `sessions/<sid>/inbox/{new,cur,bad}/` | Mail for this session: many writers, one reader |
| `sessions/<sid>/outbox/` | Drafts the editor writes and the runner delivers, `sent/` and `rejected/` hold the outcome |
| `sessions/<sid>/rounds/NNNN.mbox` | The change of one closed round as one mail message in `git format-patch` layout: `git am` applies it |
| `sessions/<sid>/rounds/NNNN.yaml` | Its record: checksum, tree ids, files, flags and what the model said about the round |
| `claims/<key>/NNNNNNNN.yaml` | Short-lived coordination claims used for queue and handoff updates, not project-file access |
| `archive/<sid>-<time>/` | A finished session (or one silent for a long time) is moved here seven days after its last heartbeat, when a later session starts. Its round files stay readable |

Every file carries `jinx: 1`, the protocol version, so there is no separate file for it. The whole directory is git-ignored, as is `.agent/export/` (the output of `--export`, below). Neither counts as a change made by a round. When legacy JINX lesson storage is enabled (`JINX_NATIVE_MEMORY=0`), scoped lessons are stored across `.agent/lessons/sessions/<sid>.yaml`, `.agent/lessons/project.yaml`, `.agent/lessons/core.yaml` and bounded shards under `.agent/lessons/index/`. Every file is independently locked and atomically replaced. The legacy `.agent/lessons.yaml` remains readable for compatibility, but new lesson writes go to the scoped store unless `JINX_SCOPED_LESSONS=0` selects the legacy single-ledger path.

**Launching and resuming FULL work.** Every FULL request that enters the runtime starts with `/jinx "<task>"`. DIRECT requests do not start a JINX session and therefore have no session id, mail room or round files. For a FULL launch, the runtime gives each run its own session and unique id (`s7f3a`) used by mail, coordination claims and round files. Every invocation that opens or resumes a run prints `[JINX_SESSION] id=<sid> request=<path> response=<path> resume="<command>"` and, when others are running, `others=<n>`. The editor uses exactly those paths and that command. With `JINX_SESSIONS=0` the line is printed too (`id=-`, and the shared `jinx_request.yaml` and `jinx_response.yaml`), so the mode is never to be guessed from a missing line: a run/resume invocation that prints none did not start a run, and its reason is on stderr, or on a `[JINX_REFUSED]`, `[JINX_BUSY]` or `[JINX_CLOSED]` line of stdout when JINX turned the launch down (*Runs inside runs*). The editor reports it and does not fall back to the shared files. `--session <sid>` (or the `JINX_SESSION` environment variable) always works: it selects the session to resume, and given together with a task it names the new one (a `JINX_SESSION` that names a session that exists, as it does below a run that was started with it, is only inherited, so the task starts a session with an id of its own, `--session <sid>` with a task for a session that exists is an error). Stale-wait recovery, signal cleanup and completion (§1.1) apply to each session separately.

The runtime also recognises the calling editor, so that the command can be a bare `/jinx` even when several sessions are unfinished. Every run/resume invocation leaves a *fingerprint* on the session's card: the processes above JINX (the editor's own process, its terminal) and the environment variables that name a terminal pane or a window (`CLAUDE_PID`, `TMUX_PANE`, `WT_SESSION`, …). The marks two calls have in common are kept. Those of the shell that ran one command drop out. The first call of a session therefore prints `resume="/jinx --session <sid>"`. Once a second call has shown the same editor and the marks single the session out among the unfinished ones, the printed command is the bare one, and a bare call finds its session. The match is strict: a session is chosen only when the caller carries *all* the marks that tell it from the others, and never when another session's marks contain them. Two sessions run by one editor process (sub-agents of one window share its process and environment) cannot be told apart, so for them the printed command keeps the id, and a bare call exits `1` and lists the unfinished sessions instead of guessing. With exactly one unfinished session a bare call resumes it, as before.

**The board.** The runner tells each model who else is running and what they are doing, by itself and as briefly as it can. The model never has to look. A session that is alone gets nothing. With others around, the digest (the last message of the `llm_generate` request, not kept in the history) carries

```yaml
mail:
  you: s7f3a
  others:                  # `team:` lists the sessions that joined this one's work
    s9c21: "r4 (reviewer) fixing the README table. Changed README.md, on your files: runner.py"
  news:  # only after the first digest, only when something changed
    - "s9c21 changed runner.py"
  use: 'mail: file_write .agent/ipc/sessions/s7f3a/outbox/<name>.yaml with to (<id>|room|*), ...'
```

Each entry shows the session's current round and editor label, summarizes what its model says it attempted in the previous round, and lists recent file changes relevant to this session. The full list appears the first time, whenever a session joins or leaves, and every three rounds, keeping the team's status current. Between full updates, a one-line `news` entry appears in the next request only when a change affects a file this session is working with, so the model learns about it promptly. When nothing has changed, no update is added. A plain informational message arrives on its own, without the list. A finished session leaves one line on the board (`s9c21 finished, changed README.md, runner.py`) listing the files from its latest rounds, newest first. Its team, including the host session it joined and any helpers that joined it, also receives a short message with the paths from its last round. No other session receives that message. Because the model sees a digest only in the request that carries it, every digest that can lead to an action ends with a one-line instruction (the outbox path, mail fields and `--peek` command). The longer explanation is shown once per session.

**Looking at another session.** `/jinx --peek` shows a compact roster, `/jinx --peek --all` lists every working, silent and finished session in one line each. `--peek <sid>` prints what that session does, one line per round that changed something (files, added and removed lines, the model's summary) and what it has changed in the round that is still running. `--diff` adds the changes themselves, the unfinished ones first and then the newest rounds, cut at 160 lines (80 per file), `--full` lifts the line limits and lists every round, but the output is still cut at 400,000 characters (12,000 without `--full`). It reads the card, the round files and `round.yaml` of that session and writes nothing. It does not import the runner, so it is safe next to a session that is editing JINX's own source. An archived session can be looked at too.

**Helping another session.** `/jinx --join <sid> ["<task>"]` starts a new session in the team of `<sid>`. It has its own files, rounds and session state, what it shares is the mail room: `to: room` reaches the host and the other helpers, the host is told that you joined, and the first request carries a briefing of a few lines (the host's task in its own words, its last three rounds with their files, its recent changes, its open questions, and the `--peek` command) instead of a transcript. Without a task the helper's task is "help session `<sid>`" with the host's task.

**Runs inside runs.** A tool call of a run can start JINX again: the task asks for a program that is itself driven through `/jinx`, or the model hands a part of the work to a nested run. Nothing in the files used to say that the second run was inside the first, whether either was still open, or who would close it: both were just unfinished sessions, a run could start itself again without end, and a run that ended left the runs it had started waiting for nobody. A session now has a scope that the runtime keeps and enforces: open from its first call until it is closed, once, with a record of how and by whom, and a run started inside another one is recorded as its child. It all lives on the card and in code. The model is told about it only in the two cases named under *What it costs*.

* **Open and closed.** A session is *open* while it is heard from within its lease, *lost* once its heartbeat has lapsed, *closed* when its card says it ended, and *gone* when its directory was archived. The card keeps how it ended (`ended`: `complete`, `deadlock`, `hard_cap`, `aborted`, `cancelled`, `orphaned` or `lost`), by whom (`closed_by`: `self`, `parent:<sid>`, `user` or `sweep`) and when (`closed_at`). A closed session cannot be resumed, whatever is left of its files (a process that was killed between marking the card and removing them does not bring it back): its request, response and run state are removed, and `--session <sid>` prints `[JINX_CLOSED] …` and exits `1`. `--peek` and the board say how it ended (`s4700 orphaned (in s47fd)`).
* **Lineage.** A run started inside another one has `parent`, `root`, `depth` (1 for a child) and `via` on its card from the first moment, and its `[JINX_SESSION]` line ends with `parent=<sid> depth=<n>`. JINX finds the parent by itself only on exact evidence: exactly one session is alive and waits for a tool batch (`waiting: tool_calls` on its card. The batch is read from its request file, or from its run state when the host has deleted the request before it runs the batch) in which a `bash_exec` both starts JINX (`jinx.py`, `jinx-cli`, `jinx.cli`) and contains the words of the new task (letters and digits only, case ignored, at least 12 of them). Two candidates, a task too short to be told from other text, or a script that does not show the task give no parent: the run is still registered as an independent project session. The words are looked for in the whole script of the command, not only in the arguments of the launch, so a task that the script keeps in a variable of its own is found too. The price is that a script that holds the same words next to the launch of another task can be taken for the parent of that launch, when it is the only candidate. A caller that knows better says so: `--parent <sid>` (the session must not be closed), or `JINX_PARENT=<sid>` in the environment of the command, which counts only while that session is alive and waits for its tool batch, so a value left behind in a shell links nothing.
* **Unlimited swarm admission.** JINX does not impose a numeric ceiling on child sessions, project-wide sessions or nesting depth. Legacy `protocol.scope`, `limits` card fields and `JINX_MAX_CHILDREN` / `JINX_MAX_DEPTH` / `JINX_MAX_SESSIONS` settings cannot reintroduce a ceiling. The one retained recursion guard refuses an exact repetition of an ancestor's task, because that would otherwise spawn the same task forever. Unrelated tasks and siblings are not capped. Each launch still needs a valid live parent when `--parent` is supplied, gets its own session directory and step lock, and is closed with its parent. Launches are serialized by `sessions/.admit.lock` until each new card is durable. The lock has no timeout, so simultaneous fan-out does not skip coordination under load. A refused launch creates nothing and prints one line, `[JINX_REFUSED] <what is wrong, and what to do instead>`, with no `[JINX_SESSION]` line, and exits `3`.
* **One step at a time.** A call takes an operating-system lock, `sessions/<sid>/.step.lock`, before it writes anything to its session and holds it while it advances it, so two calls (a resume made twice, or a command of a batch that resumes the session it runs for) cannot both read one run state and write a successor each. The second prints `[JINX_BUSY] …`, changes nothing and exits `3`. The system releases the lock when its holder dies, and a lock that cannot exist is not held by anybody: the call warns and goes on.
* **Ending.** A run that is ready to exit while runs it started are still open is held back for one round (counted on its card. Never in the last round the loop has, so that an exit stays reachable), and the prompt of the next round carries one line: `[scope] Runs you started are still open: s4700 ("Create file child_out.txt con…"). Take each to its end (/jinx --session <id>) before you finish: what is open when this run ends is closed with it.` After that the run ends and closes what is open inside it, and the runs inside those, the deepest first: `orphaned` when the run completed, `cancelled` when it was cut short (an interrupt, a signal, an error). Their request, response and run state are removed and their coordination claims released. A child that was taken to its end first is not touched. One that a call is advancing at that moment is not cut off in the middle of its step, and one that was admitted a moment before its parent closed has no run above it to report to: each of them finds out at its next call, ends there as `orphaned` or `cancelled` like the rest, with the runs inside it, and prints `[JINX_CLOSED] …` (exit `1`). If nobody drives it afterwards, the sweep below closes it.
* **Abandoned runs.** A child that nobody has driven for `max(1 hour, four leases)`, while the run it was started in is not alive either (closed, lapsed or gone), is closed as `lost` by `sweep` when the next session starts. Each candidate is asked again under its own step lock, so a child that has been driven (or whose parent has been heard from) since the list was made is left alone. A session that was not started inside another one is not swept: it is archived after seven days, as before.
* **`--close`.** `/jinx --close <sid> [<sid> ...] [--force]` closes the named sessions and the runs inside them without running anything (`cancelled`, by `user`), for the case where nobody is left to end them. A session that is alive, or has a live run inside it, needs `--force`, so that a command typed by mistake does not take a run from its editor. One that has lapsed does not. With `JINX_SESSIONS=0` and no id it closes the one shared run. It prints `[JINX_CLOSED] id=<sid> ended=cancelled [with=<ids>]` and exits `0`, and `1` when it refused or when a session was being advanced and could not be closed (`busy=<ids>`). Like `--peek` and `--export`, it is answered before the runner is imported.
* **Shared files.** With `JINX_SESSIONS=0` a run started from a tool batch would replace the run that waits for that very batch, because both use the same files. A task is refused (`[JINX_REFUSED]`, exit `3`) while the run in the files waits for a tool batch that it issued less than a lease ago, `--close --force` ends that run so that the task can start (the refusal names it, and it is typed the same way through `/jinx`, `--force` given as an argument along with the task replaces it in one step, as before), an older run is replaced without asking, and a resume is never refused. A run inside a run needs sessions, which is the default.
* **What it costs.** Nothing is added to the system prompt, to the digest or to any request of a session that has no run inside it: its requests are byte for byte what they were, and the extra file work is a lock or two (the step lock of the session, and the admission lock for a launch) and a few card fields. The model reads about scopes in two cases only: the one `[scope]` line above, and the output of a launch of its own that was refused or found busy. No child-count or depth quota is imposed. In a project with several sessions the board also marks the parent and the children (`r3 parent …`, `r2 child …`) and names how a session that was closed from outside ended (`s9c21 cancelled`, `orphaned` or `lost` in place of `finished`. Every other ending still reads `finished`). A session that is alone sees none of it.

**Mail.** An editor sends a message by writing a YAML draft with `file_write` into its own outbox (the digest's `use` line names the directory):

```yaml
to: sf0d0                # a session id (or a list of them), 'room' for the team, or '*' for every other session
kind: ask                # tell | ask | reply | patch | conflict | ack | nack
summary: Which file should I leave alone?    # one line, 160 characters at most
needs: reply             # none (the default) | ack (read receipt) | reply (work response)
re: sf0d0-3              # only when this message answers that one
thread: sf0d0-1          # optional: the message that started the conversation
ttl: 3600                # optional: seconds an unread message stays valid (10 to 604800. The default is 3600)
body: |                  # optional. A whole message is at most 64 KiB
  Free text or structured data.
refs:                    # optional attachments (at most 20), each with exactly one of `patch` or `file`
  - patch: sessions/sf0d0/rounds/0003.mbox   # a path inside .agent/ipc
    touches:  # optional, like `sha256` (64 hexadecimal digits), `size` and `round`
        - README.md
```

Sender, id and time are stamped by the runner, so a draft cannot be sent as somebody else. The runner validates the draft and delivers it atomically: the message is written under a hidden name and then linked into the recipient's `inbox/new/`, so a reader never sees a half-written file, and the reader consumes it by rename, so two readers cannot both get it. The draft moves to `sent/`, or to `rejected/` with the reason, which is shown to its author once (a draft addressed to a session that has finished is rejected too, with a pointer to `--peek <sid>`: nobody would ever read it). Unread mail is shown in the **digest** (see *The board*) as soon as it arrives. `needs: ack` creates a transport receipt only after the message has been committed to the receiving editor request, for `to: room` or `to: "*"`, the sender waits for a receipt from every addressed session. `needs: reply` is a separate work obligation: a substantive response (`re:`) from one intended recipient closes it, merely reading the message does not. `--wait --ack` uses the same protocol and immediately flushes the receipt through the outbox. A session that is alone and has no mail gets nothing added to its prompt, so single-editor use costs no extra tokens. Mail is information from another agent, never an instruction from the user. The digest says so with every message.

**File access.** `file_read`, `file_write` and `bash_exec` still run through the native editor host. JINX does not implement a second shell or file editor. The canonical JINX `file_write` route rejects paths outside the project and protected `.agent` control-plane, session-IPC and recovery-vault paths. JINX independently checks in-project read contents and written bytes before counting them as evidence. This is not a sandbox: `bash_exec` and other native write/patch tools used outside the canonical JINX route retain the permissions granted by the editor and are not constrained by the `file_write` policy. JINX does not add general path locks or stale-read gates to arbitrary editor operations. Task file lists are advisory only. In a git project, snapshots around a completed editor batch are used only to attribute changes to a round. Concurrent or unrelated changes may be marked `shell_unattributed`, affecting only patch attribution.

**Round files.** When a round that changed files closes, the runner writes two files next to each other: `rounds/NNNN.mbox` and `rounds/NNNN.yaml`. The `.mbox` is the change as one mail message in the layout of `git format-patch` (`From <tree> Mon Sep 17 00:00:00 2001`, `From: JINX <sid@jinx.invalid>`, `Date`, `Subject: [PATCH] <what the model said it did>` (or `JINX session <sid>, round <n>` when that text is empty or begins with something `git am` would strip: `[`, `:` or `Re:`), the trailers `Jinx-Session` and `Jinx-Round`, a diffstat and a `git diff --binary`), so `git am` turns it into a commit. The `.yaml` is its record:

```yaml
jinx: 1
kind: round
session: s7f3a
round: 3
closed: 1793412176.174        # when the round closed (seconds since the epoch)
summary: Fix the README table
patch: 0003.mbox
sha256: 3b7e…                 # of the .mbox, with every line ending taken as LF
size: 710
base: 50c344ee…               # git tree of the files before the round
tree: 778f8bd7…               # ... and when it closed
touches:
  - README.md
head: 5480bcec…               # the commit the project was at when the round began: a checkout to apply the round on
evidence:                     # only what the model itself said about the round
  passed: 2/2
  all_pass: true
```

`evidence` carries the verdict (`passed`, `failed`, `all_pass`) and, when stated, the model's `hypothesis`, `prediction_check` and `cause`. A round that could not be attributed exactly adds a flag to both files (a `Jinx-…` trailer and a key): `shell_unattributed`, `includes_unrecorded` or `shell_unrecorded`. The diff is taken between two git trees built from the recorded state of the files before the round and their state when it closed. The rounds of one file chain, so applying them in order reproduces the file: a round can be replayed, reviewed or reverted without touching the repository's history. The checksum is taken over the file with line endings normalised, so a round file that a Windows editor re-saved still verifies, while any other change is detected. The diff has one fixed format, `git diff --binary -M -U3` with `a/` and `b/` prefixes, whatever the person's git settings (`diff.noprefix`, `diff.context`, a textconv filter, `GIT_DIFF_OPTS`), because the format decides whether `git apply` can read it. Text the model wrote is cleaned before it is written (a lone surrogate becomes U+FFFD, control characters leave the subject), so one stray character never costs a round, and a round that changed files but could not be recorded leaves a `NNNN.yaml` with `failed:` and no `.mbox`, which the export names as left out. Building a round file never changes `HEAD`, the real index, a branch or the stash. It only adds unreferenced objects to git's object store, which `git gc` removes.

**Export.** `/jinx --export [<sid> ...] [--out DIR]` collects the round files of the named sessions (every session that is not archived when none is named) in the order the rounds closed into

* `.agent/export/jinx-<sid>.mbox`: the series, one message per round, with a blank line before every `From `, as an mbox requires. `git am --3way` applies it and makes one commit per round (the printed command adds `--keep-cr` when the repository holds CRLF files as they are, see below),
* `.agent/export/jinx-<sid>.yaml`: its record: the sessions, the checksum of the series, whether it applies, the command to apply it, and the record of every round (summary, files, flags, evidence).

A session whose run ends on its own terms (`[JINX_COMPLETE]` or the inactivity window expires, reported as `[JINX_INCOMPLETE]`) is exported without being asked, and the runner prints one line for the editor to pass on to the person:

```
[JINX_EXPORT] rounds=4 mbox=.agent/export/jinx-s7f3a.mbox yaml=.agent/export/jinx-s7f3a.yaml apply="git am --3way /home/me/project/.agent/export/jinx-s7f3a.mbox" head=5480bcecc9
```

`head` is the commit the first round began at: apply the series on a checkout of it (another clone, a `git worktree`), or on any commit where the files are unchanged. It is not meant for the working tree the session ran in: that tree already holds the work, uncommitted, and `git am` does not overwrite uncommitted changes (`--export` prints a `note:` then, commit the tree as it is, or apply the series elsewhere). `mbox=` and `yaml=` are relative to the project, but the `apply` command names the `.mbox` by its absolute path, because the checkout it is for does not have `.agent/export/` (`.agent/` is not in git): it runs as printed from any directory on this machine, and on another machine you copy the `.mbox` first and give `git am` the path of the copy. Nothing in the project is touched by the export: whether the series applies to the current `HEAD` is checked on a private copy of the index, the way `git am --3way` would apply it, and the line carries `check=` when the answer is not a plain yes: `already` (`HEAD` holds these changes), `together` (the rounds build on files that other sessions changed first, so they apply only together with theirs. The line adds `all="/jinx --export"`), `no` (the first round that does not apply is named in the `.yaml`, so is a round that `HEAD` holds already, because `git am` stops at a patch that changes nothing and `git am --skip` goes on) or `unknown` (the check could not run). A diff is made from the bytes of the files, so it carries CR line endings where a file has them. The check reads it both ways, and the command has `--keep-cr` only when `HEAD` needs it (CRLF files committed as they are): in an LF repository whose checkouts are converted (`core.autocrlf=true`) plain `git am` is the right command. A round that cannot be passed on is left out, named in the `.yaml` and counted in `skipped=N`: its `.mbox` no longer matches the checksum in its `.yaml`, it could not be recorded, or an older JINX wrote it as a `.patch`. So `check=yes skipped=1` is a series that applies but is not complete. The files are named after the session (`jinx-s7f3a`), after up to three sessions joined by `-`, or `jinx-all` when more are collected. The command exits `1` when a round was left out or the series does not apply (`check=no` or `unknown`), and `0` otherwise.

**Shell commands.** `bash_exec` runs in the native host shell and is not sandboxed by JINX. The canonical `file_write` tool follows a separate route: JINX rejects out-of-project and protected control-plane targets, checkpoints the intended content, and credits the write only after the host receipt and an exact disk read-back agree. Native patch/write tools invoked outside that route are not covered by this policy. Git snapshots around a completed editor batch only attribute changes to a round. They do not restrict shell access. Concurrent activity can mark the round `shell_unattributed`, but does not cause an otherwise permitted host operation to be retried.

**Known limits.**
* Native file operations have no JINX file lock. Two concurrent operations that rewrite the same file can race. The host editor and filesystem determine the result. Passive attribution may mark ambiguous changes as `shell_unattributed`, but it neither blocks edits nor detects or repairs lost text.
* All runs use the same file-based YAML transport and session lifecycle.
* Sub-agents of one editor process cannot be told apart by the runtime (they share the process and its environment), so each of them keeps using its own `--session <id>`. A model that ignores the printed `resume=` command and calls bare from such a process is refused when two of those sessions are unfinished, with only one of them it would get that one.
* A session that was abandoned (its editor gave up) stays "unfinished" until it is archived, and keeps the editor that started it from being recognised bare. Its id still works. `--close <sid> --force` ends it at once. A run that was started inside another one is closed with its parent, or as `lost` when nobody has driven it for long (*Runs inside runs*).
* A run inside a run is linked to its parent only when it is told (`--parent`, `JINX_PARENT`) or when the parent's pending batch shows both a JINX launch and the words of the task. A launch that a script assembles while it runs, from a variable or a file, shows neither, so it is an ordinary unlinked session: there is no numeric project-session ceiling, but it is not closed with the run that caused it, and the depth and loop checks do not see it. `--close` still ends it directly. The words of the task are looked for in the whole script, not only in the arguments of the launch (so a task that the script keeps in a variable of its own is found), and the price is that a script that holds the same words next to the launch of another task can be taken for the parent of that launch when it is the only candidate. A script that starts JINX for its own purposes should pass `JINX_PARENT`. It is used before any guess.
* Closing a scope is bookkeeping, not isolation: it removes the files of the run and releases its coordination claims, but it does not kill a process that the run started (a shell command that is still going), and the files that run wrote stay in the working tree. The step lock keeps two calls from advancing one session at the same moment. It does not say which editor should drive it, so two editors that take turns on one session still answer each other's requests, as before.
* `--peek` shows text diffs. A binary file is reported as changed. The round in progress is compared with the state recorded when JINX first observed each file, so changes made by another process afterwards appear in the comparison too.
* JINX does not block external edits. Changes made outside an observed editor batch may be reported as `includes_unrecorded` instead of being hidden.
* Round files need the project root to be the top of a git working tree. In a subdirectory of a repository, or outside git, session coordination and mail still work, but no round files are written and there is nothing to export.
* Round files record the working tree, not intentions: concurrent edits that cannot be attributed confidently may be marked `shell_unattributed`, other external changes may be recorded as `includes_unrecorded`.
* A shell command that changes files *and* commits them in the same command (`sed -i … && git commit -am …`) leaves no uncommitted difference for JINX to compare, so its change is in the history but not in the round files. A commit made by a command of its own, after the edits, loses nothing.
* A round file is evidence, not a guarantee: the series of a session applies to the `head` it names, and to a later `HEAD` only while the files it changes are unchanged, or while `git am --3way` can merge them (it merges on the blobs a patch names, which only the repository the session ran in is sure to have), `--export` says which it found (`check=`).

---

## 1.4 Operational Commands and Runtime Surfaces

The editor-facing `/jinx` skill is a launch adapter. The commands below are the runtime interface behind it. They are handled before a normal cognitive-loop step when applicable, so administrative inspection does not accidentally start a new task.

| Command | Purpose and operational notes |
| :--- | :--- |
| `/jinx --peek` / `/jinx --peek --all` | Show the compact session board, or every active, silent and finished session. |
| `/jinx --peek <sid> [--diff] [--full]` | Inspect one session’s rounds and changes. `--diff` includes patch content, `--full` lifts ordinary line limits but output remains bounded. Read-only. |
| `/jinx --peek --stalled [--min-age SEC] [--resume-cmds] [--yaml]` | List sessions whose editor has not resumed a pending host request. `--min-age` defaults to 30 seconds, `--resume-cmds` includes exact resume commands. `--yaml` emits structured output and cannot be combined with `--resume-cmds`. Check driver status before resuming. |
| `/jinx --min N "<task>"` | Deprecated compatibility option, accepted but ignored. Task completion is evidence-driven and is never delayed to satisfy a configured cycle count. |
| `/jinx --join <sid> ["<task>"]` | Start a helper session in another session’s collaboration room. The task is optional. |
| `/jinx --parent <sid> [--split-worker]` | Make the named session the parent of a new run. With `--split-worker`, atomically claim the next ready task from its validated split queue. |
| `/jinx --export [<sid> ...] [--out DIR]` | Collect completed session rounds into a `.mbox` plus a YAML manifest under `.agent/export/` by default. It does not modify the working tree, `git am --3way` can apply the exported series. |
| `/jinx --close <sid> [...] [--force]` | Close sessions and their nested runs without starting a task. A live session requires `--force`. This is an explicit cancellation, not a successful completion. |
| `/jinx --wait` (`--await-reply` alias, optional filters: `--for MSGID`, `--from SID`, `--kind`) | Wait for matching session mail without a hand-written polling loop. `--kind` accepts `tell`, `ask`, `reply`, `patch`, `conflict`, `ack`, or `nack`, omitting it matches any kind. `--timeout 0` waits indefinitely, `--poll` / `--interval` controls polling. |
| `jinx knowledge <subcommand>` | Query or update the shared project knowledge store, see §4b. |

### Copilot CLI host-adapter bridge

The project extension `.github/extensions/jinx-host-adapter/extension.mjs` exposes `jinx_host_adapter_read_request`, `jinx_host_adapter_submit_response`, and `jinx_host_adapter_drive_tools`. Use the project root and exact session ID from `[JINX_SESSION]`; pass the absolute shared IPC directory when the session uses one. The bridge reads only an active `llm_generate` request, writes only the model's `content`, and delegates `tool_calls` to the existing validated host driver. It uses the current Copilot CLI session rather than starting a nested model session. It does not attest team orchestration, model policy, or other trusted capabilities, so JINX remains in single-session fallback unless another verified adapter provides those claims. Extension activation or reload requires separate user approval.

Copilot CLI extensions are experimental. Enable them with `--experimental` when launching Copilot CLI or `/experimental on` in an active session (see [the official extension tutorial](https://github.com/github/docs/blob/main/content/copilot/tutorials/create-an-extension.md)). This bridge has not been validated in a live Copilot CLI session in this repository, so compatibility beyond the documented SDK contract remains unverified.

For `--wait`, `--ack` consumes the matched message and clears the corresponding await entry, `--no-ack` leaves it unread. `--remind` enables bounded reminders to live recipients. `--close-finished` may terminalize an await when its target session has ended, but a terminal no-reply is explicitly **not** approval. `--wait` is unavailable with `JINX_SESSIONS=0`.

The explicit legacy shared-knowledge commands are separate from a normal run and persist to `.agent/knowledge/store.yaml` by default:

```bash
jinx knowledge path
jinx knowledge stats
jinx knowledge search "session recovery" --project agent --component ipc --yaml
jinx knowledge get <record-id>
jinx knowledge render "YAML IPC recovery" --limit 8 --budget 1800
jinx knowledge apply --file .agent/knowledge/updates.yaml --yaml
```

`search` accepts repeatable `--type`, `--status` and `--tag` filters as well as `--project`, `--component` and `--limit`. `render` previews the bounded knowledge block that would be injected for a task. It does not change the store. `apply` reads a YAML list of operations from `--file` (or standard input when `--file -`), validates each operation, and reports rejected operations without silently discarding the existing store. The supported operation families are `upsert`, `confirm`, `link`, `supersede`, `revise`, `retract`, `resolve` and `archive`, `add` and `record` alias `upsert`, `relate` aliases `link`, `revision` aliases `revise`, and `resolve_conflict` aliases `resolve`.

---

## 2. Cognitive Loop Execution Protocol

The JINX runtime advances a persisted state machine. Each `/jinx` run/resume invocation performs one transition. The host handles the requested model, tool or team action and invokes the printed resume command to continue. Task state lives in the active session manifest `JINX.yaml`. IPC continuity (`rnd`, `tool_depth`, `history`, `waiting_for`) lives in `jinx_run_state.yaml`.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#0d1117", "primaryColor": "#21262d", "primaryTextColor": "#e6edf3", "primaryBorderColor": "#8b949e", "lineColor": "#8b949e", "textColor": "#e6edf3", "edgeLabelBackground": "#161b22", "mainBkg": "#21262d", "nodeBorder": "#8b949e", "nodeTextColor": "#e6edf3"}}}%%
flowchart TD
    classDef start fill:#161b22,stroke:#8b949e,stroke-width:2px,color:#e6edf3;
    classDef process fill:#21262d,stroke:#30363d,stroke-width:2px,color:#e6edf3;
    classDef decision fill:#161b22,stroke:#8b949e,stroke-width:2px,color:#c9d1d9;
    classDef success fill:#1f3b23,stroke:#56d364,stroke-width:2px,color:#85e89d;
    classDef danger fill:#442326,stroke:#f85149,color:#ff7b72;

    A["Start / resume one JINX invocation"]:::start --> B["JINX writes one pending request<br/>and persists waiting_for"]:::process
    B --> C{"Host dispatches request type"}:::decision

    C -->|"llm_generate"| D["Host calls configured model<br/>request includes host_capability_request"]:::process
    D --> E["Host writes model content only"]:::process
    E --> F["Resume JINX: waiting_for = llm_generate"]:::process
    F --> G{"Valid tool_use blocks?"}:::decision
    G -->|"Yes"| H["Write tool_calls request<br/>waiting_for = tool_calls"]:::process
    H --> B
    G -->|"No"| I["Parse newest recognized JINX YAML state candidate<br/>(optional. No candidate is also valid)"]:::process
    I --> J{"Candidate block exists?"}:::decision
    J -->|"No"| M["No state update to merge"]:::process
    J -->|"Yes"| J2{"Whole candidate accepted by merge_state?"}:::decision
    J2 -->|"Yes"| K["Apply validated state / allowed protocol fields<br/>persist accepted state"]:::process
    J2 -->|"Rejected"| L["Reject candidate. Keep prior accepted values<br/>return validation diagnostics"]:::danger
    K --> N["Close work pass and update progress ledger"]:::process
    L --> N
    M --> N
    N --> O{"State update accepted?"}:::decision
    O -->|"Yes"| P["Evaluate state-based exit / eligible deadlock recovery"]:::process
    O -->|"No"| Q["Skip state-based exit / deadlock verdict"]:::danger
    P --> R{"Verified exit and child-session gates pass?"}:::decision
    R -->|"Yes"| S["Complete session"]:::success
    R -->|"No"| T["No-progress and inactivity checks"]:::process
    Q --> T
    T --> U{"Inactivity window expired?"}:::decision
    U -->|"Yes"| V["Mark incomplete, cleanup, exit 2"]:::danger
    U -->|"No"| W{"Preflight ready, root session, pending split handoff, native capacity ≥ 1?"}:::decision
    W -->|"Yes"| X["Write type: team request"]:::process
    W -->|"No"| Y["Write llm_generate request<br/>use state.phases if native team is unavailable"]:::process
    X --> B
    Y --> B

    C -->|"tool_calls"| AA["Host deduplicates / replays cached results<br/>and executes only approved tool calls"]:::process
    AA --> AB["Host writes results. Resume waiting_for = tool_calls"]:::process
    AB --> AC["Record tool results, evidence, recovery receipts<br/>and idempotency caches<br/>and preserve trusted capability attestation"]:::process
    AC --> AD["Write next llm_generate or eligible type: team request<br/>(this branch does not close a work pass)"]:::process
    AD --> B

    C -->|"team"| AE["Host uses exact native spawn / resume API<br/>for requested worker sessions"]:::process
    AE --> AF["Each child drives its own JINX IPC loop<br/>and publishes submitted work and artifacts"]:::process
    AF --> AG["Host returns dispatch status, durable queue<br/>remains authoritative for worker outcomes"]:::process
    AG --> AH["Host acknowledges actual dispatch status,<br/>resume waiting_for = team"]:::process
    AH --> AI["Consume durable queue status and capability result,<br/>write next llm_generate (no work-pass close here)"]:::process
    AJ["Root model reviews diffs and acceptance evidence,<br/>may return generation-bound protocol.split_review"]:::process
    AK["JINX validates and persists the review,<br/>only accepted tasks unlock dependants"]:::success
    AI --> AJ
    AJ --> AK
    AK --> B
```



### Mandatory Task Preflight (Research → Design → Execution)

Every fresh task is initialized with a code-owned `preflight_required: true` manifest flag. Before JINX can start canonical file writes or dispatch the root swarm DAG, it must persist a validated `state.preflight` report. This is an extension of the existing state machine, phase DAG and split scheduler, not a second planner, queue or autonomous service.

Every new task uses preflight schema v3, reports created by the earlier preflight releases remain readable under their stored v1/v2 schema and are not silently reinterpreted. Every task, including `light`, progresses through `intake → discovery → design → ready`, required external research inserts `research` between discovery and design. Light tasks keep the analysis proportionate but never skip repository discovery, host capability negotiation or design. The typed report captures the objective, scope, constraints, acceptance criteria, repository findings with provenance, the exact capabilities advertised by the active host, research questions/status/limitations, dated HTTP(S) sources and structured evidence IDs, alternatives with benefits/trade-offs/risks, selected approach, architecture, resources, milestone DAG, risks and estimates. Every v3 task requires proportionate optimistic/likely/conservative estimates in both person-hours and elapsed wall-clock hours, with confidence and an evidence-based basis. `standard` work also requires at least two compared alternatives and architecture. `deep` work requires at least two alternatives, at least three weighted decision criteria rated across every alternative, and milestone-level estimates where practical.

These are validated checkpoints, not stage labels alone: `intake` requires the objective and acceptance criteria, `discovery` requires actual repository findings and observed host capabilities, `research` requires decision-critical questions and an explicit research status, `design` requires a selected approach and dependency-aware work plan, plus architecture and comparison for `standard/deep`. The design must be persisted before `ready`. The existing execution DAG must also be persisted at this checkpoint: exactly one of `state.phases` (single-session) or `protocol.split` (swarm), with each milestone assigned to exactly one owner, every phase/task mapped to known `milestone_ids`, and every milestone acceptance criterion copied verbatim into its owner. Dependent milestones must be separate ordered nodes, and cross-node milestone dependencies must appear as execution-DAG dependency paths. The runtime rejects missing, ambiguous or acceptance-weakened mappings. The ready transition confirms that saved design and cannot silently change its architecture, alternatives, estimate or work plan.

The V3 `output_mode` is the explicit contract for the expected end state: `answer` when the complete outcome belongs in the response and no persistent project change is requested, `artifact` when a durable project/workspace deliverable is requested, `mixed` when both are required. Agents decide this from the complete intent and relevant context, never from action verbs, keyword lists or regex matching. For `artifact` and `mixed`, required deliverables are declared during preflight and each must have a verified read-back receipt before `exit_ready`, `answer` tasks do not create artificial deliverables. The runner treats this structured preflight field as authoritative rather than running a second lexical classifier.

* **Intake:** preserve the requested outcome and define observable acceptance. Distinguish the final ambition from the first useful milestone. Do not reduce a large request to a toy demo merely because it is difficult.
* **Discovery:** inspect applicable `AGENTS.md`, `CLAUDE.md`, `GEMINI.md` and contributor instructions, repository structure, entry points, dependency/lock files, relevant callers and contracts, tests, CI, assets, current diffs and existing JINX features. Record observed facts separately from inferences and unknowns. Reuse canonical features and editor-native facilities instead of introducing duplicate planners, agents or wrappers.
* **Research:** when external/current facts can affect the design, inspect primary documentation, release notes, standards, original papers, project repositories and credible market/platform alternatives. Record source URL, publisher, publication and update dates when available, access date and the finding. Compare publication dates with the underlying release/event date. Search discovers candidates only: every source used to support a finding or design decision must be opened through a successful `web_fetch`. Runtime matches its URL and returned structured metadata. Use only browser/search/MCP or network-capable shell facilities that the editor actually exposes and permits. If research is unavailable, record `research_status: unavailable` and the concrete limitation. Never invent browsing, citations, current versions or market findings. Set `not_needed` only with a documented rationale. Once intake records research as required, discovery cannot downgrade that decision. Discovery may escalate a `false` decision to `true` when repository evidence reveals a current external dependency, and the choice is frozen when design begins.
* **Design:** compare credible alternatives, justify the selected architecture, map interfaces, data/control flow, dependencies, assets, tooling, security, failure/rollback strategy, tests and observability as relevant. Break broad goals into vertical, independently verifiable milestones with dependencies, ownership, parallelizable branches and integration/review points. Continue from the best authorized milestone instead of rejecting an ambitious goal.
* **Execution:** once the report is `ready`, use the existing `state.phases` DAG or `protocol.split` DAG (never both), existing task profiles and swarm review. If new evidence invalidates the decision, reopen the report to `design` with a concrete `reopen_reason`. Update pending work and continue.

The runner enforces stage progression and refuses `exit_ready` until the report is valid and ready. The canonical `file_write` action is omitted from the host tool schema and rejected if returned through stale IPC before readiness, root team handoff is also withheld. The cognitive self-model shows the reduced action set and current preflight stage. This is deliberately not described as a security sandbox: `bash_exec` remains an editor-controlled shell with the permissions the host grants, so read-only shell use before readiness is a protocol requirement, not a guarantee enforced by JINX. Existing sessions/manifests without the new code-owned flag retain legacy behavior.

**IPC result integrity (protocol v8).** A tool result is accepted only when it has explicit boolean `executed: true`, matches one outstanding `tool_use_id` in the current request, and is the only result for that ID. Unknown, stale, duplicate, omitted and legacy results without the execution flag are rejected or converted to synthetic refusals. They never count as execution evidence. For in-project `file_read`, JINX independently reads the current file and compares the exact requested line range. For in-project `file_write`, JINX checks the host receipt and independently reads the resulting file back, comparing its path, byte length and exact bytes to the checkpointed payload. The editor does not calculate or return content hashes. Writes outside the project are not credited as verified artifacts.

**Host boundary remains explicit.** This hardening prevents stale/fabricated IPC result IDs and prevents a host-supplied file receipt from proving a file that is not actually present with the requested bytes. It does not intercept native editor shell, write, patch, Python, or other tools invoked outside JINX. `bash_exec` exit status remains an assertion returned by the host, not a cryptographically authenticated execution receipt. To prevent those external actions, each editor must be launched with its own enforceable permission policy or inside an OS-level sandbox. A shared prompt or `AGENTS.md` instruction cannot provide that boundary. An editor without verified host enforcement must not be described as running in a secure/locked-down mode.

JINX exposes only tools and capabilities that the active editor actually provides. Optional network, project-search, approval, download and integration actions are never assumed or simulated. When the host does not provide a required capability, JINX records the concrete limitation and continues only with work that remains possible.

Person-hours and elapsed wall-clock time are separate quantities. Neither promises uninterrupted background execution. For new v3 tasks, if either likely estimate reaches 8 hours (one conventional working day), `ready` requires a native `user_approval` request with `approval_type: execution_estimate`. The host must show both estimates and return the human decision and approved amounts. Runtime matches these against the exact request and tool-call ID. A decline or missing pause/resume capability blocks implementation. The scope may be redesigned, but the estimate must not be understated to bypass approval. Exact asset/integration downloads and installs require a separate `approval_type: resource`. A model-written question is not a native approval.

### Runtime Stages

1. **Start or resume.** A new task initializes task-local state in the active session manifest and creates the first request. A resumed invocation loads `jinx_run_state.yaml` and follows its `waiting_for` value. It does not reconstruct the run from the transcript.

2. **Host handoff.** The runner writes a request for `llm_generate`, `tool_calls`, or (when split work is ready) a team handoff. The host performs the model call, editor-native tools, or team work and writes the response. Tool results may return to the model within the same round.

3. **State extraction and validation.** When an LLM response has no valid `tool_use` calls, the runner scans its text for the newest state-like YAML block. `merge_state` normalizes supported shorthand, validates the whole `StateBlock`, staged task-preflight progression and phase/split constraints, and applies the update atomically. Invalid blocks are rejected, score history is merged by round, and durable `lessons` are handled separately. `state.phases` is an optional task-specific plan, not a universal sequence of mandatory phases or a required "Breaker Test".


4. **Round Verdict, Recovery & Exit**
   After each round, JINX updates its ledgers. `_round_verdict()` checks exit and deadlock only when the response supplied a state update that passed validation. When no state block is present or a block is rejected, state-based exit/deadlock checks are skipped. The no-progress recovery check and terminal-cap check still run:
   * **Exit Condition** (`check_exit`): the latest score must be linked to the current runtime assessment and contain a non-empty requirements map, an exact `pass_count`, and `all_pass: true` with every requirement true. New tasks also require an evidence-backed `state.quality_review` with `verdict: no_material_gap`, linked to the current passing score and the previous passing baseline. Artifact/mixed outputs require a write-free final review pass with a fresh read or executable check of the exact final artifact. A pass after a failure or file mutation requires a later, write-free shell check. The runner also requires `state.preflight.stage=ready`, terminal declared phases, no unresolved `open` blockers, and no outstanding child workers.
   * **Deadlock recovery**: after the protected runtime eligibility floor, the controller can trigger recovery when one failed requirement has accumulated at least **3 semantically distinct strategy clusters** and the resulting signature is new. This floor is internal runtime policy and is not exposed to the model as a target. The runner clears the accepted `deadlock` flag and schedules recovery guidance, deadlock is not a terminal outcome and does not by itself end the session.
   * **Rolling execution window.** `HARD_CAP=40` is an internal checkpoint, not a target shown to the model. `FINAL_HARD_CAP=120` (`JINX_FINAL_HARD_CAP`) is the initial inactivity window, not an absolute lifetime round limit. The runner extends it when the durable ledger shows recent material progress: content-changed artifact writes, verified deliverables, preflight stage advancement or validated research/repository evidence. New tool calls, status text, repeated reads and review-iteration increments alone do not extend it. If the full inactivity window expires without material progress, the run ends incomplete with status `2`. This is never reported as success.
   * **Tool Depth Cap**: the runner counts tool-use batches in a round (`tool_depth`), not individual tool calls. At `TOOL_DEPTH_CAP` (default 20), it processes the returned results and issues one final `llm_generate` with `tools: []`, asking for a state update without further tools.

   **No minimum cycle floor.** Legacy `protocol.loop.min`, `RUN_DEFAULT_MIN_ROUNDS`, `RUN_SIZING_ROUNDS` and the CLI `--min` option are retained only for compatibility and have no effect on completion. Existing run-state values are migrated to `min_rounds: 0`. Exit depends on verified acceptance, the required quality review, and fresh confirmation after failures or file changes, not on reaching a configured count. Legacy `protocol.scope` values may remain in older manifests, but are ignored, child-session count, project-session count and nesting depth are not sized by the model.

   **Quality-driven continuation.** Acceptance passing is a checkpoint, not an automatic stop. A fresh task must run an independent quality sweep across relevant dimensions (light: at least 1, standard: at least 2, deep: at least 3). If it finds a material in-scope weakness, the agent implements and verifies the improvement, records `quality_review.verdict: improved`, and reviews the changed result again. It stops only after a fresh review records `no_material_gap` for the current passing score and links the previous passing baseline. Cosmetic polish and speculative feature creep are not material progress.
   * **No minimum cycle count.** The runner does not enforce a configured minimum number of work passes. Prompts do not expose internal execution counters, and the model cannot extend a run by changing them. Status narration, unchanged calls or counter-filling are not productive work.
   * **Material progress window.** Content-changed file writes, observed shell working-tree mutations, validated preflight advancement, newly recorded research/repository evidence and verified deliverables can extend the rolling inactivity window. Merely changing phase labels, deleting `open`/`debt` items, rewriting scores or increasing review iterations cannot. A new read/search/tool call by itself cannot. No material progress for the full inactive window ends the run as incomplete/recoverable, never as success.
   * **Deadlock and repeats.** Strategy clustering and repeated-call detection remain recovery aids. They must lead to a different evidence-based action. They are not a reason to manufacture rounds or repeat a narration.
   * **Confirmation pass.** A pass after a failure or any file mutation has to be re-verified in a later write-free pass with a relevant shell check before it can end the run (`CONFIRM_ROUNDS` = 1 for failures). It applies to exit only, never to the deadlock eligibility policy: a run that keeps failing must not be able to push recovery out of reach.
   * **Repeats.** An identical tool call result triggers a `REPEATED CALL` notice and eventually blocks that unchanged call until one of its dependencies changes. Repeating the same `approach` without resolving a requirement produces a `REPEATED ATTEMPT` note. These are recovery signals, not work targets: choose a materially different evidence-based action, or record the concrete blocker. Verified completion and runtime exit gates take priority over further attempts.
   * **Working style.** Agents act instead of narrating private self-talk. They do not expose chain-of-thought, describe the loop, speculate about counters, or emit status-only filler. User-facing updates are limited to verified milestones, material decisions and genuine blockers. Recovery messages request a different evidence-based action. They do not expose cycle numbers or target counts.

### Evidence-Grounded Cognitive Context

Every round now receives a bounded cognitive snapshot compiled by `cognition.py` from the canonical persisted task state and the canonical host-tool contract. It does not create a second source of truth or a second queue:

* **Goal stack:** shows the primary task, active phase or first dependency-ready phase, its acceptance criteria, phase progress and unresolved phase dependencies. The `state.phases` DAG remains optional, when a swarm split is active, `protocol.split` remains the only work queue.
* **World snapshot:** surfaces task-local `facts`, `open` blockers and `debt`, while explicitly treating carried facts as claims that must be rechecked before they support a critical decision. Provenance-bearing project knowledge continues to come from `knowledge.py`.
* **Runtime self-model:** derives the exposed action names from `tools.py` and states the boundary clearly: the editor host executes tools and enforces permissions. A declared capability is not proof of successful execution or universal access.
* **Prediction calibration:** summarizes `prediction_check` values from at most the latest eight score entries and consecutive repeated failure labels. These are model-authored observations, not an independent benchmark of general ability.

The companion `COGNITIVE_PROTOCOL` asks the model to separate observed evidence, inference and unknowns. State falsifiable hypotheses and predictions before consequential actions. Compare predictions with actual tool output, consider alternative explanations, and verify acceptance criteria independently. When `JINX_NATIVE_MEMORY=0`, durable project beliefs can use the provenance-aware knowledge graph and reusable behavioural lessons can use scoped learning. The default native-memory mode skips both automatic stores.

This is an orchestration and prompting improvement, not a claim that JINX has consciousness, subjective experience, a causal simulator, or the ability to train its underlying model weights. The cognitive snapshot is derived, bounded and advisory, validated state, the knowledge store, host permissions and runner exit checks remain authoritative.

### Cognitive Loop Control Flow

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#0d1117", "primaryColor": "#21262d", "primaryTextColor": "#e6edf3", "primaryBorderColor": "#8b949e", "lineColor": "#8b949e", "textColor": "#e6edf3", "edgeLabelBackground": "#161b22", "mainBkg": "#21262d", "nodeBorder": "#8b949e", "nodeTextColor": "#e6edf3"}}}%%
flowchart TD
    classDef start fill:#161b22,stroke:#8b949e,stroke-width:2px,color:#e6edf3;
    classDef process fill:#21262d,stroke:#30363d,stroke-width:2px,color:#e6edf3;
    classDef decision fill:#161b22,stroke:#8b949e,stroke-width:2px,color:#c9d1d9;
    classDef success fill:#1f3b23,stroke:#56d364,stroke-width:2px,color:#85e89d;
    classDef danger fill:#442326,stroke:#f85149,color:#ff7b72;

    A["LLM text response"]:::start --> B["Collect recognized Markdown YAML fences<br/>unlabeled / yaml / yml, backticks or tildes"]:::process
    B --> C["Try candidates newest-first,<br/>skip malformed YAML and other language fences"]:::process
    C --> D{"Mapping has a state wrapper<br/>or a strong JINX marker?<br/>quality_review, phases, lessons, scores,<br/>facts, debt, exit_ready, deadlock"}:::decision
    D -->|"No"| E{"More candidates?"}:::decision
    E -->|"Yes"| C
    E -->|"No"| F["No state update is returned"]:::danger
    D -->|"Yes"| G["Return original mapping,<br/>preserve any state / protocol wrapper"]:::process
    G --> H["merge_state(): unwrap state and normalize<br/>supported score / review shorthand"]:::process
    H --> I["Validate whole StateBlock, preflight evidence,<br/>quality-review progression, phase/split constraints,<br/>and artifact / deliverable gates"]:::process
    I --> J{"Whole update validates?"}:::decision
    J -->|"Yes"| K["Apply allowlisted state and protocol fields,<br/>merge score history, deduplicate facts / debt / open"]:::process
    K --> L["Persist accepted manifest state,<br/>write lessons to separate ledger when enabled"]:::process
    J -->|"No"| M["Reject the whole candidate,<br/>retain prior accepted state and protocol values"]:::danger
    L --> N["Close work pass and update progress / recovery ledger"]:::process
    M --> N
    F --> O["Close work pass without a state update"]:::process
    N --> P{"State update accepted?"}:::decision
    O --> P
    P -->|"Yes"| Q["_round_verdict(): consider exit_ready<br/>and eligible deadlock recovery"]:::process
    P -->|"No"| R["Skip state-based exit / deadlock verdict"]:::danger
    Q --> S{"exit_ready plus preflight, quality,<br/>artifact and child-session gates pass?"}:::decision
    S -->|"Yes"| T["Complete session"]:::success
    S -->|"No"| U["Continue, schedule recovery if eligible"]:::process
    R --> V["No-progress and inactivity checks still run"]:::process
    U --> V
    V --> W{"Inactivity window expires without<br/>material progress?"}:::decision
    W -->|"Yes"| X["Mark incomplete and clean up IPC"]:::danger
    W -->|"No"| Y["Prepare next request / work pass"]:::process
    Z["Verbose score fields are retained only in the latest five entries,<br/>approach history is retained"]:::process
    K -.-> Z
```



`task` and `open` are deliberately **excluded** from the strong-marker set: they are common English words, and treating them as evidence would make the parser hijack unrelated YAML examples embedded in the model's reasoning.

### Cognitive Process Sequence Flow

```mermaid
%%{init: {"theme": "base", "themeVariables": {"background": "#0d1117", "primaryColor": "#21262d", "primaryTextColor": "#e6edf3", "primaryBorderColor": "#8b949e", "lineColor": "#8b949e", "textColor": "#e6edf3", "edgeLabelBackground": "#161b22", "mainBkg": "#21262d", "nodeBorder": "#8b949e", "nodeTextColor": "#e6edf3"}}}%%
sequenceDiagram
    participant Host as Editor / CLI host
    participant CLI as cli.py
    participant Runner as runner.py
    participant IPC as Session IPC files
    participant Manifest as Session JINX.yaml
    participant Native as Editor-native child API
    participant Child as Child JINX session

    Host->>CLI: Start /jinx with task
    CLI->>Runner: run(task, min_override)
    Runner->>Manifest: Load / initialize session manifest
    Runner->>IPC: Write first request and run state
    Runner-->>Host: [JINX_SESSION] and [JINX_WAITING]

    loop Each pending request and one-step resume
        Host->>IPC: Read jinx_request.yaml
        alt Request type = llm_generate
            Note right of Host: Request includes host_capability_request
            Host->>Host: Call configured model, inspect native child-agent tools
            Host->>IPC: Write model response: content only
            Host->>CLI: Run printed resume command
            CLI->>Runner: run(None, ...)
            Runner->>IPC: Consume response for waiting_for = llm_generate
            Runner->>Runner: Update capability, inspect tool_use and optional state YAML
            alt Valid tool_use exists
                Runner->>IPC: Write type: tool_calls, waiting_for = tool_calls
            else No valid tool_use
                Runner->>Runner: Validate optional state update, merge only if accepted
                Runner->>Manifest: Persist accepted state (if any)
                Runner->>Runner: Close work pass, state-based verdict only if accepted
                Runner->>Runner: Always run no-progress / inactivity checks
                alt Verified exit and child sessions released
                    Runner-->>Host: [JINX_COMPLETE], cleanup, exit 0
                else Continue
                    alt Preflight ready, root session, pending split handoff and native capacity >= 1
                        Runner->>IPC: Write type: team, waiting_for = team
                    else Native team unavailable or no handoff ready
                        Runner->>IPC: Write llm_generate, single-session phases fallback as required
                    end
                end
            end
        else Request type = tool_calls
            Host->>Host: Deduplicate/replay cached results, execute approved tools
            Host->>IPC: Write tool results and execution metadata
            Host->>CLI: Run printed resume command
            CLI->>Runner: run(None, ...)
            Runner->>IPC: Consume response for waiting_for = tool_calls
            Runner->>Runner: Store results, evidence, recovery receipts and caches
            Runner->>IPC: Write next llm_generate or eligible type: team
            Note right of Runner: tool_calls response does not close the work pass
        else Request type = team
            Host->>IPC: Read worker_command, workers, resume_sessions and host_team
            loop Each requested worker
                alt Fresh worker session
                    Host->>Native: Spawn using exact verified spawn_tool
                    Native->>Child: Start worker_command in native child context
                else Existing worker session
                    Host->>Native: Resume matching native child handle
                    Native->>Child: Continue existing child context
                end
                Child->>IPC: Drive its own llm_generate / tool_calls session loop
                Child->>IPC: Publish submitted result and artifacts
            end
            Host->>IPC: Write acknowledgement / optional summary, with deny-only host_team on failure
            Note right of Host: On dispatch failure return available: false with a concrete reason
            Host->>CLI: Run printed parent resume command
            CLI->>Runner: run(None, ...)
            Runner->>IPC: Consume response for waiting_for = team
            Runner->>Runner: Refresh capability and read durable split queue status
            Runner->>IPC: Write next llm_generate or eligible type: team
            Note right of Runner: team response does not close the work pass
            Note over Host,Runner: The next parent llm_generate lets the root model review submitted evidence and return protocol.split_review, and JINX applies the generation-bound review to the durable queue.
        end
    end

    Note over Host,Native: Shells, terminals, tmux panes, helpers and extra top-level editor processes are not native subagents.
    Note over Runner,Manifest: Rejected state YAML is not merged, and an absent state block still closes the LLM work pass and runs inactivity checks.
```



---

## 3. State Manifest Specification (`JINX.yaml`)

All cognitive progress, failure logs, tasks, and loop settings are serialized to `JINX.yaml`, located in the isolated `.agent` workspace folder. This structure keeps state metadata out of the project repository root.

```yaml
id: JINX
protocol:
  loop: {}  # legacy namespace, min is ignored by the current runtime

state:
  task: "PyJWT RS256 token signing implementation"
  facts:
    - "Workspace root verified"
    - "Configuration schema loaded"
  scores:
    - round: 1
      approach: "PyJWT RS256 token signing implementation"
      prior_failure: null
      requirements:
        compile: true
        unit_tests: false
      pass_count: 1
      all_pass: false
      approach_graph:            # optional: enables semantic deadlock clustering
        nodes:
          - id: jwt_signer.py
            type: file
          - id: pytest
            type: tool
        edges:
          - source: pytest
            target: jwt_signer.py
            relation: tests
  debt: []
  open: []
  lessons: []                 # legacy only, automatic persistence requires JINX_NATIVE_MEMORY=0
  exit_ready: false
  deadlock: false
```

`lessons` is the only field here that is **not** stored in `JINX.yaml`. It is
routed to the legacy lesson subsystem described in §4a.1 only when
`JINX_NATIVE_MEMORY=0`. In the default native-memory mode it is ignored and
should remain empty. With legacy storage enabled, the default scoped backend
writes under `.agent/lessons/`. The older `.agent/lessons.yaml` remains a
compatibility source and is not silently migrated, renamed or deleted. Set
`JINX_SCOPED_LESSONS=0` to select the legacy single-ledger backend.

### Path Resolution

`JINX.yaml` is located by a three-tier lookup (`_resolve_jinx_path`):

1. `JINX_PATH` environment variable, if set.
2. `.agent/JINX.yaml` next to the installed package (development layout).
3. An upward walk from the current working directory looking for `<dir>/.agent/JINX.yaml`, falling back to `<cwd>/.agent/JINX.yaml`.

### Score Entry Formats

`ScoreEntry` accepts two shapes. The **full** format carries `requirements`, `pass_count`, and `all_pass`. The **simplified** format carries only a verdict and a free-text detail:

```yaml
scores:
  - round: 2
    verdict: fail        # pass | passed | ok | true | 1  → all_pass: true
    detail: "RS256 key loading still fails on rotated keys"   # → approach
```

Both are auto-normalized to the full schema (`requirements: {task_complete: <bool>}`, `pass_count`, `all_pass`, `approach`) before Pydantic validation, so a terse model reply can never be rejected. `round` defaults to `0` and `approach` to `"unspecified"`, `task`, `facts`, `debt`, and `open` are replaced wholesale by whatever the model sends, while `None`-valued keys are ignored so partial updates preserve the rest of the manifest.

`scores` is the exception: it is **merged by round number** rather than replaced (`merge_scores`). An entry whose `round` already exists replaces that stored entry, and rounds absent from the reply are preserved on disk. The model therefore only has to send the current round, while a full re-send remains valid and simply overwrites in place. Merged order is ascending by `round`, and entries without an integer `round` are keyed positionally so they survive the round trip. This removes the previous failure mode where a reply that omitted a round silently deleted it, and it is what lets the prompt stop demanding a full history echo every round.

Two working lists are kept bounded on write. Near-duplicate entries in `facts`, `debt`, and `open` collapse into one, comparison ignores case, punctuation, and whitespace, so `"Doesn't work."` and `"doesnt work"` are the same fact, and `facts` is capped at `JINX_FACTS_CAP` (default **60**) with the oldest entries dropped first, because that list is re-sent every round and is otherwise the dominant per-round cost. Facts stay *replaced* rather than accumulated, so the model can still retract a belief it has since disproved.

When a state block fails validation the previous state is kept and the reason is appended to the next round's prompt instead of being logged and discarded. A rejected block now tells the model that its block was rejected, what the validation error was, and the usual causes (an unquoted `:` or `#` inside a scalar, a tab used for indentation, a key nested one level too deep), silent rejection previously looked identical to a model that had simply done nothing.

---

## 4. Codebase Component Inventory

The JINX runtime is comprised of the following Python components located in `.agent/` (with core package files under `.agent/src/jinx/`):

* **`jinx.py`** (Entrypoint Bootstrapper, located in `.agent/`):
  Serves as the execution entrypoint. It prepends `.agent/src` to `sys.path` so `import jinx` resolves without a global install, then delegates to the command line parser. Runtime dependencies are installed with the package. The generated editor skill invokes the exact interpreter used by `jinx install`, so startup does not run `pip` or modify the environment. A call made through the editor's command starts with `--via /jinx` (the name JINX tells the editor to call it by, kept in `JINX_CMD`) and carries its words in one piece, on stdin (`--stdin`) or after `--args`: either options of JINX (`--session s7f3a`, `--peek`, or nothing at all, which goes on) or the message that starts a run, so that no shell quoting touches the message, such a call always exits `0`, and a code that is not `0` is printed as `[JINX_EXIT] <code>` instead (a command that fails is shown to the model as a failure, not as what JINX printed). `--peek`, `--export` and `--close` are answered here, before the runner is imported: `--peek` only reads, `--export` reads the round files and writes nothing but its own output (`.agent/export/`, or the folder of `--out`), and `--close` writes only the cards and the files of the sessions it closes.
* **`install.py`** (Project Installer and Doctor):
  Implements `jinx install` and `jinx doctor`. It deploys the verified source/release runtime as an exact project-local copy, removes unlisted modules and stale staging files, and refreshes JINX-managed instruction blocks and generated editor skills while preserving project text outside marked blocks. Installation is serialized by the project-level `.agent/.install.lock`, `jinx doctor` shares that lock when the project `.agent/` directory already exists.
* **`cli.py`** (Argument Parser):
  Parses positional task text and runtime options, including `--min`, `--session`, `--join`, `--parent`, `--split-worker`, `--peek`, `--export`, `--close` and `--wait`. `cli.py` owns the command-line option definitions, `team.py`, `export.py`, `scope.py` and `wait.py` own the corresponding command handlers. Administrative runtime commands are routed before a cognitive-loop transition. The separate `jinx knowledge` command is dispatched by the installed `jinx` management CLI and resolves the nearest installed project `.agent/` directory. It never stores project knowledge inside the global uv tool environment. There is one supported transport: file-based block-style YAML IPC, with per-session paths when sessions are enabled. A refused launch (`[JINX_REFUSED]`) or busy session (`[JINX_BUSY]`) exits `3`, resuming a closed session (`[JINX_CLOSED]`) exits `1`. Each run/resume invocation advances one session under its step lock, administrative commands in §1.4 are dispatched before this step. Logging uses `stderr`, leaving the IPC channel clean. A bare invocation is a resume and is legal only when a run-state file exists and the runtime can resolve the caller's session.
* **`runner.py`** (Orchestrator):
  Implements the single file-based YAML IPC state machine. Key responsibilities:
  * `run_file_ipc`: the default single-step state machine: resume detection, stale-wait recovery, response dispatch, and round advancement.
  * `run`: enters the single file-based YAML IPC state machine.
  * `parse_state_block`: extracts the last valid block-style YAML state block from markdown fences. The language tag may be `yaml`, `yml`, or omitted, other format labels and flow-style mappings/sequences are rejected.
  * `check_exit` / `_round_verdict` / `_deadlock_signature` / `_are_approaches_similar`: convergence and semantic-clustering logic.
  * `_declared_base` / `_round_floors` / `_close_round` / `_round_verdict` / `_finish_round` / `_record_tool_results`: the evidence-based recovery/confirmation gates, durable-progress window, deadlock checks and repeated-call memory, owned by the same runner so protocol rules cannot drift apart.
  * `Yaml`: isolated `SafeDumper` with a block-scalar-aware string presenter plus atomic temp-file writes, `HARD_CAP` first checkpoint (40), rolling inactivity window (`FINAL_HARD_CAP`, default 120), and `TOOL_DEPTH_CAP` (20) guard rails, signal handlers for IPC cleanup.
* **`state.py`** (Serialization Layer):
  Handles all file operations for the manifest `JINX.yaml`:
  * **Dynamic Path Resolution**: the three-tier `JINX_PATH` / dev-path / upward-walk lookup described in §3.
  * **Hardened Models**: Pydantic schemas `GraphNode`, `GraphEdge`, `ApproachGraph`, `ScoreEntry`, and `StateBlock` built with fault-tolerant defaults so a partially emitted block never raises or drops state.
  * **Atomic Writes**: `atomic_write_yaml` is the canonical block-YAML document writer for `JINX.yaml` and related stores. All persistence layers share the low-level cross-platform atomic replacement primitive in `fileops.replace_file`. The runner retains its specialized model-facing YAML dumper but uses the same replacement primitive.
  * **Format Normalization**: `_normalize_score_entry` / `_normalize_state_update` convert the simplified `verdict`/`detail` shape and drop `None` values before validation.
* **`config.py`** (Typed Engine Configuration):
  Holds the code-owned engine defaults and validates operator environment overrides once per process. These settings are separate from the editable, per-session task profile in `config.yaml`.
* **`tools.py`** (Tool Schema Registry):
  Returns the declarative tool schemas (`file_read` with optional `start_line`/`end_line`, `bash_exec`, `file_write`, `file_read` is declared first for a consistent host contract) shipped in every `llm_generate` request. It performs no I/O.
* **`learning.py`** (Legacy Single-File Lesson Ledger and Compatibility Backend):
  Implements the legacy single-file lesson ledger and its compatibility helpers. `facts`/`debt`/`open` are per-run working memory and are deliberately bounded. Durable lessons survive task boundaries only in legacy mode (`JINX_NATIVE_MEMORY=0`). When that mode is enabled, the default `JINX_SCOPED_LESSONS=1` backend delegates writes and outcome feedback to `scoped_learning.py`, existing `.agent/lessons.yaml` entries remain a compatibility source for prompt rendering. Setting `JINX_SCOPED_LESSONS=0` selects this module's original single-ledger write path (`JINX_LESSONS_PATH`). Key responsibilities:
  * `add_lessons`: additive and deduplicating: a re-stated rule increments a `seen` counter instead of appending a copy, so a model that restates its rules every round cannot grow the file. Bounded by `JINX_LESSONS_CAP`.
  * `render_lessons`: injects a bounded `LEARNED RULES` block. Bounded by **both** a count (`JINX_LESSONS_INJECT_LIMIT`) and a character budget (`JINX_LESSONS_BUDGET_CHARS`), because characters are what actually cost tokens. Returns the keys of the lessons shown, which is what makes credit assignment possible.
  * `record_outcome`: each round credits or blames the lessons it was actually shown, by whether that round passed. A rule that keeps failing sinks and stops being injected, so the store self-prunes instead of growing. Without this the ledger would be a write-only log.
* **`mail.py`** (Office: Mail, Coordination Claims, Round Files):
  The coordination layer for several sessions, using the standard library, PyYAML, Pydantic and `filelock`. Key responsibilities:
  * `Office` / `Session`: presence cards with heartbeats, per-session inbox and outbox, atomic publish-by-link and consume-by-rename delivery, a validated `Mail` schema, and the digest shown to the model: the board (`peer_line`, a snapshot of what concerns the reader, the `news` that differ from what was last shown) and unread mail.
  * `claim` / `release`: coordination claims used for task/queue serialization and passive patch attribution. They do not gate editor file access.
  * `Round`: snapshots file state for patch attribution and on close writes `rounds/NNNN.mbox` and `rounds/NNNN.yaml` from two git trees made with a private index (`tree_from_entries`, `round_diff`, `make_round_mbox`, `write_round`, `checksum`, `split_mbox` and `read_record` read them back), so building a round file never touches `HEAD`, the real index or the stash.
* **`identity.py`** (Which Editor Is Calling):
  Fingerprints the editor above a JINX process (its ancestors and a few terminal/window environment variables, from `/proc` or `ps`), `refine`s a session's marks across calls and `identify`s the caller among the unfinished sessions under the strict rule of §1.3. It never raises: no fingerprint just means the explicit `--session <id>`.
* **`team.py`** (Looking at Other Sessions):
  `--peek` (`board`, `status`, `rounds_of` over the round files, `in_progress`), helper briefing, and a bounded `swarm_context` snapshot. It exposes each worker's task/profile, declared reads/writes, assignment generation, accepted dependency handoffs, review backlog, plan diagnostics and operational metrics while keeping transcripts and run state private.
* **`export.py`** (Rounds as One `.mbox`):
  `jinx.py --export` and the automatic export at the end of a run. `find_rounds` reads the `.mbox`/`.yaml` pairs of the chosen sessions and drops, with the reason, any whose checksum no longer matches, that could not be recorded or that an older JINX wrote, `check_series` tries the series on a private copy of the index the way `git am --3way` applies it, as written and without CR line endings (`yes`, `already`, `no`, and `together` when the rounds of other sessions are needed too), `build` writes `.agent/export/jinx-<sid>.mbox` and `.yaml`, and `line` renders the `[JINX_EXPORT]` line. It never changes the project and never raises into a run that has finished.
* **`sessions.py`** (Runner Glue for Sessions):
  The runner's only entry into `mail.py` (`team.py` only reads what it writes, `export.py` reads the round files and writes only the collected series). `open_session` finds or creates the session for an invocation (a task, `--session`, `--join`, `--parent`, or the session it recognises as the caller's) and records the run it was started in (`_lineage`. A launch that is refused raises `scope.Refused`), serializes new-card publication under the admission lock (`scope.admission`) without a numeric capacity check and takes the step lock of the session before anything is written to it (`scope.Busy` when another call holds it), `describe` (`describe_shared` with `JINX_SESSIONS=0`) prints the `[JINX_SESSION]` line, `digest_message` / `commit_digest` / `flush_outbox` handle mail, `record_file_read` notes inspected paths and `before_batch` / `after_batch` take passive snapshots for best-effort patch attribution, none of them gates editor file access, `round_closed` writes the round files, `mark_waiting`, `declare_scope` and `hold_exit` serve the scope of §1.3 (what a session waits for, clearing legacy numeric limits. The hold on the end of a run that has open runs inside it), and `end` exports a session's rounds when its run finishes and closes the session and the runs still open inside it. Non-critical I/O failures are logged, shared-state mutations run only while holding their lock and skip the write when the lock cannot be acquired.
* **`scope.py`** (Open and Closed: Runs Inside Runs):
  The lifecycle of a session as the runtime enforces it (§1.3, *Runs inside runs*), using `mail.py`, PyYAML and the shared `filelock` wrapper. `state_of` reads a card as open, lost, closed or gone, `resolve_parent` and `find_parent_by_batch` decide which run a launch is inside, and `admit` refuses only exact repetition of an ancestor task (to stop infinite self-spawning), child count, nesting depth and project-wide session count are unlimited, legacy `protocol.scope` and card limit fields are ignored, `step_lock` is the per-session call lock and `admission` serializes launch-card publication without a numeric capacity check, `close_tree` closes a session and the runs inside it, once, deepest first, and records how and by whom, `orphan_close` ends a run at its next call when a run above it has been closed, `reap` closes the children that nobody drives any more, `hold_note` is the one line the model reads when an exit is held back, `shared_refusal` applies the same rule to `JINX_SESSIONS=0`, and `close_main` answers `--close`. Non-critical I/O failures are logged, critical state transitions are refused when the lock cannot be acquired. Its locks protect session state only. They do not restrict access to project files.
* **`reasoning.py`** (Reasoning Notes from the Score History):
  Derives advisory notes from the scores the model itself wrote and renders them as one bounded block for the round prompt (`render_notes`): whether the prediction held (`classify_prediction`, `prediction_stats`), whether a failure repeats under a new name, why a run that looks finished is not allowed to exit (`exit_blockers`), renamed requirement keys, regressions, contradictions between a round's own claims, plan and citation checks against the file system, and a check that these notes still mirror the brake logic they describe. It adds no state and decides nothing: `check_exit` and `_round_verdict` remain the only code paths that authorize ending a run.
* **`state.py`** (Validated Task State): validates the bounded `TaskPreflight` report, source URLs, estimates, stage transitions and readiness contract inside the existing `StateBlock`, `merge_state` keeps the preflight report durable and holds exit until ready for new tasks.
* **`tools.py`** (Canonical Editor Tool Contract): filters `file_write` from the per-request tool schema until the runner confirms preflight readiness. The editor remains the execution and permission authority.
* **`cognition.py`** (Evidence-Grounded Cognitive Context):
  Compiles a bounded per-round view of the current goal DAG, task-local facts/open items/debt, preflight stage, gate-aware host-tool capabilities and recent prediction calibration. All cognitive limits come from `config.py`, and all model-facing wording/templates come from `prompts.py`. Session-local `config.yaml` / `prompts.yaml` remain task profiles, not engine settings or built-in prompt sources. It makes no writes and owns no task queue, `state.preflight`, `state.phases`, `protocol.split`, the knowledge store and the runner remain canonical.
* **`attention.py`** (Deterministic Semantic Attention Ranking):
  Ranks canonical task records by unresolved work: open blockers first, then blocked/active/pending phases and failed/partial rounds, with debt/facts as lower-priority context. Vedic weights are used only to break ties. It does not mutate task state, persist data or render prompts.
* **`vedic.py`** (Deterministic State Projection and Addressed Arithmetic):
  Builds a pure-Python 192×400 numeric embedding of the current canonical task state and performs reversible addressed arithmetic/sweeps. It does not train parameters, run a neural network, start workers or persist/mutate task state. Its output is advisory input to cognition, not a second source of truth.
* **`yamlutil.py`** (Protocol YAML Boundary):
  Central strict loader for new protocol documents. It rejects duplicate mapping keys and non-empty flow-style collections, while explicitly selected legacy readers can opt into compatibility parsing. Empty `{}` and `[]` remain valid YAML values. New structured writes and IPC documents are block-style YAML.
* **`locking.py`** (Cross-Process Lock Wrapper):
  Wraps `filelock` for synchronous runtime state changes. Lock contention or an OS-level acquisition error yields a failed acquisition, so callers do not enter a read/modify/write critical section without holding the lock.
* **`package_data.py`** (Packaged YAML Data Loader):
  Loads package-owned YAML with safe constructors, rejects duplicate mapping keys and recursive aliases, and enforces input-size and structure limits.
* **`prompts.py`** (Built-In Prompt Catalog and Renderers):
  Owns built-in host instructions, model-facing prompts, tool descriptions, CLI/help, installation copy and prompt rendering. Error, doctor diagnostic, log and runtime-notice text is kept in `errors.py`. The editable `prompts.yaml` is a separate task-local profile, not a replacement for the built-in host protocol.
* **`errors.py`** (Canonical Error Catalog):
  Owns runtime and validation errors, doctor diagnostics, user-facing diagnostics, log messages and runtime notices. Functional modules resolve stable keys here instead of mixing diagnostic text into prompt content.
* **`fileops.py`, `pathutil.py`, `timeutil.py`** (Shared Runtime Primitives):
  `fileops.replace_file` is the one low-level atomic replacement operation, including bounded Windows sharing-lock retries, shared by state, mail and installer writes. `pathutil.relative_posix` owns display-only project-relative path formatting (security checks stay in the modules that resolve and validate paths). `timeutil` owns UTC timestamp formatting (`format_utc_iso`, `utc_now_iso`, `utc_timestamp_iso`), callers select seconds, automatic or microsecond precision without keeping local copies of the formatter.
* **`knowledge.py`** (Shared Project Knowledge):
  Maintains the project-wide `.agent/knowledge/store.yaml` record graph. It validates typed assertions, provenance, confidence, lifecycle states and relations, performs bounded BM25-style search and graph expansion, and applies versioned mutations under a file lock with atomic persistence.
* **`memory.py` / `scoped_learning.py`** (Scoped Durable Lessons):
  Route lesson writes and outcome feedback to session-, project- and core-level YAML files, rank them for the current task, and promote repeatable rules after independent sessions. The legacy `lessons.yaml` remains a compatibility input, `JINX_SCOPED_LESSONS=0` selects the original single-ledger path.
* **`split.py`** (Validated Task DAG and Worker Queue):
  Validates the split DAG and its `reads`/`writes`/artifact declarations, performs deterministic plan diagnostics, weighted critical-path scheduling, overlap deferral, bounded concurrency, dependency-result handoff, assignment-generation fencing and submitted/review/accepted transitions. Only coordinator acceptance unlocks dependants. Host file enforcement remains cooperative.
* **`swarm_metrics.py`** (Swarm Telemetry):
  Writes bounded JSONL events for claims, submissions, reviews, retries, recovery, conflicts and optional host-reported token/cost usage. Telemetry is observational and never authoritative for queue state.
* **`barrier.py`** (Non-blocking Helper Handoff):
  When a session finishes while another live session is still working, it can create a helper session and print a `[JINX_TEAM]` line with the exact command the host must execute. This is a best-effort handoff, not a blocking barrier.
* **`wait.py`** (Mailbox Await and Reminder CLI):
  Implements `--wait` / `--await-reply`, message filtering, timeout and polling, optional acknowledgement, bounded reminders and terminal handling for recipients that have finished.
* **`task_profiles.py`** (Per-Session Task Configuration):
  Seeds empty, validated `config.yaml` and `prompts.yaml` templates into each session directory, preserves agent edits across resumes, and reloads them into every model request. Profiles are isolated per worker, cross-worker decisions travel through the mailbox rather than shared-file writes.
* **`context.py`** (Request-Time Context Compiler):
  Adds the JINX instruction router to every model request and compacts the complete message packet (recent history plus fresh swarm/mail/runtime notices) under `JINX_CONTEXT_BUDGET_CHARS`. It drops old exchanges first, marks shortened evidence, keeps the current round and pins fresh runtime packets. Source files, durable state and retry caches are not rewritten.

### Runtime Environment Variables

**Task configuration and prompts:** `.agent/src/jinx/config.yaml` and `.agent/src/jinx/prompts.yaml` are the only editable, goal-agnostic templates. Each live session receives private copies at `.agent/ipc/sessions/<id>/config.yaml` and `prompts.yaml`. JINX validates and injects their latest contents into every model request. Agents may completely rewrite task-specific YAML fields while preserving only the small `schema_version` / `format` header. The files are private to each worker, so parallel edits cannot overwrite another worker’s task context. With `JINX_SESSIONS=0`, one shared pair lives under `.agent/ipc/shared-profile/` and the whole run is serialized by the shared-run lock. Cross-worker decisions are shared through JINX mail. Engine defaults, mandatory host protocol and built-in runtime wording are part of the JINX Python package and cannot be replaced by task profiles, operator `JINX_*` environment overrides retain precedence.


| Variable | Default | Applies to | Purpose |
| :--- | :--- | :--- | :--- |
| `JINX_PATH` | *(auto)* | both | Explicit path to `JINX.yaml` |
| `JINX_NATIVE_MEMORY` | `1` | both | Use the active editor CLI session archive/native memory by default, set `0` to re-enable legacy JINX lesson and YAML knowledge injection/writes |
| `JINX_KNOWLEDGE_PATH` | `knowledge/store.yaml` | both | Store path, relative to `.agent/` unless absolute |
| `JINX_KNOWLEDGE` | `true` | both | Enables the shared store, set `0`, `false`, `no`, `off` or `disabled` to turn it off |
| `JINX_KNOWLEDGE_PROJECT` | *(unset)* | both | Default project context, when unset, it is derived from the project-root directory name |
| `JINX_KNOWLEDGE_CAP` | `5000` | both | Maximum number of records in the store |
| `JINX_KNOWLEDGE_HISTORY_CAP` | `500` | both | Maximum retained history items |
| `JINX_KNOWLEDGE_RELATIONS_CAP` | `64` | both | Maximum relations per record |
| `JINX_KNOWLEDGE_TAGS_CAP` | `24` | both | Maximum tags per record |
| `JINX_KNOWLEDGE_INJECT_LIMIT` | `8` | both | Maximum records injected into a model request |
| `JINX_KNOWLEDGE_BUDGET_CHARS` | `1800` | both | Character budget for injected knowledge |
| `JINX_KNOWLEDGE_SEARCH_LIMIT` | `10` | both | Default maximum result count for `search` |
| `JINX_KNOWLEDGE_GRAPH_DEPTH` | `2` | both | Maximum relation-graph expansion depth (0-2) |
| `JINX_KNOWLEDGE_LINE_CHARS` | `320` | both | Maximum rendered characters per knowledge-record line |
| `JINX_KNOWLEDGE_TOKEN_MATCH_LIMIT` | `8` | both | Maximum near/exact vocabulary matches retained per query token during search expansion |
| `JINX_COGNITIVE_CONTEXT_CHARS` | `3600` | both | Maximum rendered cognitive-context characters (512-12,000) |
| `JINX_COGNITIVE_MAX_ITEMS` | `5` | both | Maximum evidence items in each cognitive summary (1-20) |
| `JINX_COGNITIVE_ITEM_CHARS` | `220` | both | Maximum characters in one cognitive evidence item (40-1,000) |
| `JINX_COGNITIVE_TASK_CHARS` | `420` | both | Maximum characters in the cognitive task summary (80-2,000) |
| `JINX_COGNITIVE_SCORE_WINDOW` | `8` | both | Recent score records considered for prediction calibration (1-64) |
| `JINX_COGNITIVE_TOOL_LIMIT` | `12` | both | Maximum host tool names shown in the cognitive self-model (1-64) |
| `JINX_BACKGROUND_WAIT_TIMEOUT` | `30` | file-based YAML IPC | Seconds before an unanswered run is considered stale |
| `JINX_AWAIT_TIMEOUT_S` | `0` | file-based YAML IPC | Default `--wait` timeout in seconds, `0` waits indefinitely unless overridden on the command line |
| `JINX_AWAIT_POLL_S` | `2` | file-based YAML IPC | Default interval in seconds between `--wait` mailbox checks, `--poll` / `--interval` overrides it |
| `JINX_HISTORY_WINDOW` | `10` | both | Messages shipped in each `llm_generate` request |
| `JINX_CONTEXT_BUDGET_CHARS` | `28000` | both | Character budget for each request message bundle, including fresh runtime packets. The newest round/state anchor is protected |
| `JINX_SWARM_CONTEXT_CHARS` | `10000` | file-based YAML IPC | Character budget for the shared room snapshot. The current agent assignment and mission are pinned |
| `JINX_HISTORY_PERSIST_WINDOW` | `16` | both | Messages retained in `jinx_run_state.yaml` |
| `JINX_FINAL_HARD_CAP` | `120` | both | Initial inactive execution window. It rolls forward only while the durable ledger records material task progress |
| `JINX_HISTORY_TOOL_INPUT_CHARS` | `1500` | both | Character bound for retained tool inputs in recent history |
| `JINX_TEXT_ITEM_CHARS` | `400` | both | Max characters per `facts`, `debt`, or `open` item |
| `JINX_HISTORY_RESULT_CHARS` | `800` | both | Head/tail budget for older tool-output strings |
| `JINX_FACTS_CAP` | `60` | both | Max `facts` entries kept, oldest dropped first |
| `JINX_KEEP_IPC_ON_SIGNAL` | `false` | both | Set to `1` to keep IPC files on Ctrl+C for inspection |
| `JINX_TOOL_RESULT_CACHE_CAP` | `64` | both | Max memoized tool results kept, oldest evicted |
| `JINX_SESSIONS` | `1` | file-based YAML IPC | `0`, `false`, `no` or `off` turns sessions off: one shared set of files in `.agent/` (§1.3) |
| `JINX_SESSION` | *(unset)* | file-based YAML IPC | Session to resume when `--session` is not given |
| `JINX_PARENT` | *(unset)* | file-based YAML IPC | Session that the new run is inside (the same as `--parent`), counts only while that session is alive and waits for its tool batch, so a value left in a shell links nothing (§1.3) |
| `JINX_EDITOR` | *(unset)* | file-based YAML IPC | Free-text label of the editor, stored on the presence card when the session is created. The other sessions see it on the board (`r4 (label) …`) |
| `JINX_LEASE_S` | `900` | file-based YAML IPC | Seconds (a decimal such as `45.5` is accepted) that a session remains live after its last heartbeat (minimum `30`). Read when a session is created |
| `JINX_IPC_DIR` | `.agent/ipc` | file-based YAML IPC | Directory of the office: sessions and coordination claims |
| `JINX_PROJECT_ROOT` | *parent of `.agent/`* | file-based YAML IPC | Project root that paths in coordination and round files are relative to. The repository that `--export` checks the series against |
| `JINX_MAIL_PURE_YAML` | `false` | file-based YAML IPC | Set to a truthy value (`1`, `true`, `yes`, `on` or `enabled`) to force PyYAML's pure-Python parser, otherwise libyaml is used when available |
| `JINX_LESSONS_PATH` | `lessons.yaml` | legacy memory | Path to the legacy lesson ledger, relative to `.agent/` unless absolute |
| `JINX_LESSONS_ARCHIVE_PATH` | *(derived)* | legacy memory | Archive path, defaults to a sibling `.archive.yaml` file beside `JINX_LESSONS_PATH` |
| `JINX_LESSONS_CAP` | `40` | legacy memory | Maximum number of lessons retained in the legacy ledger |
| `JINX_LESSONS_INJECT_LIMIT` | `12` | legacy memory | Maximum legacy lessons injected into one model request |
| `JINX_LESSONS_BUDGET_CHARS` | `1200` | legacy memory | Character budget for the legacy learned-rules block |
| `JINX_LESSONS_REBUILD_INTERVAL_S` | `30` | legacy memory | Minimum interval between compatibility-ledger rebuild/compaction passes |
| `JINX_SCOPED_LESSONS` | `true` | legacy memory | Use the session/project/core scoped lesson backend when `JINX_NATIVE_MEMORY=0`, `0` selects the legacy single-ledger writer |
| `JINX_SCOPED_LESSONS_DIR` | `lessons` | legacy memory | Scoped lesson directory under `.agent/` |
| `JINX_SCOPED_SESSION_CAP` | `60` | legacy memory | Maximum lessons retained at session scope |
| `JINX_SCOPED_PROJECT_CAP` | `80` | legacy memory | Maximum lessons retained at project scope |
| `JINX_SCOPED_CORE_CAP` | `80` | legacy memory | Maximum lessons retained at core scope |
| `JINX_SCOPED_INDEX_SHARDS` | `256` | legacy memory | Number of bounded index shards used by scoped lessons |
| `JINX_SCOPED_INDEX_ENTRY_CAP` | `128` | legacy memory | Maximum entries retained in each scoped index shard |
| `JINX_SCOPED_PROJECT_AFTER` | `3` | legacy memory | Number of distinct sessions that must contribute a lesson before promotion to project scope |
| `JINX_SCOPED_CORE_AFTER` | `10` | legacy memory | Number of distinct sessions that must contribute a lesson before promotion to core scope |
| `JINX_SCOPED_INJECT_LIMIT` | *(derived)* | legacy memory | Scoped lesson injection limit, defaults to `JINX_LESSONS_INJECT_LIMIT` |
| `JINX_SCOPED_BUDGET_CHARS` | *(derived)* | legacy memory | Scoped lesson character budget, defaults to `JINX_LESSONS_BUDGET_CHARS` |
| `JINX_SIGNAL_TTL_S` | `604800` | legacy memory | Lifetime in seconds for temporary memory signals before expiry |
| `JINX_CORE_PROMOTION_SOURCES` | `2` | legacy memory | Distinct sources/confirmations required to promote a legacy candidate lesson to core scope |
| `JINX_LESSON_ARCHIVE_S` | `2592000` | legacy memory | Age in seconds before an underperforming candidate/core lesson can be archived |
| `JINX_MAIL_BLOB_MAX_BYTES` | `1000000` | file-based YAML IPC | Maximum blob size read from the repository for a mail attachment/reference |
| `JINX_MAIL_SWEEP_CURRENT_AGE_S` | `86400` | file-based YAML IPC | Age in seconds after which old consumed/bad inbox files can be removed |
| `JINX_MAIL_SWEEP_ARCHIVE_AGE_S` | `604800` | file-based YAML IPC | Age in seconds after which finished or long-silent sessions can be moved to the archive |
| `JINX_MAIL_DIGEST_LIMIT` | `5` | file-based YAML IPC | Maximum unread mail entries included in a session digest |
| `JINX_MAIL_DIGEST_INLINE_CHARS` | `300` | file-based YAML IPC | Maximum inline preview length for each mail entry in the digest |
| `JINX_MAIL_SEEN_CAP` | `300` | file-based YAML IPC | Maximum remembered mail/touch entries kept for deduplication |
| `JINX_MAIL_NUDGE_TTL_SEC` | `300` | file-based YAML IPC | Minimum interval in seconds before another bounded mail reminder may be sent |
| `JINX_MAIL_NUDGE_MAX` | `1` | file-based YAML IPC | Maximum reminders sent to a recipient before the message is seen |
| `JINX_LOCK_TIMEOUT_S` | `5` | both | Default time in seconds to wait when acquiring a runtime file lock |
| `JINX_AWAIT_NUDGE_EVERY_S` | *(derived)* | file-based YAML IPC | Reminder interval for `--wait`, defaults to `JINX_MAIL_NUDGE_TTL_SEC` |
| `JINX_EXPORT_UNCOMMITTED_PATH_CAP` | `400` | file-based YAML IPC | Maximum uncommitted paths checked/included while validating a session export |
| `JINX_TEAM_STALLED_MIN_AGE_S` | `30` | file-based YAML IPC | Minimum age in seconds before a pending host request appears in `--peek --stalled` |
| `JINX_TEAM_METADATA_MAX_BYTES` | `1000000` | file-based YAML IPC | Maximum size read for an individual session/team metadata document |
| `JINX_TEAM_SWARM_TASK_LIMIT` | `16` | file-based YAML IPC | Maximum task summaries included in the compact shared swarm context, not the split-plan task limit |
| `JINX_TEAM_SWARM_QUEUE_LIMIT` | `8` | file-based YAML IPC | Maximum queued task entries included in the compact shared swarm context |
| `JINX_INSTALL_COMMAND_TIMEOUT_S` | `120` | installer | Timeout in seconds for subprocess checks run by install/doctor |
| `JINX_INSTALL_LOCK_TIMEOUT_S` | `180` | installer | Maximum time in seconds to wait for the project-wide install lock |
| `JINX_TEAM_SWARM_MEMBER_LIMIT` | `16` | file-based YAML IPC | Maximum sessions per swarm wave, including the coordinator, minimum 3 (one coordinator plus two workers), hard cap 128 |

Legacy-memory settings in this table are inactive while the default `JINX_NATIVE_MEMORY=1` mode is used. They apply when `JINX_NATIVE_MEMORY=0`. In that compatibility mode, scoped lessons are enabled by default. `JINX_SCOPED_INJECT_LIMIT` and `JINX_SCOPED_BUDGET_CHARS` inherit their corresponding legacy lesson limits unless explicitly overridden. `JINX_AWAIT_NUDGE_EVERY_S` inherits the mail nudge interval unless explicitly overridden.

---

## 4a. Self-Improvement: Two Distinct Capabilities

**Compatibility note:** the file-backed lessons described below are a legacy mechanism. With the default `JINX_NATIVE_MEMORY=1`, JINX does not automatically read or update them. See §4c for the default memory design.

JINX can improve itself, but "self-improvement" covers two very different things with very different risk profiles. Conflating them is the main design mistake available here, so they are kept separate.

<a id="4a1-durable-lessons--bounded-scoped-behavioural-memory"></a>
### 4a.1 Durable Lessons: bounded, scoped behavioural memory

The working evidence in `prior_failure`, `approach_graph` and `facts`/`debt`/`open` is **per-run** and deliberately bounded to keep per-round cost predictable, `facts` is capped at 60 entries and `prior_failure` keeps the last 5 rounds. Those fields are reset for a new task. They are not the project's persistent memory. When legacy memory is enabled (`JINX_NATIVE_MEMORY=0`), scoped lessons and the shared knowledge store are separate durable layers described below and in §4b.

In legacy mode (`JINX_NATIVE_MEMORY=0`), the `lessons` field in the state block stores durable lessons. Leave it empty in native-memory mode and use the editor session archive instead. Legacy lessons are:

* **Additive.** Unlike `facts`/`debt`/`open`, which are *replaced* by whatever the model sends each round, lessons are merged. Send only new ones.
* **Durable and scoped.** When legacy memory is enabled (`JINX_NATIVE_MEMORY=0`), its default scoped backend (`JINX_SCOPED_LESSONS=1`) writes new entries to `.agent/lessons/sessions/<sid>.yaml`, cross-session promotions are stored in `.agent/lessons/project.yaml` and `.agent/lessons/core.yaml`, with bounded shard files under `.agent/lessons/index/`. The session, project and core layers have independent caps. The legacy `.agent/lessons.yaml` remains a compatibility source in prompt rendering. It is not silently renamed or deleted. Set `JINX_SCOPED_LESSONS=0` to use the legacy single-ledger implementation.
* **Promoted by independent use.** A session lesson is indexed by the sessions that produced it. By default it is promoted to the project layer after being observed in 3 distinct sessions and to the core layer after 10 distinct sessions. Set `JINX_SCOPED_PROJECT_AFTER` (default `3`) and `JINX_SCOPED_CORE_AFTER` (default `10`) to change these distinct-session thresholds, promotion is not based merely on repeating a phrase in one session.
* **Relevant and credit-assigned.** The injector ranks entries against the current task, prefers the more specific session/project/core scope, and enforces both an item limit and a character budget. Lessons actually injected are credited or blamed according to the round outcome. Rules with negative evidence stop being injected rather than being presented as reliable guidance.

Because they survive into later tasks, a lesson must be a general, reusable imperative rather than a note about the current task:

```yaml
lessons:
  - text: "state blocks are validated as one unit, so never leave approach_graph half-filled"
    kind: antipattern        # rule | skill | antipattern (inferred if omitted)
    evidence: "round 2 was rejected wholesale for one incomplete edge"
```

`kind` is optional and inferred from the wording when absent. `evidence` is optional.

For a full reset, first back up the data, then remove the `.agent/lessons/` scoped store (including `sessions/`, `project.yaml`, `core.yaml` and `index/`) and the legacy `.agent/lessons.yaml` / `.agent/lessons.archive.yaml` files. Removing only the legacy file does not clear scoped lessons.

## 4b. Shared Project Knowledge Store

**Compatibility note:** the YAML store remains available through the explicit `jinx knowledge` command, but it is not used as automatic long-term memory while `JINX_NATIVE_MEMORY=1`, see §4c.

The legacy knowledge store is an optional, independent memory layer. It is not a replacement for the current task's `JINX.yaml` state and it is not the behavioural playbook maintained by the lessons subsystem. Its default path is `.agent/knowledge/store.yaml`. It is shared by all sessions in the project and remains outside per-session IPC directories.

A record describes a typed assertion or project artifact. The compact form is `subject` + `relation` + `object`, `body` carries detail that does not fit a concise triple. `context` can scope a record to a `project`, `component` or other named context. `provenance` records the source and supporting evidence. `state` records trust and lifecycle information: `status`, `confidence`, `confirmations`, validators and whether the record has become stale. Canonical record types include `technical_fact`, `decision`, `hypothesis`, `pattern`, `research`, `project_map`, `incident`, `preference`, `agent_experience` and `note`.

```yaml
knowledge:
  - op: upsert
    type: technical_fact
    subject: "JINX IPC"
    relation: "serializes"
    object: "new protocol documents as block-style YAML"
    context:
      project: "agent"
      component: "ipc"
    tags:
      - serialization
      - yaml
    provenance:
      source: "runtime implementation"
      evidence: "The strict loader rejects duplicate mapping keys and non-empty flow collections."
    state:
      status: active
      confidence: 0.9
```

Records are not anonymous snippets. Their lifecycle status is one of `active`, `disputed`, `superseded`, `retracted` or `archived`, status and confidence affect retrieval, and an update does not silently erase the record's history. `upsert` adds or merges a record, `confirm` raises confidence and records a validator, `link` adds a graph edge, `revise` creates a successor while retaining the prior version, `supersede` marks the old record as superseded, `retract` records that a claim should no longer be trusted, `resolve` resolves a known conflict, and `archive` removes a record from normal active retrieval without deleting its audit history. Supported graph predicates include `confirms`, `contradicts`, `derived_from`, `depends_on`, `used_in`, `supersedes`, `refines` and `related_to`. When a record is revised, retracted or superseded, dependent records may be marked stale so they are rechecked rather than treated as current facts.

Search uses field-weighted BM25-style lexical ranking and can expand the result set through relevant graph relations. Query filters can narrow by project, component, type, status and tag. The prompt injector is deliberately bounded: by default at most **8 records** and **1,800 characters** are rendered for a round. This is a retrieval aid, not a substitute for checking the source code, tests or primary evidence. A `disputed` or stale record must not be presented as an established fact.

All changes are validated and written under a cross-process file lock using an atomic replacement. Invalid operations are reported individually. A corrupt or unreadable existing store is not silently treated as an empty database and overwritten. The store is YAML-only for normal reads and writes. The environment variable `JINX_KNOWLEDGE=0` disables the layer, `JINX_KNOWLEDGE_PATH` changes its location. The remaining `JINX_KNOWLEDGE_*` controls and their defaults are listed in the environment table above.

Use the knowledge store for durable, sourced project information and decisions that should be discoverable across tasks. Use scoped lessons for reusable agent behaviour, and keep transient hypotheses, open questions and round evidence in the current `JINX.yaml` state. Keeping these responsibilities separate prevents a project fact from being mistaken for a behavioural rule and prevents temporary task state from becoming permanent institutional knowledge.

---

## 4c. Native Editor CLI Memory (default mode)

By default, JINX no longer maintains a second long-term memory in project files. `JINX_NATIVE_MEMORY=1` (the default) disables automatic reads and updates of `.agent/lessons/`, `.agent/lessons.yaml`, and `.agent/knowledge/store.yaml`. Existing data is left untouched. Nothing is deleted or migrated. The current `JINX.yaml` is still persisted as bounded working state and active-task crash recovery. That is IPC state, not an archive of everything the agent learns.

Instead of adding another store, JINX relies on the **active editor's native session archive**. Most supported CLIs automatically save conversations, tool calls, and results. When an old fact is needed, the editor should use its built-in session search/list, reopen the relevant conversation, and read only the required turns. This keeps detailed history available without copying it into `knowledge.yaml`, `lessons.yaml`, `MEMORY.md`, or another project file.

Native capabilities differ by CLI:

| Editor | Retrieve older context | Long-term memory |
| :--- | :--- | :--- |
| Claude Code | `/resume`, `claude --continue` or `claude --resume` | Auto Memory. Keep `MEMORY.md` as a short index and put detail in topic files loaded on demand. Only the first 200 lines or 25 KB of the index are loaded automatically. |
| Codex CLI | `codex resume` (latest chat) or `codex resume <SESSION_ID>` | `/memories` controls whether Codex may use existing memories or generate new ones when the feature is available. Do not change this setting on the user's behalf. |
| OpenCode | `session.list` (`<leader>l`) and `session.find` (`<leader>f`, default `<leader>` is `Ctrl+X`) | No universal separate memory layer is assumed, saved sessions are the detailed archive. |
| Gemini CLI | `/resume` opens the searchable session browser, `gemini --resume` resumes the latest session, or use an index/UUID, and `gemini --list-sessions` lists sessions. Manual checkpoints: `/resume save <tag>`, `/resume list`, `/resume resume <tag>` (`/chat` is an alias). | `/memory show`, `/memory list`, `/memory refresh` and `/memory add <text>` manage hierarchical `GEMINI.md` context. Experimental Auto Memory is off by default (`experimental.autoMemory=true` enables it), candidates are reviewed in `/memory inbox` and are not applied automatically. |
| Grok Build | `/resume` opens the session picker, `grok --resume [<session-id-or-title>]` resumes a session, `grok -c` continues the latest, and `grok sessions list` / `grok sessions search "<terms>"` list or search history. | `/memory` browses saved memories, `/remember` saves a note, `/flush` captures current-session knowledge and `/dream` consolidates it. `/flush` and `/dream` require memory to be enabled (`GROK_MEMORY=1` or `[memory] enabled=true`). |
| Kimi Code CLI | `kimi --continue`, `kimi --session` (session picker) or `kimi --session <id>`, in the TUI, `/sessions` (`/resume` alias) | Use the saved session history. Do not export it into another file unless needed. |

**Keeping history for as long as possible.** The editors control session retention. Current Gemini CLI documentation sets a 30-day default (`general.sessionRetention.maxAge: "30d"`) and allows automatic cleanup to be disabled with `general.sessionRetention.enabled: false`, other editors have their own policies. Verify the installed editor version and settings before relying on a retention period, and do not change global settings without explicit user approval. JINX itself imposes no session-count cap in native-memory mode. No model has an infinite context window: older content remains in the editor archive and must be retrieved on demand.

Use native long-term memory only for reusable preferences, stable project discoveries, and repeated corrections. Do not save every step, plan, intermediate hypothesis, command output, or full transcript. Verify old technical facts against the current source before relying on them. Never store secrets.

`JINX_NATIVE_MEMORY=0` restores the previous JINX lesson injection/writes and shared YAML knowledge store. This is retained only for compatibility, new installations should keep the default `1`.
---

## 5. Host Integration & Subprocess Implementation Guide

To integrate JINX, the host editor or corporate orchestrator must spawn the JINX execution command as a child process and drive the request/response loop.

### Spawning Specification
* **Command**: the entrypoint `.agent/jinx.py`, which an editor has as its command `/jinx`: `/jinx "[TASK_DESCRIPTION]"` to start, `/jinx --session <id>` to resume (the id is on the `[JINX_SESSION]` line. A bare `/jinx` works while JINX can tell which run is yours, §1.3).
* **Process Configuration**: run with text-mode pipes. The host owns no in-memory state: everything needed to continue the loop is on disk.
* **Loop Mechanics**: every invocation that opens or resumes a run prints a `[JINX_SESSION] id=… request=… response=… resume="…"` line (§1.3). After each invocation, read the file `request=` names (`jinx_request.yaml` only with `JINX_SESSIONS=0`), dispatch on `type`, execute, write the file `response=` names, and re-invoke with no task argument. The loop ends when the request file no longer appears. A run/resume invocation that prints no such line did not start a run: report what it printed (its stderr, or a `[JINX_REFUSED]`, `[JINX_BUSY]` or `[JINX_CLOSED]` line). A resume that stops with a non-zero exit code is reported the same way, because the session may have been closed under it.

### Host Integration Python Example

The following script implements the host-side File-IPC execution protocol:

```python
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str((Path(".agent") / "src").resolve()))

import yaml
from jinx.fileops import durable_atomic_write_bytes
from jinx.yamlutil import load_yaml_document

AGENT = Path(".agent")
# Every invocation that opens or resumes a run prints this line first: where the run keeps its files (`id=-` with JINX_SESSIONS=0).
SESSION = re.compile(r"^\[JINX_SESSION\] id=(\S+) request=(\S+) response=(\S+)", re.MULTILINE)


class Run:
    """The files of one run, as the [JINX_SESSION] line of its first call names them."""

    def __init__(self, result: subprocess.CompletedProcess) -> None:
        found = SESSION.search(result.stdout)
        if not found:  # no line, no run: the reason is on stderr
            raise RuntimeError(result.stderr.strip() or "JINX printed no [JINX_SESSION] line")
        sid, request, response = found.groups()
        self.sid = None if sid == "-" else sid  # `-`: one shared set of files
        self.request, self.response = Path(request), Path(response)
        self.run_state = self.request.with_name("jinx_run_state.yaml")


def current_round(run: Run) -> int:
    """The round JINX is asking about, read from the run state it just wrote.

    The manifest merges `scores` by round number, so the host only ever sends the
    round it is currently answering. Earlier rounds are already on disk.
    """
    state = load_yaml_document(run.run_state.read_text(encoding="utf-8")) or {}
    return int(state.get("rnd", 1))


def spawn(task: str | None = None, session: str | None = None) -> subprocess.CompletedProcess:
    """One JINX transition. Returns immediately after a request is written."""
    argv = [sys.executable, str(AGENT / "jinx.py")]
    if session:  # resume this run. A bare call works only while JINX can tell whose it is
        argv += ["--session", session]
    if task:
        argv.append(task)
    return subprocess.run(argv, text=True, capture_output=True, check=False)


def call_llm(request: Dict[str, Any], run: Run) -> Dict[str, Any]:
    """Route `system` / `messages` / `tools` to your inference gateway.

    Replace the body with a real gateway call. This stub reads one file on the
    first round, then reports a state block, so the loop below actually reaches
    [JINX_COMPLETE] instead of requesting tools forever.
    """
    already_ran_a_tool = any(
        isinstance(m, dict) and isinstance(m.get("content"), list)
        and any(isinstance(b, dict) and b.get("type") == "tool_result"
                for b in m["content"])
        for m in request.get("messages", [])
    )
    if not already_ran_a_tool:
        return {"content": [
            {"type": "text", "text": "Inspecting the workspace."},
            {"type": "tool_use", "id": "call_01", "name": "file_read",
             "input": {"path": ".agent/src/jinx/state.py"}},
        ]}
    return {"content": [{"type": "text", "text": (
        "Read the manifest module.\n\n"
        "```yaml\nid: JINX\nstate:\n"
        "  task: Update the auth schema\n"
        "  facts:\n    - Inspected src/jinx/state.py\n"
        # Only this round's entry. merge_scores() keeps every earlier round, so
        # the manifest accumulates distinct rounds and check_exit can complete.
        f"  scores:\n    - round: {current_round(run)}\n"
        "      approach: Read the manifest module\n"
        "      requirements:\n        task_complete: true\n"
        "      pass_count: 1\n      all_pass: true\n"
        "  debt: []\n  open: []\n  exit_ready: true\n  deadlock: false\n```"
    )}]}


def execute_tool(call: Dict[str, Any]) -> Dict[str, Any]:
    """Execute one current JINX call and attach receipts from this host process."""
    call_id = call["id"]
    name, params = call["name"], call.get("params") or {}
    try:
        if name == "bash_exec":
            script = params["script"]
            completed = subprocess.run(
                script, shell=True, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
            )
            return {
                "tool_use_id": call_id,
                "content": completed.stdout,
                "executed": True,
                "success": completed.returncode == 0,
                "structured_content": {"execution": {
                    "executed": True,
                    "exit_code": completed.returncode,
                }},
            }
        if name == "file_read":
            target = Path(params["path"])
            text = target.read_bytes().decode("utf-8")  # preserve exact CRLF/LF bytes as text
            lines = text.splitlines(keepends=True)
            start = max(1, int(params.get("start_line") or 1))
            end = params.get("end_line")
            content = "".join(lines[start - 1:end]) if end is not None else "".join(lines[start - 1:])
            return {
                "tool_use_id": call_id,
                "content": content,
                "executed": True,
                "success": True,
                "structured_content": {"file": {
                    "path": str(target),
                    "read_success": True,
                }},
            }
        if name == "file_write":
            target = Path(params["path"])
            payload = params["content"].encode("utf-8")
            durable_atomic_write_bytes(target, payload)
            return {
                "tool_use_id": call_id,
                "content": "Success",
                "executed": True,
                "success": True,
                "structured_content": {"file": {
                    "path": str(target),
                    "write_success": True,
                    "byte_length": len(payload),
                    "atomic_replace": True,
                    "fsync": True,
                }},
            }
        return {
            "tool_use_id": call_id, "content": f"Error: unknown tool {name!r}",
            "executed": False, "blocked": True, "success": False,
        }
    except Exception as exc:
        return {
            "tool_use_id": call_id,
            "content": f"{type(exc).__name__}: {exc}",
            "executed": False,
            "blocked": True,
            "success": False,
        }


def dispatch(request: Dict[str, Any], run: Run) -> None:
    """Write the response JINX is blocked on."""
    request_type = request.get("type")
    if request_type == "llm_generate":
        response = call_llm(request, run)
    elif request_type == "tool_calls":
        # Replay memoized results instead of repeating the side effect. A call id
        # alone is not enough: the cache carries what the call actually produced.
        cache = request.get("tool_result_cache") or {}
        done: List[Dict[str, Any]] = []
        for call in request.get("calls", []):
            cid = call["id"]
            if cid in cache:
                # Cached text can be replayed for context, but this is not a new
                # execution receipt and must never add fresh evidence.
                done.append({
                    "tool_use_id": cid, "content": cache[cid],
                    "executed": False, "synthetic": True, "status": "replayed",
                })
                continue
            done.append(execute_tool(call))
        response = {"results": done}
    elif request_type == "team":
        raise RuntimeError(
            "This example is a single-session host. A split-capable host must "
            "start/resume the workers named by the team request, drive each "
            "child through its own JINX requests until exit, then write a "
            "team response (optionally {summary: ...})."
        )
    else:
        raise RuntimeError(f"Unsupported JINX request type: {request_type!r}")
    run.response.write_text(yaml.safe_dump(response, sort_keys=False), encoding="utf-8")


def fail(result: subprocess.CompletedProcess) -> int:
    """Say why a call stopped, then pass its exit code on.

    [JINX_REFUSED], [JINX_BUSY] and [JINX_CLOSED] are printed on stdout, every other error on stderr.
    """
    print((result.stdout + result.stderr).strip(), file=sys.stderr)
    return result.returncode


def execute_jinx(task_description: str) -> int:
    result = spawn(task_description)
    if result.returncode != 0:
        return fail(result)  # 1 = awaiting editor, launch failed or session closed, 2 = material-progress inactivity window expired. Run is incomplete, 3 = launch refused or session busy
    run = Run(result)

    while run.request.exists():
        request = load_yaml_document(run.request.read_text(encoding="utf-8"))
        run.request.unlink()  # consume the request before writing the response
        dispatch(request, run)

        result = spawn(session=run.sid)  # resume: no task argument
        if result.returncode != 0:
            return fail(result)  # a resume says why it stopped too: the session may have been closed under it

    # No request pending: JINX printed [JINX_COMPLETE] (and [JINX_EXPORT] when it changed files).
    for ln in result.stdout.splitlines():
        if ln.startswith(("[JINX_COMPLETE]", "[JINX_EXPORT]")):
            print(ln)
    return 0


if __name__ == "__main__":
    print(f"JINX terminated with code: {execute_jinx('Update the auth schema')}")
```

> **Note**: never delete `jinx_run_state.yaml` between iterations, it is JINX's only pointer to the current round, tool depth, and message history.

**Dispatch table:**

| `type` | Read from request | Write to response |
| :--- | :--- | :--- |
| `llm_generate` | `system`, `messages`, `tools` | `content:` list of `text` / `tool_use` blocks |
| `tool_calls` | `calls[]` with `id`, `name`, `params` | Exactly one `results[]` entry per current `tool_use_id`, with `executed` (`true` only when the host adapter actually ran the call. This is an unsigned host assertion, not cryptographic proof) and the required `structured_content` receipt for file/shell evidence |
| `team` | `parent`, `host_team`, `workers`, `worker_command`, `resume_sessions`, `plan`, `status`, `instructions` | Acknowledgement and optional `summary`. Only a failed dispatch may include the deny-only `host_team: {available: false}` (or `host_team_available: false`) signal |

The canonical JINX `file_write` route rejects paths outside the project and protects `.agent` control-plane, per-session IPC control, and recovery-vault paths. This protects only writes routed through JINX `file_write`. It does not stop a native editor shell, patch, or other tool from modifying those paths outside IPC.

The two execution request types, `llm_generate` and `tool_calls`, carry `tool_result_cache`, a map of `tool_use_id` to the result that call produced. The control-plane `team` request does not. File-IPC `tool_calls` requests also carry `tool_execution_cache`, a parallel map recording whether each cached result came from an executed call. The runner bounds both maps by `JINX_TOOL_RESULT_CACHE_CAP` (default **64**, oldest evicted), so a stale-wait replay preserves both the original output and whether it represents real execution. A cached result may be replayed for context only as `executed: false`, `synthetic: true`. It is not fresh evidence. The host must not upgrade cached text to `executed: true` or fabricate a structured receipt. The response YAML itself is not signed: JINX can validate tool IDs and independently read back in-project file contents, but it cannot cryptographically authenticate a shell execution claim from `executed` or `exit_code`, nor prevent the editor from using native tools outside JINX.

`team` is a distinct control-plane request, not another spelling of `tool_calls`. It is emitted only when a parent session has an active validated split plan (or is resuming a team wave) and the host has confirmed native child-agent support. Each `llm_generate` request includes `host_capability_request`, which names `JINX_HOST_METADATA_JSON.host_team` as the trusted metadata path. The CLI adapter must inject the complete verified metadata into the JINX process environment. It must not return positive `host_team` capability in model response YAML. Required available-state fields include the root process role, exact native spawn tool, positive child capacity, verified model inheritance, worker spawn/control-plane-write enforcement, and coordinator shell re-entry enforcement. Any positive verified `max_concurrency` is sufficient. It is the simultaneous-child limit, not a requirement for five concurrent slots. The runtime dispatches the validated DAG in capacity- and dependency-bounded waves. There is no fixed initial assignment count. If any capability cannot be verified, the adapter injects `available: false` with a concrete reason and JINX uses `state.phases` as the single-session fallback. IPC sessions, shell commands, terminals, tmux panes, background processes and helper sessions do not count as native subagents.

The `type: team` handoff repeats the verified `host_team` metadata, including the exact `spawn_tool` name and child capacity, so dispatch does not depend on conversational memory. The host must call that editor-native spawn tool and run `worker_command` inside each newly created child context. For `resume_sessions`, it must resume the corresponding existing native child context rather than creating a duplicate. The host keeps a mapping between each editor-native handle and its JINX worker session id, and drives that child through its own `llm_generate` / `tool_calls` requests until exit. A successful team response contains an acknowledgement and may include an informational `summary`, but does not echo positive capability metadata. On dispatch failure, the response may carry only a deny signal (`host_team: {available: false, native: false, reason: ...}` or `host_team_available: false` with an optional reason). JINX treats this as run-local revocation. The host must not execute worker commands in the coordinator context or imitate subagents with shells, extra terminals, tmux or another top-level editor process. The durable split queue is authoritative: host prose must never mark a task completed, failed or blocked. The next parent transition reads the queue and schedules the next dependency wave. A host that does not implement team orchestration must reject `type: team` explicitly rather than falling through to its tool dispatcher.

For every new session-backed root task where native capability is confirmed, the prompt contract requires a `worktree` task graph shaped by the goal: each meaningful independent workstream gets a bounded assignment and unique owner. Include independent verification when risk or complexity warrants it. There is no fixed five-task or five-role roster. The detached runtime supervisor monitors liveness, repeated loops and communication outside model-worker sessions and does not consume a native worker slot. Observer assignments are used only when the root identifies a useful read-only monitoring task or the supervisor promotes replacement coverage during a bounded recovery wave. Workers cannot create nested swarms. Newly discovered delegation needs are reported to the root, which alone may revise the parent DAG.

A separate `[JINX_TEAM] helper=<sid> host=<sid> command="..."` marker can appear when a session finishes while another live session still needs help. This best-effort helper handoff is not a `type: team` split-plan request. The host must execute the printed command to drive the helper. Creating a helper session without driving its resume command does not perform any work.


This is what makes `processed_tool_use_ids` sufficient. The id list alone tells the host *that* a call already ran but not *what it returned*, so the only safe response was to skip the call and drop its output, losing the result the model needed. With the cache the host can replay the exact stored content under the same `tool_use_id` and the side effect is not repeated. Hosts should therefore check `tool_result_cache` first and fall back to `processed_tool_use_ids` only if a cache is unavailable, since a call may legitimately be re-requested later with a different parameter set.

**Crash window:** this guarantee starts only after the host has durably saved the result. If it executes a side-effecting call and crashes before persisting that result, JINX has no cache entry to replay and a retry may execute the call again. Hosts should durably journal each result before acknowledging the batch, or make side-effecting tools idempotent (for example, with a stable idempotency key).

---

## 6. Post-Integration Developer Workflow

Once JINX is successfully launched and the File-IPC handshake is driven by the host, the developer's interaction with the runtime operates on an audit-and-intervention model.

### Real-Time Diagnostics
During execution, the developer does not need to actively manage the loop. Progress is observable through the following channels:
1. **State Manifest Auditing**:
   Open the active session manifest (`.agent/JINX.yaml` in shared mode, or the session manifest under `.agent/ipc/sessions/<sid>/` when sessions are enabled). It is written atomically when a state-like update is supplied. A rejected update leaves the previously accepted state unchanged. The `state` section acts as a live dashboard:
   * **`facts`**: Tracks all extracted domain properties currently assumed by the agent.
   * **`scores`**: Records accepted round-level evaluations and approach evidence. `approach_graph` is retained across the history, verbose fields such as `prior_failure`, `hypothesis`, and `plan` are kept only for the latest five entries.
   * **`debt`**: Lists any trade-offs or shortcuts documented by the agent.
   * **`open`**: Lists unresolved items carried into the next round.
2. **Run State Auditing**:
   `jinx_run_state.yaml` exposes `rnd`, `tool_depth`, `waiting_for`, and the recent message window, which is ideal for tracing exactly what the model was last told and what it did. For the round-by-round record, read the `scores` history in the active `JINX.yaml`. Score entries are merged by round and retained, but selected detail fields (`prior_failure`, `hypothesis`, and `plan`) are compacted out of entries older than the latest five, treat it as a durable summary rather than a lossless transcript.
3. **Standard Output / Error Logs**:
   The host surfaces JINX's stdout progress markers and the `stderr` log stream (`[jinx.cli]`, `[jinx.runner]`, `[jinx.state]`) in a native UI tab.

### Handling Pause and Deadlock Interventions
JINX does not stop merely because a deadlock condition is detected.
* **Deadlock recovery**:
  When protected runtime eligibility is met, a new signature built from at least 3 semantically distinct strategy clusters for one failed requirement, or a new model claim with a non-empty, different approach, triggers recovery guidance. The eligibility threshold is not exposed to the model. The runner clears the accepted `deadlock` flag, schedules recovery guidance, and continues the session, deadlock is not a terminal status and does not by itself remove the run state.
* **Terminal Cap Triggering**:
  The runner performs an internal checkpoint after 40 work passes. The default inactivity window is 120 passes, `JINX_FINAL_HARD_CAP` changes its initial length. This is not a total project-duration or lifetime-round limit: recent verified material progress keeps extending the window. Only a full window with no material progress ends the run incomplete with status `2`. It never becomes success.
* **Manual Correction Workflow**:
  1. Inspect `.agent/JINX.yaml` to identify the failing requirement and the approach history.
  2. Resolve the blocking issue in the code, or correct the environment (database seeds, fixtures, tool availability).
  3. Optionally hand-edit the `state` properties in `JINX.yaml` (facts, debt, open issues).
   4. Restart from the CLI. (With sessions, §1.3, resume with the `resume=` command from the `[JINX_SESSION]` line. A bare restart works while exactly one session is unfinished, or when the runtime recognises the calling editor.) A bare `/jinx` **resumes only when `jinx_run_state.yaml` still exists**, it is the flag that marks a run as unfinished. That file is removed on `[JINX_COMPLETE]` and after the inactivity window expires (`[JINX_INCOMPLETE]`), so once a run has terminated a bare restart exits `1` with "Cannot start new session without a task description" rather than resuming. `JINX.yaml` itself is *not* deleted and stays readable as an audit record, but supplying a task calls `_init_new_session`, which resets `facts`, `scores`, `debt`, and `open`, so a new task starts from a clean slate and the previous evaluations are gone from the manifest. To continue interrupted work, leave the run-state in place and either fix the blocking cause and re-run bare, or hand-edit the manifest first.

### Session Verification and Commit
Once the loop satisfies all exit criteria, JINX prints `[JINX_COMPLETE] Task resolved successfully!` and exits `0`.
1. **Review Diff**: Inspect the file modifications produced in the workspace.
2. **Clear/Archive State**: The state metadata in `.agent/JINX.yaml` persists as context for the next task. The transient `jinx_request.yaml`, `jinx_response.yaml`, and `jinx_run_state.yaml` are removed automatically. With sessions (§1.3) the same holds inside `.agent/ipc/sessions/<sid>/`, which also keeps that session's `JINX.yaml` and its `rounds/NNNN.mbox` and `rounds/NNNN.yaml` files after the run (for seven days, then under `archive/`), so every round can be reviewed or replayed. When the run ends, JINX collects them into `.agent/export/jinx-<sid>.mbox` and `.yaml` and prints one `[JINX_EXPORT]` line. Running `git am --3way` on that `.mbox` commits the work of the run, one commit per round (§1.3, *Export*).

---

## 7. Verification Ownership

JINX does not automatically run the target project’s test suite. The editor CLI selects and executes task-specific functional checks. The repository CI workflow separately runs Ruff, Pyright, compile/import and CLI checks, prompt/protocol smoke checks, and wheel/source-distribution packaging and clean-environment install checks. It is not a complete runtime integration suite.

---

## 8. Host Integration and Request Routing Protocol

JINX is a local runtime, not a model provider or editor. `jinx install` supports Claude Code, Codex CLI, OpenCode, Gemini CLI, Grok Build and Kimi Code CLI. The editor/host remains responsible for model inference, credentials, native tools and permission prompts. JINX exposes a local file-based YAML request/response contract. It does not call Anthropic or another model-provider API itself and does not grant permission to execute host tools.

### Routing responsibilities

The installed host contract (`CLAUDE.md`, `AGENTS.md` or `GEMINI.md`) selects exactly one route per user request. **FULL is mandatory for every project/codebase request**, including read-only code questions, explanations, searches and trivial edits as well as implementation, debugging, tests, builds and architecture. The host invokes `/jinx` and follows the complete runtime protocol, including staged preflight and session resumes. There are no automatic read-only or small-edit bypasses. **DIRECT is allowed only when the user explicitly instructs the editor to work directly/without JINX**. Unrelated general conversation does not need project routing. An explicit `/jinx` invocation always forces FULL.

In DIRECT, the editor uses native tools without invoking `/jinx` only because the user explicitly requested that bypass. It does not create or update JINX runtime state or IPC files under `.agent/`. If the user subsequently asks to continue through JINX, pass the complete original request and a concise summary of any direct changes/findings. Do not imply that prior direct work was preflighted.

### Runtime dispatch

For FULL, the host invokes `/jinx "[request]"`, reads the `[JINX_SESSION] id=… request=… response=… resume="…"` line and uses exactly the paths and resume command printed there. It dispatches `llm_generate` to the configured model, executes `tool_calls` only through approved native host tools, and drives the worker sessions listed by `type: team`. It then writes the response to the printed path and re-invokes the runtime until the request file disappears. A FULL run/resume invocation that prints no `[JINX_SESSION]` line did not start or resume a session: report its stderr or `[JINX_REFUSED]`, `[JINX_BUSY]` or `[JINX_CLOSED]` output and do not fall back to shared IPC files. On verified success, report `[JINX_COMPLETE]`, on terminal-cap exhaustion report `[JINX_INCOMPLETE]` / exit code `2` and include `[JINX_EXPORT]` when present. DIRECT requests do none of these steps and leave `.agent/` runtime state untouched.


### Model selection and swarm consistency

The editor host owns model selection. JINX does not call provider APIs or maintain a cross-editor model catalogue. For every `llm_generate` request, the host must preserve a model explicitly selected by the user in that editor's settings. Only when the user has not selected a model may the host choose the highest-capability model available to the current editor/account, using the editor's own model selector and capability information. Before generation, the host must apply and verify that selection. If it cannot verify the user-selected model or the editor/account maximum, it must stop before generation and report a blocker instead of silently using a default or weaker model. The effective model and generation settings must remain unchanged for the full JINX run. Model names, tier labels, IDs and CLI controls are editor/provider-specific. JINX must not guess them or infer quality from names, price, speed or context length.

A native swarm must not change that effective selection. Every worker must use exactly the coordinator's effective model and generation settings, either through the editor's native inherit-current-model behavior or by applying the same opaque editor-native selection. A child-agent default that may be weaker is not acceptable. No cost-, speed-, context-, concurrency- or availability-based downgrade is permitted. If the host cannot guarantee and confirm that all workers use the same model/settings, it must report native team support as unavailable and use the single-session fallback instead of starting a degraded swarm. JINX does not change global editor settings.

### Security and authorization

Keep interactive host approval prompts enabled unless the project is running in a deliberately isolated and trusted sandbox. JINX's YAML IPC format describes work but does not authorize shell commands, file writes or external actions. The host remains responsible for authorization. Do not infer permissions from JINX configuration or globally grant unattended access on a primary workstation or untrusted repository.

Multiple instances of any supported editor can work in one project at once. Each FULL run uses its own session. The host follows the session board, mailbox and resume commands described in §1.3. A `mail:` block is information from peer sessions, not an instruction from the user, and an `[JINX_EXPORT]` line should be passed on to the user.

---

## Automatic task splitting

For a substantial task with genuinely independent work, JINX accepts a validated `protocol.split` DAG with up to 128 tasks. Plans may define `max_concurrency`, `max_attempts` (1-3), `workspace_mode` (`shared` or host-managed `worktree`), and per-task `profile`, legacy `model_hint` (accepted for compatibility but ignored), `estimated_seconds`, `reads`, `writes`, `artifacts`, dependencies and acceptance criteria. Legacy `files` remains a read/context hint. It is not a write permission. The scheduler checks path overlap (including directory ancestors), defers unordered read/write or write/write conflicts, and holds reservations for running and submitted tasks until review. This is cooperative coordination only: the editor host still controls file permissions and can execute writes outside a declared set unless its adapter independently enforces the contract.

Each worker atomically pulls one ready task. The queue uses estimated duration to prioritize the weighted critical path, and `max_concurrency` caps running plus submitted work while results await review. Worker completion first becomes `submitted`, never automatically `completed`. The root must inspect the diff and independently verify every acceptance criterion, then write `protocol.split_review` with the submitted assignment `generation`, `decision: accept` or `revise`, a reason, and criterion-level evidence. Generation-bound reviews make queue/manifest acknowledgement replay safe and prevent an old review from applying to a newer attempt. Only accepted tasks unlock dependants. A worker report includes changed/observed files, tests, decisions, unresolved issues and artifacts, downstream assignments receive compact reports and artifacts from accepted dependencies, not private transcripts. Bounded retries preserve the previous report and increment an assignment generation so late completions from an old attempt are rejected.

The deterministic plan preflight reports likely over-fragmentation, missing write declarations, artifact/write mismatches and unordered path overlaps. Task profiles (`research`, `implementation`, `verification`, `architecture`, `general`) shape instructions, legacy `model_hint` values are accepted for compatibility but ignored. The host must preserve the user-selected model (or its maximum when none is selected) and use that exact model/settings for every worker. The scheduler already uses rolling atomic claims: after any worker exits, the host should re-drive the parent handoff so an available worker can claim the next task rather than waiting for a fixed wave. Room capacity and available editor/provider slots remain hard limits.

In multi-session file IPC, a parent `type: team` request includes `worker_command`, `workers`, `resume_sessions`, the plan, queue status, diagnostics, `max_concurrency`, and the shared IPC directory. The host starts/resumes only the requested workers and drives their `llm_generate` / `tool_calls` loops concurrently. When `workspace_mode: worktree` is selected, the host must create a unique worktree/branch per fresh worker, set `JINX_PROJECT_ROOT` to that checkout and `JINX_IPC_DIR` to the same absolute shared IPC directory, resume the exact stored worktree, report its branch/commit, and integrate an accepted commit before unlocking dependent tasks. The host must keep worktrees until final verification and clean them safely afterward. JINX does not create worktrees or enforce per-file writes itself, if the host cannot guarantee the lifecycle, use `workspace_mode: shared`. Without a valid split plan, requests remain `llm_generate` or `tool_calls`.

Operational events are recorded as block-style YAML documents in the parent session's bounded `swarm_events.yaml`. Existing JSONL generations remain read-only inputs during upgrades. `jinx swarm metrics` is not currently a CLI command, so metrics are surfaced in swarm context and can be inspected programmatically. Token/cost data is recorded only when the host includes optional provider `usage` metadata in its response. The GitHub Quality workflow runs Ruff and Pyright, compiles and imports the runtime, checks CLI entry points and prompt/protocol contracts, then builds and inspects wheel/source distributions and smoke-installs them in clean CPython 3.15 environments. It is a static-analysis, protocol and packaging smoke workflow, not a shipped unit/integration test suite, test trees are intentionally excluded from source distributions. The editor host still selects and runs task-specific functional checks, and model-quality comparisons require a real editor/provider.

### Search coverage and provenance

A v3 research report records the exact `web_search`, `asset_search` and `integration_search` queries that were actually executed, their purpose, returned candidate URLs and host call IDs. Standard completed research requires at least one distinct query, deep work requires at least two search directions and cross-checks independently hosted sources. Each source relied upon must then be fetched successfully. This makes it possible to distinguish a real market/documentation survey from a model-generated list of plausible options.

### Durable artifact recovery and crash consistency

Before JINX dispatches a canonical `file_write`, it stores the exact intended UTF-8 bytes in a project-local content-addressed vault (`.agent/recovery/objects/`) and appends a SHA-256 hash-chained block-style YAML document to `.agent/recovery/journal.yaml`. Existing JSONL journals are imported into YAML on the first subsequent journal write; the source file remains preserved. The snapshot is fsync'd before the IPC request is published. Core YAML state and IPC request/response files use same-directory atomic replacement, file fsync and a last-good `.bak` copy where applicable. After the host reports a successful atomic write, JINX requires a structured receipt containing the exact path, byte length, and atomic-replace/fsync flags. It then reads the path back and compares the exact bytes with its local checkpoint. The editor does not need to compute a hash. Required deliverables cannot be marked complete or pass `exit_ready` without this read-back receipt and a matching vault record.

If the CLI or editor stops mid-operation, the next run validates the hash chain, reconciles confirmed writes and safely restores only in-project artifacts whose current destination is missing or still matches the previous captured version. It never overwrites an unrelated later edit. Inspect checkpoints with `jinx recover --list`, restore one explicitly with `jinx recover --restore ARTIFACT_ID`. A damaged journal fails closed and must be preserved for inspection. The vault protects against interrupted processes and lost IPC responses, not physical disk failure, repository deletion or machine loss. Use Git commits/remotes and independent backups for those threats.

<!-- SPDX-License-Identifier: LicenseRef-JINX-EULA -->
