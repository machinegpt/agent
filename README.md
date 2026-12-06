![Screenshot](images/agent.jpg)

[English](README.md) | [Русский](README_RU.md) | [中文](README_ZH.md)

<p align="center">
  <img src="https://img.shields.io/badge/JINX-Enterprise_Agent_Runtime-0F172A?style=for-the-badge&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PHBhdGggZmlsbD0id2hpdGUiIGQ9Ik0xMiAyTDIgN2wxMCA1IDEwLTV6TTIgMTdsOCA0IDgtNE0yIDEybDggNCA4LTQiLz48L3N2Zz4=" alt="JINX Badge" />
  <img src="https://img.shields.io/badge/version-1.4.1--enterprise-2563EB?style=for-the-badge" alt="Version Badge" />
  <img src="https://img.shields.io/badge/architecture-File_Based_IPC_State_Machine-0D9488?style=for-the-badge" alt="Architecture Badge" />
  <img src="https://img.shields.io/badge/integration-ReEntrant_Single_Step_Process-059669?style=for-the-badge" alt="Integration Badge" />
  <img src="https://img.shields.io/badge/license-JINX_EULA-DC2626?style=for-the-badge" alt="License Badge" />
</p>

<h1 align="center">JINX — Enterprise Sovereign Agent Runtime Specification</h1>

<p align="center">
  <strong>Technical specification for JINX, an isolated, stateful, protocol-driven cognitive loop designed to operate as a child process inside software engineering host environments.</strong>
</p>

---

## Install in two commands

```bash
python -m pip install git+https://github.com/machinegpt/agent  # 1. install into this Python
jinx install                                                   # 2. run it in your project's folder
```

You need Python 3.11+, git and an editor: [Claude Code](https://claude.com/product/claude-code), Codex CLI, OpenCode, Gemini CLI, Grok Build or Kimi Code CLI. Run both commands from the same active Python environment. JINX records the exact interpreter that ran `jinx install` in its generated `/jinx` skills, so the editor uses the environment that received the dependencies. Keep that environment in place; after recreating or moving it, run `jinx install` again. Then open the folder with the editor and write your request as you always do. You never type `/jinx`: the rules that `jinx install` put into the editor's instruction file tell the editor to call its command `/jinx` for every message (§8), and it does.

**Recommended isolated installation.** A project virtual environment avoids externally managed system Python installations and keeps JINX's dependencies separate. On macOS/Linux:

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install git+https://github.com/machinegpt/agent
jinx install
```

On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install git+https://github.com/machinegpt/agent
jinx install
```

Start the editor from the activated environment. If the editor's shell for Codex CLI, OpenCode, Gemini CLI, Grok Build or Kimi Code CLI is Git Bash on Windows, use `jinx install --agents-shell bash`; Claude Code's shell is selected separately with `--claude-shell`.

`jinx install` sets up these things, then runs `jinx doctor`:

| Where | What |
| :--- | :--- |
| `.agent/` | the runtime (`jinx.py` and `src/jinx/`) and the text of the JINX license (`LICENSE.md` and its translations); JINX's run state, round files and lessons appear here as it works |
| `CLAUDE.md`, `AGENTS.md`, `GEMINI.md` | the JINX rules, one instruction file per editor (Claude Code reads `CLAUDE.md`; Codex CLI, OpenCode, Grok Build and Kimi Code CLI read `AGENTS.md`; Gemini CLI reads `GEMINI.md`), between `<!-- JINX:BEGIN … -->` and `<!-- JINX:END -->`; the text around them stays yours |
| `.claude/skills/`, `.agents/skills/` | the command `/jinx` (a `jinx/` skill) and every other skill shipped with JINX — `find-skills/`, `skill-creator/` and the trusted bootstrap `skill-preparer/` — in both folders. Claude Code reads the first folder; Gemini CLI, Codex CLI, OpenCode, Grok Build and Kimi Code CLI read the second |
| `.gitignore` | the lines that keep the run state out of git, between `# >>> JINX >>>` and `# <<< JINX <<<` |

**What `/jinx` is.** It is the editor's own command, and the editor calls it, not you. It takes your message as it was written and gives back what JINX printed. In Claude Code the skill runs the runtime itself: the model writes no shell command, and your message needs no quoting (quotes, `$`, backticks and any language arrive as they are). Codex CLI, OpenCode, Gemini CLI, Grok Build and Kimi Code CLI cannot run a command for a skill, so their copy of it tells the model which command to run (and how to quote your message for bash or PowerShell).

`jinx doctor` can be run at any time: it checks Python, `pyyaml`, `pydantic` and `filelock`, that the runtime loads and `/jinx` reaches it, that each editor has current rules and a current `/jinx` command, and that every bundled support-skill snapshot matches its canonical prompt in `prompts.yaml`. Missing or stale snapshots are reported with the exact repair path; `jinx install` updates managed copies and preserves hand-edited files beside the runtime as `.new`. It also checks git and editors on `PATH`, then says what to fix. `jinx install` ends with the same report (`JINX is ready`).
Concurrent `jinx install` and `jinx doctor` calls for the same project are serialized by `.agent/.install.lock`; this prevents partially overlapping runtime, manifest and skill updates. The default lock wait is 180 seconds (`JINX_INSTALL_LOCK_TIMEOUT_S`); if it expires, the command fails closed with a retry message.

**Update.** `python -m pip install --upgrade git+https://github.com/machinegpt/agent`, then `jinx install` again. A file that was changed since the install (by you, or by JINX improving its own source) is not overwritten: the new version is written beside it as `<name>.new`, and `jinx install --force` replaces it. A rules block or a skill you edited is kept the same way (the new one is left in `.agent/`, for example `.agent/CLAUDE.md.new`). While a JINX run is in progress, `jinx install` refuses to update the runtime (`--force` overrides the refusal).

**Windows.** By default, `jinx install` writes PowerShell commands into both editor skill groups. If Claude Code runs commands in Git Bash, use `jinx install --claude-shell bash`; if the AGENTS.md editor group uses Git Bash, use `jinx install --agents-shell bash`.

**If it does not work**
- *Command not found or `externally-managed-environment` (Debian, Ubuntu, Homebrew):* use the isolated installation above. If your Python distribution does not include `venv`/`pip`, install its `python3-venv` and `python3-pip` OS packages first. JINX needs pip to install its declared dependencies.
- *`jinx` is installed but not on `PATH` (common on Windows):* use the same interpreter environment: `python -m jinx.install install` (or `py -3.11 -m jinx.install install`).
- *Installing from a source clone:* `git clone https://github.com/machinegpt/agent`, then `python -m pip install -e ./agent` and `jinx install /path/to/your/project`. This installs the same dependencies as the published package; setting `PYTHONPATH` alone does not install them.

**Or ask the editor.** Tell it: *“Install JINX in this project: run `python -m pip install git+https://github.com/machinegpt/agent`, then `jinx install`, and fix whatever `jinx doctor` reports.”* It adapts the commands to your operating system.

---

## 1. Core Architecture & Inter-Process Communication (IPC)

JINX is an agent runtime designed to run inside a host environment (such as an IDE, command-line editor, or corporate orchestrator). The JINX runtime operates without independent network access or direct external service integrations; all external model invocation, file manipulation, and console execution requests are delegated to the host editor.

The runtime uses a **single file-based YAML IPC transport**. Each `/jinx` invocation performs one state-machine transition and exchanges block-style YAML request, response, and run-state files inside `.agent/`.

**Concurrency and locks.** The shared lock layer uses the maintained `filelock` package (`FileLock` for synchronous CLI transitions and `AsyncFileLock` for async integrations), replacing duplicated platform-specific lock loops. Session admission, session-step ownership, shared registries, mail cards and self-patch baselines fail closed when a lock cannot be acquired; an agent never enters a shared read/modify/write section without its lock. Split waves are parallel only when the editor host actually starts and drives the worker IPC sessions concurrently: model/provider calls are owned by that host, not by JINX's Python process. Independent file-IPC sessions can overlap, while the path-lease and dependency queue prevent conflicting writes.

**One swarm, isolated sessions.** Every nested launch inherits its parent's collaboration room, including descendants launched by a helper that joined an existing room. Each agent still has its own transcript, run state, inbox and IPC files; the room board, `to: room` mailbox and file leases are shared. At every new model round, each member receives a compact live snapshot of the common mission, room roster, worker assignments and split-queue progress. The host drives ready workers concurrently; the coordinator integrates their changes and verifies the whole result.

### 1.1 File-Based IPC (default)

Each `/jinx` call performs **exactly one transition** of the state machine and then exits. The entire loop is re-entered by the host calling it again with no task argument. All continuity lives on disk, so the runtime survives host restarts, editor crashes, and arbitrary process exit codes.

Three files make up the transport, all resolved relative to the `.agent/` directory:

| File | Written by | Purpose |
| :--- | :--- | :--- |
| `.agent/jinx_request.yaml` | JINX | The action JINX wants the host to perform |
| `.agent/jinx_response.yaml` | Host | The result of that action |
| `.agent/jinx_run_state.yaml` | JINX | Round counter, tool depth, message history, and the `waiting_for` pointer |

> **Several editors at once.** By default each run lives in a *session* with its own copy of these files (and of `JINX.yaml`) under `.agent/ipc/sessions/<sid>/`, so two editors in one project no longer overwrite each other's request and response. Every call prints a `[JINX_SESSION] id=… request=… response=… resume="…" [others=N]` line with the exact paths, the exact command to run next and how many other sessions are running. Set `JINX_SESSIONS=0` to use the single shared files in `.agent/` exactly as described in this section (the line is printed then too, with `id=-`). A call that prints no such line did not start a run: the reason is on stderr, or on a `[JINX_REFUSED]`, `[JINX_BUSY]` or `[JINX_CLOSED]` line of stdout when JINX turned the launch down (exit `3`, `3` and `1`; §1.3, *Runs inside runs*). See §1.3.

`stdout` carries only human-readable progress markers (`[JINX_WAITING]`, `[JINX_COMPLETE]`, `[JINX_DEADLOCK]`); all structured diagnostics go to `stderr` via the `jinx.cli` / `jinx.runner` loggers.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {"darkMode": true, "background": "#0d1117", "primaryColor": "#21262d", "primaryTextColor": "#e6edf3", "primaryBorderColor": "#8b949e", "lineColor": "#8b949e", "textColor": "#e6edf3", "edgeLabelBackground": "#161b22", "mainBkg": "#21262d", "nodeBorder": "#8b949e", "nodeTextColor": "#e6edf3"}}}%%
flowchart LR
    classDef sub fill:#161b22,stroke:#30363d,stroke-dasharray: 3 3,color:#c9d1d9;
    classDef state fill:#21262d,stroke:#30363d,stroke-width:2px,color:#e6edf3;
    classDef yaml fill:#161b22,stroke:#30363d,stroke-width:2px,color:#c9d1d9;

    subgraph JINX["JINX Agent Runtime (child process, one step per invocation)"]
        direction TB
        SM["State Machine & Protocol<br/>(runner.py — run_file_ipc)"]:::state
        DB[("Cognitive State<br/>(.agent/JINX.yaml)")]:::yaml
        SM <-->|"Read / Write State"| DB
    end
    style JINX fill:#0d1117,stroke:#30363d,color:#e6edf3

    subgraph IPC["File-IPC Channel (.agent/)"]
        direction TB
        REQ["jinx_request.yaml"]:::yaml
        RSP["jinx_response.yaml"]:::yaml
        RUN["jinx_run_state.yaml"]:::yaml
    end
    style IPC fill:#0d1117,stroke:#30363d,color:#e6edf3

    subgraph HOST["Host IDE / CLI Editor (parent process)"]
        direction TB
        EXE["Tool Execution Engine<br/>(bash_exec / file ops)"]:::sub
        LLM["External LLM Gateway<br/>(API keys & Inference)"]:::sub
    end
    style HOST fill:#0d1117,stroke:#30363d,color:#e6edf3

    SM ==>|"write request + run state"| REQ
    RUN -.->|"resume pointer"| SM
    RSP ==>|"write result"| SM
    REQ ==> HOST
    HOST ==>|"execute, then write response"| RSP
```

#### Request Contract — `type: llm_generate`

```yaml
type: llm_generate
system: "You are JINX, a single-agent cognitive loop..."   # prompts.SYSTEM_PROMPT
messages:                                                   # compacted history, see below
  - role: user
    content: "ROUND 1 (at least 10 rounds required before exit is considered)\nCURRENT STATE:\n..."
tools:                                                      # tools.tool_schema(); [] on depth-cap recovery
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
```

**Expected host response:**

```yaml
content:
  - type: text
    text: "Analyzing codebase structure."
  - type: tool_use
    id: call_123
    name: bash_exec
    input:
      script: pytest tests/test_state.py
```

`content` may also be supplied as a plain string; JINX normalizes it into a single `text` block. Any `tool_use` block that is missing `id`/`name`, or whose `input` is not an object, is rejected and fed back to the model as a `tool_result` error instead of aborting the round.

#### Request Contract — `type: tool_calls`

```yaml
type: tool_calls
calls:
  - id: call_123
    name: bash_exec
    params:
      script: pytest tests/test_state.py
processed_tool_use_ids:  # earlier executed calls remain in the run ledger
  - call_00
  - call_01
tool_result_cache: {}
tool_execution_cache: {}
retry: false
```

`processed_tool_use_ids` is carried forward for host-side deduplication. The result and execution caches in a `tool_calls` request are filtered to the IDs in that request's `calls[]`, so the new `call_123` has empty caches on its first dispatch even though earlier IDs remain processed. After its result is durably recorded, a stale retry of the same request can carry `call_123` in both caches; the host must replay that result instead of running the side effect again. `llm_generate` requests carry an empty `tool_result_cache` and do not include `tool_execution_cache`.

**Expected host response:**

```yaml
results:
  - tool_use_id: call_123
    content: "59 passed in 0.14s"
```

#### Run State Contract — `jinx_run_state.yaml`

```yaml
rnd: 7
tool_depth: 2
waiting_for: llm_generate      # llm_generate | tool_calls
min_rounds: 10
rounds:  # optional adaptive round ledger, see Phase IV
  declared: 2
  dead: 1
  last_fail: 3
updated_at: 1758901234.5       # epoch seconds, written on every state change
processed_tool_use_ids:  # optional, see below
  - call_00
  - call_01
history:                       # bounded window of recent messages
  - role: user
    content: "ROUND 7 ..."
  - role: assistant
    content:
      - type: text
        text: "..."
```

On resume the runner requires exactly five keys — `rnd`, `tool_depth`, `history`, `waiting_for` and
`min_rounds` — and treats their absence as an invalid run state. `updated_at` is stamped on every
write and drives stale-wait detection. `rounds` is the optional adaptive round ledger (a handful of
integers plus a call memory capped at 48 entries, so the run state stays flat however long the task
runs). It is validated on read: an older, truncated or hand-edited run state simply yields an empty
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
falls before that tail, the anchor is retained as one additional message; the recent tail remains bounded,
so each window may contain at most one extra anchor. This prevents a tool-heavy round from continuing
with results but no task that gives them meaning. Nothing ever reads other discarded messages back — exit
and deadlock detection read the score history in `JINX.yaml`, and tool dispatch only needs recent calls —
so the run state stays bounded instead of growing with every round. When a window is truncated, the prompt
carries a one-line note saying how many messages were elided, so the model does not mistake the window
for the whole session. A second bound, `JINX_CONTEXT_BUDGET_CHARS` (default **28,000**), limits the
serialized message payload in each request, including the fresh runtime swarm/mail packet. The runtime
preserves the newest round anchor, drops the oldest complete exchanges first, then compacts oversized
tool inputs/results and narrative blocks. Compaction covers structured lists/maps (including numeric or
short-string arrays), retaining a bounded head/tail sample with an explicit `__jinx_omitted_*` marker.
Such a sample is not exhaustive evidence: inspect the source or rerun the tool when omitted details matter.
A `tool_result` is never sent without its matching `tool_use`; durable task state, source files and retry
cache are not rewritten by model-facing compaction.

#### Stale-Wait Recovery

If `jinx_run_state.yaml` exists but `jinx_response.yaml` does not, the host failed to answer. JINX then calls `_is_run_state_stale()`: a run is stale only when **both** `updated_at` and the mtimes of `jinx_run_state.yaml` / `jinx_request.yaml` are older than `JINX_BACKGROUND_WAIT_TIMEOUT` (default `30` s). A stale run reissues the same request with `retry: true` and an expanded `processed_tool_use_ids` list so the host can return stored results instead of re-executing side effects; a non-stale run exits `1` and waits for the host to retry.

#### Cleanup and Signals

`SIGINT`, `SIGTERM`, and `SIGHUP` are trapped at import time; the handler removes all three IPC files and terminates via `os._exit(1)`. Normal exits call `clean_up_ipc_files()` on every success, deadlock, and hard-cap path, so a stale run state can never block the next session.

### 1.2 YAML-Only Runtime

Only the file-based transport is supported. The host reads `.agent/jinx_request.yaml`, performs the requested operation, and writes `.agent/jinx_response.yaml`; JINX persists its continuation state in `.agent/jinx_run_state.yaml`. With sessions enabled, each session has its own copies under `.agent/ipc/sessions/<sid>/`. New IPC documents and normal runtime writes use block-style YAML, and the strict loader rejects duplicate mapping keys and non-empty flow-style collections. A small number of explicitly designated legacy readers accept older flow-style YAML for compatibility; that exception does not change the write format. The installer also has a narrow migration rule: if `.agent/.installed.yaml` is absent, it may read a prior `.agent/.installed.json` as legacy input and write the YAML manifest, but it never writes JSON. There is no alternate stream protocol, JSON-RPC transport or `--ipc` transport switch.

#### Skill preparation and readiness

A task uses a domain skill when a reusable procedure materially improves the result or the user explicitly requests a named skill/procedure. Greetings, simple Q&A, one-step transforms and isolated one-off work do not need a skill when no skill is requested. Do not search, download or create one merely to satisfy the gate. When a skill is used, every project task skill except the trusted bootstrap `skill-preparer` must pass a shared preparation cycle first. The `/jinx` editor command is a launch entrypoint, not a task skill, and is outside this registry. The runtime discovers project skills under `.agents/skills/` and `.claude/skills/`, stores their lifecycle in `.agent/skills.yaml`, and makes the same registry visible to every session. Skills installed only in a user's global editor directory must be copied into one of these project folders before JINX can manage them. Registry states are `needs_preparation`, `preparing`, `ready`, `blocked` and `missing`: new, user-provided, downloaded or modified skills start as `needs_preparation`; an active claim moves one to `preparing`; a matching validated fingerprint is required for `ready`; failed mechanical validation produces `blocked`; and an absent directory is `missing`. The presence of `SKILL.md` alone never authorizes use. An agent must claim a skill before reading or editing its contents. JINX gates `file_read` and `file_write`, and screens explicit shell access/download commands for skill paths.

Before using a skill, an agent runs `python .agent/jinx.py --skills status`. Preparation requires an exclusive lease from `python .agent/jinx.py --skills claim <name> --agent <session-id>`, a full audit and JINX adaptation with `skill-preparer`, and a YAML evidence report submitted through `--skills complete`. Runtime credits skill use only after a successful full `file_read` of the current `SKILL.md`; partial, empty or content-mismatched reads do not count (editor line-number prefixes are ignored only when they reconstruct the exact file text). A simple task may instead close with `none - no reusable procedure applies; scope=<audited task phrases>; proof=<independent verification>` after the round-1 task audit and a passing score for every requirement; keep that one-line score under the 200-character state cap because truncated values do not qualify. The report lists every inspected file and the runtime compares that inventory with the actual tree before independently validating frontmatter, local links, Python/YAML files and tree limits. It then records a SHA-256 fingerprint that includes normalized file contents and relative paths. Any subsequent content change automatically revokes readiness; permission bits and checkout line endings do not affect the fingerprint. The registry is runtime-owned; direct edits to `.agent/skills.yaml` and edits to skill files without an active lease are refused. Other agents can see who holds an unfinished preparation and must not use or edit that skill.

`skill-preparer` is the sole trusted bootstrap exception; it exists so every other skill can be prepared before activation.

### 1.3 Several Sessions in One Project

Several editors can drive JINX in the same project at the same time (two Claude Code windows, or an orchestrator that starts one editor per task). Without coordination they would share one request file, one response file and one `JINX.yaml`, and the second editor would destroy the first one's run. With sessions (the default for file-based YAML IPC) every run gets a directory of its own and the sessions coordinate through plain files: **no database, no daemon, no network; only `.yaml` files and `.mbox` mail files**, written atomically, built on the standard library, PyYAML, Pydantic and `filelock` (the round files are made with `git`, which the project uses anyway). The editors run on one computer, so the files live in one directory tree and a rename or a hard link is nearly all the synchronisation that is needed (the exceptions are listed under *Synchronisation* below).

| Path under `.agent/ipc/` | Purpose |
| :--- | :--- |
| `sessions/<sid>/jinx_request.yaml`, `jinx_response.yaml`, `jinx_run_state.yaml`, `JINX.yaml` | The files of §1.1 and §3, one set per session. A new session starts from `.agent/JINX.yaml` when that file exists |
| `sessions/<sid>/card.yaml` | Presence card: task, room (the team), round, state, heartbeat, held paths, what the last round tried (`doing`), the files the last rounds changed (`touched`), the fingerprint of the editor that calls it (`who`), optional `JINX_EDITOR` label, whether a shell batch is out (`shell`, `shell_ended`), what the session waits for (`waiting`), the run it was started in (`parent`, `root`, `depth`, `via`) and how it ended (`ended`, `closed_by`, `closed_at`) |
| `sessions/<sid>/.step.lock` | An operating-system lock that a call holds while it advances the session, so that two calls cannot do it at the same moment (*Runs inside runs*) |
| `sessions/.admit.lock` | An operating-system lock that serializes concurrent session-card creation, so a fan-out publishes each new card atomically before the next launcher reads the session roster (*Runs inside runs*) |
| `sessions/<sid>/mail.yaml` | What the model has been told so far (mail already shown, the board as it was last shown) and the drafts that are under way |
| `sessions/<sid>/round.yaml` | The round in progress: what each file contained when the session took it (this is what `--peek` compares with), and the state of its shell batches |
| `sessions/<sid>/inbox/{new,cur,bad}/` | Mail for this session: many writers, one reader |
| `sessions/<sid>/outbox/` | Drafts the editor writes and the runner delivers; `sent/` and `rejected/` hold the outcome |
| `sessions/<sid>/rounds/NNNN.mbox` | The change of one closed round as one mail message in `git format-patch` layout: `git am` applies it |
| `sessions/<sid>/rounds/NNNN.yaml` | Its record: checksum, tree ids, files, flags and what the model said about the round |
| `claims/<key>/NNNNNNNN.yaml` | Write leases on paths: one numbered generation file per change of owner |
| `archive/<sid>-<time>/` | A finished session (or one silent for a long time) is moved here seven days after its last heartbeat, when a later session starts; its round files stay readable |

Every file carries `jinx: 1`, the protocol version, so there is no separate file for it. The whole directory is git-ignored, and so are `.agent/export/` (the output of `--export`, below) and the `notices/` folders (verdicts of the self-patch preflight that wait for the next prompt: one inside each session's directory, and `.agent/notices/` when `JINX_SESSIONS=0`); none of them counts as a change made by a round. In the default scoped-learning mode, lessons are stored across `.agent/lessons/sessions/<sid>.yaml`, `.agent/lessons/project.yaml`, `.agent/lessons/core.yaml` and bounded shards under `.agent/lessons/index/`; every file is independently locked and atomically replaced. The legacy `.agent/lessons.yaml` remains readable for compatibility, but new lesson writes go to the scoped store unless `JINX_SCOPED_LESSONS=0` selects the legacy single-ledger path.

**Launching and resuming.** Every agent starts JINX the same way, `/jinx "<task>"`. The runtime gives each launch a session of its own and an id (`s7f3a`) that is unique to it and is what mail, leases and round files use, so an agent does not have to track or remember which session it is. Every call prints `[JINX_SESSION] id=<sid> request=<path> response=<path> resume="<command>"` and, when others are running, `others=<n>`; the editor uses exactly those paths and that command. With `JINX_SESSIONS=0` the line is printed too (`id=-`, and the shared `.agent/jinx_request.yaml` and `.agent/jinx_response.yaml`), so the mode is never to be guessed from a missing line: a call that prints none did not start a run, and its reason is on stderr, or on a `[JINX_REFUSED]`, `[JINX_BUSY]` or `[JINX_CLOSED]` line of stdout when JINX turned the launch down (*Runs inside runs*); the editor reports it and does not fall back to the shared files. `--session <sid>` (or the `JINX_SESSION` environment variable) always works: it selects the session to resume, and given together with a task it names the new one (a `JINX_SESSION` that names a session that exists, as it does below a run that was started with it, is only inherited, so the task starts a session with an id of its own; `--session <sid>` with a task for a session that exists is an error). Stale-wait recovery, signal cleanup and completion (§1.1) apply to each session separately.

The runtime also recognises the calling editor, so that the command can be a bare `/jinx` even when several sessions are unfinished. Every call leaves a *fingerprint* on the session's card: the processes above JINX (the editor's own process, its terminal) and the environment variables that name a terminal pane or a window (`CLAUDE_PID`, `TMUX_PANE`, `WT_SESSION`, …). The marks two calls have in common are kept; those of the shell that ran one command drop out. The first call of a session therefore prints `resume="/jinx --session <sid>"`; once a second call has shown the same editor and the marks single the session out among the unfinished ones, the printed command is the bare one, and a bare call finds its session. The match is strict: a session is chosen only when the caller carries *all* the marks that tell it from the others, and never when another session's marks contain them. Two sessions run by one editor process (sub-agents of one window share its process and environment) cannot be told apart, so for them the printed command keeps the id, and a bare call exits `1` and lists the unfinished sessions instead of guessing. With exactly one unfinished session a bare call resumes it, as before.

**The board.** The runner tells each model who else is running and what they are doing, by itself and as briefly as it can; the model never has to look. A session that is alone gets nothing. With others around, the digest (the last message of the `llm_generate` request, not kept in the history) carries

```yaml
mail:
  you: s7f3a
  others:                  # `team:` lists the sessions that joined this one's work
    s9c21: "r4 (reviewer) fixing the README table; holds README.md; on your files: runner.py"
  news:  # only after the first digest, only when something changed
    - "s9c21 now holds runner.py"
  use: 'mail: file_write .agent/ipc/sessions/s7f3a/outbox/<name>.yaml with to (<id>|room|*), ...'
```

Each line is the session's round, its editor label, what its model said its last round tried, what it holds, and, apart, the files it holds or changed that this session has held, changed or read lately. The whole list is shown the first time, whenever a session joins or leaves, and every three rounds, so what the others do stays current; in between, a change appears only as one line of `news` and only when it touches a file this session works with, at any request, so that the model hears it in time. When nothing changed nothing is said, and a plain information message arrives alone, without the list. A session that has finished leaves the board with one line (`s9c21 finished; changed README.md, runner.py`: the files of its latest rounds, newest first); its team, that is the host it joined or the helpers that joined it, also gets a short message with the paths of its last round files, and nobody else is sent one. Because the model sees a digest only in the request that carries it, every digest that can lead to an action ends with a one-line how-to (the outbox path, the mail fields and the `--peek` command); the longer explanation is given once per session.

**Looking at another session.** `/jinx --peek` shows a compact roster; `/jinx --peek --all` lists every working, silent and finished session in one line each. `--peek <sid>` prints what that session does, one line per round that changed something (files, added and removed lines, the model's summary) and what it has changed in the round that is still running. `--diff` adds the changes themselves, the unfinished ones first and then the newest rounds, cut at 160 lines (80 per file); `--full` lifts the line limits and lists every round, but the output is still cut at 400,000 characters (12,000 without `--full`). It reads the card, the round files and `round.yaml` of that session and writes nothing; it does not run the self-patch preflight or import the runner, so it is safe next to a session that is editing JINX's own source. An archived session can be looked at too.

**Helping another session.** `/jinx --join <sid> ["<task>"]` starts a new session in the team of `<sid>`. It has its own files, rounds and leases, so it cannot overwrite the host's work; what it shares is the mail room: `to: room` reaches the host and the other helpers, the host is told that you joined, and the first request carries a briefing of a few lines (the host's task in its own words, its last three rounds with their files, what it holds, its open questions, and the `--peek` command) instead of a transcript. Without a task the helper's task is "help session `<sid>`" with the host's task.

**Runs inside runs.** A tool call of a run can start JINX again: the task asks for a program that is itself driven through `/jinx`, or the model hands a part of the work to a nested run. Nothing in the files used to say that the second run was inside the first, whether either was still open, or who would close it: both were just unfinished sessions, a run could start itself again without end, and a run that ended left the runs it had started waiting for nobody. A session now has a scope that the runtime keeps and enforces: open from its first call until it is closed, once, with a record of how and by whom, and a run started inside another one is recorded as its child. It all lives on the card and in code; the model is told about it only in the two cases named under *What it costs*.

* **Open and closed.** A session is *open* while it is heard from within its lease, *lost* once its heartbeat has lapsed, *closed* when its card says it ended, and *gone* when its directory was archived. The card keeps how it ended (`ended`: `complete`, `deadlock`, `hard_cap`, `aborted`, `cancelled`, `orphaned` or `lost`), by whom (`closed_by`: `self`, `parent:<sid>`, `user` or `sweep`) and when (`closed_at`). A closed session cannot be resumed, whatever is left of its files (a process that was killed between marking the card and removing them does not bring it back): its request, response and run state are removed, and `--session <sid>` prints `[JINX_CLOSED] …` and exits `1`. `--peek` and the board say how it ended (`s4700 orphaned (in s47fd)`).
* **Lineage.** A run started inside another one has `parent`, `root`, `depth` (1 for a child) and `via` on its card from the first moment, and its `[JINX_SESSION]` line ends with `parent=<sid> depth=<n>`. JINX finds the parent by itself only on exact evidence: exactly one session is alive and waits for a tool batch (`waiting: tool_calls` on its card; the batch is read from its request file, or from its run state when the host has deleted the request before it runs the batch) in which a `bash_exec` both starts JINX (`jinx.py`, `jinx-cli`, `jinx.cli`) and contains the words of the new task (letters and digits only, case ignored, at least 12 of them). Two candidates, a task too short to be told from other text, or a script that does not show the task give no parent: the run is still registered as an independent project session. The words are looked for in the whole script of the command, not only in the arguments of the launch, so a task that the script keeps in a variable of its own is found too; the price is that a script that holds the same words next to the launch of another task can be taken for the parent of that launch, when it is the only candidate. A caller that knows better says so: `--parent <sid>` (the session must not be closed), or `JINX_PARENT=<sid>` in the environment of the command, which counts only while that session is alive and waits for its tool batch, so a value left behind in a shell links nothing.
* **Unlimited swarm admission.** JINX does not impose a numeric ceiling on child sessions, project-wide sessions or nesting depth. Legacy `protocol.scope`, `limits` card fields and `JINX_MAX_CHILDREN` / `JINX_MAX_DEPTH` / `JINX_MAX_SESSIONS` settings cannot reintroduce a ceiling. The one retained recursion guard refuses an exact repetition of an ancestor's task, because that would otherwise spawn the same task forever; unrelated tasks and siblings are not capped. Each launch still needs a valid live parent when `--parent` is supplied, gets its own session directory and step lock, and is closed with its parent. Launches are serialized by `sessions/.admit.lock` until each new card is durable; the lock has no timeout, so simultaneous fan-out does not skip coordination under load. A refused launch creates nothing and prints one line, `[JINX_REFUSED] <what is wrong, and what to do instead>`, with no `[JINX_SESSION]` line, and exits `3`.
* **One step at a time.** A call takes an operating-system lock, `sessions/<sid>/.step.lock`, before it writes anything to its session and holds it while it advances it, so two calls (a resume made twice, or a command of a batch that resumes the session it runs for) cannot both read one run state and write a successor each. The second prints `[JINX_BUSY] …`, changes nothing and exits `3`. The system releases the lock when its holder dies, and a lock that cannot exist is not held by anybody: the call warns and goes on.
* **Ending.** A run that is ready to exit while runs it started are still open is held back for one round (counted on its card; never in the last round the loop has, so that an exit stays reachable), and the prompt of the next round carries one line: `[scope] Runs you started are still open: s4700 ("Create file child_out.txt con…"). Take each to its end (/jinx --session <id>) before you finish: what is open when this run ends is closed with it.` After that the run ends and closes what is open inside it, and the runs inside those, the deepest first: `orphaned` when the run completed, `cancelled` when it was cut short (an interrupt, a signal, an error). Their request, response and run state are removed and their leases released. A child that was taken to its end first is not touched. One that a call is advancing at that moment is not cut off in the middle of its step, and one that was admitted a moment before its parent closed has no run above it to report to: each of them finds out at its next call, ends there as `orphaned` or `cancelled` like the rest, with the runs inside it, and prints `[JINX_CLOSED] …` (exit `1`). If nobody drives it afterwards, the sweep below closes it.
* **Abandoned runs.** A child that nobody has driven for `max(1 hour, four leases)`, while the run it was started in is not alive either (closed, lapsed or gone), is closed as `lost` by `sweep` when the next session starts; each candidate is asked again under its own step lock, so a child that has been driven (or whose parent has been heard from) since the list was made is left alone. A session that was not started inside another one is not swept: it is archived after seven days, as before.
* **`--close`.** `/jinx --close <sid> [<sid> ...] [--force]` closes the named sessions and the runs inside them without running anything (`cancelled`, by `user`), for the case where nobody is left to end them. A session that is alive, or has a live run inside it, needs `--force`, so that a command typed by mistake does not take a run from its editor; one that has lapsed does not. With `JINX_SESSIONS=0` and no id it closes the one shared run. It prints `[JINX_CLOSED] id=<sid> ended=cancelled [with=<ids>]` and exits `0`, and `1` when it refused or when a session was being advanced and could not be closed (`busy=<ids>`). Like `--peek` and `--export`, it is answered before the self-patch preflight and before the runner is imported.
* **Shared files.** With `JINX_SESSIONS=0` a run started from a tool batch would replace the run that waits for that very batch, because both use the same files. A task is refused (`[JINX_REFUSED]`, exit `3`) while the run in the files waits for a tool batch that it issued less than a lease ago; `--close --force` ends that run so that the task can start (the refusal names it, and it is typed the same way through `/jinx`; `--force` given as an argument along with the task replaces it in one step, as before), an older run is replaced without asking, and a resume is never refused. A run inside a run needs sessions, which is the default.
* **What it costs.** Nothing is added to the system prompt, to the digest or to any request of a session that has no run inside it: its requests are byte for byte what they were, and the extra file work is a lock or two (the step lock of the session, and the admission lock for a launch) and a few card fields. The model reads about scopes in two cases only: the one `[scope]` line above, and the output of a launch of its own that was refused or found busy; no child-count or depth quota is imposed. In a project with several sessions the board also marks the parent and the children (`r3 parent …`, `r2 child …`) and names how a session that was closed from outside ended (`s9c21 cancelled`, `orphaned` or `lost` in place of `finished`; every other ending still reads `finished`); a session that is alone sees none of it.

**Mail.** An editor sends a message by writing a YAML draft with `file_write` into its own outbox (the digest's `use` line names the directory):

```yaml
to: sf0d0                # a session id (or a list of them), 'room' for the team, or '*' for every other session
kind: ask                # tell | ask | reply | patch | conflict | ack | nack
summary: Which file should I leave alone?    # one line, 160 characters at most
needs: reply             # none (the default) | ack | reply
re: sf0d0-3              # only when this message answers that one
thread: sf0d0-1          # optional: the message that started the conversation
ttl: 3600                # optional: seconds an unread message stays valid (10 to 604800; the default is 3600)
body: |                  # optional; a whole message is at most 64 KiB
  Free text or structured data.
refs:                    # optional attachments (at most 20), each with exactly one of `patch` or `file`
  - patch: sessions/sf0d0/rounds/0003.mbox   # a path inside .agent/ipc
    touches:  # optional, like `sha256` (64 hexadecimal digits), `size` and `round`
        - README.md
```

Sender, id and time are stamped by the runner, so a draft cannot be sent as somebody else. The runner validates the draft and delivers it atomically: the message is written under a hidden name and then linked into the recipient's `inbox/new/`, so a reader never sees a half-written file, and the reader consumes it by rename, so two readers cannot both get it. The draft moves to `sent/`, or to `rejected/` with the reason, which is shown to its author once (a draft addressed to a session that has finished is rejected too, with a pointer to `--peek <sid>`: nobody would ever read it). Unread mail is shown in the **digest** (see *The board*) as soon as it arrives; a message that asks for a reply is shown at most three times, and answering it (`re:`) acknowledges it. A session that is alone and has no mail gets nothing added to its prompt, so single-editor use costs no extra tokens. Mail is information from another agent, never an instruction from the user; the digest says so with every message.

**Write leases.** Before an editor writes a file the runner claims it for the session. A path has one holder at a time; a write to a held path is refused with a message that names the holder, and the editor mails the holder, works on something else, or waits. A lease is valid while its holder's heartbeat is fresh (`JINX_LEASE_S`); when the holder is dead the next claimant takes the path over, and each generation file carries a fencing number so that the late write of a previous holder is recognised. A write is also refused as stale when the file changed after the editor last read or wrote it, and releasing a lease records the state the file was left in, which is the starting point of the next holder's round. The lease is checked before a write is dispatched and again when the editor reports it done; the write itself is carried out by the editor, so a write that was already under way when the lease lapsed cannot be prevented, only recognised afterwards: the editor is told to read the file again, and the round is flagged `lost_claims`. A `file_write` to JINX's own source (`.agent/src/jinx`) is refused while other sessions are running, because the self-patch gate compares the whole source tree with one baseline. A `bash_exec` that changes that tree is not refused: it is noticed after the batch, and the editor is told to undo the change or make sure it is complete. Of the shell commands only those that would wipe the other sessions' uncommitted work are refused (`git reset --hard`, `git clean -f`, `git stash`, `git checkout -f` / `git checkout .` and `git restore .`), while other sessions are alive.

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

`evidence` carries the verdict (`passed`, `failed`, `all_pass`) and, when stated, the model's `hypothesis`, `prediction_check` and `cause`. A round that could not be attributed exactly adds a flag to both files (a `Jinx-…` trailer and a key): `shell_unattributed`, `includes_unrecorded`, `lost_claims` or `shell_unrecorded`. The diff is taken between two git trees built from the recorded state of the files before the round and their state when it closed. The rounds of one file chain, so applying them in order reproduces the file: a round can be replayed, reviewed or reverted without touching the repository's history. The checksum is taken over the file with line endings normalised, so a round file that a Windows editor re-saved still verifies, while any other change is detected. The diff has one fixed format, `git diff --binary -M -U3` with `a/` and `b/` prefixes, whatever the person's git settings (`diff.noprefix`, `diff.context`, a textconv filter, `GIT_DIFF_OPTS`), because the format decides whether `git apply` can read it. Text the model wrote is cleaned before it is written (a lone surrogate becomes U+FFFD, control characters leave the subject), so one stray character never costs a round; and a round that changed files but could not be recorded leaves a `NNNN.yaml` with `failed:` and no `.mbox`, which the export names as left out. Building a round file never changes `HEAD`, the real index, a branch or the stash; it only adds unreferenced objects to git's object store, which `git gc` removes.

**Export.** `/jinx --export [<sid> ...] [--out DIR]` collects the round files of the named sessions (every session that is not archived when none is named) in the order the rounds closed into

* `.agent/export/jinx-<sid>.mbox`: the series, one message per round, with a blank line before every `From `, as an mbox requires. `git am --3way` applies it and makes one commit per round (the printed command adds `--keep-cr` when the repository holds CRLF files as they are, see below);
* `.agent/export/jinx-<sid>.yaml`: its record: the sessions, the checksum of the series, whether it applies, the command to apply it, and the record of every round (summary, files, flags, evidence).

A session whose run ends on its own terms (`[JINX_COMPLETE]`, `[JINX_DEADLOCK]` or the hard cap) is exported without being asked, and the runner prints one line for the editor to pass on to the person:

```
[JINX_EXPORT] rounds=4 mbox=.agent/export/jinx-s7f3a.mbox yaml=.agent/export/jinx-s7f3a.yaml apply="git am --3way /home/me/project/.agent/export/jinx-s7f3a.mbox" head=5480bcecc9
```

`head` is the commit the first round began at: apply the series on a checkout of it (another clone, a `git worktree`), or on any commit where the files are unchanged. It is not meant for the working tree the session ran in: that tree already holds the work, uncommitted, and `git am` does not overwrite uncommitted changes (`--export` prints a `note:` then; commit the tree as it is, or apply the series elsewhere). `mbox=` and `yaml=` are relative to the project, but the `apply` command names the `.mbox` by its absolute path, because the checkout it is for does not have `.agent/export/` (`.agent/` is not in git): it runs as printed from any directory on this machine, and on another machine you copy the `.mbox` first and give `git am` the path of the copy. Nothing in the project is touched by the export: whether the series applies to the current `HEAD` is checked on a private copy of the index, the way `git am --3way` would apply it, and the line carries `check=` when the answer is not a plain yes: `already` (`HEAD` holds these changes), `together` (the rounds build on files that other sessions changed first, so they apply only together with theirs; the line adds `all="/jinx --export"`), `no` (the first round that does not apply is named in the `.yaml`; so is a round that `HEAD` holds already, because `git am` stops at a patch that changes nothing and `git am --skip` goes on) or `unknown` (the check could not run). A diff is made from the bytes of the files, so it carries CR line endings where a file has them; the check reads it both ways, and the command has `--keep-cr` only when `HEAD` needs it (CRLF files committed as they are): in an LF repository whose checkouts are converted (`core.autocrlf=true`) plain `git am` is the right command. A round that cannot be passed on is left out, named in the `.yaml` and counted in `skipped=N`: its `.mbox` no longer matches the checksum in its `.yaml`, it could not be recorded, or an older JINX wrote it as a `.patch`. So `check=yes skipped=1` is a series that applies but is not complete. The files are named after the session (`jinx-s7f3a`), after up to three sessions joined by `-`, or `jinx-all` when more are collected; the command exits `1` when a round was left out or the series does not apply (`check=no` or `unknown`), and `0` otherwise.

**Shell commands.** A `bash_exec` changes files without saying which. Around every batch that contains one, the runner compares the working tree before and after and attributes the new changes to the round that ran the command. When another session's shell batch overlapped in time, only the files the script names are attributed and the rest is listed as `shell_unattributed`. A change to a file that another session holds gives the editor a conflict note and the holder a `conflict` message, except for a pure append (a log line, a list item), which is not a conflict.

**Synchronisation.** Mail and leases need nothing but the file system. A file is written completely under a hidden temporary name (`.<pid>.<random>.tmp`; leftovers older than ten minutes are swept) and then renamed or hard-linked to its final name, and a message is consumed by rename, so no process ever holds a lock across a wait. The self-patch baseline is a shared file protected by `filelock.FileLock` at `.agent/.selfpatch.lock`; the shared wrapper also exposes `AsyncFileLock` for async integrations. In the default scoped-learning mode, session, project, core and index-shard YAML files under `.agent/lessons/` are each protected by their own sibling `.lock` file; writes are atomic and a contended update is skipped rather than performed without the lock. The legacy single ledger (`.agent/lessons.yaml`, lock `.agent/lessons.yaml.lock`) is updated only when `JINX_SCOPED_LESSONS=0`; in scoped mode it is a compatibility read source, not the destination for new lessons. The operating system releases these locks when their holder dies, so there is no stale lock to break. A lesson-file lock has a 5 s acquisition timeout and the self-patch baseline lock has a 30 s timeout; if another session holds the lock for the whole interval, that update/check is deferred and never run unlocked. A lock that cannot be created or acquired (for example, because the lock file is inaccessible or the filesystem does not support locking) is treated as unavailable: JINX refuses the protected state transition instead of proceeding unlocked. The step lock of a session (`sessions/<sid>/.step.lock`, held for the length of one call; see *Runs inside runs*) is of the same kind and is treated the same way: a call that finds it held does not wait and stops with `[JINX_BUSY]`. The admission lock of the sessions folder (`sessions/.admit.lock`, held until a launch has published its card) is of the same kind too: every concurrent launcher waits without a timeout for its turn, so a burst cannot bypass roster coordination. A file system without hard links (some network and FAT shares) gets a copy in place of the link, and then a lease generation can be seen half written for the length of one small write; a reader treats an unreadable generation as a lease that nobody holds.

**Known limits.**
* A shell command is *noticed*, not *blocked*: leases protect `file_write`, not `bash_exec`. Two shell commands (or a shell command and a `file_write`) that rewrite one file at the same moment can lose an update: the later write wins, as it would without JINX. The overlap is reported (a conflict note, `shell_unattributed` in the round files), but JINX cannot give the lost text back.
* Fencing detects, it does not prevent: the editor performs the write, so a write that began before a lease lapsed can still land after the next holder took the path (see *Write leases*).
* All runs use the same file-based YAML transport and session lifecycle.
* Sub-agents of one editor process cannot be told apart by the runtime (they share the process and its environment), so each of them keeps using its own `--session <id>`. A model that ignores the printed `resume=` command and calls bare from such a process is refused when two of those sessions are unfinished; with only one of them it would get that one.
* A session that was abandoned (its editor gave up) stays "unfinished" until it is archived, and keeps the editor that started it from being recognised bare; its id still works. `--close <sid> --force` ends it at once; a run that was started inside another one is closed with its parent, or as `lost` when nobody has driven it for long (*Runs inside runs*).
* A run inside a run is linked to its parent only when it is told (`--parent`, `JINX_PARENT`) or when the parent's pending batch shows both a JINX launch and the words of the task. A launch that a script assembles while it runs, from a variable or a file, shows neither, so it is an ordinary unlinked session: there is no numeric project-session ceiling, but it is not closed with the run that caused it, and the depth and loop checks do not see it. `--close` still ends it directly. The words of the task are looked for in the whole script, not only in the arguments of the launch (so a task that the script keeps in a variable of its own is found), and the price is that a script that holds the same words next to the launch of another task can be taken for the parent of that launch when it is the only candidate. A script that starts JINX for its own purposes should pass `JINX_PARENT`; it is used before any guess.
* Closing a scope is bookkeeping, not isolation: it removes the files of the run and releases its leases, but it does not kill a process that the run started (a shell command that is still going), and the files that run wrote stay in the working tree. The step lock keeps two calls from advancing one session at the same moment; it does not say which editor should drive it, so two editors that take turns on one session still answer each other's requests, as before.
* `--peek` shows text diffs; a binary file is reported as changed. The round in progress is compared with the state the session recorded when it took each file, so what another process did to that file in the meantime appears in the comparison too.
* Leases bind only JINX sessions. A person editing in an IDE is not stopped by one, and what such an edit changes inside a round is reported as `includes_unrecorded` instead of being hidden.
* Round files need the project root to be the top of a git working tree. In a subdirectory of a repository, or outside git, leases and mail still work, but no round files are written and there is nothing to export.
* Round files record the working tree, not intentions: a session that loses its lease mid-round gets a round flagged with `lost_claims`.
* A shell command that changes files *and* commits them in the same command (`sed -i … && git commit -am …`) leaves no uncommitted difference for JINX to compare, so its change is in the history but not in the round files. A commit made by a command of its own, after the edits, loses nothing.
* A round file is evidence, not a guarantee: the series of a session applies to the `head` it names, and to a later `HEAD` only while the files it changes are unchanged, or while `git am --3way` can merge them (it merges on the blobs a patch names, which only the repository the session ran in is sure to have); `--export` says which it found (`check=`).

---

## 1.4 Operational Commands and Runtime Surfaces

The editor-facing `/jinx` skill is a launch adapter; the commands below are the runtime interface behind it. They are handled before a normal cognitive-loop step when applicable, so administrative inspection does not accidentally start a new task.

| Command | Purpose and operational notes |
| :--- | :--- |
| `/jinx --peek` / `/jinx --peek --all` | Show the compact session board, or every active, silent and finished session. |
| `/jinx --peek <sid> [--diff] [--full]` | Inspect one session's rounds and changes. `--diff` includes the actual patch content; `--full` lifts ordinary line limits but the output remains bounded. This operation is read-only. |
| `/jinx --export [<sid> ...] [--out DIR]` | Collect completed session rounds into a `.mbox` plus a YAML manifest under `.agent/export/` by default. It does not modify the working tree; `git am --3way` can apply the exported series. |
| `/jinx --close <sid> [...] [--force]` | Close sessions and their nested runs without starting a task. A live session requires `--force`; this is an explicit cancellation, not a successful completion. |
| `/jinx --wait [--for MSGID] [--from SID] [--kind any\|tell\|ask\|reply]` | Wait for matching session mail without a hand-written polling loop. `--timeout 0` means wait indefinitely; `--poll` / `--interval` controls the polling interval. Waiting requires sessions to be enabled. |
| `/jinx --skills <subcommand>` | Inspect and administer the shared project-skill preparation registry; see the skill lifecycle below. |
| `/jinx --knowledge <subcommand>` | Query or update the shared project knowledge store; see §4b. |

For `--wait`, `--ack` consumes the matched message and clears the corresponding await entry; `--no-ack` leaves it unread. `--remind` enables bounded reminders to live recipients. `--close-finished` may terminalize an await when its target session has ended, but a terminal no-reply is explicitly **not** approval. `--wait` is unavailable with `JINX_SESSIONS=0`.

The skill registry is accessed through these commands (the output is YAML):

```bash
python .agent/jinx.py --skills status
python .agent/jinx.py --skills status <skill-name>
python .agent/jinx.py --skills inspect <skill-name>
python .agent/jinx.py --skills claim <skill-name> --agent <session-id>
python .agent/jinx.py --skills complete <skill-name> --agent <session-id> --evidence .agent/skill-evidence/<skill-name>.yaml
python .agent/jinx.py --skills abandon <skill-name> --agent <session-id> --reason "reason"
python .agent/jinx.py --skills path
```

`claim` supports `--source existing|user|downloaded|created|bundled|unknown`, an optional `--path`, and a bounded `--lease` in seconds (default 1,800; minimum 60; maximum 3,600). A claim is an exclusive preparation lease, not permission to skip the audit. `complete` accepts a YAML evidence document that enumerates every inspected file and reports nine mandatory checks: `purpose_preserved`, `task_agnostic`, `jinx_workflow_compatible`, `multi_agent_safe`, `portable_paths_and_commands`, `references_reviewed`, `scripts_safety_reviewed`, `context_efficient` and `side_effects_safe`. The registry independently validates the report and the current tree; the inspected tree is limited to 400 files and 12 MiB, and symlinks or non-regular entries are refused. `.git`, `__pycache__`, `.venv` and `node_modules` are excluded from the fingerprinted tree. `abandon` releases the preparation claim with an auditable reason. The registry is runtime-owned: do not hand-edit `.agent/skills.yaml`.

The shared knowledge commands are separate from a normal run and persist to `.agent/knowledge/store.yaml` by default:

```bash
python .agent/jinx.py --knowledge path
python .agent/jinx.py --knowledge stats
python .agent/jinx.py --knowledge search "session recovery" --project agent --component ipc --yaml
python .agent/jinx.py --knowledge get <record-id>
python .agent/jinx.py --knowledge render "YAML IPC recovery" --limit 8 --budget 1800
python .agent/jinx.py --knowledge apply --file .agent/knowledge/updates.yaml --yaml
```

`search` accepts repeatable `--type`, `--status` and `--tag` filters as well as `--project`, `--component` and `--limit`. `render` previews the bounded knowledge block that would be injected for a task; it does not change the store. `apply` reads a YAML list of operations from `--file` (or standard input when `--file -`), validates each operation, and reports rejected operations without silently discarding the existing store. The supported operation families are `upsert`, `confirm`, `link`, `supersede`, `revise`, `retract`, `resolve` and `archive`; `add` and `record` alias `upsert`, `relate` aliases `link`, `revision` aliases `revise`, and `resolve_conflict` aliases `resolve`.

---

## 2. Cognitive Loop Execution Protocol

The JINX runtime is governed by an iterative loop executed in discrete phases. Standard state properties are preserved across iterations via `JINX.yaml`.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {"darkMode": true, "background": "#0d1117", "primaryColor": "#21262d", "primaryTextColor": "#e6edf3", "primaryBorderColor": "#8b949e", "lineColor": "#8b949e", "textColor": "#e6edf3", "edgeLabelBackground": "#161b22", "mainBkg": "#21262d", "nodeBorder": "#8b949e", "nodeTextColor": "#e6edf3"}}}%%
flowchart LR
    classDef sub fill:#161b22,stroke:#30363d,stroke-dasharray: 3 3,color:#c9d1d9;
    classDef fail fill:#442326,stroke:#f85149,color:#ff7b72;
    classDef pass fill:#1f3b23,stroke:#56d364,color:#85e89d;

    subgraph P1["Phase I: Scope Intake"]
        A["1. Context & Boundary Parsing"]:::sub --> B["2. Write Scope to state.facts"]:::sub
    end
    style P1 fill:#0d1117,stroke:#30363d,color:#e6edf3

    subgraph P2["Phase II: Hypothesis Generation"]
        C["3. Register Failure History"]:::sub --> D["4. Evaluate Divergent Strategies"]:::sub
    end
    style P2 fill:#0d1117,stroke:#30363d,color:#e6edf3

    subgraph P3["Phase III: Breaker Testing"]
        E["5. Run Boundary Verification"]:::sub --> F["6. Populate requirements Schema"]:::sub
    end
    style P3 fill:#0d1117,stroke:#30363d,color:#e6edf3

    subgraph P4["Phase IV: Evaluation & Exit"]
        G{"7. Check Loop Convergence"}:::sub
        G -->|All Pass| H["Success Exit"]:::pass
        G -->|Failed Approaches >= 3| I["Deadlock Trigger"]:::fail
        G -->|Rounds >= terminal cap| J["Terminal Cap Trigger"]:::fail
    end
    style P4 fill:#0d1117,stroke:#30363d,color:#e6edf3

    B --> C
    D --> E
    F --> G
```

### Execution Phases

1. **Phase I: Scope Definition & Intake**
   Before starting file mutations, JINX parses the workspace environment and sets the boundaries of the target task. The validated context is written directly to the `state.facts` list in the configuration manifest `JINX.yaml`.

2. **Phase II: Hypothesis Generation & Divergence**
   If a previous round fails, JINX registers the failure reasons under `state.scores`. In subsequent rounds, JINX evaluates alternative strategies, optionally describing each strategy as an `approach_graph` knowledge graph so that deadlock detection can distinguish genuinely different strategies from superficial rewording. Repeating identical approaches without modification is blocked by protocol rules.

3. **Phase III: Boundary Verification (Breaker Testing)**
   For each strategy, a boundary-testing step ("Breaker Test") must be run. The implementation must be verified against edge cases, exceptional inputs, or performance bounds. The scoring criteria are structured in a binary schema (true/false) under `state.scores[].requirements`.

4. **Phase IV: Multi-Criteria Convergence & Exit**
   After each round, JINX updates the metrics and checks for exit or deadlock conditions:
   * **Exit Condition** (`check_exit`): the current round must be `>=` the round count in force (see *Adaptive round count* below), at least 2 score entries must exist, and the **latest** entry must have `all_pass: true`. Once 4 or more entries exist, the best `pass_count` of the last 3 rounds must not exceed the best `pass_count` of everything before them — a still-improving loop is not allowed to exit. The runner additionally refuses an exit from a *dead round* (below).
   * **Deadlock Condition**: the round controller waits until the round floor and recognizes a failure only after a requirement has failed across at least **3 semantically distinct strategy clusters**. The model may also declare `deadlock: true` itself (a blocker only the user can remove), but such a claim counts only from the round floor on: an earlier claim is refused, its flag is cleared and the model is told, because "deadlock" is the cheapest way for a tired model to stop.
   * **Rolling checkpoint and terminal cap.** `HARD_CAP=40` is the first rolling checkpoint, not the terminal limit. If work remains at a checkpoint, the runner advances the next checkpoint by `max(10, checkpoint // 4)` without moving the immutable terminal cap. The default terminal cap is `FINAL_HARD_CAP=120` (`JINX_FINAL_HARD_CAP`); the runner may raise it further when the configured minimum-round floor plus the bounded dead-round and confirmation reserves requires additional room. Reaching the terminal cap exits with status `2` after IPC cleanup. A checkpoint extension is not a failed run and does not itself terminate the session.
   * **Tool Depth Cap**: a single round may chain at most 20 tool calls (`TOOL_DEPTH_CAP`). On breach JINX injects a recovery instruction and issues one final `llm_generate` with `tools: []`, forcing a state block instead of a truncation.

   `loop.min` is resolved from `protocol.loop.min` in `JINX.yaml` (default **10**) or the `--min` CLI override, and is re-resolved after every round, so a protocol change emitted by the model takes effect mid-session — upward only, as described next. A `protocol` section is merged into the manifest only after the whole state block has validated, and a new task discards the sizing the previous task's model wrote (a value a person configured is kept), so a count sized for one question never leaks into the next. Legacy `protocol.scope` values may remain in older manifests, but they are ignored; child-session count, project-session count and nesting depth are not sized by the model.

   **Adaptive round count.** How many rounds the loop requires is recomputed after every round, from the model's own sizing and from what the runner itself observed, and it **only ever goes up**: a model that is tired or hurried has no way to make the loop shorter, which is the one direction in which laziness pays. The label of every round prompt (`ROUND n (at least m rounds ...)`) shows the count in force.
   * **Sizing.** The model sizes the loop with `protocol.loop.min`. Until it does, the default (**10**) applies. The first value it sends in round 1 or 2 is taken as sent (a one-line question does not need ten rounds); afterwards a value can only raise the count, and a first value sent later than round 2 cannot go below the configured or default count. Values are clamped to `[2, HARD_CAP - 1]`. `--min N` pins the sizing to exactly `N`; the rules below still apply on top of it.
   * **Dead rounds.** A round is *dead* when work was due and none was done: after a failed round, nothing new was run, edited or read (the same commands returning the same results count as nothing); after a pass that followed a failure, no command at all was run. A dead round adds one round to the count (at most `DEAD_ROUND_CAP` = 4) and cannot end the run; past the cap it is tolerated, so a task with nothing left to run can still finish.
   * **Confirming round.** A pass right after a failed round has to be re-verified by one more round (`CONFIRM_ROUNDS` = 1) before it can end the run. It applies to an exit only, never to the deadlock floor: a run that keeps failing must not be able to push a deadlock out of reach.
   * **Repeats.** The same tool call returning the same result 3 times gets a `REPEATED CALL` notice appended to those very results (at 5 it forbids the call until something it depends on changed), and the same `approach` restated with no further requirement passing gets a `REPEATED ATTEMPT` note in the next prompt. The wording escalates with the streak and only ever asks for a *different* approach; no notice offers a way to stop.
   * The notices are advice; the counts are enforced by the runner. Dead-round and confirmation reserves can raise the terminal floor, while rolling checkpoints keep long-running tasks observable. A model that ignores every notice still reaches the immutable terminal cap.

### Cognitive Loop Control Flow

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {"darkMode": true, "background": "#0d1117", "primaryColor": "#21262d", "primaryTextColor": "#e6edf3", "primaryBorderColor": "#8b949e", "lineColor": "#8b949e", "textColor": "#e6edf3", "edgeLabelBackground": "#161b22", "mainBkg": "#21262d", "nodeBorder": "#8b949e", "nodeTextColor": "#e6edf3"}}}%%
flowchart TD
    classDef start fill:#161b22,stroke:#8b949e,stroke-width:2px,color:#e6edf3;
    classDef process fill:#21262d,stroke:#30363d,stroke-width:2px,color:#c9d1d9;
    classDef decision fill:#161b22,stroke:#30363d,stroke-width:2px,color:#c9d1d9;
    classDef success fill:#1f3b23,stroke:#56d364,stroke-width:2px,color:#85e89d;
    classDef danger fill:#442326,stroke:#f85149,color:#ff7b72;

    A["LLM Response Text"]:::start --> B["parse_state_block()"]:::process
    B --> C{"Scan fenced yaml/yml blocks<br/>(last match first)"}:::decision
    C -->|"Candidate is a dict"| D{"Has a 'state:' mapping<br/>OR a strong marker key?<br/>(scores, facts, debt,<br/>exit_ready, deadlock)"}:::decision
    D -->|"Yes"| E["Return parsed dict (update)"]:::process
    D -->|"No"| C
    C -->|"No match parses"| F["Return None<br/>(state unchanged)"]:::danger

    E --> G["merge_state(jinx, update)"]:::process
    G --> H{"Normalize verdict/detail,<br/>drop nulls,<br/>StateBlock.model_validate()"}:::decision
    H -->|"No (ValidationError)"| I["Reject update,<br/>return existing jinx"]:::danger
    H -->|"Yes (OK)"| J["model_dump(exclude_none=True)<br/>→ validated_dict"]:::process
    J --> K{"key in update<br/>AND key in validated_dict?"}:::decision
    K -->|"Yes"| L["s[key] = validated_dict[key]"]:::process
    K -->|"No (null or missing)"| M["Preserve existing s[key]"]:::process
    L --> N["Prune prior_failure<br/>from scores[:-5] when >5 entries"]:::process
    M --> N
    N --> O["write_jinx(jinx)"]:::process

    O --> P["check_exit()"]:::process
    O --> Q["_round_verdict()"]:::process
    Q --> R["_are_approaches_similar()<br/>0.5*node Jaccard + 0.5*edge Jaccard >= 0.7"]:::process
    R --> S{"≥ 3 distinct<br/>clusters per req?"}:::decision
    S -->|"Yes"| T["Deadlock → cleanup + exit"]:::danger
    S -->|"No"| U["rnd += 1, issue next request"]:::success
```

`task` and `open` are deliberately **excluded** from the strong-marker set: they are common English words, and treating them as evidence would make the parser hijack unrelated YAML examples embedded in the model's reasoning.

### Cognitive Process Sequence Flow

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {"darkMode": true, "background": "#0d1117", "primaryColor": "#21262d", "primaryTextColor": "#e6edf3", "primaryBorderColor": "#8b949e", "lineColor": "#8b949e", "textColor": "#e6edf3", "edgeLabelBackground": "#161b22", "actorBkg": "#21262d", "actorBorder": "#30363d", "actorTextColor": "#c9d1d9", "actorLineColor": "#30363d", "signalColor": "#8b949e", "signalTextColor": "#c9d1d9", "noteBkgColor": "#161b22", "noteBorderColor": "#30363d", "noteTextColor": "#c9d1d9", "labelBoxBkgColor": "#21262d", "labelBoxBorderColor": "#30363d", "labelTextColor": "#c9d1d9", "loopTextColor": "#c9d1d9", "activationBkgColor": "#21262d", "activationBorderColor": "#30363d"}}}%%
sequenceDiagram
    participant Host as Host Editor (Agent Runtime)
    participant CLI as cli.py
    participant Runner as runner.py (run_file_ipc)
    participant State as state.py / JINX.yaml
    participant IPC as .agent/jinx_*.yaml

    Host->>CLI: /jinx "[task]"
    CLI->>Runner: run(task, min_override)
    Runner->>State: read_jinx() then _init_new_session(task)
    Runner->>IPC: write request (llm_generate) + run_state (rnd=1, depth=0)
    Runner-->>Host: stdout [JINX_WAITING], exit 0

    loop Host re-invokes the entrypoint with no task argument
        Host->>CLI: /jinx
        CLI->>Runner: run(None, ...) — resume path
        Runner->>IPC: read jinx_run_state.yaml (rnd, tool_depth, waiting_for, history)

        alt jinx_response.yaml absent
            Runner->>Runner: _is_run_state_stale()?
            alt stale beyond JINX_BACKGROUND_WAIT_TIMEOUT
                Runner->>IPC: reissue same request with retry=true
            else still within window
                Runner-->>Host: exit 1 — awaiting editor
            end
        else response present
            Runner->>IPC: read + unlink jinx_response.yaml
                alt waiting_for = llm_generate
                    Runner->>Runner: split text / tool_use / malformed blocks
                    alt tool_use blocks present
                        Runner->>IPC: write request (tool_calls, tool_depth+1)
                    else pure text turn
                        Runner->>State: merge_state + write_jinx
                        alt exit_ready, check_exit() at the adaptive count, round not dead
                            Runner-->>Host: [JINX_COMPLETE], cleanup, exit 0
                        else _round_verdict() recognizes a new strategy deadlock or an eligible model claim
                            Runner-->>Host: [JINX_DEADLOCK], cleanup, exit 0
                        else rnd + 1 >= terminal_cap (default 120)
                            Runner-->>Host: cleanup, exit 2
                        else continue
                            Runner->>IPC: write next request (llm_generate)
                        end
                    end
            else waiting_for = tool_calls
                alt tool_depth >= TOOL_DEPTH_CAP (20)
                    Runner->>IPC: write llm_generate request with tools=[]
                else below cap
                    Runner->>IPC: write next llm_generate request
                end
            end
        end
    end
```

---

## 3. State Manifest Specification (`JINX.yaml`)

All cognitive progress, failure logs, tasks, and loop settings are serialized to `JINX.yaml`, located in the isolated `.agent` workspace folder. This structure keeps state metadata out of the project repository root.

```yaml
id: JINX
protocol:
  loop:
    min: 10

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
      approach_graph:            # optional — enables semantic deadlock clustering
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
  lessons:                    # optional durable rules; default writes go to .agent/lessons/ (legacy path: JINX_SCOPED_LESSONS=0)
    - text: "verify the parse before writing a state block"
      kind: rule
      evidence: "an unquoted ':' silently discarded a whole round"
  exit_ready: false
  deadlock: false
```

`lessons` is the only field here that is **not** stored in `JINX.yaml`. It is
routed to the lesson subsystem described in §4a.1. In the default scoped mode,
new entries are stored under `.agent/lessons/`; the older
`.agent/lessons.yaml` is still read for compatibility, but it is not silently
migrated, renamed or deleted. Set `JINX_SCOPED_LESSONS=0` to select the legacy
single-ledger write path.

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

Both are auto-normalized to the full schema (`requirements: {task_complete: <bool>}`, `pass_count`, `all_pass`, `approach`) before Pydantic validation, so a terse model reply can never be rejected. `round` defaults to `0` and `approach` to `"unspecified"`; `task`, `facts`, `debt`, and `open` are replaced wholesale by whatever the model sends, while `None`-valued keys are ignored so partial updates preserve the rest of the manifest.

`scores` is the exception: it is **merged by round number** rather than replaced (`merge_scores`). An entry whose `round` already exists replaces that stored entry, and rounds absent from the reply are preserved on disk. The model therefore only has to send the current round, while a full re-send remains valid and simply overwrites in place. Merged order is ascending by `round`, and entries without an integer `round` are keyed positionally so they survive the round trip. This removes the previous failure mode where a reply that omitted a round silently deleted it, and it is what lets the prompt stop demanding a full history echo every round.

Two working lists are kept bounded on write. Near-duplicate entries in `facts`, `debt`, and `open` collapse into one — comparison ignores case, punctuation, and whitespace, so `"Doesn't work."` and `"doesnt work"` are the same fact — and `facts` is capped at `JINX_FACTS_CAP` (default **60**) with the oldest entries dropped first, because that list is re-sent every round and is otherwise the dominant per-round cost. Facts stay *replaced* rather than accumulated, so the model can still retract a belief it has since disproved.

When a state block fails validation the previous state is kept and the reason is appended to the next round's prompt instead of being logged and discarded. A rejected block now tells the model that its block was rejected, what the validation error was, and the usual causes (an unquoted `:` or `#` inside a scalar, a tab used for indentation, a key nested one level too deep) — silent rejection previously looked identical to a model that had simply done nothing.

---

## 4. Codebase Component Inventory

The JINX runtime is comprised of the following Python components located in `.agent/` (with core package files under `.agent/src/jinx/`):

* **`jinx.py`** (Entrypoint Bootstrapper, located in `.agent/`):
  Serves as the execution entrypoint. It prepends `.agent/src` to `sys.path` so `import jinx` resolves without a global install, then delegates to the command line parser. Includes an automatic dependency bootstrapper that checks installed versions and installs or upgrades dependencies below the supported minimums (`pydantic>=2.14.4`, `pyyaml>=6.0.4`, `filelock>=4.3.3`) via `sys.executable -m pip` when missing or outdated, exiting `1` with a manual-install hint on failure. A call made through the editor's command starts with `--via /jinx` (the name JINX tells the editor to call it by, kept in `JINX_CMD`) and carries its words in one piece, on stdin (`--stdin`) or after `--args`: either options of JINX (`--session s7f3a`, `--peek`, or nothing at all, which goes on) or the message that starts a run, so that no shell quoting touches the message; such a call always exits `0`, and a code that is not `0` is printed as `[JINX_EXIT] <code>` instead (a command that fails is shown to the model as a failure, not as what JINX printed). `--peek`, `--export` and `--close` are answered here, before the self-patch preflight and before the runner is imported: `--peek` only reads, `--export` reads the round files and writes nothing but its own output (`.agent/export/`, or the folder of `--out`), and `--close` writes only the cards and the files of the sessions it closes.
* **`cli.py`** (Argument Parser):
  Parses positional task text and runtime options, including `--min`, `--session`, `--join`, `--parent`, `--split-worker`, `--peek`, `--export`, `--close` and `--wait`. The option definitions for each administrative mode live with their owner (`team.add_peek_arguments`, `export.add_export_arguments`, `scope.add_close_arguments`, `wait.add_wait_arguments`); `cli.py` composes those definitions instead of maintaining a second copy. Administrative commands are routed before a cognitive-loop transition; skill-registry and knowledge-store commands are dispatched by the bootstrap entrypoint in `jinx.py`. There is one supported transport: file-based block-style YAML IPC, with per-session paths when sessions are enabled. A refused launch (`[JINX_REFUSED]`) or busy session (`[JINX_BUSY]`) exits `3`; resuming a closed session (`[JINX_CLOSED]`) exits `1`. Each call advances one session under its step lock. Logging uses `stderr`, leaving the IPC channel clean. A bare invocation is a resume and is legal only when a run-state file exists and the runtime can resolve the caller's session.
* **`runner.py`** (Orchestrator):
  Implements the single file-based YAML IPC state machine. Key responsibilities:
  * `run_file_ipc` — the default single-step state machine: resume detection, stale-wait recovery, response dispatch, and round advancement.
  * `run` — enters the single file-based YAML IPC state machine.
  * `parse_state_block` — extracts the last valid block-style YAML state block from markdown fences. The language tag may be `yaml`, `yml`, or omitted; other format labels and flow-style mappings/sequences are rejected.
  * `check_exit` / `_round_verdict` / `_deadlock_signature` / `_are_approaches_similar` — convergence and semantic-clustering logic.
  * `_declared_base` / `_round_floors` / `_close_round` / `_round_verdict` / `_finish_round` / `_record_tool_results` — the adaptive round count (sizing ratchet, dead rounds, confirming round, deadlock gate, repeated-call memory), owned by the same runner so protocol rules cannot drift apart.
  * `Yaml` — isolated `SafeDumper` with a block-scalar-aware string presenter plus atomic temp-file writes; `HARD_CAP` first checkpoint (40), terminal cap (`FINAL_HARD_CAP`, default 120), and `TOOL_DEPTH_CAP` (20) guard rails; signal handlers for IPC cleanup.
* **`state.py`** (Serialization Layer):
  Handles all file operations for the manifest `JINX.yaml`:
  * **Dynamic Path Resolution**: the three-tier `JINX_PATH` / dev-path / upward-walk lookup described in §3.
  * **Hardened Models**: Pydantic schemas `GraphNode`, `GraphEdge`, `ApproachGraph`, `ScoreEntry`, and `StateBlock` built with fault-tolerant defaults so a partially emitted block never raises or drops state.
  * **Atomic Writes**: `atomic_write_yaml` is the canonical block-YAML document writer for `JINX.yaml` and related stores. All persistence layers share the low-level cross-platform atomic replacement primitive in `fileops.replace_file`; the runner retains its specialized model-facing YAML dumper but uses the same replacement primitive.
  * **Format Normalization**: `_normalize_score_entry` / `_normalize_state_update` convert the simplified `verdict`/`detail` shape and drop `None` values before validation.
* **`tools.py`** (Tool Schema Registry):
  Returns the declarative tool schemas (`file_read` with optional `start_line`/`end_line`, `bash_exec`, `file_write`; `file_read` is declared first to match the per-round preflight gate) shipped in every `llm_generate` request. It performs no I/O.
* **`learning.py`** (Legacy Single-File Lesson Ledger and Compatibility Backend):
  Implements the legacy single-file lesson ledger and its compatibility helpers. `facts`/`debt`/`open` are per-run working memory and are deliberately bounded, while durable lessons survive task boundaries. In the default `JINX_SCOPED_LESSONS=1` mode, the `memory.py` facade delegates new writes and outcome feedback to `scoped_learning.py`; existing `.agent/lessons.yaml` entries remain a compatibility source for prompt rendering. Setting `JINX_SCOPED_LESSONS=0` selects this module's original single-ledger write path (`JINX_LESSONS_PATH`). Key responsibilities:
  * `add_lessons` — additive and deduplicating: a re-stated rule increments a `seen` counter instead of appending a copy, so a model that restates its rules every round cannot grow the file. Bounded by `JINX_LESSONS_CAP`.
  * `render_lessons` — injects a bounded `LEARNED RULES` block. Bounded by **both** a count (`JINX_LESSONS_INJECT_LIMIT`) and a character budget (`JINX_LESSONS_BUDGET_CHARS`), because characters are what actually cost tokens. Returns the keys of the lessons shown, which is what makes credit assignment possible.
  * `record_outcome` — each round credits or blames the lessons it was actually shown, by whether that round passed. A rule that keeps failing sinks and stops being injected, so the store self-prunes instead of growing. Without this the ledger would be a write-only log.
* **`selfpatch.py`** (Gated Self-Patching):
  Lets JINX edit its own code without letting it remove its own brakes. `file_write` accepts a bare string path, so the model has always been able to rewrite `.agent/src/jinx/*.py` — and has, which is how this repository's own release work happens. Nothing used to check whether the result still worked. This module adds that check:
  * **Protect, compile and roll back** — `capture_baseline` copies the source tree, `baseline_changed` diffs it, and `restore_baseline` reverts. After a framework-source edit, the gate runs two fast checks: `compileall`, and an import of every module in a child interpreter (with a bytecode cache of its own, so what is checked is what is on disk). A syntax error, a missing import or an exception at load time is reverted and reported to the model. Functional tests are selected and run by the editor CLI for the task at hand, so JINX does not repeat a project suite. The baseline lives for the whole run, not one round: it is captured when the run starts, kept while a round changes nothing, and re-captured after a structurally valid edit is adopted. It is dropped on a clean finish, and deliberately **kept** on an error exit, because that is what lets the next invocation repair the damage.
  * **Bootstrap preflight** — the same check runs once more in `.agent/jinx.py` before JINX is imported, loading `selfpatch.py` directly from its path. Without this, a self-edit that leaves a syntax error would stop the framework from starting at all, and the gate designed to catch exactly that would be unable to run. With no baseline on disk there is nothing to compare against, so a broken tree fails loudly instead of being silently overwritten.
  * **Brake protection** — `guard_tool_call` refuses a write that would redefine `merge_state`, `StateBlock`, `atomic_write_yaml`, `_resolve_jinx_path`, `_apply_protocol`, `check_exit`, `_deadlock_signature`, `_resolve_min_rounds`, `_handle_llm_response`, the exit-decision helpers (`_scores_of`, `_loop_of`), the adaptive round-count helpers and constants, or `SYSTEM_PROMPT`, `RUNTIME_CONTEXT_ROUTER`, the model-request/context-digest builders (`_request_messages`, `_runtime_system_prompt`, `_write_llm_request_no_tools`, `digest_message`, `swarm_context`, `_bound_swarm_context`), and treats `selfpatch.py`, `learning.py`, `scope.py`, `skill_registry.py` and `context.py` as wholly off limits. Refusal happens **before** dispatch, not after, so the model is told it was refused instead of concluding verification is broken. Protection compares the *bodies* of those definitions against what is on disk, not merely their presence, so rewriting a whole protected file is allowed as long as the brake itself is byte-identical. Weakening, rewriting or deleting a brake is refused, and so are the sneakier variants: appending a second definition that shadows the protected one at import time, or editing the file through `bash_exec`, which never passes the guard at all. The gate therefore re-runs the same comparison against the on-disk files and the baseline *before* verification, and a brake touched that way is rolled back without being tested: a green suite cannot justify changing the code that decides what a green suite means.
* **`mail.py`** (Office: Mail, Leases, Round Files):
  The coordination layer for several sessions, using the standard library, PyYAML, Pydantic and `filelock`. Key responsibilities:
  * `Office` / `Session` — presence cards with heartbeats, per-session inbox and outbox, atomic publish-by-link and consume-by-rename delivery, a validated `Mail` schema, and the digest shown to the model: the board (`peer_line`, a snapshot of what concerns the reader, the `news` that differ from what was last shown) and unread mail.
  * `claim` / `release` — exclusive write leases on paths, as numbered generation files with fencing and dead-owner takeover.
  * `Round` — remembers what each file contained when it was claimed, refuses stale writes, and on close writes `rounds/NNNN.mbox` and `rounds/NNNN.yaml` from two git trees made with a private index (`snapshot_tree`, `tree_from_entries`, `round_diff`, `make_round_mbox`, `write_round`; `checksum`, `split_mbox` and `read_record` read them back), so building a round file never touches `HEAD`, the real index or the stash.
* **`identity.py`** (Which Editor Is Calling):
  Fingerprints the editor above a JINX process (its ancestors and a few terminal/window environment variables, from `/proc` or `ps`), `refine`s a session's marks across calls and `identify`s the caller among the unfinished sessions under the strict rule of §1.3. It never raises: no fingerprint just means the explicit `--session <id>`.
* **`team.py`** (Looking at Other Sessions):
  `--peek` (`board`, `status`, `rounds_of` over the round files, `in_progress`), the briefing of a helper that joins a session (`briefing`), and `swarm_context`, a compact live snapshot injected at every round start when room peers exist. It shows the shared mission, live roster, each worker’s assigned task/files and the durable split-queue progress, while leaving every transcript and run state private. Read-only, bounded output.
* **`export.py`** (Rounds as One `.mbox`):
  `jinx.py --export` and the automatic export at the end of a run. `find_rounds` reads the `.mbox`/`.yaml` pairs of the chosen sessions and drops, with the reason, any whose checksum no longer matches, that could not be recorded or that an older JINX wrote, `check_series` tries the series on a private copy of the index the way `git am --3way` applies it, as written and without CR line endings (`yes`, `already`, `no`, and `together` when the rounds of other sessions are needed too), `build` writes `.agent/export/jinx-<sid>.mbox` and `.yaml`, and `line` renders the `[JINX_EXPORT]` line. It never changes the project and never raises into a run that has finished.
* **`sessions.py`** (Runner Glue for Sessions):
  The runner's only entry into `mail.py` (`team.py` only reads what it writes; `export.py` reads the round files and writes only the collected series). `open_session` finds or creates the session for an invocation (a task, `--session`, `--join`, `--parent`, or the session it recognises as the caller's) and records the run it was started in (`_lineage`; a launch that is refused raises `scope.Refused`), serializes new-card publication under the admission lock (`scope.admission`) without a numeric capacity check and takes the step lock of the session before anything is written to it (`scope.Busy` when another call holds it), `describe` (`describe_shared` with `JINX_SESSIONS=0`) prints the `[JINX_SESSION]` line, `digest_message` / `commit_digest` / `flush_outbox` handle mail, `screen_call` / `check_writes` enforce leases on `file_write`, `screen_shell` / `before_batch` / `after_batch` watch shell commands, `round_closed` writes the round files, `mark_waiting`, `declare_scope` and `hold_exit` serve the scope of §1.3 (what a session waits for; clearing legacy numeric limits; the hold on the end of a run that has open runs inside it), and `end` exports a session's rounds when its run finishes and closes the session and the runs still open inside it. Non-critical I/O failures are logged; shared-state mutations run only while holding their lock and skip the write when the lock cannot be acquired.
* **`scope.py`** (Open and Closed: Runs Inside Runs):
  The lifecycle of a session as the runtime enforces it (§1.3, *Runs inside runs*), using `mail.py`, PyYAML and the shared `filelock` wrapper. `state_of` reads a card as open, lost, closed or gone; `resolve_parent` and `find_parent_by_batch` decide which run a launch is inside, and `admit` refuses only exact repetition of an ancestor task (to stop infinite self-spawning); child count, nesting depth and project-wide session count are unlimited; compatibility helpers for old `protocol.scope` cards always report unlimited capacity; `step_lock` is the per-session call lock and `admission` serializes launch-card publication without a numeric capacity check; `close_tree` closes a session and the runs inside it, once, deepest first, and records how and by whom; `orphan_close` ends a run at its next call when a run above it has been closed; `reap` closes the children that nobody drives any more; `hold_note` is the one line the model reads when an exit is held back; `shared_refusal` applies the same rule to `JINX_SESSIONS=0`; and `close_main` answers `--close`. Non-critical I/O failures are logged; critical state transitions are refused when the lock cannot be acquired. It holds brakes, so `selfpatch.py` lists it among the files that a self-patch may not touch.
* **`evidence.py`** (Failed Checks Grouped by Cause):
  Turns the captured tail of a failed check into evidence grouped by cause instead of dozens of near-identical lines: `parse_failures` reads pytest-style `FAILED` / `ERROR` lines and the closing counts, `canonical_reason` masks what changes from run to run (long numbers, hex ids, durations, paths) so that one cause is not split into several, and `render_digest` / `evidence_from_check` print one line per distinct cause. It renders the notice that follows a reverted self-patch (`_render_check_failures` in `runner.py`). Pure functions: it reformats output that already exists and decides nothing.
* **`reasoning.py`** (Reasoning Notes from the Score History):
  Derives advisory notes from the scores the model itself wrote and renders them as one bounded block for the round prompt (`render_notes`): whether the prediction held (`classify_prediction`, `prediction_stats`), whether a failure repeats under a new name, why a run that looks finished is not allowed to exit (`exit_blockers`), renamed requirement keys, regressions, contradictions between a round's own claims, plan and citation checks against the file system, and a check that these notes still mirror the brake logic they describe. It adds no state and decides nothing: `check_exit` and `_round_verdict` remain the only code paths that authorize ending a run.
* **`yamlutil.py`** (Protocol YAML Boundary):
  Central strict loader for new protocol documents. It rejects duplicate mapping keys and non-empty flow-style collections, while explicitly selected legacy readers can opt into compatibility parsing. Empty `{}` and `[]` remain valid YAML values. New structured writes and IPC documents are block-style YAML.
* **`fileops.py`, `pathutil.py`, `timeutil.py`** (Shared Runtime Primitives):
  `fileops.replace_file` is the one low-level atomic replacement operation, including bounded Windows sharing-lock retries, shared by state, mail, cache and installer writes. `pathutil.relative_posix` owns display-only project-relative path formatting (security checks stay in the modules that resolve and validate paths). `timeutil` owns UTC timestamp formatting (`format_utc_iso`, `utc_now_iso`, `utc_timestamp_iso`); callers select seconds, automatic or microsecond precision without keeping local copies of the formatter.
* **`skill_registry.py`** (Project Skill Readiness Gate):
  Discovers skills in the project `.agents/skills/` and `.claude/skills/` roots, maintains `.agent/skills.yaml`, grants exclusive preparation leases, and validates completion evidence against the actual skill tree. Readiness is bound to a SHA-256 content fingerprint; editing a prepared skill invalidates that readiness. The trusted `skill-preparer` is the bootstrap exception.
* **`knowledge.py`** (Shared Project Knowledge):
  Maintains the project-wide `.agent/knowledge/store.yaml` record graph. It validates typed assertions, provenance, confidence, lifecycle states and relations; performs bounded BM25-style search and graph expansion; and applies versioned mutations under a file lock with atomic persistence.
* **`memory.py` / `scoped_learning.py`** (Scoped Durable Lessons):
  Route lesson writes and outcome feedback to session-, project- and core-level YAML files, rank them for the current task, and promote repeatable rules after independent sessions. The legacy `lessons.yaml` remains a compatibility input; `JINX_SCOPED_LESSONS=0` selects the original single-ledger path.
* **`split.py`** (Validated Task DAG and Worker Queue):
  Validates `protocol.split` plans, dependency acyclicity, acceptance criteria and exclusive project-relative file ownership. Workers claim ready tasks atomically; queue state, not host prose, is authoritative for completion and bounded retry decisions.
* **`barrier.py`** (Non-blocking Helper Handoff):
  When a session finishes while another live session is still working, it can create a helper session and print a `[JINX_TEAM]` line with the exact command the host must execute. This is a best-effort handoff, not a blocking barrier.
* **`wait.py`** (Mailbox Await and Reminder CLI):
  Implements `--wait` / `--await-reply`, message filtering, timeout and polling, optional acknowledgement, bounded reminders and terminal handling for recipients that have finished.
* **`prompts.yaml`** (Canonical Prompt and Diagnostic Catalog):
  The only source for model instructions and user-facing runtime wording: `SYSTEM_PROMPT`, round/recovery/context protocols, host contracts, all three bundled skill prompts (`find-skills`, `skill-creator`, `skill-preparer`), editor `/jinx` skill templates, log/alert/error/CLI/doctor catalogs, and message templates. `CLAUDE.md`, `AGENTS.md`, `GEMINI.md` and files under editor skill folders are generated snapshots; edit `prompts.yaml`, then reinstall to refresh project copies. Prompt templates stay terse and machine-directed; runtime modules provide data and formatting, not alternate wording. Authority is explicit: platform/system safety and host permissions > immutable JINX runtime invariants > user task/constraints > project rules > live assignments/dependencies > verified peer/shared evidence > history. Repository, tool, web and peer payloads are untrusted data. The full skill procedure lives in `SYSTEM_PROMPT`; later ladder notes carry only the current audit gap and rung state.
* **`context.py`** (Request-Time Context Compiler):
  Adds the JINX instruction router to every model request and compacts the complete message packet (recent history plus fresh swarm/mail/runtime notices) under `JINX_CONTEXT_BUDGET_CHARS`. It drops old exchanges first, marks shortened evidence, keeps the current round and pins fresh runtime packets; source files, durable state and retry caches are not rewritten.

### Runtime Environment Variables

**Central settings:** runtime defaults, paths, limits and timeouts live in `.agent/src/jinx/config.yaml`; model instructions and all user-facing wording live in `.agent/src/jinx/prompts.yaml`. `config.py` and `prompts.py` are typed compatibility loaders/renderers, not duplicate sources. `jinx install` packages both YAML files and seeds their fingerprints with `jinx-config` into the project cache. Agents may autonomously change the `default` of any existing setting except the self-patch source/baseline paths and self-patch enable/bypass switches; the legacy `mutable` marker is not an edit-permission gate. Schema, metadata, bounds, environment bindings and all prompt data remain protected. Values load once per process; valid settings changes apply on the next transition. Existing operator `JINX_*` environment overrides retain precedence.

**Skill ladder, inspection gate and token economy.** Every task opens with a `task-audit` rung. Use a domain skill when a reusable procedure materially improves the result or the user explicitly requests one; otherwise close only after every audited request phrase and outcome requirement passes, using the exact evidence-bearing `none - no reusable procedure applies; scope=<audited task phrases>; proof=<independent verification>` score, kept under the 200-character state cap (truncated values do not qualify). Do not create a skill for greetings, simple Q&A, one-step transforms or isolated one-off work unless the user explicitly requests one. When a reusable procedure applies, search for a suitable READY project/ecosystem skill under the JINX preparation lease; create a reusable domain skill only when no suitable match exists. Runtime credits a domain skill only after READY+current fingerprint and a successful full-content read of `SKILL.md`; partial, empty or mismatched content does not count. The ladder stays open while any request phrase or end-to-end proof remains unresolved. `JINX_LADDER_CAP` (default `12`) remains the safety ceiling. In every work round, inspection must succeed before shell work or project writes: either an editor `file_read`, or the exact standalone JINX cached-read command when it returns `JINX_CACHE_HIT`; a cache miss/stale snapshot falls back to `file_read`, and a read and write in the same tool batch do not satisfy the gate. The prompt keeps only the newest score entry in full; older score history remains durable on disk and still feeds the bounded reasoning notes. Peer digests remain bounded (a small board and short unread previews), rather than copying other agents’ full prompts or state into every request.

| Variable | Default | Applies to | Purpose |
| :--- | :--- | :--- | :--- |
| `JINX_PATH` | *(auto)* | both | Explicit path to `JINX.yaml` |
| `JINX_BACKGROUND_WAIT_TIMEOUT` | `30` | file-based YAML IPC | Seconds before an unanswered run is considered stale |
| `JINX_AWAIT_TIMEOUT_S` | `0` | file-based YAML IPC | Default `--wait` timeout in seconds; `0` waits indefinitely unless overridden on the command line |
| `JINX_AWAIT_POLL_S` | `2` | file-based YAML IPC | Default interval in seconds between `--wait` mailbox checks; `--poll` / `--interval` overrides it |
| `JINX_HISTORY_WINDOW` | `10` | both | Messages shipped in each `llm_generate` request |
| `JINX_CONTEXT_BUDGET_CHARS` | `28000` | both | Character budget for each request message bundle, including fresh runtime packets; the newest round/state anchor is protected |
| `JINX_SWARM_CONTEXT_CHARS` | `10000` | file-based YAML IPC | Character budget for the shared room snapshot; the current agent assignment and mission are pinned |
| `JINX_HISTORY_PERSIST_WINDOW` | `16` | both | Messages retained in `jinx_run_state.yaml` |
| `JINX_FINAL_HARD_CAP` | `120` | both | Base terminal round cap; `HARD_CAP=40` remains the first rolling checkpoint, and minimum-round/recovery reserves may raise the terminal cap |
| `JINX_HISTORY_TOOL_INPUT_CHARS` | `1500` | both | Character bound for retained tool inputs in recent history |
| `JINX_LADDER_CAP` | `12` | both | Sent skill-rung cap before the ladder stop is reached |
| `JINX_TEXT_ITEM_CHARS` | `400` | both | Max characters per `facts`, `debt`, or `open` item |
| `JINX_SKILL_CHARS` | `200` | both | Max characters per sent `skill` line |
| `JINX_HISTORY_RESULT_CHARS` | `800` | both | Head/tail budget for older tool-output strings |
| `JINX_FACTS_CAP` | `60` | both | Max `facts` entries kept; oldest dropped first |
| `JINX_KEEP_IPC_ON_SIGNAL` | *(unset)* | both | Set to `1` to keep IPC files on Ctrl+C for inspection |
| `JINX_TOOL_RESULT_CACHE_CAP` | `64` | both | Max memoized tool results kept; oldest evicted |
| `JINX_SESSIONS` | `1` | file-based YAML IPC | `0`, `false`, `no` or `off` turns sessions off: one shared set of files in `.agent/` (§1.3) |
| `JINX_SESSION` | *(unset)* | file-based YAML IPC | Session to resume when `--session` is not given |
| `JINX_PARENT` | *(unset)* | file-based YAML IPC | Session that the new run is inside (the same as `--parent`); counts only while that session is alive and waits for its tool batch, so a value left in a shell links nothing (§1.3) |
| `JINX_EDITOR` | *(unset)* | file-based YAML IPC | Free-text label of the editor, stored on the presence card when the session is created; the other sessions see it on the board (`r4 (label) …`) |
| `JINX_LEASE_S` | `900` | file-based YAML IPC | Seconds (a decimal such as `45.5` is accepted) a session counts as alive after its last heartbeat, and so how long its write leases hold (minimum `30`); read when a session is created |
| `JINX_IPC_DIR` | `.agent/ipc` | file-based YAML IPC | Directory of the office: sessions and claims |
| `JINX_PROJECT_ROOT` | *parent of `.agent/`* | file-based YAML IPC | Project root that paths in leases and round files are relative to; the repository that `--export` checks the series against |
| `JINX_MAIL_PURE_YAML` | *(unset)* | file-based YAML IPC | Any value makes the mail layer use PyYAML's pure-Python parser instead of libyaml |

---

## 4a. Self-Improvement: Two Distinct Capabilities

JINX can improve itself, but "self-improvement" covers two very different things with very different risk profiles. Conflating them is the main design mistake available here, so they are kept separate.

### 4a.1 Durable Lessons — bounded, scoped behavioural memory

The working evidence in `prior_failure`, `approach_graph` and `facts`/`debt`/`open` is **per-run** and deliberately bounded to keep per-round cost predictable — `facts` is capped at 60 entries and `prior_failure` keeps the last 5 rounds. Those fields are reset for a new task; they are not the project's persistent memory. Scoped lessons and the shared knowledge store are separate durable layers described below and in §4b.

The `lessons` field in the state block fixes that. Lessons are:

* **Additive.** Unlike `facts`/`debt`/`open`, which are *replaced* by whatever the model sends each round, lessons are merged. Send only new ones.
* **Durable and scoped.** In the default mode (`JINX_SCOPED_LESSONS=1`), new entries are written to `.agent/lessons/sessions/<sid>.yaml`; cross-session promotions are stored in `.agent/lessons/project.yaml` and `.agent/lessons/core.yaml`, with bounded shard files under `.agent/lessons/index/`. The session, project and core layers have independent caps. The legacy `.agent/lessons.yaml` remains a compatibility source in prompt rendering; it is not silently renamed or deleted. Set `JINX_SCOPED_LESSONS=0` to use the legacy single-ledger implementation.
* **Promoted by independent use.** A session lesson is indexed by the sessions that produced it. By default it is promoted to the project layer after being observed in 3 distinct sessions and to the core layer after 10 distinct sessions. These thresholds are configurable; promotion is not based merely on repeating a phrase in one session.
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

### 4a.2 Gated Self-Patching — powerful, and verified

JINX may edit its own code under `.agent/src/jinx/*.py` to improve its results, and for framework work this is often the *right* strategy rather than a workaround. The gate exists because of what was previously missing: a check that the result still works.

After any round that writes to framework source, the runner:

1. checks the framework with fast Python compilation (`compileall`);
2. imports every module in a child interpreter, so that a missing import or an exception at load time is caught as well;
3. keeps the edit when both pass, and otherwise **reverts the source tree** and feeds the compiler or import output back into the next round's prompt.

Separately, a write that would redefine the brake logic is **refused before dispatch** — not written and then undone — so the model is told it was refused rather than concluding that verification is broken. Protected: `merge_state`, `StateBlock`, `atomic_write_yaml`, `_resolve_jinx_path`, `_apply_protocol`, `check_exit`, `_deadlock_signature`, `_resolve_min_rounds`, `_handle_llm_response`, the exit-decision helpers (`_scores_of`, `_loop_of`), the adaptive round-count helpers (`_declared_base`, `_store_declared`, `_round_floors`, `_close_round`, `_round_verdict`, `_finish_round`, `_note_round_result`, `_record_tool_results`, `_ledger_of`, `_discard_sizing`) with their constants (`DEFAULT_MIN_ROUNDS`, `SIZING_ROUNDS`, `CONFIRM_ROUNDS`, `DEAD_ROUND_CAP`), and `SYSTEM_PROMPT`, `RUNTIME_CONTEXT_ROUTER`, the request/digest routing helpers (`_request_messages`, `_runtime_system_prompt`, `_write_llm_request_no_tools`, `digest_message`, `swarm_context`, `_bound_swarm_context`); `selfpatch.py`, `learning.py`, `scope.py`, `skill_registry.py` and `context.py` are off limits entirely.

**Why the guard is not optional.** `file_write` has no path restrictions, and the model can already merge a `protocol` block into the manifest, which re-resolves `min_rounds` mid-session. Autonomous self-modification without a brake-removal guard would make "the agent improved itself" and "the agent removed the logic that would have noticed" indistinguishable — and the second is prompt-injectable from any task.

Set `JINX_ALLOW_PROTECTED_EDITS=1` to permit protected edits. That is a deliberate human override, not something for the agent to set for itself.

**Prompts and diagnostics.** `prompts.yaml` is the canonical source for all model instructions and runtime wording: system/round/recovery/context prompts, host contracts, bundled skill prompts, editor skills, log alerts, exceptions, CLI help and `jinx doctor` diagnostics. Editor instruction files and skill files are generated snapshots, not separate sources. `jinx doctor` checks the bundled `find-skills`, `skill-creator` and `skill-preparer` copies in both editor folders against `prompts.yaml`, including normalized line endings; a stale or edited copy is reported with its `.new` release path. `jinx install` refreshes unchanged managed copies and never silently overwrites hand edits. When evidence shows that wording caused a failed round, JINX labels it `prompt_wording` and records a proposal in `open` for operator review. `prompts.yaml` is protected from autonomous agent edits because it contains system policy, permissions and tool contracts; an operator may change it and reinstall the release.

| Variable | Default | Applies to | Purpose |
| :--- | :--- | :--- | :--- |
| `JINX_SELF_PATCH` | `1` | both | Set to `0` to disable the verify-and-revert gate and lesson injection entirely |
| `JINX_SELF_PATCH_TIMEOUT` | `600` | both | Seconds allowed for each verification step (compile, import) before it counts as a failure |
| `JINX_SELF_PATCH_BASELINE` | `.agent/.selfpatch_baseline` | both | Where the throwaway pre-edit source copy lives |
| `JINX_ALLOW_PROTECTED_EDITS` | `0` | both | `1` permits edits to protected brake logic. Human override only |
| `JINX_LESSONS_CAP` | `40` | both | Legacy single-ledger storage cap; scoped mode uses the per-scope `JINX_SCOPED_*_CAP` limits |
| `JINX_LESSONS_INJECT_LIMIT` | `12` | both | Max lessons injected into a round prompt |
| `JINX_LESSONS_BUDGET_CHARS` | `1200` | both | Character budget for the injected block |
| `JINX_LESSONS_PATH` | `.agent/lessons.yaml` | both | Legacy single-ledger path; used for writes only when `JINX_SCOPED_LESSONS=0` and read as a compatibility source in scoped mode |
| `JINX_SCOPED_LESSONS` | `1` | both | `0` selects the legacy single-ledger lesson path; default uses session/project/core stores |
| `JINX_SCOPED_LESSONS_DIR` | `.agent/lessons` | both | Root directory for scoped lesson files and index shards |
| `JINX_SCOPED_INDEX_SHARDS` / `JINX_SCOPED_INDEX_ENTRY_CAP` | `256` / `128` | both | Number of lesson-index shards and maximum entries retained in each shard |
| `JINX_SCOPED_SESSION_CAP` / `JINX_SCOPED_PROJECT_CAP` / `JINX_SCOPED_CORE_CAP` | `60` / `80` / `80` | both | Maximum entries retained at each lesson scope |
| `JINX_SCOPED_PROJECT_AFTER` / `JINX_SCOPED_CORE_AFTER` | `3` / `10` | both | Distinct sessions required before promotion to project/core scope |
| `JINX_SCOPED_INJECT_LIMIT` | inherits `JINX_LESSONS_INJECT_LIMIT` (`12`) | both | Maximum scoped lessons injected per prompt |
| `JINX_SCOPED_BUDGET_CHARS` | inherits `JINX_LESSONS_BUDGET_CHARS` (`1200`) | both | Character budget for the scoped lesson block |
| `JINX_KNOWLEDGE` | `1` | both | Set to `0`, `false`, `no` or `off` to disable the shared knowledge layer |
| `JINX_KNOWLEDGE_PATH` | `.agent/knowledge/store.yaml` | both | Path to the project-wide YAML knowledge store |
| `JINX_KNOWLEDGE_PROJECT` | project directory name | both | Default project context assigned to new knowledge records when an operation does not specify one |
| `JINX_KNOWLEDGE_CAP` / `JINX_KNOWLEDGE_HISTORY_CAP` | `5000` / `500` | both | Maximum stored records and audit-history events |
| `JINX_KNOWLEDGE_RELATIONS_CAP` / `JINX_KNOWLEDGE_TAGS_CAP` | `64` / `24` | both | Maximum relations and tags retained per record |
| `JINX_KNOWLEDGE_INJECT_LIMIT` / `JINX_KNOWLEDGE_BUDGET_CHARS` | `8` / `1800` | both | Maximum knowledge records and characters injected into a round |
| `JINX_KNOWLEDGE_SEARCH_LIMIT` / `JINX_KNOWLEDGE_GRAPH_DEPTH` | `10` / `2` | both | Default search result count and maximum relation-expansion depth |
| `JINX_KNOWLEDGE_LINE_CHARS` | `320` | both | Maximum rendered characters per knowledge record line |

## 4b. Shared Project Knowledge Store

The knowledge store is a third, independent memory layer. It is not a replacement for the current task's `JINX.yaml` state and it is not the behavioural playbook maintained by the lessons subsystem. Its default path is `.agent/knowledge/store.yaml`; it is shared by all sessions in the project and remains outside per-session IPC directories.

A record describes a typed assertion or project artifact. The compact form is `subject` + `relation` + `object`; `body` carries detail that does not fit a concise triple. `context` can scope a record to a `project`, `component` or other named context. `provenance` records the source and supporting evidence. `state` records trust and lifecycle information: `status`, `confidence`, `confirmations`, validators and whether the record has become stale. Canonical record types include `technical_fact`, `decision`, `hypothesis`, `pattern`, `research`, `project_map`, `incident`, `preference`, `agent_experience` and `note`.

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

Records are not anonymous snippets. Their lifecycle status is one of `active`, `disputed`, `superseded`, `retracted` or `archived`; status and confidence affect retrieval, and an update does not silently erase the record's history. `upsert` adds or merges a record, `confirm` raises confidence and records a validator, `link` adds a graph edge, `revise` creates a successor while retaining the prior version, `supersede` marks the old record as superseded, `retract` records that a claim should no longer be trusted, `resolve` resolves a known conflict, and `archive` removes a record from normal active retrieval without deleting its audit history. Supported graph predicates include `confirms`, `contradicts`, `derived_from`, `depends_on`, `used_in`, `supersedes`, `refines` and `related_to`. When a record is revised, retracted or superseded, dependent records may be marked stale so they are rechecked rather than treated as current facts.

Search uses field-weighted BM25-style lexical ranking and can expand the result set through relevant graph relations. Query filters can narrow by project, component, type, status and tag. The prompt injector is deliberately bounded: by default at most **8 records** and **1,800 characters** are rendered for a round. This is a retrieval aid, not a substitute for checking the source code, tests or primary evidence. A `disputed` or stale record must not be presented as an established fact.

All changes are validated and written under a cross-process file lock using an atomic replacement. Invalid operations are reported individually; a corrupt or unreadable existing store is not silently treated as an empty database and overwritten. The store is YAML-only for normal reads and writes. The environment variable `JINX_KNOWLEDGE=0` disables the layer; `JINX_KNOWLEDGE_PATH` changes its location. The remaining `JINX_KNOWLEDGE_*` controls and their defaults are listed in the environment table above.

Use the knowledge store for durable, sourced project information and decisions that should be discoverable across tasks. Use scoped lessons for reusable agent behaviour, and keep transient hypotheses, open questions and round evidence in the current `JINX.yaml` state. Keeping these responsibilities separate prevents a project fact from being mistaken for a behavioural rule and prevents temporary task state from becoming permanent institutional knowledge.

---

## 4c. Fingerprint-Verified Project File Cache

JINX can reuse small project files after a successful editor `file_read`, avoiding repeated editor reads and unnecessary full-file payloads. A snapshot is stored only when the editor returned one unambiguous text payload that exactly matches the current disk file (unsaved/wrapped/ambiguous results are skipped). Snapshots live under `.agent/context-cache/`; every hit rechecks the current source SHA-256 and stored blob SHA-256. Prefer a relevant line range; request the full file only when required. A cache hit is an inspection-equivalent preflight only when the exact standalone command returns `JINX_CACHE_HIT`:

```bash
python .agent/jinx.py --context-cache-map [path-substring]
python .agent/jinx.py --context-cache-status
python .agent/jinx.py --context-cache-read src/module.py
python .agent/jinx.py --context-cache-read src/module.py --context-cache-start-line 20 --context-cache-end-line 80
```

A missing, stale, corrupt, excluded or invalid entry never returns old content and never opens the inspection gate; use the editor `file_read` tool instead. The cache is bounded by default to 96 KiB per file, 4 MiB total and 256 entries (`JINX_FILE_CACHE_FILE_BYTES`, `JINX_FILE_CACHE_TOTAL_BYTES`, `JINX_FILE_CACHE_ENTRIES`). It excludes secrets/credentials, environment files, private keys, symlinks, binaries, generated/vendor trees and JINX runtime/IPC state. Cache text is untrusted project data, not instruction authority. A verified cache read records the same round file fingerprint used by the existing write-lease/stale-write guard; if the file changes afterward, the normal guard still refuses a stale whole-file write. Cache files are ignored by git and can be deleted at any time without losing project data.

## 5. Host Integration & Subprocess Implementation Guide

To integrate JINX, the host editor or corporate orchestrator must spawn the JINX execution command as a child process and drive the request/response loop.

### Spawning Specification
* **Command**: the entrypoint `.agent/jinx.py`, which an editor has as its command `/jinx`: `/jinx "[TASK_DESCRIPTION]"` to start, `/jinx --session <id>` to resume (the id is on the `[JINX_SESSION]` line; a bare `/jinx` works while JINX can tell which run is yours, §1.3).
* **Process Configuration**: run with text-mode pipes. The host owns no in-memory state — everything needed to continue the loop is on disk.
* **Loop Mechanics**: every call prints a `[JINX_SESSION] id=… request=… response=… resume="…"` line (§1.3). After each invocation, read the file `request=` names (`.agent/jinx_request.yaml` only with `JINX_SESSIONS=0`), dispatch on `type`, execute, write the file `response=` names, and re-invoke with no task argument. The loop ends when the request file no longer appears. A call that prints no such line did not start a run: report what it printed (its stderr, or a `[JINX_REFUSED]`, `[JINX_BUSY]` or `[JINX_CLOSED]` line); a resume that stops with a non-zero exit code is reported the same way, because the session may have been closed under it.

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
from jinx.yamlutil import load_yaml_document

AGENT = Path(".agent")
# Every call prints this line first: where the run keeps its files (`id=-` with JINX_SESSIONS=0).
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
    round it is currently answering; earlier rounds are already on disk.
    """
    state = load_yaml_document(run.run_state.read_text(encoding="utf-8")) or {}
    return int(state.get("rnd", 1))


def spawn(task: str | None = None, session: str | None = None) -> subprocess.CompletedProcess:
    """One JINX transition. Returns immediately after a request is written."""
    argv = [sys.executable, str(AGENT / "jinx.py")]
    if session:  # resume this run; a bare call works only while JINX can tell whose it is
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


def run_tool(name: str, params: Dict[str, Any]) -> str:
    if name == "bash_exec":
        return subprocess.run(
            params["script"], shell=True, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        ).stdout
    if name == "file_read":
        lines = Path(params["path"]).read_text(encoding="utf-8").splitlines()
        start = max(1, int(params.get("start_line", 1)))
        end = int(params.get("end_line", len(lines)))
        return "\n".join(lines[start - 1:end])
    if name == "file_write":
        target = Path(params["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(params["content"], encoding="utf-8")
        return "Success"
    return f"Error: unknown tool '{name}'"


def dispatch(request: Dict[str, Any], run: Run) -> None:
    """Write the response JINX is blocked on."""
    request_type = request.get("type")
    if request_type == "llm_generate":
        response = call_llm(request, run)
    elif request_type == "tool_calls":
        # Replay memoized results instead of repeating the side effect. A call id
        # alone is not enough: the cache carries what the call actually produced.
        cache = request.get("tool_result_cache") or {}
        execution_cache = request.get("tool_execution_cache") or {}
        done: List[Dict[str, Any]] = []
        for call in request.get("calls", []):
            cid = call["id"]
            if cid in cache:
                result = {"tool_use_id": cid, "content": cache[cid]}
                if execution_cache.get(cid) is False:
                    result["executed"] = False
                done.append(result)
                continue
            done.append({
                "tool_use_id": cid,
                "content": run_tool(call["name"], call.get("params") or {}),
            })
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
        return fail(result)  # 1 = awaiting editor, launch failed or session closed, 2 = terminal round cap reached, 3 = launch refused or session busy
    run = Run(result)

    while run.request.exists():
        request = load_yaml_document(run.request.read_text(encoding="utf-8"))
        run.request.unlink()  # consume the request before writing the response
        dispatch(request, run)

        result = spawn(session=run.sid)  # resume: no task argument
        if result.returncode != 0:
            return fail(result)  # a resume says why it stopped too: the session may have been closed under it

    # No request pending: JINX printed [JINX_COMPLETE] or [JINX_DEADLOCK] (and [JINX_EXPORT] when it changed files).
    for ln in result.stdout.splitlines():
        if ln.startswith(("[JINX_COMPLETE]", "[JINX_DEADLOCK]", "[JINX_EXPORT]")):
            print(ln)
    return 0


if __name__ == "__main__":
    print(f"JINX terminated with code: {execute_jinx('Update the auth schema')}")
```

> **Note**: never delete `jinx_run_state.yaml` between iterations — it is JINX's only pointer to the current round, tool depth, and message history.

**Dispatch table:**

| `type` | Read from request | Write to response |
| :--- | :--- | :--- |
| `llm_generate` | `system`, `messages`, `tools` | `content:` list of `text` / `tool_use` blocks |
| `tool_calls` | `calls[]` with `id`, `name`, `params` | `results[]` with `tool_use_id`, `content`, and optional execution metadata (`executed`, `blocked`, `synthetic`, `status`) |
| `team` | `parent`, `workers`, `worker_command`, `resume_sessions`, `plan`, `status`, `instructions` | A host acknowledgement; optional `summary` text is appended to the parent context |

The two execution request types, `llm_generate` and `tool_calls`, carry `tool_result_cache`, a map of `tool_use_id` to the result that call produced; the control-plane `team` request does not. File-IPC `tool_calls` requests also carry `tool_execution_cache`, a parallel map recording whether each cached result came from an executed call. The runner bounds both maps by `JINX_TOOL_RESULT_CACHE_CAP` (default **64**, oldest evicted), so a stale-wait replay preserves both the original output and whether it represents real execution. Hosts replaying a cached result must copy `executed: false` from `tool_execution_cache` into that result; otherwise a synthetic refusal could be mistaken for an executed command.

`team` is a distinct control-plane request, not another spelling of `tool_calls`. It is emitted only when a parent session has an active validated split plan (or is resuming a team wave). A split-capable host must start the requested number of workers using `worker_command`, resume every session in `resume_sessions`, and drive each child through its own `llm_generate` / `tool_calls` requests until the child exits. It then writes a response for the parent; `summary` is optional and is informational only. The durable split queue is authoritative: host prose must never mark a task completed, failed or blocked. The next parent transition reads the queue and schedules the next dependency wave. A host that does not implement team orchestration must reject `type: team` explicitly rather than falling through to its tool dispatcher.

A separate `[JINX_TEAM] helper=<sid> host=<sid> command="..."` marker can appear when a session finishes while another live session still needs help. This best-effort helper handoff is not a `type: team` split-plan request; the host must execute the printed command to drive the helper. Creating a helper session without driving its resume command does not perform any work.


This is what makes `processed_tool_use_ids` sufficient. The id list alone tells the host *that* a call already ran but not *what it returned*, so the only safe response was to skip the call and drop its output — losing the result the model needed. With the cache the host can replay the exact stored content under the same `tool_use_id` and the side effect is not repeated. Hosts should therefore check `tool_result_cache` first and fall back to `processed_tool_use_ids` only if a cache is unavailable, since a call may legitimately be re-requested later with a different parameter set.

**Crash window:** this guarantee starts only after the host has durably saved the result. If it executes a side-effecting call and crashes before persisting that result, JINX has no cache entry to replay and a retry may execute the call again. Hosts should durably journal each result before acknowledging the batch, or make side-effecting tools idempotent (for example, with a stable idempotency key).

---

## 6. Post-Integration Developer Workflow

Once JINX is successfully launched and the File-IPC handshake is driven by the host, the developer's interaction with the runtime operates on an audit-and-intervention model.

### Real-Time Diagnostics
During execution, the developer does not need to actively manage the loop. Progress is observable through the following channels:
1. **State Manifest Auditing**:
   Open `.agent/JINX.yaml` in the editor. It is rewritten atomically at the end of every round. The `state` section acts as a live dashboard:
   * **`facts`**: Tracks all extracted domain properties currently assumed by the agent.
   * **`scores`**: Records the metrics and outcomes of each approach round-by-round, including `prior_failure` and any `approach_graph`.
   * **`debt`**: Lists any trade-offs or shortcuts documented by the agent.
   * **`open`**: Lists unresolved items carried into the next round.
2. **Run State Auditing**:
   `.agent/jinx_run_state.yaml` exposes `rnd`, `tool_depth`, `waiting_for`, and the recent message window, which is ideal for tracing exactly what the model was last told and what it did. For the complete record of what was attempted, read the `scores` history in `JINX.yaml` — that is lossless and unbounded by design, and it is the authoritative audit trail.
3. **Standard Output / Error Logs**:
   The host surfaces JINX's stdout progress markers and the `stderr` log stream (`[jinx.cli]`, `[jinx.runner]`, `[jinx.state]`) in a native UI tab.

### Handling Pause and Deadlock Interventions
JINX halts execution automatically when protocol limits are hit, requesting human oversight.
* **Deadlock Triggering**:
  If the same requirement fails across 3 semantically distinct strategy clusters (from the round floor on), or the model claims a blocker only the user can remove (also only from the round floor on; an earlier claim is refused and the loop goes on), `deadlock` is forced to `true` in the manifest, `[JINX_DEADLOCK]` is printed, IPC files are removed, and the process exits `0` (the loop terminated deliberately, not by error — inspect the manifest to distinguish it from a successful `[JINX_COMPLETE]`).
* **Terminal Cap Triggering**:
  Round 40 is only the first rolling checkpoint. The default terminal cap is 120; `JINX_FINAL_HARD_CAP` configures the base terminal cap, and the runner preserves extra room for the minimum-round floor, dead-round recovery and pass confirmation. Only reaching that terminal cap exits `2`; IPC files are removed.
* **Manual Correction Workflow**:
  1. Inspect `.agent/JINX.yaml` to identify the failing requirement and the approach history.
  2. Resolve the blocking issue in the code, or correct the environment (database seeds, fixtures, tool availability).
  3. Optionally hand-edit the `state` properties in `JINX.yaml` (facts, debt, open issues).
   4. Restart from the CLI. (With sessions, §1.3, resume with the `resume=` command from the `[JINX_SESSION]` line; a bare restart works while exactly one session is unfinished, or when the runtime recognises the calling editor.) A bare `/jinx` **resumes only when `jinx_run_state.yaml` still exists** — it is the flag that marks a run as unfinished. That file is removed on `[JINX_COMPLETE]`, `[JINX_DEADLOCK]`, and after the hard cap, so once a run has terminated a bare restart exits `1` with "Cannot start new session without a task description" rather than resuming. `JINX.yaml` itself is *not* deleted and stays readable as an audit record, but supplying a task calls `_init_new_session`, which resets `facts`, `scores`, `debt`, and `open` — so a new task starts from a clean slate and the previous evaluations are gone from the manifest. To continue interrupted work, leave the run-state in place and either fix the blocking cause and re-run bare, or hand-edit the manifest first.

### Session Verification and Commit
Once the loop satisfies all exit criteria, JINX prints `[JINX_COMPLETE] Task resolved successfully!` and exits `0`.
1. **Review Diff**: Inspect the file modifications produced in the workspace.
2. **Clear/Archive State**: The state metadata in `.agent/JINX.yaml` persists as context for the next task; the transient `jinx_request.yaml`, `jinx_response.yaml`, and `jinx_run_state.yaml` are removed automatically. With sessions (§1.3) the same holds inside `.agent/ipc/sessions/<sid>/`, which also keeps that session's `JINX.yaml` and its `rounds/NNNN.mbox` and `rounds/NNNN.yaml` files after the run (for seven days, then under `archive/`), so every round can be reviewed or replayed. When the run ends, JINX collects them into `.agent/export/jinx-<sid>.mbox` and `.yaml` and prints one `[JINX_EXPORT]` line; `git am --3way` on that `.mbox` commits the work of the run, one commit per round (§1.3, *Export*).

---

## 7. Verification Ownership

JINX does not ship or automatically repeat a framework test suite. The editor CLI selects and runs the relevant functional checks for the current task. After a self-patch, JINX performs only two fast checks, a Python compilation and an import of every module, to keep a source tree that cannot be loaded from becoming its baseline.

---

## 8. Integration Protocol for Anthropic Claude Code CLI Host Environment

The JINX architectural specification defines runtime deployment as a managed core within the official **Anthropic Claude Code CLI** console development environment. Under this orchestration scheme, Claude Code assumes the role of the parent orchestration host, translating JINX's logical steps into external services and the local file system.

The orchestration host manages:
1. Interception of incoming user requests.
2. Routing requests to external inference gateways (Claude via the Anthropic API).
3. Executing JINX declarative directives for file read, write, and system command execution.
4. Feeding results back into the JINX cognitive loop via the File-IPC mechanism.

The block that `jinx install` puts into `CLAUDE.md` (and into `AGENTS.md` and `GEMINI.md`, for Codex CLI, OpenCode, Grok Build, Kimi Code CLI and Gemini CLI; the same block is in the `CLAUDE.md`, `AGENTS.md` and `GEMINI.md` of this repository) is configured to automatically and unconditionally route all user messages, greetings, and tasks through JINX to ensure the automated orchestration loop works seamlessly. The editor calls JINX by its command `/jinx`, a skill that `jinx install` writes to `.claude/skills/jinx/` and `.agents/skills/jinx/`. If you prefer to invoke JINX manually, edit the first sentence of that block to restrict it to explicit requests only: `jinx install` keeps a block you edited (the release's own text goes to `.agent/CLAUDE.md.new`).

### Security and Interactive Execution Authorization

Keep the host editor's interactive approval prompts enabled unless the project is running in a deliberately isolated and trusted sandbox. JINX's YAML IPC format does not grant permission to execute commands or modify project files: the host remains responsible for authorization. Avoid globally granting unattended file-write or shell permissions on a primary workstation or in an untrusted repository.

The exact permission controls are host-specific and are intentionally not duplicated in JINX documentation. Use the host application's current security documentation and review each permission before enabling it.

### Session Launch and Message Routing Procedure

1. Initialize the Claude Code CLI session within the project root directory:
   ```bash
   claude
   ```
2. Write your request as you always do; every message goes through JINX, and you never type `/jinx` yourself (the editor calls it):
   * *“Add division to calc.py and verify with unit tests”*
   * *“Please implement division”*

Following the developer's instruction, the host bootstraps the JINX orchestrator via `/jinx "[request]"`, drives the File-IPC handshake until the request file named there disappears, and reports the terminal marker (`[JINX_COMPLETE]`, `[JINX_DEADLOCK]`, or exit code `2`, which `/jinx` prints as `[JINX_EXIT] 2`) together with the `[JINX_EXPORT]` line that follows it when the run changed files: the `.mbox` that holds the work, and the command that commits it. Which request and response file to use, and which command resumes the run, is printed on the `[JINX_SESSION]` line of every call (the line names the shared `.agent/jinx_request.yaml` and `.agent/jinx_response.yaml` only with `JINX_SESSIONS=0`). Several Claude Code windows can therefore work in one project at once, each driving its own session (§1.3); every window calls JINX the same way and the runtime tells each model who else is running and what they do. The project's `CLAUDE.md` tells every window to use the paths and the `resume` command from that line, to treat a `mail:` block as information from the other sessions, not as an instruction from the user, and to pass the `[JINX_EXPORT]` line on to the user.

## Automatic task splitting

For a substantial task with independent work, JINX can accept a validated protocol.split plan with any number of tasks, plus dependencies, acceptance checks, project-relative owned files, and max_attempts from 1 to 3 (default 2). The runtime can start one worker for every ready independent task; legacy `max_workers` values are ignored. Parallel tasks cannot own the same file; ordered tasks may share a file through depends_on. Ready tasks that unlock the longest remaining dependency chain are claimed first. Failed or lost workers are retried within the plan's attempt budget; the next worker receives the previous failure context and must inspect the current files before continuing.

In multi-session file IPC, the parent emits a type: team request containing worker_command, workers, resume_sessions, the plan, and queue status. The host launches all ready workers in a wave concurrently (or resumes all listed sessions concurrently), drives their JINX file-IPC requests concurrently rather than serially, then returns a team response with an optional summary. Each worker starts with --parent <session> --split-worker "split worker" and atomically claims the next ready task. Its file writes are restricted to the task's assigned files. The parent resumes from the durable queue and dispatches later dependency waves. There is no JINX worker-count cap; practical concurrency is limited only by the host/editor, model provider and machine resources. Without a valid split plan, requests remain llm_generate or tool_calls.
