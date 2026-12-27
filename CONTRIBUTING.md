# Contributing and automated quality checks

JINX runs its quality checks automatically on every pull request and on pushes to
`main` or `master`. Contributors do not need to run the checks manually before
opening a pull request. GitHub Actions provides the repeatable result.

## License and attribution

JINX first-party implementation files are distributed under the JINX End User
License Agreement (EULA). The canonical English terms are in [LICENSE.md](LICENSE.md),
the Russian and Chinese translations are in [LICENSE_RU.md](LICENSE_RU.md) and
[LICENSE_ZH.md](LICENSE_ZH.md). The English text governs if translations differ.

Keep the machine-readable notice `SPDX-License-Identifier: LicenseRef-JINX-EULA`
and the JINX copyright notice at the top of first-party source, configuration,
and build files. Keep `pyproject.toml` aligned with that identifier and package
all three EULA texts in the wheel, source distribution and installer kit. The
installer's release manifest must cover the exact bytes of all three license
files. Do not remove the license notices or let packaged copies drift from the
repository versions. Components distributed under separate licenses retain
their own notices and terms.

## What CI checks

- **Ruff** checks syntax-adjacent and high-signal correctness rules, including
  undefined names. The initial rule set intentionally avoids formatting-only
  churn and can be expanded as the existing codebase is brought into compliance.
- **Pyright** checks the runtime package using the `basic` type-checking policy
  configured in `pyproject.toml`.
- **Compile/import smoke checks** compile the package and import every module
  under CPython 3.13.5 on Linux, Windows, and macOS. Both public command-line
  entry points are also invoked with `--help`.
- **Distribution smoke check** builds the wheel and source distribution, verifies
  that every runtime module, YAML resource, launcher and license is packaged,
  rejects `/test/` and `/tests/` from the source distribution, builds a wheel
  from that sdist, then installs both artifacts into clean CPython 3.13.5
  environments and runs `jinx install`, `jinx doctor`, both CLI entry points,
  every packaged module import, the prompt catalog and the generated editor
  rules/skills in fresh Git projects.
  The wheel build generates `jinx/_kit/runtime-manifest.yaml` from the exact
  package bytes. It records every Python/YAML runtime file and its SHA-256,
  `find_kit()` validates the complete inventory before install/doctor may use it.
  A missing, unlisted or modified module is a broken release kit, not a partial
  installation that can silently pass.

The development tools are isolated from runtime dependencies. To run the same
static checks locally:

```sh
uv sync --group dev
uv run ruff check .agent/src/jinx .agent/jinx.py setup.py
uv run pyright --level error .agent/src/jinx
uv run python -m compileall -q .agent/src/jinx .agent/jinx.py setup.py
```

## Require the checks before merging

A workflow can report failures, but repository policy decides whether a pull
request may merge. In GitHub, configure a branch ruleset (or branch protection)
for the default branch and enable **Require status checks to pass before merging**.
Select all three matrix checks named `Static analysis and smoke checks (...)` and
`Build and install distribution`. This makes the automated checks a merge gate
rather than a report that can be ignored.

## What these checks do not prove

Static analysis and smoke checks catch a broad class of defects, but they cannot
prove arbitrary runtime behavior or the absence of all bugs. Distribution checks
are not a substitute for end-to-end validation in real editor hosts. In particular,
host permissions, native agent spawning, model selection, tool execution and
provider-specific worktree behavior must be checked in each supported host.


## Editor-native integration boundary

JINX is installed into several editor CLIs. Prefer each host's documented native
facility for skills, project instructions, shell/tool access, subagents, memory,
hooks and MCP. JINX should adapt to those facilities rather than reimplementing
their user interface, command registry, transcript archive or permission system.
Keep host-specific skill launch contracts separate where their native interfaces
differ: Claude Code receives a Claude-specific skill wrapper, while the shared
Agent Skills path serves the other compatible hosts. Do not remove either path
without checking the discovery rules of every supported editor.

The runtime remains responsible for the parts that are intentionally host-neutral:
validated task state, durable dependency/work queues, cross-editor shared project
knowledge, recovery, and its file-based protocol. Native session history is not
a replacement for this active-run state; likewise, native subagent spawning does
not by itself supply JINX's persisted task DAG or acceptance checks. Do not add a
second implementation when a host provides the needed capability, and never trust
model-authored capability claims as host permissions. Trusted host metadata must
come from the adapter process environment.

Use `.claude/skills/jinx/SKILL.md` for Claude Code's host-specific discovery path;
use `.agents/skills/jinx/SKILL.md` as the portable Agent Skills source for the
other supported CLI hosts. Keep the two generated copies byte-for-byte aligned
with the canonical template in `prompts.py` unless a documented host contract
requires a deliberate divergence. OpenCode currently discovers both locations;
when skill identifiers collide, its source precedence can make the shared
`.agents` copy override the Claude-specific copy. Avoid introducing different
skill content under the same identifier without testing each host explicitly.

The integration assumptions should be rechecked against current official docs:
[Claude Code Skills](https://code.claude.com/docs/en/skills),
[Codex customization](https://learn.chatgpt.com/docs/customization/overview),
[Codex project instructions](https://learn.chatgpt.com/docs/agent-configuration/agents-md),
[Codex Hooks](https://learn.chatgpt.com/docs/hooks) and
[Codex Subagents](https://learn.chatgpt.com/docs/agent-configuration/subagents),
[Gemini CLI Agent Skills](https://geminicli.com/docs/cli/skills/) and
[Gemini CLI skill management](https://geminicli.com/docs/cli/using-agent-skills/),
[OpenCode instructions](https://opencode.ai/docs/instructions) and
[OpenCode Skills](https://opencode.ai/docs/skills/),
[Grok Build Agent Skills](https://docs.grok.com/build/agents-window/skills) and
[Grok Build hooks](https://docs.grok.com/build/agents-window/hooks),
[Antigravity Skills](https://antigravity.google/docs/skills/) and
[Antigravity customization discovery](https://antigravity.google/docs/customization-discovery/),
[Kimi Code Skills](https://www.kimi.com/code/docs/en/kimi-code-cli/customization/skills) and
[Kimi Code agents/subagents](https://www.kimi.com/code/docs/en/kimi-code-cli/customization/agents.html).

## Source ownership and text placement

JINX has explicit module ownership. Place a change in the module that owns the
behavior, not in the module that happens to call it or in the file currently
open in the editor. Before changing code, inspect this map together with the
module docstrings, imports/callers, public contracts and existing implementation.

| File | Owns | Must not become the home for |
| --- | --- | --- |
| `.agent/src/jinx/prompts.py` | Prompt export validation, host adapters, dynamic prompt rendering and catalog publication | Runtime business logic, config schema, CLI routing, tool execution or diagnostics/log text |
| `.agent/src/jinx/errors.py` | Error-catalog validation, stable formatting and compatibility exports | Prompt methodology, CLI/help copy or business logic |
| `.agent/jinx.py` | Direct launcher, editor-text-to-argv adapter, host-shell selection, Python preflight and editor resume protocol | Runtime parser definitions, domain persistence or business logic |
| `.agent/src/jinx/cli.py` | Canonical CLI option definitions, argparse construction, parser validation and runtime command dispatch | Editor-specific raw-text parsing, shell adaptation or domain persistence |
| `.agent/src/jinx/config.py` | Typed settings, defaults loading, limits, environment overrides and configuration validation | Prompt text, CLI behavior or session business logic |
| `.agent/src/jinx/tools.py` | Tool identifiers, parameter schemas, required fields, enums and host protocol shapes | Tool descriptions or natural-language schema descriptions |
| `.agent/src/jinx/state.py` | Durable state loading, migration, merge rules, progression checks and atomic publication | Pydantic schema declarations or orchestration; diagnostics belong in `errors.py` |
| `.agent/src/jinx/runner.py` | Model/tool execution loop, IPC lifecycle and orchestration | Prompt catalogs, CLI parsing, incoming tool-call validation or unrelated domain behavior |
| `.agent/src/jinx/split.py` | Durable task queue transactions, worker scheduling, atomic claims and dependency handoff | Pure plan/schema validation, prompt prose, session lifecycle or generic persistence |
| `.agent/src/jinx/sessions.py` | Session lifecycle, identity, coordination, resume and close behavior | CLI parsing, passive file observation or durable DAG implementation |
| `.agent/src/jinx/team.py` | Peer/team inspection, round diffs, worker briefing and team summaries | Session metadata loading or swarm-context projection |
| `.agent/src/jinx/recovery.py` | Durable recovery journal, checkpoints and restore logic | User-facing error wording or CLI parsing |
| `.agent/src/jinx/fileops.py` | Small low-level atomic and cross-platform file primitives | Recovery policy or user-facing messages |
| `.agent/src/jinx/task_profiles.py` | Session-local `config.yaml` / `prompts.yaml` profile loading, validation and persistence | Built-in prompt definitions or engine defaults |
| `.agent/src/jinx/install.py` | Project installation/update transactions, editor integration and doctor diagnostics | Release-kit inventory, integrity hashing or CLI parser definitions |
| `.agent/src/jinx/knowledge.py` | Shared cross-session store persistence, locking, mutations, history and lifecycle operations | Pydantic schema declarations, retrieval ranking or generic text normalization |
| `.agent/src/jinx/attention.py` | Deterministic priority/attention ranking over canonical task state | State mutation or prompt wording |
| `.agent/src/jinx/barrier.py` | Best-effort helper handoff before a session exits | Blocking coordination or task-plan ownership |
| `.agent/src/jinx/cognition.py` | Evidence-grounded cognitive view and bounded interpretation of canonical state | State repair, persistence or prompt prose |
| `.agent/src/jinx/context.py` | Compilation/compaction of model-facing runtime context from authoritative sources | Durable source ownership or message catalog text |
| `.agent/src/jinx/export.py` | Collection and validation of round exports (`.mbox` / `.yaml`) | Runtime execution or CLI parsing |
| `.agent/src/jinx/identity.py` | Determine the calling editor/process and associated session identity | Session lifecycle or user-facing messages |
| `.agent/src/jinx/learning.py` | Durable cross-run lesson ledger and promotion | Prompt catalog or active task state |
| `.agent/src/jinx/locking.py` | Cross-process locks for synchronous state transitions | Business-level retry policy or CLI behavior |
| `.agent/src/jinx/mail.py` | File-backed local agent mail transport and receipts | Swarm DAG validation or prompt prose |
| `.agent/src/jinx/memory.py` | Rebuild/compact long-lived memory from the lesson ledger | Session-local prompt profiles or built-in prompts |
| `.agent/src/jinx/package_data.py` | Strict bounded parsing and structural safety for packaged/task-profile YAML | Runtime message wording or prompt composition |
| `.agent/src/jinx/pathutil.py` | Canonical path normalization and presentation helpers | File-write/recovery policy or CLI parsing |
| `.agent/src/jinx/reasoning.py` | Derived reasoning/calibration signals and advisory note selection from score history | Direct task orchestration or message text |
| `.agent/src/jinx/scope.py` | Session/nested-run scope lifecycle and propagation rules | Session persistence or team assignment |
| `.agent/src/jinx/scoped_learning.py` | Scope-specific lesson selection, isolation and retention | Global prompt catalog or state schema |
| `.agent/src/jinx/swarm_metrics.py` | Bounded cross-process swarm telemetry semantics and persistence | Task DAG ownership or human-readable log text |
| `.agent/src/jinx/supervision.py` | Out-of-band supervision, generation-fenced worker recovery and observer lifecycle | Mail transport, normal worker scheduling or model prompt policy |
| `.agent/src/jinx/swarm_cleanup.py` | Root-authorized cleanup of accepted swarm session trees and per-root temporary artifacts | Arbitrary project cleanup or user-owned data deletion |
| `.agent/src/jinx/timeutil.py` | Canonical UTC timestamp formatting for persisted metadata | Scheduling policy or free-form date messages |
| `.agent/src/jinx/vedic.py` | Deterministic Vedic state projection and addressed arithmetic | Runtime prompt wording or state persistence |
| `.agent/src/jinx/wait.py` | Wait/poll for JINX mail replies using the native session protocol | Mail transport or orchestration policy |
| `.agent/src/jinx/yamlutil.py` | Strict block-style YAML parsing/serialization boundary | User-facing error wording or task-profile ownership |

### Text ownership is strict

All built-in prompt paragraphs and role directives, model-facing tool
descriptions, configuration-field descriptions, CLI help, installation copy
and prompt-rendering templates are stored in `prompts.py`. All error
wording, doctor and validation diagnostics, operational log messages and runtime
notices are stored separately in `errors.py`. Functional modules reference stable keys
in the owning catalog; they do not define duplicate message literals. Keep
format placeholders explicit and verify that each placeholder is supplied by
the call site.

The mandatory `USER_INTENT_CONTEXT_PROTOCOL` and `USER_ACCOUNTABILITY_PROTOCOL`
are code-owned in `prompts.py` and appended to every model work pass, including
swarm workers. Update them there. Do not add competing tone, intent-inference or
accountability rules to runner or role-specific modules. The intent layer may
use only evidence-grounded, tentative and task-local signals of temporary
interaction state to interpret changing requests and adapt collaboration. It
must not diagnose, build a psychological profile, persist inferred state or
claim access to unrelated/inaccessible personal history. The accountability
layer requires direct challenge of task-relevant premises and decisions while
forbidding personal abuse and exposure of private reasoning.

`prompts.yaml` is task-local untrusted guidance for one session. It is not the
source-code catalog for built-in JINX prompts. `config.yaml` is task-local
configuration/context. It is not the engine configuration implementation.
`config.py` owns engine settings and schema.

### Required placement review for every task

Before editing: identify the owner of every touched concern and read the complete
owner module plus its callers/contracts. For every new symbol, message, prompt,
tool field or CLI option, name its canonical owner and justify the placement.
Reuse existing owners. Do not add a module or duplicate a subsystem merely for
convenience. After editing, inspect the complete diff for misplaced logic,
inline prose, duplicate literals, circular imports, dead code and accidental
changes to public contracts. This review applies to light, standard and deep
tasks and to all supported CLI editors.

Reviewers must reject new built-in prompt/message/tool-description/help text
outside `prompts.py` / `errors.py`, CLI option definitions, parser construction
and command routing outside `.agent/src/jinx/cli.py`, or editor-text and host-shell
adaptation outside `.agent/jinx.py`. Keep engine configuration
schema/defaults outside `config.py`, tool descriptions embedded in `tools.py`,
and domain logic placed in callers instead of their existing owning module. Machine-readable protocol keys, enum values, field
names and schema tokens remain in their domain modules. They are data contracts,
not prose, and must not be moved into `prompts.py`.

<!-- SPDX-License-Identifier: LicenseRef-JINX-EULA -->
