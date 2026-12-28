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
  under CPython 3.15 on Linux, Windows, and macOS. Both public command-line
  entry points are also invoked with `--help`.
- **Behavioral contract checks** run `.github/scripts/validate_quality_contracts.py`,
  the same checked-in harness used by GitHub Actions. It validates prompt and
  host-adapter contracts, split-plan rules, generation fencing, review evidence,
  helper restrictions, and a concurrent three-worker queue/dependency simulation.
- **Distribution smoke check** builds the wheel and source distribution, verifies
  that every runtime module, YAML resource, launcher and license is packaged,
  rejects `/test/` and `/tests/` from the source distribution, builds a wheel
  from that sdist, then installs both artifacts into clean CPython 3.15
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
uv run python .github/scripts/validate_quality_contracts.py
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
prove arbitrary runtime behavior or the absence of all bugs. The repository contract harness covers critical protocol paths and simulates
concurrent split workers, but it is not a complete proof of runtime correctness.
In particular, real editor-native agent concurrency, model
quality, tool execution and provider-specific worktree behavior require end-to-end
evaluation in each supported host. Property-based tests remain valuable for YAML
parsers, state transitions, path handling and message/acknowledgement protocols.


## Source ownership and text placement

JINX has explicit module ownership. Place a change in the module that owns the
behavior, not in the module that happens to call it or in the file currently
open in the editor. Before changing code, inspect this map together with the
module docstrings, imports/callers, public contracts and existing implementation.

| File | Owns | Must not become the home for |
| --- | --- | --- |
| `.agent/src/jinx/prompts.py` | Built-in system/agent/role/methodology prompts, model-facing tool descriptions, CLI/help and installation copy, prompt rendering | Runtime business logic, config schema, CLI routing, tool execution or diagnostics/log text |
| `.agent/src/jinx/errors.py` | Canonical user-facing/runtime errors, doctor and validation diagnostics, log messages, runtime notices and stable message formatting | Prompt methodology, CLI/help copy or business logic |
| `.agent/src/jinx/cli.py` | CLI argument definitions, parsing and top-level command routing | Command implementation, business logic or inline help prose |
| `.agent/src/jinx/config.py` | Typed engine settings, defaults, limits, environment overrides and configuration validation, references human-readable field descriptions from `prompts.py` | Prompt text, CLI behavior or session business logic |
| `.agent/src/jinx/tools.py` | Tool identifiers, parameter schemas, required fields, enums and host protocol shapes | Tool descriptions or natural-language schema descriptions |
| `.agent/src/jinx/state.py` | Persisted state schema, structural validation and state transitions | Prompt wording or orchestration. Diagnostics belong in `errors.py` |
| `.agent/src/jinx/runner.py` | Model/tool execution loop, IPC lifecycle and orchestration | Prompt catalogs, CLI parsing or unrelated domain behavior |
| `.agent/src/jinx/split.py` | Durable task DAG, validation, assignment and dependency handoff | Prompt prose, session lifecycle or generic persistence |
| `.agent/src/jinx/sessions.py` | Session lifecycle, coordination, resume and close behavior | CLI parsing or durable DAG implementation |
| `.agent/src/jinx/team.py` | Peer/team inspection, worker briefing and team summaries | Session storage or task-plan validation |
| `.agent/src/jinx/recovery.py` | Durable recovery journal, checkpoints and restore logic | User-facing error wording or CLI parsing |
| `.agent/src/jinx/fileops.py` | Small low-level atomic and cross-platform file primitives | Recovery policy or user-facing messages |
| `.agent/src/jinx/task_profiles.py` | Session-local `config.yaml` / `prompts.yaml` profile loading, validation and persistence | Built-in prompt definitions or engine defaults |
| `.agent/src/jinx/install.py` | Installation, doctor and installer command implementations | CLI parser definitions or prompt catalog text |
| `.agent/src/jinx/knowledge.py` | Shared cross-session knowledge storage and retrieval | Prompt catalog or session orchestration |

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
| `.agent/src/jinx/reasoning.py` | Derived reasoning/calibration signals from persisted score history | Direct task orchestration or message text |
| `.agent/src/jinx/scope.py` | Session/nested-run scope lifecycle and propagation rules | Session persistence or team assignment |
| `.agent/src/jinx/scoped_learning.py` | Scope-specific lesson selection, isolation and retention | Global prompt catalog or state schema |
| `.agent/src/jinx/swarm_metrics.py` | Bounded cross-process swarm telemetry semantics and persistence | Task DAG ownership or human-readable log text |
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
in the owning catalog. They do not define duplicate message literals. Keep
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

Every host instruction intended for installed projects must be part of
`PROJECT_RULES_BLOCK` in `prompts.py` and therefore remain between the
`JINX:BEGIN` / `JINX:END` markers. `jinx install` deliberately preserves text
outside those markers as project-owned content; it does not distribute that
text. Keep the source `AGENTS.md`, `CLAUDE.md` and `GEMINI.md` copies aligned
with `prompts.project_instruction_block()` and test the installed result in the
distribution smoke check. Do not leave required host policy in an unmarked tail.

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
outside `prompts.py` / `errors.py`, CLI parser logic outside `cli.py`, engine configuration
schema/defaults outside `config.py`, tool descriptions embedded in `tools.py`,
and domain logic placed in callers instead of their existing owning module. Machine-readable protocol keys, enum values, field
names and schema tokens remain in their domain modules. They are data contracts,
not prose, and must not be moved into `prompts.py`.

<!-- SPDX-License-Identifier: LicenseRef-JINX-EULA -->
