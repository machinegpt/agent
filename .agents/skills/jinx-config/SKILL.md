---
name: jinx-config
description: Read and safely tune JINX configuration; inspect canonical prompt data and cache rules.
---
# JINX runtime data

## Sources of truth

- `.agent/src/jinx/config.yaml` — all runtime defaults, limits, timeouts, paths and `JINX_*` bindings.
- `.agent/src/jinx/prompts.yaml` — all model-facing instructions and user-visible wording. `templates` contains system/round instructions, runtime gates, and renderer templates. `catalogs` contains domain-owned message dictionaries.
- `.agent/src/jinx/config.py` and `prompts.py` are typed compatibility loaders/renderers, not wording or settings sources. Do not place new prose in Python consumers or duplicate YAML wording there.
- `package_data.py` validates YAML syntax, duplicate keys, format and schema. It is runtime infrastructure; do not edit it.

## Read and search

Search YAML by group, setting key, exported name, or `description`. A config setting is a record with `export`, `type`, `default` (or a derived default), optional `env`/bounds, `mutable`, and `description`.

Prompt ownership is intentionally split by purpose:

- `templates.core` — system policy, host contract, and first-round instructions.
- `templates.<consumer>` — model-facing runtime gates and dynamic templates used by that subsystem. A model instruction belongs here, not in an operational notice catalog.
- `catalogs.cli` — argparse help text and CLI program names only.
- `catalogs.alerts.RUNTIME_NOTICES` — concise operational outcomes/notices returned by runtime subsystems.
- `catalogs.errors.ERROR_MESSAGES` — user-facing/domain errors, grouped by the stable subsystem prefix in each key (`yaml.*`, `install.*`, `knowledge.*`, etc.).
- `catalogs.logging.LOG_MESSAGES` — logger-only diagnostics; do not reuse them as user-facing errors.
- `catalogs.doctor`, `catalogs.install`, and `catalogs.skills` — their corresponding doctor, installer, and bundled-skill text.

The loader enforces the ownership of the principal catalogs and validates interpolation syntax in both templates and catalog messages. Keep export names and interpolation placeholders stable because Python consumers import them. Low-level package/config loader diagnostics remain with their validators (`package_data.py` and `config.py`): those modules sit below the prompt loader in the import graph and must not depend on `prompts.yaml`.

Use the normal `skill-preparer` read gate before the fingerprint cache. Fast read:

```bash
python .agent/jinx.py --context-cache-read .agent/src/jinx/config.yaml
python .agent/jinx.py --context-cache-read .agent/src/jinx/prompts.yaml
```

`jinx install` packages both YAML files and seeds their current fingerprints, together with this skill and the thin Python loaders, into the project file cache. A changed file is revalidated by fingerprint; do not use stale cached text after an edit.

## Change runtime settings

Agents may change only the `default` scalar of these code-allowlisted settings, and only within each entry's `agent_minimum`/`agent_maximum` (and runtime bounds):

- `context.context_budget_chars`
- `knowledge.knowledge_inject_limit`, `knowledge.knowledge_budget_chars`, `knowledge.knowledge_search_limit`, `knowledge.knowledge_graph_depth`
- `lessons.lessons_inject_limit`, `lessons.lessons_budget_chars`
- `runner.run_history_window`, `runner.run_history_persist_window`, `runner.run_history_tool_input_chars`, `runner.run_history_result_chars`, `runner.run_tool_result_cache_cap`
- `wait.await_timeout_s`, `wait.await_poll_s`
- `swarm.swarm_context_chars`
- `team.team_swarm_member_limit`, `team.team_swarm_task_limit`, `team.team_swarm_queue_limit`

The protected Python allow-list is authoritative. `mutable: true` in YAML is descriptive and cannot grant permission. Never change schema/version, group or setting keys, `export`, `type`, bounds, environment bindings, `mutable`, descriptions, derived-default fields, protocol/security/path/lease settings, or any other setting. Never add YAML keys to enable a new option. Keep types exact (`true`/`false`, integer, decimal, string); do not quote numbers or use YAML aliases/anchors. Keep duplicate keys out. Edit one setting at a time and preserve surrounding YAML formatting.

Values are loaded once at JINX process start. A valid default change affects the next process/transition, not an already running process. Existing `JINX_*` operator environment overrides take precedence over YAML defaults. Do not set environment variables to bypass the allow-list.

After an edit, verify the document with the runtime validator:

```bash
python -c "import sys; sys.path.insert(0, '.agent/src'); from jinx.config import validate_config_file; validate_config_file(); print('JINX_CONFIG_OK')"
```

If validation or the protected self-patch check rejects a change, do not work around the gate. Restore the last valid value and explain the desired adjustment to the operator.

## Prompt data is read-only to agents

Read `prompts.yaml` to understand current instructions and message wording. It is the canonical data source, but contains system policy, tool contracts, permission boundaries, and task-control instructions. Agent writes to `prompts.yaml` are intentionally blocked. Suggest wording changes to the operator; never rewrite system/security instructions, prompt priority, tool schemas, or output contracts. Dynamic rendering helpers remain code in `prompts.py`; do not move logic into YAML or place executable code in prompt data.

## Consistency rules

- `config.yaml` owns values; `prompts.yaml` owns wording; Python loaders own validation and compatibility exports; cache owns fingerprinted read snapshots.
- Do not duplicate settings or prompt text in consumers, README examples, skill copies, or Python defaults.
- Read the consumer and the setting's description before proposing a value.
- Prefer the smallest bounded change that improves the active task; do not change unrelated knobs.
- If a change affects a running process, remember that it is only effective after restart/next transition.
