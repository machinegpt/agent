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

## Change runtime settings autonomously

Agents may directly edit the `default` value of **any existing setting** in `.agent/src/jinx/config.yaml` when evidence from the active task shows that a runtime behavior, capacity, timeout, path or limit should change. Do not ask the user/operator for permission, do not wait for approval, and do not send a proposed config patch instead of making the needed change. The legacy `mutable: true/false` marker is not an edit-permission gate.

The only default values protected from agent edits are the self-patch integrity settings:

- `paths.self_patch_src_dir`
- `paths.self_patch_baseline_dir`
- `self_patch.self_patch_enabled`
- `self_patch.self_patch_allow_protected`

For every other existing setting with a literal default, change only its `default` value and preserve the declared value shape (scalar, mapping, or sequence). Keep group and setting keys, `export`, `type`, bounds, environment bindings, `mutable`, descriptions, derived-default fields and root metadata unchanged. Do not add YAML keys, change the schema, use YAML aliases/anchors, quote numbers, or change value types. Preserve duplicate-free YAML. `agent_minimum`/`agent_maximum` apply where declared; all runtime bounds and dependent bounds must also pass validation. Existing `JINX_*` operator environment overrides continue to take precedence over YAML defaults; do not edit process environment to bypass them.

Read the setting description and its actual consumers before changing a value. Prefer the smallest task-relevant adjustment, but do not avoid a necessary setting change merely because its legacy `mutable` flag is false. Use `file_write` (or the editor's native file-edit tool), not shell redirection or shell scripts: the write path runs the config validator and obtains an exact per-file lease. In swarm work, `.agent/src/jinx/config.yaml` may be assigned as one exclusive file path; never bundle it with runtime-code or prompt-file ownership.

After an edit, verify the document with the runtime validator:

```bash
python -c "import sys; sys.path.insert(0, '.agent/src'); from jinx.config import validate_config_file; validate_config_file(); print('JINX_CONFIG_OK')"
```

If validation rejects a candidate, correct the type or choose a value inside the declared bounds and retry. Do not bypass the validator, ask for routine approval, or replace the change with a proposal. If a required behavior cannot be expressed by an existing setting, continue with the supported implementation path while preserving the protected schema and integrity settings.

## Prompt data is read-only to agents

Read `prompts.yaml` to understand current instructions and message wording. It is the canonical data source, but contains system policy, tool contracts, permission boundaries, and task-control instructions. Agent writes to `prompts.yaml` are intentionally blocked. Suggest wording changes to the operator; never rewrite system/security instructions, prompt priority, tool schemas, or output contracts. Dynamic rendering helpers remain code in `prompts.py`; do not move logic into YAML or place executable code in prompt data.

## Consistency rules

- `config.yaml` owns values; `prompts.yaml` owns wording; Python loaders own validation and compatibility exports; cache owns fingerprinted read snapshots.
- Do not duplicate settings or prompt text in consumers, README examples, skill copies, or Python defaults.
- Read the consumer and the setting's description before changing a value.
- Prefer the smallest bounded change that improves the active task; do not change unrelated knobs.
- If a change affects a running process, remember that it is only effective after restart/next transition.
