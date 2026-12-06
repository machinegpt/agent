---
name: jinx-config
description: Find and inspect JINX runtime settings and tuning boundaries.
---
# JINX settings

**Source:** `.agent/src/jinx/config.py` (operator-owned; protected from agent edits).

**Find:** search `config.py` for `KNOWLEDGE_`, `RUN_`, `MAIL_`, `CONTEXT_`, `FILE_CACHE_`, `LESSONS_`, `SCOPED_`, `AWAIT_`, `SCOPE_`, `SHELL_`, `REASONING_`, `TEAM_`, `SPLIT_`, `SKILL_REGISTRY_`, or `SELF_PATCH_`. Read the consumer before recommending a value.

**Runtime:** values load once at process start. There is no per-task/session override API. `JINX_*` overrides are operator-provided startup settings; shell `export` changes only that child process. Do not edit `.agent/src/jinx`, set `JINX_*` from mutating shell commands, or weaken self-patch controls. Propose required changes to the operator; preserve validation bounds and protocol/schema invariants.

**Groups:** knowledge/search; runner/tool/round budgets; mail/leases/dedup; context/cache; lessons/memory; sessions/shell; reasoning/evidence; team/export; skills/split; self-patch.

**Fast read:** `python .agent/jinx.py --context-cache-read .agents/skills/jinx-config/SKILL.md` (after the normal `skill-preparer` read gate). `jinx install` seeds this skill and `config.py` into the fingerprint-verified project cache.
