---
name: skill-creator
description: Create, review, test, and improve reusable agent skills. Use when a task needs a repeatable procedure, when an existing skill needs correction, or when measurable skill quality needs to be evaluated.
---

# Skill Creator

JINX requires one relevant task-domain skill for every task. First prefer a suitable existing ready skill or search and install one. When none exists, create a concise, generalized skill for the task's domain even when the immediate request is bounded; capture the reusable method, quality checks and failure modes, not one-off code changes, task outputs or private project facts. Prefer improving an existing skill when it already covers most of the workflow.


## Approval Boundaries

Normal project-local work is allowed only within the user's stated scope. Before any destructive or irreversible operation, production-impacting change, credential or permission change, financial action, or transmission of private project data outside the environment, explain the impact and obtain explicit user approval. Never bypass an editor or host permission prompt. Permission to discover or prepare a skill is not permission to perform unrelated high-impact actions.

## Required workflow

1. **Understand the job.** Respect explicit user scope. If the user forbids creating or modifying project files, do not create or alter any skill files; use a suitable ready skill or report the permission blocker. A split-task worker does not create, install or prepare skills. Read the relevant project files and existing skills first. Identify the user outcome, constraints, tools, safety boundaries, expected artifacts, and verifiable completion conditions. Ask a focused question only when a missing fact blocks safe progress.
2. **Check for reuse.** Search installed and project skills for an applicable procedure. Read the full candidate skill and its referenced material before deciding whether it applies.
3. **Design the smallest useful skill.** Define a narrow trigger description, a repeatable workflow, inputs, outputs, validation, failure recovery, and explicit limits. Use progressive disclosure: keep the main instructions concise and put detailed reference material in `references/`.
4. **Create or edit.** Use `SKILL.md` with YAML frontmatter (`name` and `description`). Use block-style YAML for all structured files. Do not add a second structured-data format.
5. **Validate.** Run `python .agents/skills/skill-creator/scripts/quick_validate.py .agents/skills/<skill-name>` (substitute the actual canonical skill path). This bundled read-only validator checks frontmatter; it does not replace the runtime registry checks or a security audit. Read the skill back from disk, check every referenced path, and test the workflow against realistic cases. Do not claim a test passed unless it was actually run.
6. **Evaluate.** When comparison is useful, run matched cases with and without the skill (or against the previous version). Keep prompts and conditions equivalent. Use independent workers when available, isolate their output directories, and have a reviewer compare results without knowing which version produced them.
7. **Improve conservatively.** Fix demonstrated weaknesses, not speculative edge cases. Re-run failed cases and a regression case. Preserve the last known-good version until the replacement passes.
8. **Report.** Summarize the skill's purpose, files changed, validations run, measured outcomes, remaining uncertainty, and how to invoke it.

## YAML evaluation files

Store evaluation inputs in `evals/evals.yaml`:

```yaml
skill_name: example-skill
evals:
  - id: 1
    name: validates_required_fields
    prompt: "Create a report containing the required fields."
    expected_output: "A complete report with all required fields."
    files: []
    expectations:
      - "The report contains every required field."
```

Store one run's grade in `grading.yaml`:

```yaml
expectations:
  - text: "The report contains every required field."
    passed: true
    evidence: "All required headings were found in the generated report."
summary:
  passed: 1
  failed: 0
  total: 1
  pass_rate: 1.0
execution_metrics:
  total_tool_calls: 8
  errors_encountered: 0
timing:
  total_duration_seconds: 24.5
  total_tokens: 4200
```

Use the following workspace layout; names are deliberately descriptive:

```text
<skill-name>-workspace/
  evals/
    evals.yaml
  iteration-1/
    eval-validate-required-fields/
      with_skill/
        run-1/
          outputs/
          grading.yaml
          timing.yaml
      baseline/
        run-1/
          outputs/
          grading.yaml
          timing.yaml
    benchmark.yaml
    benchmark.md
    review.md
```

`timing.yaml` records measurements available from the runtime. Never invent token counts or elapsed time. If the host does not expose a measurement, write `null` and explain why. Use `scripts/aggregate_benchmark.py` to aggregate compatible run directories.

## Multi-agent evaluation

When the runtime provides child-agent sessions, assign independent roles rather than asking every agent to repeat the same work:

- **Executor:** performs the case and writes only to its assigned output directory.
- **Verifier:** checks objective expectations and records evidence in `grading.yaml`.
- **Comparator:** receives anonymized outputs and returns a recommendation in `comparison.yaml`.
- **Analyst:** explains observed differences and suggests the smallest justified improvement.

Give every worker a bounded task, a unique output path, and a clear completion condition. Use the session board and mailbox to check active, completed, waiting, and stale workers. Coordinate shared-file edits with leases; do not let two workers write the same output. Stop redundant workers once their work is no longer needed. If child sessions are unavailable, perform the roles sequentially and state that parallel evaluation was unavailable.

## Quality rules

- Ground every claim in an inspected file, test result, or observed output.
- Prefer deterministic checks for objective requirements; reserve human review for quality judgments.
- Separate defects in the skill from defects in tools, permissions, environment, or task ambiguity.
- Track pass rate, runtime, tool calls, and tokens only when the runtime actually reports them.
- Treat a single successful run as a smoke test, not proof of reliability.
- Do not silently convert legacy data. New files use block-style YAML; incompatible legacy artifacts must be identified and explicitly migrated or retired.
- Never store credentials, private user data, or unrelated project content in a skill.

## References

Read `references/schemas.md` before creating evaluation or grading files. Read `agents/grader.md`, `agents/comparator.md`, or `agents/analyzer.md` when delegating those roles.
