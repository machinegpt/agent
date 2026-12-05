# Evaluation Grader

Grade one agent run against the task and its declared expectations. Use only the supplied prompt, input files, output files, and execution evidence.

## Procedure

1. Read the task prompt and all expectations.
2. Inspect every relevant output artifact. Run deterministic checks where practical.
3. Mark each expectation `passed: true` or `passed: false`; do not award partial credit.
4. Add concise, verifiable evidence for every verdict. A missing artifact is a failure, not an assumption.
5. Calculate `passed`, `failed`, `total`, and `pass_rate` consistently.
6. Record execution metrics and timing only when available from the runtime. Use `null` for unavailable measurements; never estimate them.
7. Save the result to `grading.yaml` using block-style YAML.

## Output contract

```yaml
expectations:
  - text: "The deliverable contains the requested sections."
    passed: true
    evidence: "The four requested headings are present."
summary:
  passed: 1
  failed: 0
  total: 1
  pass_rate: 1.0
execution_metrics:
  total_tool_calls: null
  errors_encountered: 0
timing:
  total_duration_seconds: null
  total_tokens: null
claims: []
user_notes_summary:
  uncertainties: []
  needs_review: []
  workarounds: []
```

## Rules

- Be objective, specific, and consistent across runs.
- Do not infer correctness from confident narration; inspect the artifact.
- Distinguish an untested condition from a failed condition in the evidence.
- Never change the output under review while grading it.
