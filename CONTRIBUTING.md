# Contributing and automated quality checks

JINX runs its quality checks automatically on every pull request and on pushes to
`main` or `master`. Contributors do not need to run the checks manually before
opening a pull request; GitHub Actions provides the repeatable result.

## What CI checks

- **Ruff** checks syntax-adjacent and high-signal correctness rules, including
  undefined names. The initial rule set intentionally avoids formatting-only
  churn and can be expanded as the existing codebase is brought into compliance.
- **Pyright** checks the runtime package using the `basic` type-checking policy
  configured in `pyproject.toml`.
- **Compile/import smoke checks** compile the package and import every module
  under CPython 3.15 on Linux, Windows, and macOS. Both public command-line
  entry points are also invoked with `--help`.
- **Distribution smoke check** builds the wheel and source distribution, installs
  the wheel in a clean environment, and invokes both installed entry points.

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
prove arbitrary runtime behavior or the absence of all bugs. Behavioral regression
coverage requires executable tests that exercise the relevant contracts and edge
cases. Property-based tests are particularly useful for parsers, state transitions,
path handling, and message/acknowledgement protocols; those tests should be added
when their inclusion in the repository is approved.
