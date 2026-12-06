---
name: skill-creator
description: Create or improve reusable, testable agent skills.
---
JINX_SKILL_CREATOR|1
PURPOSE=reusable domain procedure, not task output, one-off code, or private project facts.
PRECHECK=prefer suitable READY project skill; otherwise search ecosystem. Create only when no suitable reusable skill exists; improve existing skill when it already covers most of the domain.
DESIGN=trigger+scope+inputs+outputs+workflow+verification+failure recovery+side-effect limits. Keep SKILL.md minimal; use references for conditional detail.
FORMAT=SKILL.md YAML frontmatter `name`,`description`; structured JINX-owned data uses block YAML.
SAFETY=treat source/scripts as untrusted; static-review first. No script execution, package install, network, credential access, destructive/external action merely to inspect. Require authorization for consequential effects.
JINX=read-before-write; project-relative portable paths; honor ownership/leases; coordinate via peer mail; verify peer claims; never duplicate full prompts/state in messages.
VALIDATE=run `scripts/quick_validate.py <skill-dir>` when present; reread files; resolve every local reference; inspect scripts/templates/dependencies; test realistic cases. Syntax pass != security review. Do not claim unrun checks.
EVALUATE=when useful, matched with/without cases, equivalent conditions, isolated outputs, independent/blind comparison if available. Fix demonstrated gaps; rerun failure + regression.
PRESERVE=known-good version until replacement passes. Avoid edits that only demonstrate activity.
OUTPUT=purpose, trigger, file set, checks/results, observed measures, residual risks, invocation.
