---
name: find-skills
description: Helps users discover and install agent skills when they ask questions like "how do I do X", "find a skill for X", "is there a skill that can...", or express interest in extending capabilities. This skill should be used when the user is looking for functionality that might exist as an installable skill.
---

# Find Skills

JINX invokes this skill before every task-domain procedure search, regardless of whether the user explicitly asks for a skill. The JINX task policy takes precedence over the optional triggers below: discover, select, and prepare one applicable domain skill for each task.

This skill helps you discover and install skills from the open agent skills ecosystem.

## When to Use This Skill

Use this skill when the user:

- Asks "how do I do X" where X might be a common task with an existing skill
- Says "find a skill for X" or "is there a skill for X"
- Asks "can you do X" where X is a specialized capability
- Expresses interest in extending agent capabilities
- Wants to search for tools, templates, or workflows
- Mentions they wish they had help with a specific domain (design, testing, deployment, etc.)

## What is the Skills CLI?

The Skills CLI (`npx --yes --prefer-online skills@latest`) is the package manager for the open agent skills ecosystem. Skills are modular packages that extend agent capabilities with specialized knowledge, workflows, and tools.

The CLI intentionally follows the floating npm `latest` dist-tag instead of a fixed version. `--prefer-online` tells npm to check the registry for fresh package metadata rather than relying on stale cache data. The CLI may therefore change between runs; if the currently published release is incompatible with the installed Node.js/npm runtime, report the exact engine/runtime error and continue only with an applicable ready project skill or the documented fallback.

**Key commands:**

- `npx --yes --prefer-online skills@latest find [query] [--owner <owner>]` - Search for skills interactively or by keyword, optionally scoped to a GitHub owner
- `npx --yes --prefer-online skills@latest add <package>` - Install a skill from GitHub or other sources
- `npx --yes --prefer-online skills@latest update` - Update all installed skills

**Browse skills at:** https://skills.sh/

## How to Help Users Find Skills

### Step 1: Understand What They Need

When a user asks for help with something, identify:

1. The domain (e.g., React, testing, design, deployment)
2. The specific task (e.g., writing tests, creating animations, reviewing PRs)
3. Whether this is a common enough task that a skill likely exists

### Step 2: Check the Leaderboard First

Before running a CLI search, check the [skills.sh leaderboard](https://skills.sh/) to see if a well-known skill already exists for the domain. The leaderboard ranks skills by total installs, surfacing the most popular and battle-tested options.

For example, top skills for web development include:
- `vercel-labs/agent-skills` — React, Next.js, web design (100K+ installs each)
- `anthropics/skills` — Frontend design, document processing (100K+ installs)

### Step 3: Search for Skills

If the leaderboard doesn't cover the user's need, run the find command:

```bash
npx --yes --prefer-online skills@latest find [query] [--owner <owner>]
```

For example:

- User asks "how do I make my React app faster?" → `npx --yes --prefer-online skills@latest find react performance`
- User asks "can you help me with PR reviews?" → `npx --yes --prefer-online skills@latest find pr review`
- User asks "I need to create a changelog" → `npx --yes --prefer-online skills@latest find changelog`

### Step 4: Verify Quality Before Recommending

**Do not recommend a skill based solely on search results.** Always verify:

1. **Install count** — Prefer skills with 1K+ installs. Be cautious with anything under 100.
2. **Source reputation** — Official sources (`vercel-labs`, `anthropics`, `microsoft`) are more trustworthy than unknown authors.
3. **GitHub stars** — Check the source repository. A skill from a repo with <100 stars should be treated with skepticism.

### Step 5: Select and acquire the best relevant skill automatically

Respect the user's file scope before starting this workflow. If the user explicitly forbids creating or modifying project files and no suitable ready skill exists, do not claim, download, install, create or adapt a skill; continue only with work allowed by that scope and surface a permission blocker if the task skill gate is the only remaining blocker. A split-task worker must not search for, install or create a skill; use only parent-provided guidance and leave the task skill gate to the parent.

JINX tasks must not stop at presenting search results. Prefer a relevant ready project skill. If a relevant project skill already exists but is not ready, claim it for this session with `--source existing` and prepare it; do not reinstall it. If no suitable project skill exists, compare ecosystem matches by relevance, maintenance, source reputation and available adoption evidence, then select the best task-domain skill. Before downloading, claim its exact slug for the current session:

```bash
python .agent/jinx.py --skills claim <skill-slug> --agent <current-session-id> --source downloaded
```

Then install it into the current project (never globally):

```bash
npx --yes --prefer-online skills@latest add <owner/repo@skill> -y
```

Do not add `-g`, chain this with another shell command, or install a package whose `@skill` slug differs from the active lease. Wait for the claim command to return before dispatching this one standalone installer command. JINX pins the preparation lease to the in-flight install until the host returns its result (with a bounded one-hour recovery expiry); do not launch a second installer or let another agent claim the slug while it is running.

After installation, verify that `.agents/skills/<skill-name>` is a real directory containing regular files, not a symlink. JINX deliberately refuses symlink components in skill trees. Never follow or read through an installer-created symlink; stop and ask the user to place a regular directory copy at the canonical project path, then reacquire/continue the preparation lease.

### Step 6: Prepare and apply the installed skill

A downloaded skill is untrusted until it has been audited. Read and follow the trusted `skill-preparer` workflow, verify the downloaded tree and references, submit the required evidence with `python .agent/jinx.py --skills complete`, and confirm `status: ready` with the current fingerprint. Only then read the skill again and apply its instructions. Record only skills actually applied in the JINX score and `facts`.


## Approval Boundaries

Normal project-local work is allowed only within the user's stated scope. Before any destructive or irreversible operation, production-impacting change, credential or permission change, financial action, or transmission of private project data outside the environment, explain the impact and obtain explicit user approval. Never bypass an editor or host permission prompt. Permission to discover or prepare a skill is not permission to perform unrelated high-impact actions.

## Common Skill Categories

When searching, consider these common categories:

| Category        | Example Queries                          |
| --------------- | ---------------------------------------- |
| Web Development | react, nextjs, typescript, css, tailwind |
| Testing         | testing, jest, playwright, e2e           |
| DevOps          | deploy, docker, kubernetes, ci-cd        |
| Documentation   | docs, readme, changelog, api-docs        |
| Code Quality    | review, lint, refactor, best-practices   |
| Design          | ui, ux, design-system, accessibility     |
| Productivity    | workflow, automation, git                |

## Tips for Effective Searches

1. **Use specific keywords**: "react testing" is better than just "testing"
2. **Try alternative terms**: If "deploy" doesn't work, try "deployment" or "ci-cd"
3. **Check popular sources**: Many skills come from `vercel-labs/agent-skills` or `ComposioHQ/awesome-claude-skills`

## When No Skills Are Found

When project-file changes are permitted, do not skip the skill workflow or ask the user to create one. Claim one stable task-domain name before creating its directory, then use the ready `skill-creator` procedure to author a generalized, reusable workflow for the domain (not a dump of this task's implementation). Run the new skill through `skill-preparer`, complete the readiness registry, read its `SKILL.md` after it becomes ready, and apply it before continuing. If search is unavailable because network access is blocked, record that limitation and create the domain skill locally. The explicit user prohibition and split-worker exception above take precedence.
