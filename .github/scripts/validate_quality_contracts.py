# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root.

import re
import tempfile
from pathlib import Path
from unittest.mock import patch

from jinx import install as installer
from jinx import prompts


def validate_install_source_sync():
    """The project runtime must always be an exact copy of the canonical release."""
    # A stale generated kit in a source checkout must never shadow tracked files.
    with tempfile.TemporaryDirectory() as temporary:
        checkout = Path(temporary) / "checkout"
        package = checkout / ".agent" / "src" / "jinx"
        package.mkdir(parents=True)
        (checkout / "pyproject.toml").write_text('[project]\nname = "jinx"\n', encoding="utf-8")
        for relative, content in {
            ".agent/jinx.py": "canonical launcher\n",
            ".gitignore": "canonical ignore\n",
            "setup.py": "# build\n",
            "MANIFEST.in": "# manifest\n",
            "LICENSE.md": "license\n",
            "LICENSE_RU.md": "лицензия\n",
            "LICENSE_ZH.md": "许可证\n",
        }.items():
            target = checkout / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        for relative in installer._REQUIRED_RUNTIME_FILES:
            target = package / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("# canonical source\n", encoding="utf-8")
        stale_kit = package / "_kit"
        stale_kit.mkdir()
        (stale_kit / "jinx.py").write_text("stale generated launcher\n", encoding="utf-8")
        with patch.object(installer, "PKG", package):
            kit = installer.find_kit()
        if kit.entry != checkout / ".agent" / "jinx.py":
            raise SystemExit("source checkout selected a stale generated _kit instead of tracked files")

    # Local edits, stale modules, bytecode and release sidecars are replaced/removed.
    with tempfile.TemporaryDirectory() as temporary:
        agent = Path(temporary) / ".agent"
        package = agent / "src" / "jinx"
        package.mkdir(parents=True)
        release = {
            "jinx.py": b"print('canonical launcher')\n",
            "src/jinx/__init__.py": b"from .runtime import VALUE\n",
            "src/jinx/runtime.py": b"VALUE = 'current release'\n",
            "LICENSE.md": b"current license\n",
        }
        old_runtime = b"VALUE = 'old release'\n"
        (package / "__init__.py").write_bytes(b"old package\n")
        (package / "runtime.py").write_bytes(old_runtime)
        (package / "obsolete.py").write_bytes(b"old module\n")
        (package / "untracked.py").write_bytes(b"unlisted module\n")
        cache = package / "__pycache__"
        cache.mkdir()
        (cache / "runtime.cpython-315.pyc").write_bytes(b"old bytecode")
        (agent / "jinx.py").write_bytes(b"old launcher\n")
        (agent / "jinx.py.new").write_bytes(b"older staged launcher\n")
        (package / "runtime.py.new").write_bytes(b"staged stale runtime\n")
        known = {
            "src/jinx/runtime.py": installer.digest(old_runtime),
            "src/jinx/obsolete.py": installer.digest(b"old module\n"),
        }
        installer._prune_runtime_package(agent, release)
        _done, installed = installer.install_runtime(agent, release, known, force=False)
        for relative, expected in release.items():
            if (agent / relative).read_bytes() != expected:
                raise SystemExit(f"installer did not replace {relative} from the current release")
        for stale in (
            package / "obsolete.py", package / "untracked.py", package / "__pycache__",
            package / "runtime.py.new", agent / "jinx.py.new",
        ):
            if stale.exists():
                raise SystemExit(f"installer retained stale runtime asset: {stale.relative_to(agent)}")
        if installed != {name: installer.digest(data) for name, data in release.items()}:
            raise SystemExit("installed runtime manifest does not describe the exact release payload")

    # --force must not permit a package swap while a project run is active.
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        agent = root / ".agent"
        agent.mkdir()
        (agent / "jinx_run_state.yaml").write_text("active: true\n", encoding="utf-8")
        messages = []
        status = installer.install(root, force=True, out=messages.append)
        if status == 0 or not any("run is in progress" in message for message in messages):
            raise SystemExit("--force bypassed the active-run installation safety check")

    # Doctor must fail closed on an extra importable module that is not in the release.
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        kit = installer.find_kit()
        expected = installer.runtime_files(kit)
        agent = root / ".agent"
        for relative, data in expected.items():
            installer._write(agent / relative, data)
        rogue = agent / "src" / "jinx" / "legacy.py"
        rogue.write_text("VALUE = 'stale'\n", encoding="utf-8")
        status, _label, _hint = installer._runtime_payload_check(root, kit)
        if status != "FAIL":
            raise SystemExit("doctor did not fail on an unlisted importable runtime module")


validate_install_source_sync()

# The installed instruction files must be rendered from the canonical
# project-rules template so jinx install and jinx doctor agree.
rules_pattern = re.compile(
    r"<!--\s*JINX:BEGIN\b.*?-->.*?<!--\s*JINX:END\s*-->", re.S
)
manual_sections = (
    "Peer coordination", "Host handling for split requests",
    "Host handling for helper handoffs", "Anti-stop / host-drive gate",
    "Autonomous decisions", "Autonomous task pickup",
    "Evidence-led recovery and disagreement resolution", "Temporary files",
)
manual_section_text = {heading: [] for heading in manual_sections}

# Updating the managed block must leave project-owned text on both sides
# untouched. This is especially important now that the managed JINX block
# includes the complete host contract rather than a shorter prefix.
with tempfile.TemporaryDirectory() as temporary:
    path = Path(temporary) / "AGENTS.md"
    prefix = "# Project-owned prefix\n\n"
    suffix = "\n\n# Project-owned suffix\n"
    old_block = (
        "<!-- JINX:BEGIN (test) -->\n"
        "old managed instructions\n"
        "<!-- JINX:END -->"
    )
    new_block = (
        "<!-- JINX:BEGIN (test) -->\n"
        "new managed instructions\n"
        "<!-- JINX:END -->"
    )
    path.write_text(prefix + old_block + suffix, encoding="utf-8")
    status, _recorded = installer.merge_block(
        path, new_block, rules_pattern, "test host rules",
        installer.digest(old_block.encode("utf-8")),
    )
    if status != "updated" or path.read_text(encoding="utf-8") != prefix + new_block + suffix:
        raise SystemExit("updating a managed instruction block changed text outside its markers")

for name in ("CLAUDE.md", "AGENTS.md", "GEMINI.md"):
    rendered = prompts.project_instruction_block(name)
    if "MODEL_POLICY:" not in rendered:
        raise SystemExit(f"{name}: canonical project rules omit MODEL_POLICY")
    content = Path(name).read_text(encoding="utf-8").replace("\r\n", "\n")
    match = rules_pattern.search(content)
    if match is None or match.group(0) != rendered:
        raise SystemExit(f"{name}: generated JINX rules differ from the canonical template")
    if (content[:match.start()] + content[match.end():]).strip():
        raise SystemExit(f"{name}: required host instructions remain outside the installable JINX block")
    if "<!-- SPDX-License-Identifier: LicenseRef-JINX-EULA -->" not in rendered:
        raise SystemExit(f"{name}: the installed JINX block omits its SPDX notice")
    elr_host_requirements = (
        "A failed attempt is evidence about that method",
        "smallest decisive check",
        "continue independent work",
        "do not refuse solely because a prior attempt failed",
    )
    if any(item.casefold() not in rendered.casefold() for item in elr_host_requirements):
        raise SystemExit(f"{name}: installable host contract is missing evidence-led recovery guidance")

    # Every operational host instruction must be in the same canonical block
    # that `jinx install` writes to downstream editor projects.
    for heading in manual_sections:
        section_heading = f"## {heading}"
        if rendered.count(section_heading) != 1:
            raise SystemExit(f"{name}: expected exactly one installable {section_heading!r} section")
        section = re.search(
            rf"^## {re.escape(heading)}\s*\n(.*?)(?=^## |\Z)", rendered, re.M | re.S
        )
        if section is None:
            raise SystemExit(f"{name}: could not extract {section_heading!r}")
        manual_section_text[heading].append(section.group(1).strip())
    for required_text in (
        "JINX_HOST_METADATA_JSON", "host_team.context_role",
        "A joined helper is a room peer only",
        "cannot claim root DAG assignments", "dispatch or resize workers",
        "create/join another helper", "do not execute it",
        "do not open an unrelated task",
    ):
        if required_text.casefold() not in rendered.casefold():
            raise SystemExit(f"{name}: installable host instructions omit {required_text!r}")
    if "If a helper prints another [JINX_TEAM] line, drive that helper too" in rendered:
        raise SystemExit(f"{name}: recursive helper handoff is still authorized")

for heading, variants in manual_section_text.items():
    if len(set(variants)) != 1:
        raise SystemExit(f"manual {heading!r} section differs between editor instruction files")

# Translated host documentation must describe the same trusted metadata source
# and dynamic queue capacity as the runtime. Reject the former YAML attestation
# and fixed-five-worker contract before it can drift back into a README.
for readme in ("README.md", "README_RU.md", "README_ZH.md"):
    content = Path(readme).read_text(encoding="utf-8")
    if ("JINX_HOST_METADATA_JSON" not in content
            or "response_field: JINX_HOST_METADATA_JSON.host_team" not in content
            or 'producer: "trusted CLI host adapter outside model-generated response YAML"' not in content
            or "model_may_author: false" not in content
            or "cryptographic_signature: false" not in content
            or "adapter_must_protect_from_model_and_worker: true" not in content
            or "fields: [host_capabilities, host_facilities, host_team]" not in content
            or "minimum_concurrency: 1" not in content):
        raise SystemExit(f"{readme}: trusted metadata path or one-worker minimum is missing")
    stale_contracts = (
        "content + top-level host_team", "response_field: host_team",
        "minimum_concurrency: 5", "Host writes content and top-level host_team",
        "Write response: content plus top-level host_team",
        "Хост записывает content и top-level host_team",
        "Записать ответ: content и top-level host_team",
        "宿主写入 content 和顶层 host_team", "写入响应：content 和顶层 host_team",
        "must return a top-level `host_team` field",
        "В ответе он обязан передать top-level `host_team`",
        "宿主必须在响应顶层返回 `host_team`",
        "The team response must echo `host_team`",
        "В ответе на `team` хост должен повторить `host_team`",
        "团队响应才能重复返回 `host_team`",
        "Пять стартовых назначений запускаются", "五个初始 assignment 会",
    )
    for stale in stale_contracts:
        if stale in content:
            raise SystemExit(f"{readme}: stale host capability contract remains: {stale!r}")

protocol = prompts.USER_ACCOUNTABILITY_PROTOCOL
required = (
    "USER_ACCOUNTABILITY|v1",
    "TASK-RELEVANT AUDIT",
    "DIRECT CHALLENGE",
    "MUTUAL ACCOUNTABILITY",
    "TRANSIENT_USER_CONTEXT",
    "VISIBLE DELIVERY",
)
missing = [item for item in required if item not in protocol]
if missing:
    raise SystemExit(f"user-accountability prompt is incomplete: {missing}")

intent_protocol = prompts.USER_INTENT_CONTEXT_PROTOCOL
intent_required = (
    "TRANSIENT_USER_CONTEXT|v1",
    "EVIDENCE AND CONFIDENCE",
    "RECONSTRUCT CHANGING INTENT",
    "STATE-INFORMED COLLABORATION",
    "PRIVACY AND SCOPE",
    "Temporary hypotheses are ephemeral task",
)
missing_intent = [item for item in intent_required if item not in intent_protocol]
if missing_intent:
    raise SystemExit(f"user-intent context prompt is incomplete: {missing_intent}")
for name in ("ENGINEERING_REALITY_PROTOCOL", "ENGINEERING_REALITY_PROTOCOL_STANDARD"):
    text = getattr(prompts, name)
    if "USER_INTENT_CONTEXT_PROTOCOL" not in text:
        raise SystemExit(f"{name} conflicts with or omits the transient user-context contract")
if "infer personality, emotions or hidden motives" in prompts.ENGINEERING_REALITY_PROTOCOL:
    raise SystemExit("engineering protocol still blanket-forbids task-relevant transient-state context")

# Product-quality rules must live in the active, depth-aware prompt path.
if "DOMAIN_SPECIALIZATION=" not in prompts.SYSTEM_PROMPT:
    raise SystemExit("task profiles are missing domain-specific specialization guidance")
if "Select the solution approach from the actual outcome" not in prompts.TASK_PREFLIGHT_PROTOCOL:
    raise SystemExit("preflight is missing outcome-led solution selection")
if "do not start from a preferred technology" not in prompts.TASK_PREFLIGHT_PROTOCOL.casefold():
    raise SystemExit("preflight still permits preferred-stack-first decisions")
if "target users and their job-to-be-done" not in prompts.TASK_PREFLIGHT_PROTOCOL:
    raise SystemExit("preflight design is missing a product/user outcome contract")
if "SOLUTION AND PRODUCT CONTRACT" not in prompts.ENGINEERING_REALITY_PROTOCOL_STANDARD:
    raise SystemExit("standard work is missing the product implementation contract")
if "DOMAIN AND PRODUCT REALITY" not in prompts.ENGINEERING_REALITY_PROTOCOL:
    raise SystemExit("deep work is missing software/game product verification guidance")
if "CONCEPT_DESIGN=" not in prompts.TASK_PREFLIGHT_PROTOCOL:
    raise SystemExit("preflight is missing outcome-led concept design")
if "Preserve the full original ambition" not in prompts.TASK_PREFLIGHT_REMINDER:
    raise SystemExit("preflight continuation can silently narrow accepted scope")
elr_required = (
    "EVIDENCE_LED_RECOVERY|v1", "NON_FINALITY=", "FAILURE_RECORD=", "DIAGNOSE=",
    "PIVOT=", "DISAGREEMENT=", "BOUNDS=", "PROGRESS=", "BLOCKER=",
)
missing_elr = [item for item in elr_required if item not in prompts.COGNITIVE_PROTOCOL]
if missing_elr:
    raise SystemExit(f"always-on evidence-led recovery protocol is incomplete: {missing_elr}")
if "FAILURE_RECOVERY:" not in prompts.ROUND_REASONING_PROTOCOL:
    raise SystemExit("per-pass reasoning omits evidence-led failure recovery")
if "do not refuse solely because a prior attempt failed" not in prompts.COGNITIVE_PROTOCOL:
    raise SystemExit("explicit user retry requests can be rejected based on an earlier failure")
if "is not proof that the objective is impossible" not in prompts.SPLIT_RETRY_CONTEXT_FACT:
    raise SystemExit("split retry context still treats a previous failed attempt as final")
if "materially different follow-up/recovery task" not in prompts.SWARM_COORDINATOR_GUIDANCE:
    raise SystemExit("coordinator does not recover the parent goal after a bounded task exhausts attempts")
if "evaluate that approach on its merits" not in prompts.SWARM_WORKER_GUIDANCE:
    raise SystemExit("worker can refuse a new approach solely because an earlier approach failed")
if "falsifiable check" not in prompts.REASONING_PROTOCOL:
    raise SystemExit("conditional failure reasoning omits evidence-based disagreement resolution")
if "conduct a separate red-team pass" not in prompts.ROUND_REASONING_PROTOCOL:
    raise SystemExit("quality sweep is missing a true independent challenge path")
if "design-only review is not final product verification" not in prompts.AGENT_PROFILE_DIRECTIVES["verification"]:
    raise SystemExit("verification profile can pass before the integrated product exists")
if "append a distinct final-verification task wave" not in prompts.TASK_PREFLIGHT_PROTOCOL:
    raise SystemExit("preflight does not plan a final independent verification pass")
if "command_sha256" in prompts.TOOL_TEXT["bash_exec.description"]:
    raise SystemExit("bash_exec prompt still requires an editor-generated command hash")
if "content_sha256" in prompts.TOOL_TEXT["file_read.description"]:
    raise SystemExit("file_read prompt still requires an editor-generated content hash")

# The same renderer is used for coordinator and worker model passes.
# Verify the unconditional overlay survives first/subsequent passes
# at every task depth, not just in the source catalog.
states = {
    "light": "preflight:\n  depth: light\n",
    "standard": "preflight:\n  depth: standard\n",
    "deep": "preflight:\n  depth: deep\n",
}
for depth, state in states.items():
    for work_pass in (1, 2):
        rendered = prompts.construct_round_prompt(
            work_pass, 0, state, split_capable=True
        )
        if rendered.count("USER_ACCOUNTABILITY|v1") != 1:
            raise SystemExit(
                f"user-accountability overlay missing/duplicated: {depth}, pass {work_pass}"
            )
        if depth == "standard" and "SOLUTION AND PRODUCT CONTRACT" not in rendered:
            raise SystemExit(f"standard solution/product contract missing: pass {work_pass}")
        if depth == "deep" and "DOMAIN AND PRODUCT REALITY" not in rendered:
            raise SystemExit(f"deep domain/product contract missing: pass {work_pass}")
        if rendered.count("TRANSIENT_USER_CONTEXT|v1") != 1:
            raise SystemExit(
                f"user-intent context missing/duplicated: {depth}, pass {work_pass}"
            )
        if "OBSERVATION → CONFLICT/PATTERN → CONSEQUENCE" not in rendered:
            raise SystemExit(f"accountability delivery rule missing: {depth}")
        change_markers = ("REPLACEMENT", "REFINEMENT", "EXPLORATION", "REACTION", "CONFLICT", "preserve compatible work", "inspect what missed the goal")
        rendered_folded = rendered.casefold()
        missing_change = [marker for marker in change_markers if marker.casefold() not in rendered_folded]
        if missing_change:
            raise SystemExit(f"intent-change reasoning missing: {depth}, pass {work_pass}: {missing_change}")
        if rendered.count("JINX_SWARM_REQUIRED|v6") != 1:
            raise SystemExit(f"root swarm mandate missing/duplicated: {depth}, pass {work_pass}")
        if (rendered.count("EVIDENCE_LED_RECOVERY|v1") != 1
                or rendered.count("WORK_REASONING|v3") != 1
                or "FAILURE_RECOVERY:" not in rendered):
            raise SystemExit(f"root evidence-led recovery overlay missing/duplicated: {depth}, pass {work_pass}")
        if "smallest decisive check" not in rendered.casefold():
            raise SystemExit(f"root prompt lacks a concrete disagreement-resolution method: {depth}, pass {work_pass}")
        if ("MODEL=" not in rendered
                or "user-selected editor model takes precedence" not in rendered.casefold()
                or "never downgrade or use an implicit weaker worker default" not in rendered.casefold()):
            raise SystemExit(f"coordinator model inheritance policy missing: {depth}, pass {work_pass}")
        if rendered.count("JINX_SUPERVISION|v1") != 1:
            raise SystemExit(f"supervision contract missing/duplicated: {depth}, pass {work_pass}")
        worker_rendered = prompts.construct_round_prompt(
            work_pass, 0, state, split_capable=True, swarm_worker=True
        )
        if (worker_rendered.count("JINX_SWARM_WORKER|v3") != 1
                or "JINX_SWARM_REQUIRED|v6" in worker_rendered
                or worker_rendered.count("JINX_SUPERVISION|v1") != 1):
            raise SystemExit(f"worker swarm contract invalid: {depth}, pass {work_pass}")
        if ("MODEL=" not in worker_rendered
                or "exact model and generation settings inherited from the coordinator" not in worker_rendered.casefold()
                or "lower-tier default or downgrade" not in worker_rendered.casefold()):
            raise SystemExit(f"worker model inheritance policy missing: {depth}, pass {work_pass}")
        if (worker_rendered.count("EVIDENCE_LED_RECOVERY|v1") != 1
                or "evaluate that approach on its merits" not in worker_rendered.casefold()
                or "do not debate in circles" not in worker_rendered.casefold()):
            raise SystemExit(f"worker evidence-led recovery guidance missing: {depth}, pass {work_pass}")
unavailable = prompts.construct_round_prompt(1, 0, states["light"], split_capable=False)
if "JINX_SWARM_CAPABILITY_UNAVAILABLE|v3" not in unavailable:
    raise SystemExit("single-session capability limitation is not disclosed")
from jinx import split as split_runtime, state as state_runtime
from jinx import tools as tools_runtime

# Installed editor skills must be exact outputs of the canonical
# renderers and describe the trusted adapter contract.
source_checkout_python = "uv run --managed-python --python 3.15 python"
skill_renderers = {
    ".agents/skills/jinx/SKILL.md": prompts.agents_skill(source_checkout_python, shell="bash"),
    ".claude/skills/jinx/SKILL.md": prompts.claude_skill(source_checkout_python, shell="bash"),
}
for skill_path, expected_skill in skill_renderers.items():
    skill_text = Path(skill_path).read_text(encoding="utf-8")
    if skill_text.replace("\r\n", "\n") != expected_skill:
        raise SystemExit(f"{skill_path} differs from the canonical skill renderer")
    capability_line = next((line for line in skill_text.splitlines() if line.startswith("CAPABILITY_HANDSHAKE:")), "")
    facilities_line = next((line for line in skill_text.splitlines() if line.startswith("NATIVE_FACILITIES:")), "")
    if ("JINX_HOST_METADATA_JSON" not in capability_line
            or "context_role: root_coordinator" not in capability_line
            or "leaf_worker" not in capability_line
            or "Never author a top-level `host_team`" not in capability_line):
        raise SystemExit(f"{skill_path} does not define trusted process-role metadata")
    if ("Never author `host_facilities`" not in facilities_line
            or "JINX_HOST_METADATA_JSON" not in facilities_line
            or "host_facilities: []" not in facilities_line
            or "On every `llm_generate` response" in facilities_line):
        raise SystemExit(f"{skill_path} does not use trusted host-facilities metadata")

# v2 makes dynamic-workforce queues explicit. New readers keep v1
# compatibility. Old v1-only readers must reject v2 instead of
# silently accepting a shape they cannot validate.
if (split_runtime.PROTOCOL_VERSION != 2
        or not {1, 2}.issubset(split_runtime.SUPPORTED_PROTOCOL_VERSIONS)):
    raise SystemExit("split queue protocol does not expose the v1-read/v2-write compatibility contract")
model_request = tools_runtime.host_capability_request()
metadata_transport = model_request.get("trusted_metadata_transport", {})
team_request = model_request.get("team_orchestration", {})
if (metadata_transport.get("environment_variable") != "JINX_HOST_METADATA_JSON"
        or metadata_transport.get("model_may_author") is not False
        or metadata_transport.get("adapter_must_protect_from_model_and_worker") is not True
        or team_request.get("response_field") != "JINX_HOST_METADATA_JSON.host_team"
        or team_request.get("minimum_concurrency") != 1):
    raise SystemExit("host capability request no longer defines the trusted one-worker-minimum metadata contract")
model_policy_request = model_request.get("generation_model_policy", {})
if model_policy_request.get("selection_order") != ["user_settings", "editor_maximum"]:
    raise SystemExit("host model policy does not prioritize the user's explicit editor selection")
if model_policy_request.get("allow_downgrade") is not False:
    raise SystemExit("host model policy permits a model downgrade")
if model_policy_request.get("selection_scope") != "coordinator_and_every_llm_generation":
    raise SystemExit("model policy does not cover coordinator generations")
if model_policy_request.get("apply_and_verify_before_generation") is not True:
    raise SystemExit("model policy does not require verification before generation")
if model_policy_request.get("if_selection_unavailable_or_unverifiable") != "stop_before_generation_and_report_blocker":
    raise SystemExit("model policy permits an unverified model fallback")
if model_policy_request.get("swarm_workers") != "same_effective_model_as_coordinator":
    raise SystemExit("host model policy does not require exact coordinator/worker model matching")
valid_host_team = {
    "available": True, "native": True, "context_role": "root_coordinator",
    "spawn_tool": "agent_spawn", "max_concurrency": 5,
    "model_policy": {
        "verified": True, "selection_source": "user_settings",
        "user_selection_preserved": True, "effective_model_verified": True,
        "workers_match_coordinator": True, "generation_settings_preserved": True,
        "allow_downgrade": False, "effective_model_id": "provider/model:opaque-id",
    },
    "worker_spawn_policy": {
        "verified": True, "worker_spawn_denied": True, "shell_cli_reentry_denied": True,
        "root_control_plane_write_denied": True, "control_plane_write_scope": "all_write_surfaces",
        "scope": "every_worker_context", "enforcement": "native_tool_exclusion",
        "shell_reentry_enforcement": "native_command_permission_deny",
        "control_plane_write_enforcement": "native_permission_policy",
    },
    "coordinator_shell_policy": {
        "verified": True, "task_cli_reentry_denied": True,
        "supervisor_cli_allowlist_only": True, "scope": "root_coordinator_context",
        "enforcement": "native_command_permission_deny",
    },
}
if tools_runtime.native_team_capacity(valid_host_team) != 5:
    raise SystemExit("valid no-downgrade host model policy did not authorize native capacity")
one_slot_host_team = {**valid_host_team, "max_concurrency": 1}
if tools_runtime.native_team_capacity(one_slot_host_team) != 1:
    raise SystemExit("one verified native child slot was incorrectly rejected")
editor_maximum_policy = {
    **valid_host_team,
    "model_policy": {**valid_host_team["model_policy"], "selection_source": "editor_maximum"},
}
if tools_runtime.native_team_capacity(editor_maximum_policy) != 5:
    raise SystemExit("editor-maximum model selection did not satisfy the host model policy")
invalid_model_policies = (
    {},
    {**valid_host_team, "model_policy": {**valid_host_team["model_policy"], "selection_source": "guessed_tier"}},
    {**valid_host_team, "model_policy": {**valid_host_team["model_policy"], "workers_match_coordinator": False}},
    {**valid_host_team, "model_policy": {**valid_host_team["model_policy"], "generation_settings_preserved": False}},
    {**valid_host_team, "model_policy": {**valid_host_team["model_policy"], "allow_downgrade": True}},
    {**valid_host_team, "model_policy": {**valid_host_team["model_policy"], "verified": False}},
)
for invalid_host_team in invalid_model_policies:
    if tools_runtime.native_team_capacity(invalid_host_team) != 0:
        raise SystemExit("native team dispatch accepted an absent or unsafe model policy")
if tools_runtime.native_team_capacity({**valid_host_team, "context_role": "leaf_worker"}) != 0:
    raise SystemExit("leaf worker process was allowed to become a native team coordinator")
valid_plan = {"version": split_runtime.PROTOCOL_VERSION, "max_concurrency": None, "workspace_mode": "worktree", "tasks": [
    {"id": "primary", "description": "Research and prepare the requested outcome", "profile": "research", "acceptance": ["Primary findings are evidenced"], "depends_on": [], "reads": ["docs/requirements.md"], "writes": ["reports/primary.md"]},
    {"id": "review", "description": "Independently verify assumptions and risks", "profile": "verification", "acceptance": ["Independent review identifies gaps"], "depends_on": [], "reads": ["docs/constraints.md"], "writes": []},
    {"id": "integrate", "description": "Integrate accepted findings", "profile": "implementation", "acceptance": ["Integrated outcome is ready"], "depends_on": ["primary", "review"], "reads": ["reports/primary.md"], "writes": ["reports/final.md"]},
]}
split_runtime.validate_required_swarm_plan(valid_plan)
legacy_v1_plan = {**valid_plan, "version": 1}
migrated_v1_plan = split_runtime.validate_plan(legacy_v1_plan)
if migrated_v1_plan.get("version") != split_runtime.PROTOCOL_VERSION:
    raise SystemExit("legacy v1 split plan was not normalized to the current v2 writer format")
# Staffing and concurrency are dynamic: one-task projects, four-way
# parallelism and an unspecified legacy hint are valid. The runtime
# dispatches only up to current trusted host capacity.
one_task_plan = {
    **valid_plan, "tasks": [valid_plan["tasks"][0]], "max_concurrency": 1,
}
split_runtime.validate_required_swarm_plan(one_task_plan)
four_task_plan = {
    **valid_plan, "max_concurrency": 4,
    "tasks": [*valid_plan["tasks"], {
        "id": "security_review", "description": "Review security assumptions",
        "profile": "verification", "acceptance": ["Security risks are checked"],
        "depends_on": [], "reads": ["docs/security.md"], "writes": [],
    }],
}
split_runtime.validate_required_swarm_plan(four_task_plan)
legacy_hint_plan = {
    **valid_plan,
    "tasks": [{**task, "model_hint": "provider-specific-lower-tier"} for task in valid_plan["tasks"]],
}
normalized_hint_plan = split_runtime.validate_plan(legacy_hint_plan)
if any(task["model_hint"] for task in normalized_hint_plan["tasks"]):
    raise SystemExit("legacy task model_hint was forwarded instead of being ignored")
invalid_plans = ({**valid_plan, "workspace_mode": "shared"},)
for invalid_plan in invalid_plans:
    try:
        split_runtime.validate_required_swarm_plan(invalid_plan)
    except split_runtime.SplitError:
        pass
    else:
        raise SystemExit("root swarm accepted a plan without worktree isolation")
overlapping_plan = {
    **valid_plan,
    "tasks": [valid_plan["tasks"][0],
        {**valid_plan["tasks"][1], "reads": ["reports/primary.md"]},
        valid_plan["tasks"][2]],
}
if not any("overlap" in item.casefold() for item in split_runtime.plan_diagnostics(overlapping_plan)):
    raise SystemExit("root DAG diagnostics missed a concurrent read/write overlap")
import os
from types import SimpleNamespace
from unittest.mock import patch

from jinx import barrier as barrier_runtime, recovery as recovery_runtime
from jinx import runner as runner_runtime, scope as scope_runtime, tools as tools_runtime
from jinx import sessions as sessions_runtime, supervision as supervision_runtime

# One canonical host-result classifier is shared by the runner and
# recovery vault. Keep refusals and failures consistent at both sites.
host_result_cases = (
    ({"executed": True}, True, True),
    ({"executed": True, "status": "blocked"}, False, False),
    ({"executed": True, "status": "error"}, True, False),
    ({"executed": True, "synthetic": True}, False, False),
    ({"executed": True, "error": {"message": "failed"}}, True, False),
)
for host_result, was_executed, succeeded in host_result_cases:
    assert tools_runtime.host_result_was_executed(host_result) is was_executed
    assert tools_runtime.host_result_succeeded(host_result) is succeeded
    assert runner_runtime._tool_result_was_executed(host_result) is was_executed
    assert runner_runtime._tool_result_succeeded(host_result) is succeeded
    assert recovery_runtime._host_result_reports_success(host_result) is succeeded
# Use the editor's native project search only when the active host
# explicitly advertises it. Otherwise, the model must retain its normal
# shell/read fallback instead of assuming a tool exists.
assert "prefer it over shell grep/rg" in prompts.TOOL_TEXT["project_search.description"]
advertised_tools = tools_runtime.tool_schema(host_capabilities=["project_search"])
fallback_tools = tools_runtime.tool_schema(host_capabilities=[])
assert any(item["name"] == "project_search" for item in advertised_tools)
assert not any(item["name"] == "project_search" for item in fallback_tools)
assigned_worker = SimpleNamespace(split_task="task-a", split_team="root", session=None, sid="worker")
joined_helper = SimpleNamespace(split_task="", split_team="", session=SimpleNamespace(card=lambda: {"room": "root"}), sid="helper", briefing=None, parent="")
root_coordinator = SimpleNamespace(split_task="", split_team="", session=SimpleNamespace(card=lambda: {"room": "root"}), sid="root", briefing=None, parent="")
assert sessions_runtime.is_swarm_worker(assigned_worker)
assert sessions_runtime.is_swarm_worker(joined_helper)
assert not sessions_runtime.is_swarm_worker(root_coordinator)

# Single-session work must work without optional host tools, while a
# failed dispatch revokes native capacity for the rest of this run.
with patch.object(runner_runtime, "_host_metadata_from_environment", return_value={}):
    model_authored_positive_claim = {}
    runner_runtime._update_host_team_capability(
        model_authored_positive_claim,
        {"host_team": {"available": True, "native": True, "context_role": "root_coordinator",
                       "spawn_tool": "agent_spawn", "max_concurrency": 5}},
    )
    if (runner_runtime._native_team_capacity(model_authored_positive_claim) != 0
            or model_authored_positive_claim.get("host_team", {}).get("available") is not False):
        raise SystemExit("model-authored positive host_team claim bypassed trusted environment metadata")
    capability_state = {}
    runner_runtime._update_host_capabilities(capability_state, {})
    assert capability_state == {"host_capabilities": [], "host_capabilities_confirmed": True}
    runner_runtime._update_host_team_capability(
        capability_state, {"host_team": {"available": False, "reason": "adapter refused"}},
        dispatch_response=True,
    )
    assert capability_state["host_team"]["available"] is False
    assert capability_state["native_dispatch_blocked"] is True
    with patch.object(runner_runtime, "_host_metadata_from_environment", return_value={"host_team": valid_host_team}):
        runner_runtime._update_host_team_capability(capability_state, {})
    assert capability_state["host_team"]["available"] is False

with patch.object(runner_runtime, "_host_metadata_from_environment", return_value={"host_team": valid_host_team}):
    llm_claim_state = {}
    runner_runtime._update_host_team_capability(
        llm_claim_state, {"host_team": {"available": False, "reason": "model-authored denial"}},
    )
    assert runner_runtime._native_team_capacity(llm_claim_state) == 5
    assert llm_claim_state.get("native_dispatch_blocked") is not True
    dispatch_state = {}
    runner_runtime._update_host_team_capability(
        dispatch_state, {"host_team": {"available": False, "reason": "native spawn rejected"}},
        dispatch_response=True,
    )
    assert dispatch_state.get("native_dispatch_blocked") is True
    assert runner_runtime._native_team_capacity(dispatch_state) == 0
    persisted_dispatch_state = runner_runtime._compact_run_state_for_storage(dispatch_state)
    assert persisted_dispatch_state.get("native_dispatch_blocked") is True
    alias_dispatch_state = {}
    runner_runtime._update_host_team_capability(
        alias_dispatch_state,
        {"host_team_available": False, "host_team_reason": "adapter refused alias"},
        dispatch_response=True,
    )
    assert alias_dispatch_state.get("native_dispatch_blocked") is True
    assert runner_runtime._native_team_capacity(alias_dispatch_state) == 0

# A root-authorized internal handoff does not depend on an ambient
# JINX_SESSION variable, which is not guaranteed by every editor CLI.
class _FakeSession:
    def __init__(self, sid, directory, office=None):
        self.sid = sid
        self.dir = directory
        self.office = office
        self.sent = []
        self.released = []
    def send(self, *args, **kwargs):
        self.sent.append((args, kwargs))
    def claim(self, path): return SimpleNamespace(ok=True)
    def release(self, path, record=None):
        self.released.append((path, record))
        return True
    def beat(self, **fields):
        if self.office is not None:
            self.office.cards[self.sid].update(fields)
class _FakeOffice:
    cmd = "jinx"
    def __init__(self, root_dir):
        self.sessions_dir = root_dir
        self.cards = {
            "a1b2c": {"room": "a1b2c", "state": "running"},
            "b2c3d": {"room": "b2c3d", "state": "running"},
            "e5f6a": {"room": "a1b2c", "parent": "a1b2c", "split_task": "t1", "split_team": "a1b2c", "state": "running"},
        }
        self.created = []
        self.root_session = _FakeSession("a1b2c", root_dir / "a1b2c", self)
    def card(self, sid): return dict(self.cards.get(sid, {}))
    def alive(self, sid, card=None): return sid in self.cards or sid in ("c3d4e", "d4e5f", "g1h2i")
    def new_session(self, task, **kwargs):
        session = _FakeSession("d4e5f", self.sessions_dir / "d4e5f", self)
        self.created.append((task, kwargs, session))
        return session
    def session(self, sid): return self.root_session
    def path(self, *parts): return "/".join(parts)
from tempfile import TemporaryDirectory
from pathlib import Path
from contextlib import nullcontext

# Preparing N writes should parse the existing recovery journal once,
# not once per tool call. Replays remain idempotent and payload changes
# under an existing tool_use_id must still be rejected.
with TemporaryDirectory() as recovery_root:
    recovery_path = Path(recovery_root)
    vault = recovery_runtime.RecoveryStore(
        project_root=recovery_path, store_dir=recovery_path / ".agent" / "recovery",
    )
    read_count = [0]
    original_records = vault.records
    def counted_records(session_id=None):
        read_count[0] += 1
        return original_records(session_id)
    vault.records = counted_records
    write_calls = [
        {"id": f"write-{index}", "name": "file_write",
         "params": {"path": f"reports/{index}.md", "content": f"report {index}"}}
        for index in range(4)
    ]
    first_preparation = vault.prepare_file_writes(write_calls, session_id="session-a")
    if len(first_preparation) != 4 or read_count[0] != 1:
        raise SystemExit("recovery batch preparation rescanned the journal per file_write")
    first_ids = [item["artifact_id"] for item in first_preparation]
    replayed = vault.prepare_file_writes(write_calls, session_id="session-a")
    if read_count[0] != 2 or [item["artifact_id"] for item in replayed] != first_ids:
        raise SystemExit("recovery file_write replay was not idempotent")
    changed_call = [{**write_calls[0], "params": {"path": "reports/0.md", "content": "different"}}]
    try:
        vault.prepare_file_writes(changed_call, session_id="session-a")
    except recovery_runtime.RecoveryError:
        pass
    else:
        raise SystemExit("recovery accepted a reused tool_use_id with a different payload")

with TemporaryDirectory() as temp_dir:
    fake_office = _FakeOffice(Path(temp_dir))
    root_caller = {"room": "c3d4e", "state": "running"}
    fake_office.cards["c3d4e"] = root_caller
    with patch.object(scope_runtime, "admission", return_value=nullcontext()), \
         patch.object(scope_runtime, "admit"), \
         patch.object(sessions_runtime, "_seed"), \
         patch("jinx.team.briefing", return_value={}), \
         patch.dict(os.environ, {}, clear=True):
        authorized_helper = sessions_runtime._join(
            fake_office, "a1b2c", None, None, [], automatic_helper_by="c3d4e",
        )
        assert authorized_helper.sid == "d4e5f"
        assert fake_office.created[-1][1]["extra"]["automatic_helper_authorized_by"] == "c3d4e"
        fake_office.cards["e5f6a"] = {"room": "a1b2c", "parent": "a1b2c", "split_task": "t1", "split_team": "a1b2c", "state": "running"}
        try:
            sessions_runtime._join(fake_office, "a1b2c", None, None, [], automatic_helper_by="e5f6a")
        except scope_runtime.Refused:
            pass
        else:
            raise SystemExit("worker session was allowed to create/join an automatic helper")

        # An already-started idle CLI process may attach to one root.
        # It must claim the slot and publish a reusable resume command.
        idle_session = _FakeSession("g1h2i", Path(temp_dir) / "g1h2i", fake_office)
        idle_context = SimpleNamespace(office=fake_office, sid="g1h2i", session=idle_session)
        with patch.object(sessions_runtime, "_idle_help_target", return_value="a1b2c"), \
             patch.object(sessions_runtime, "_join", return_value=idle_context), \
             patch.object(barrier_runtime, "_has_live_helper", return_value=False):
            attached = sessions_runtime._auto_join_idle(fake_office, [])
        assert attached is idle_context
        assert fake_office.cards["a1b2c"]["auto_helper"] == "g1h2i"
        assert fake_office.cards["a1b2c"]["auto_helper_cmd"] == "jinx --session g1h2i"
        assert idle_session.sent and idle_session.released

    # When a root finishes, its bounded room bridge creates one peer.
    # Subsequent handoffs reuse that live helper instead of duplicating it.
    class _BridgeSession(_FakeSession):
        def beat(self, **fields):
            self.office.cards[self.sid].update(fields)
    class _BridgeOffice(_FakeOffice):
        def __init__(self, root_dir):
            super().__init__(root_dir)
            self.cards = {
                "a1b2c": {"id": "a1b2c", "room": "a1b2c", "state": "running", "round": 2},
                "c3d4e": {"id": "c3d4e", "room": "c3d4e", "state": "running", "round": 1},
            }
        def peers(self, exclude=None):
            return [{"id": sid} for sid in self.cards if sid != exclude]
        def session(self, sid):
            return _BridgeSession(sid, self.sessions_dir / sid, self)
    bridge_office = _BridgeOffice(Path(temp_dir))
    bridge_helper = SimpleNamespace(sid="f6g7h")
    bridge_office.cards["f6g7h"] = {"id": "f6g7h", "room": "a1b2c", "state": "running"}
    bridge_ctx = SimpleNamespace(office=bridge_office, sid="c3d4e", split_team="", split_task="")
    joins = []
    def _create_bridge_helper(*args, **kwargs):
        joins.append((args, kwargs))
        return bridge_helper
    with patch.object(sessions_runtime, "_active", return_value=["a1b2c", "c3d4e"]), \
         patch.object(sessions_runtime, "_join", side_effect=_create_bridge_helper):
        assert barrier_runtime.handoff(bridge_ctx) == "f6g7h"
        assert bridge_office.cards["a1b2c"]["auto_helper"] == "f6g7h"
        assert barrier_runtime.handoff(bridge_ctx) == "f6g7h"
        assert len(joins) == 1, "a live helper was duplicated rather than reused"
        worker_ctx = SimpleNamespace(office=bridge_office, sid="e5f6a", split_team="a1b2c", split_task="task-1")
        bridge_office.cards["e5f6a"] = {"id": "e5f6a", "room": "a1b2c", "parent": "a1b2c", "split_team": "a1b2c", "split_task": "task-1", "state": "running"}
        assert barrier_runtime.handoff(worker_ctx) is None
        assert len(joins) == 1, "a worker was allowed to start a room-helper handoff"

# Command lineage recognizes actual launches but ignores prose/arguments.
assert scope_runtime._command_starts_jinx(["uv", "run", "jinx", "--help"])
assert scope_runtime._command_starts_jinx(["python", "-m", "jinx"])
assert scope_runtime._command_starts_jinx(["python", ".agent/jinx.py", "--task", "demo"])
assert scope_runtime._command_starts_jinx(["&", r"C:\Python\python.exe", r".agent\jinx.py"])
assert not scope_runtime._command_starts_jinx(["echo", "jinx"])
assert not scope_runtime._command_starts_jinx(["python", "example.py", "--arg", "jinx"])
assert not scope_runtime._command_starts_jinx(["echo", "python -m jinx"])

process_token = supervision_runtime.process_birth_token(os.getpid())
if not process_token or supervision_runtime._process_state(os.getpid(), process_token) != "same":
    raise SystemExit(f"platform process identity is unavailable or inconsistent: {process_token!r}")
required_tasks = [
    {"id": "primary", "profile": "research", "depends_on": []},
    {"id": "review", "profile": "verification", "depends_on": []},
]
worker_ids = ("worker_a", "worker_b")
completed_queue = {
    "status": "completed",
    "parent_preflight_contract": {"preflight": {"schema_version": 3, "stage": "ready"}},
    "plan": {"tasks": required_tasks},
    "tasks": {
        task["id"]: {"status": "completed", "worker": worker}
        for task, worker in zip(required_tasks, worker_ids)
    },
}
assert runner_runtime._required_swarm_queue_completed(completed_queue)
unfinished_tasks = dict(completed_queue["tasks"])
unfinished_tasks["review"] = {"status": "submitted", "worker": "worker_b"}
for unfinished in (
    {**completed_queue, "status": "active"},
    {**completed_queue, "tasks": unfinished_tasks},
):
    assert not runner_runtime._required_swarm_queue_completed(unfinished)
# Sequential reuse of a worker identity is allowed. Queue completion
# is about accepted DAG tasks, never a fixed number of distinct workers.
reused_worker = dict(completed_queue["tasks"])
reused_worker["review"] = {"status": "completed", "worker": "worker_a"}
assert runner_runtime._required_swarm_queue_completed({**completed_queue, "tasks": reused_worker})

# A phases-only single-session fallback must not be held hostage by
# a queue that was never created. An already-created queue remains
# mandatory even if the runtime is later operating in fallback mode.
root_context = SimpleNamespace(
    split_task="", split_team="", session=SimpleNamespace(card=lambda: {"room": "root"}),
    sid="root", office=object(), briefing=None, parent="",
)
ready_preflight = {"schema_version": 3, "stage": "ready"}
phases_fallback = {"state": {
    "preflight": ready_preflight,
    "phases": [{"id": "phase-1", "status": "completed"}],
}}
with patch.object(runner_runtime.split, "read_plan", return_value={}):
    assert not runner_runtime._root_swarm_queue_unresolved(phases_fallback, root_context)
with patch.object(runner_runtime.split, "read_plan", return_value={"status": "active"}):
    assert runner_runtime._root_swarm_queue_unresolved(phases_fallback, root_context)
with patch.object(runner_runtime.split, "read_plan", return_value=completed_queue):
    assert not runner_runtime._root_swarm_queue_unresolved(phases_fallback, root_context)
swarm_required_without_phases = {"state": {
    "preflight": ready_preflight,
    "phases": [],
}}
with patch.object(runner_runtime.split, "read_plan", return_value={}):
    assert runner_runtime._root_swarm_queue_unresolved(swarm_required_without_phases, root_context)

preflight = state_runtime.TaskPreflight.model_construct(schema_version=3, stage="design", milestones=[])
state_runtime._validate_v3_execution_map(preflight, None, valid_plan, require_swarm=True)
try:
    state_runtime._validate_v3_execution_map(preflight, [{"id": "solo", "acceptance": [], "milestone_ids": []}], None, require_swarm=True)
except ValueError:
    pass
else:
    raise SystemExit("mandatory root swarm accepted state.phases")

# A required code artifact cannot pass final review on an earlier or
# unreferenced shell result. The current review must cite the command
# receipt produced in its own final, write-free cycle.
def quality_review_case(kind, *, reads, checks, successful_checks=None, output_mode="artifact",
                        requirement_evidence=None, fresh_read_ids=None):
    successful = checks if successful_checks is None else successful_checks
    evidence_map = requirement_evidence or {
        "acceptance": ["read-1", "check-1"],
        "integration": ["read-1", "check-1"],
    }
    jinx = {"preflight_required": True, "state": {
        "quality_review": {"verdict": "no_material_gap", "reviewed_round": 2,
                           "dimensions": ["correctness", "usability"], "evidence": ["fresh review"],
                           "requirement_evidence": evidence_map},
        "preflight": {"output_mode": output_mode,
                      "deliverables": [{"required": True, "kind": kind,
                                       "verification_tool_call_id": "read-1"}]},
    }}
    scores = [{"round": 2, "requirements": {"acceptance": True, "integration": True},
               "all_pass": True, "pass_count": 2}]
    ledger = {"preflight_required": True, "last_round_file_writes": 0,
              "quality_review_file_write_count": 1, "file_write_count": 1,
              "last_round_reads": reads, "last_round_checks": checks,
              "last_round_successful_checks": successful,
              "last_round_successful_check_ids": ["check-1"] if successful else [],
              "last_round_verified_read_ids": (
                  list(fresh_read_ids) if fresh_read_ids is not None
                  else (["read-1"] if reads else [])
              )}
    return runner_runtime._quality_review_ready(jinx, scores, 2, ledger)
for code_kind in ("source", "patch", "build"):
    if quality_review_case(code_kind, reads=1, checks=0):
        raise SystemExit(f"{code_kind} deliverable passed final review without an executable check")
    if quality_review_case(code_kind, reads=0, checks=1, successful_checks=0):
        raise SystemExit(f"{code_kind} deliverable passed despite a failed host check")
    if not quality_review_case(code_kind, reads=1, checks=1, successful_checks=1):
        raise SystemExit(f"{code_kind} deliverable rejected despite final-cycle read-back and shell evidence")
    if quality_review_case(code_kind, reads=1, checks=1, successful_checks=1,
                           fresh_read_ids=["unrelated-read"]):
        raise SystemExit(f"{code_kind} deliverable passed without a fresh read-back of the required artifact")
    if quality_review_case(code_kind, reads=1, checks=1, successful_checks=1,
                           requirement_evidence={"acceptance": ["read-1"], "wrong-key": ["check-1"]}):
        raise SystemExit(f"{code_kind} deliverable passed with mismatched criterion evidence keys")
    if quality_review_case(code_kind, reads=1, checks=1, successful_checks=1,
                           requirement_evidence={"acceptance": ["read-1"], "integration": ["old-check"]}):
        raise SystemExit(f"{code_kind} deliverable passed without citing the final-cycle shell check")
if not quality_review_case("source", reads=1, checks=1, output_mode="mixed"):
    raise SystemExit("mixed code deliverable did not require/accept executable evidence correctly")

# Only explicit host execution receipts count. The exact call is
# associated through tool_use_id. The editor does not compute hashes.
command = "npm test"
def recorded_check(host_result):
    ledger = runner_runtime._new_ledger()
    calls = {"check-1": {"name": "bash_exec", "params": {"script": command}}}
    result = {"tool_use_id": "check-1", "content": "check output", **host_result}
    runner_runtime._record_tool_results(ledger, calls, [result])
    return ledger["round_checks"], ledger["round_successful_checks"], ledger["round_successful_check_ids"]
valid_receipt = {"executed": True, "status": "success", "structured_content": {
    "execution": {"executed": True, "exit_code": 0}}}
if recorded_check({"executed": True, "status": "failed"}) != (1, 0, []):
    raise SystemExit("failed bash_exec result was counted as a successful quality check")
if recorded_check(valid_receipt) != (1, 1, ["check-1"]):
    raise SystemExit("valid bash_exec receipt was not recorded as successful evidence")
bad_exit = {**valid_receipt, "structured_content": {"execution": {
    "executed": True, "exit_code": 1}}}
if recorded_check(bad_exit) != (1, 0, []):
    raise SystemExit("non-zero bash_exec exit was counted as success")
missing_exit = {**valid_receipt, "structured_content": {"execution": {"executed": True}}}
if recorded_check(missing_exit) != (1, 0, []):
    raise SystemExit("missing process exit code was counted as success")
boolean_exit = {**valid_receipt, "structured_content": {"execution": {
    "executed": True, "exit_code": True}}}
if recorded_check(boolean_exit) != (1, 0, []):
    raise SystemExit("boolean exit code was accepted as an integer process status")
if recorded_check({"executed": True, "status": "success"}) != (1, 0, []):
    raise SystemExit("missing execution receipt was treated as a successful shell check")
if recorded_check({"status": "success", "structured_content": valid_receipt["structured_content"]}) != (0, 0, []):
    raise SystemExit("missing explicit host execution flag was treated as successful shell evidence")
ledger = runner_runtime._new_ledger()
calls = {"check-1": {"name": "bash_exec", "params": {"script": command}}}
runner_runtime._record_tool_results(ledger, calls, [{"tool_use_id": "check-1", "content": "ok", **valid_receipt}])
runner_runtime._finish_round(ledger, [], 2)
if ledger["last_round_successful_check_ids"] != ["check-1"] or ledger["round_successful_check_ids"]:
    raise SystemExit("final-review shell evidence IDs were not isolated to the correct round")
reloaded = runner_runtime._ledger_of({"rounds": ledger})
if reloaded["last_round_successful_check_ids"] != ["check-1"]:
    raise SystemExit("final-review shell evidence IDs were not durable across runner reload")

# File reads count as final-artifact evidence only when JINX can
# independently match the returned text to the requested on-disk file.
read_content = "final report content"
read_call = {"read-1": {"name": "file_read", "params": {"path": "reports/final.md"}}}
valid_read = {"tool_use_id": "read-1", "executed": True, "status": "success",
              "content": read_content, "structured_content": {"file": {
                  "path": "reports/final.md", "read_success": True}}}
# Read evidence is independently checked by JINX against actual disk
# bytes, so this smoke test must use a real temporary project file.
with TemporaryDirectory() as read_root:
    read_file = Path(read_root) / "reports" / "final.md"
    read_file.parent.mkdir(parents=True)
    read_file.write_text(read_content, encoding="utf-8")
    with patch.object(runner_runtime.sessions, "project_root", return_value=Path(read_root)):
        read_ledger = runner_runtime._new_ledger()
        runner_runtime._record_tool_results(read_ledger, read_call, [valid_read])
        if read_ledger["round_verified_read_ids"] != ["read-1"]:
            raise SystemExit("valid exact file-read receipt was not recorded")
        runner_runtime._finish_round(read_ledger, [], 2)
        if read_ledger["last_round_verified_read_ids"] != ["read-1"]:
            raise SystemExit("verified file-read ID was not isolated to its final review round")
        reloaded_read = runner_runtime._ledger_of({"rounds": read_ledger})
        if reloaded_read["last_round_verified_read_ids"] != ["read-1"]:
            raise SystemExit("verified file-read IDs were not durable across runner reload")
        for invalid_read in (
            {**valid_read, "executed": False},
            {**valid_read, "structured_content": {"file": {
                "path": "reports/other.md", "read_success": True}}},
            {**valid_read, "content": "tampered read content"},
            {**valid_read, "structured_content": {"file": {
                "path": "reports/final.md", "read_success": False}}},
        ):
            invalid_ledger = runner_runtime._new_ledger()
            runner_runtime._record_tool_results(invalid_ledger, read_call, [invalid_read])
            if invalid_ledger["round_verified_read_ids"]:
                raise SystemExit("invalid or mismatched file-read receipt was counted as verification")

# The state validator binds each scored criterion to real retained
# host evidence, every deliverable read-back and a successful shell exit.
from types import SimpleNamespace
verified_preflight = state_runtime.TaskPreflight.model_construct(
    schema_version=3, output_mode="artifact",
    deliverables=[SimpleNamespace(required=True, verification_tool_call_id="read-1", kind="source")],
)
verified_review = state_runtime.QualityReview.model_construct(
    reviewed_round=2,
    requirement_evidence={"acceptance": ["read-1", "check-1"],
                          "integration": ["read-1", "check-1"]},
)
score_rows = [{"round": 2, "requirements": {"acceptance": True, "integration": True}}]
host_evidence = [
    {"tool_call_id": "read-1", "name": "file_read", "executed": True},
    {"tool_call_id": "check-1", "name": "bash_exec", "executed": True,
     "params": {"script": command},
     "execution": {"executed": True, "exit_code": 0}},
]
state_runtime._validate_quality_review_evidence(
    verified_review, score_rows, verified_preflight, evidence_ledger=host_evidence
)
invalid_evidence_cases = (
    [host_evidence[0]],
    [host_evidence[0], {**host_evidence[1], "execution": {
        "executed": True, "exit_code": 1}}],
    [host_evidence[0], {**host_evidence[1], "execution": {
        "executed": False, "exit_code": 0}}],
)
for invalid_evidence in invalid_evidence_cases:
    try:
        state_runtime._validate_quality_review_evidence(
            verified_review, score_rows, verified_preflight, evidence_ledger=invalid_evidence
        )
    except ValueError:
        pass
    else:
        raise SystemExit("quality review accepted missing or mismatched executable evidence")
answer_preflight = state_runtime.TaskPreflight.model_construct(
    schema_version=3, output_mode="answer", deliverables=[]
)
answer_review = state_runtime.QualityReview.model_construct(
    reviewed_round=2,
    requirement_evidence={"acceptance": ["final_response"], "clarity": ["final_response"]},
)
state_runtime._validate_quality_review_evidence(
    answer_review, [{"round": 2, "requirements": {"acceptance": True, "clarity": True}}],
    answer_preflight, evidence_ledger=[],
)
if not quality_review_case("report", reads=1, checks=0,
                           requirement_evidence={"acceptance": ["read-1"], "integration": ["read-1"]}):
    raise SystemExit("non-code report lost its valid read-back review path")
if quality_review_case("report", reads=1, checks=0,
                       requirement_evidence={"acceptance": ["read-1"], "integration": ["read-1"]},
                       fresh_read_ids=["unrelated-read"]):
    raise SystemExit("non-code report passed with a fresh read of an unrelated file")
if quality_review_case("report", reads=0, checks=0,
                       requirement_evidence={"acceptance": ["read-1"], "integration": ["read-1"]}):
    raise SystemExit("non-code report passed without fresh inspection evidence")
# Exercise the durable queue with three independent worker sessions racing to
# claim work. This is a runtime scheduling simulation, not an editor-native
# child-agent integration test.
from concurrent.futures import ThreadPoolExecutor
from jinx import mail as mail_runtime


def _swarm_report(criterion, evidence):
    return {
        "summary": f"Completed: {criterion}",
        "acceptance": [{"criterion": criterion, "status": "pass", "evidence": [evidence]}],
        "tests": [{"command": "contract simulation", "status": "passed", "exit_code": 0}],
    }


with TemporaryDirectory(prefix="jinx-swarm-contract-") as swarm_temp:
    swarm_root = Path(swarm_temp)
    project_root = swarm_root / "project"
    project_root.mkdir()
    with patch.dict(os.environ, {"JINX_PROJECT_ROOT": str(project_root)}):
        office = mail_runtime.Office(swarm_root / "ipc")
        coordinator = office.new_session("root coordinator", sid="root001")
        workers = [
            office.new_session(
                f"worker {index}", sid=f"worker{index}", room=coordinator.sid,
                extra={"parent": coordinator.sid, "via": "flag"},
            )
            for index in (1, 2, 3)
        ]
        helper = office.new_session(
            "room helper", sid="helper01", room=coordinator.sid,
            extra={"automatic_helper": True, "automatic_helper_for": coordinator.sid,
                   "automatic_helper_authorized_by": "otherroot"},
        )
        helper_context = SimpleNamespace(
            sid=helper.sid, session=helper, split_task="", split_team="", briefing={}, parent="",
        )
        if not sessions_runtime.is_swarm_worker(helper_context):
            raise SystemExit("joined helper did not receive the non-root worker contract")
        try:
            split_runtime.claim_next(office, coordinator.sid, helper)
        except split_runtime.SplitError:
            pass
        else:
            raise SystemExit("joined helper was allowed to claim a root DAG assignment")

        swarm_plan = {
            "version": split_runtime.PROTOCOL_VERSION,
            "workspace_mode": "shared",
            "tasks": [
                {"id": "research_a", "description": "Prepare research A", "profile": "research",
                 "acceptance": ["Research A is evidence-backed"], "depends_on": [],
                 "reads": ["docs/a.md"], "writes": ["artifacts/a.md"]},
                {"id": "research_b", "description": "Prepare research B", "profile": "research",
                 "acceptance": ["Research B is evidence-backed"], "depends_on": [],
                 "reads": ["docs/b.md"], "writes": ["artifacts/b.md"]},
                {"id": "research_c", "description": "Prepare research C", "profile": "research",
                 "acceptance": ["Research C is evidence-backed"], "depends_on": [],
                 "reads": ["docs/c.md"], "writes": ["artifacts/c.md"]},
                {"id": "integrate", "description": "Integrate accepted research", "profile": "implementation",
                 "acceptance": ["Integrated report includes all three accepted results"],
                 "depends_on": ["research_a", "research_b", "research_c"],
                 "reads": ["artifacts/a.md", "artifacts/b.md", "artifacts/c.md"],
                 "writes": ["artifacts/final.md"]},
            ],
        }
        split_runtime.create_plan(office, coordinator, swarm_plan)
        with ThreadPoolExecutor(max_workers=3) as pool:
            claims = list(pool.map(
                lambda worker: split_runtime.claim_next(office, coordinator.sid, worker), workers,
            ))
        assignments = [(worker, assignment) for worker, assignment in zip(workers, claims) if assignment]
        expected_parallel_tasks = {"research_a", "research_b", "research_c"}
        if (len(assignments) != 3
                or {assignment["id"] for _, assignment in assignments} != expected_parallel_tasks
                or len({assignment["id"] for _, assignment in assignments}) != 3):
            raise SystemExit(f"concurrent workers did not claim distinct ready tasks: {assignments}")

        # A worker may submit. Only the root's generation-bound acceptance can
        # unlock the dependent integration task.
        for worker, assignment in assignments:
            criterion = next(
                task["acceptance"][0] for task in swarm_plan["tasks"]
                if task["id"] == assignment["id"]
            )
            result = split_runtime.complete_task(
                office, coordinator.sid, worker, assignment["id"],
                _swarm_report(criterion, f"worker evidence for {assignment['id']}"),
                expected_generation=assignment["generation"],
            )
            if result != "submitted":
                raise SystemExit(f"worker completion bypassed submission state: {result}")
        submitted = split_runtime.read_plan(office, coordinator.sid)
        if any(submitted["tasks"][task_id]["status"] != "submitted"
               for task_id in expected_parallel_tasks):
            raise SystemExit("worker results were not durably submitted")
        if split_runtime.claim_next(office, coordinator.sid, workers[0]) is not None:
            raise SystemExit("submitted tasks incorrectly unlocked the dependent integration task")

        for _, assignment in assignments:
            criterion = next(
                task["acceptance"][0] for task in swarm_plan["tasks"]
                if task["id"] == assignment["id"]
            )
            outcome = split_runtime.review_task(
                office, coordinator.sid, coordinator, assignment["id"], "accept",
                "Independent root review passed",
                [{"criterion": criterion, "evidence": f"root checked {assignment['id']}"}],
                expected_generation=assignment["generation"],
            )
            if outcome != "completed":
                raise SystemExit(f"root review did not accept the submitted task: {outcome}")

        integration = split_runtime.claim_next(office, coordinator.sid, workers[0])
        if not integration or integration["id"] != "integrate":
            raise SystemExit(f"accepted dependencies did not unlock integration: {integration}")
        final_criterion = next(
            task["acceptance"][0] for task in swarm_plan["tasks"] if task["id"] == "integrate"
        )
        result = split_runtime.complete_task(
            office, coordinator.sid, workers[0], "integrate",
            _swarm_report(final_criterion, "merged all three accepted artifacts"),
            expected_generation=integration["generation"],
        )
        if result != "submitted":
            raise SystemExit(f"integration result bypassed submission state: {result}")
        outcome = split_runtime.review_task(
            office, coordinator.sid, coordinator, "integrate", "accept", "Integration checked",
            [{"criterion": final_criterion, "evidence": "root verified final output against all three accepted inputs"}],
            expected_generation=integration["generation"],
        )
        final_state = split_runtime.read_plan(office, coordinator.sid)
        if outcome != "completed" or final_state["status"] != "completed" or any(
            task["status"] != "completed" for task in final_state["tasks"].values()
        ):
            raise SystemExit("simulated multi-worker DAG did not reach fully reviewed completion")

print("intent-change, concept design, evidence traceability, hash-free shell receipts, independent verification and swarm contracts verified. Three-worker split queue simulation passed")
