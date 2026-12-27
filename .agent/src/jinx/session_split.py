# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Session-facing split coordination and round publication.

This module adapts the durable split DAG to the current session: publishing a
root plan, applying coordinator review/cancel requests, reporting worker scope,
and reflecting completed rounds on the session card. Durable queue semantics
remain owned by :mod:`jinx.split`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from . import errors, export, mail, prompts, split
from .config import (
    MAX_TOUCHED, SCOPE_REQUEST_READ_CAP as REQUEST_READ_CAP, SESSIONS_ENABLED, SPLIT_MAX_REPORT_FILES,
    SPLIT_REPORT_ITEM_CHARS, SPLIT_REPORT_SUMMARY_CHARS, SPLIT_REVIEW_REASON_CHARS,
    SPLIT_STATUS_DETAIL_CHARS,
)
from .fileops import read_bytes
from .pathutil import is_link_or_reparse_point
from .yamlutil import load_yaml_document
from .sessions import (
    Context, _pending_peer_mail, _split_work_exit_hold, flush_outbox,
    is_swarm_worker, project_rel,
)

logger = logging.getLogger("jinx.sessions")


def _prepare_split_plan(ctx: Context) -> None:
    """Publish root work and apply coordinator cancellation requests after each round."""
    if is_swarm_worker(ctx):
        return

    def add_note(note: str) -> None:
        if note not in ctx.pending_notes:
            ctx.pending_notes.append(note)

    try:
        if is_link_or_reparse_point(ctx.manifest) or not ctx.manifest.is_file():
            raise OSError(errors.ERROR_MESSAGES['sessions.session_manifest_is_not_a_regular_file'])
        raw_state = load_yaml_document(
            read_bytes(ctx.manifest, REQUEST_READ_CAP), max_bytes=REQUEST_READ_CAP
        ) or {}
        if not isinstance(raw_state, dict):
            raise ValueError(errors.ERROR_MESSAGES["sessions.manifest_mapping_required"])
        protocol = raw_state.get("protocol")
        if protocol is None:
            return
        if not isinstance(protocol, dict):
            raise ValueError(errors.ERROR_MESSAGES["sessions.protocol_mapping_required"])

        raw_plan = protocol.get("split")
        session_state = raw_state.get("state")
        existing_phases = session_state.get("phases") if isinstance(session_state, dict) else None
        if raw_plan is not None:
            if existing_phases:
                add_note(prompts.SESSION_SPLIT_MODE_CONFLICT)
            elif not SESSIONS_ENABLED:
                add_note(prompts.SESSION_SPLIT_UNAVAILABLE_SINGLE_SESSION)
            else:
                try:
                    parent_preflight = (session_state.get("preflight")
                                        if isinstance(session_state, dict) else None)
                    parent_run_state: Dict[str, Any] = {}
                    if ctx.run_state.exists() and not is_link_or_reparse_point(ctx.run_state):
                        loaded_run_state = load_yaml_document(
                            read_bytes(ctx.run_state, REQUEST_READ_CAP), max_bytes=REQUEST_READ_CAP,
                        ) or {}
                        if isinstance(loaded_run_state, dict):
                            parent_run_state = loaded_run_state
                    from .tools import native_team_capacity
                    native_capacity = native_team_capacity(
                        parent_run_state.get("host_team"),
                        confirmed=parent_run_state.get("host_team_confirmed") is True,
                    )
                    parent_evidence = parent_run_state.get("host_evidence") if isinstance(parent_run_state.get("host_evidence"), list) else []
                    parent_capabilities = parent_run_state.get("host_capabilities") if isinstance(parent_run_state.get("host_capabilities"), list) else []
                    require_swarm = bool(
                        SESSIONS_ENABLED and native_capacity >= 1
                        and isinstance(parent_preflight, dict)
                        and parent_preflight.get("schema_version") == 3
                        and parent_preflight.get("stage") in ("design", "ready")
                    )
                    plan = (
                        split.validate_required_swarm_plan(raw_plan)
                        if require_swarm else split.validate_plan(raw_plan)
                    )
                    for warning in split.plan_diagnostics(plan):
                        add_note(errors.RUNTIME_NOTICES["split.plan_critic_prefix"] + warning)
                    if native_capacity < 1:
                        add_note(
                            "[JINX_TEAM] Split plan was not published: the editor has not confirmed "
                            "a native child-agent API with capacity for at least one concurrent worker. "
                            "Do not emulate workers with shell processes or extra terminals. Keep the task "
                            "in state.phases until the host capability is verified."
                        )
                    elif (isinstance(parent_preflight, dict)
                            and parent_preflight.get("schema_version") == 3
                            and parent_preflight.get("stage") != "ready"):
                        add_note(errors.RUNTIME_NOTICES["split.plan_held"])
                    else:
                        # Only the root coordinator publishes the root DAG. Native capacity
                        # is a host-owned concurrency bound; ancestors from a nested
                        # coordinator are no longer deducted because workers cannot nest.
                        split.create_plan(
                            ctx.office, ctx.session, raw_plan,
                            parent_preflight=parent_preflight,
                            parent_evidence_ledger=parent_evidence,
                            parent_host_capabilities=parent_capabilities,
                        )
                        try:
                            from . import supervision
                            supervision.ensure_watchdog_daemon(ctx.office, ctx.sid, known_active=True)
                        except Exception:
                            logger.warning(errors.LOG_MESSAGES['runner.supervisor_daemon_start_failed'], exc_info=True)
                except (OSError, ValueError, mail.MailError, split.SplitError) as exc:
                    note = prompts.SESSION_SPLIT_PLAN_NOT_DISPATCHED % exc
                    add_note(note)
                    logger.warning(note)

        manifest_changed = False
        requests = protocol.get("split_cancel")
        if requests is not None:
            if not isinstance(requests, list):
                add_note(prompts.SESSION_SPLIT_CANCEL_INVALID)
            else:
                remaining = []
                for request in requests:
                    if (
                        not isinstance(request, dict)
                        or set(request) != {"task_id", "reason"}
                        or not isinstance(request.get("task_id"), str)
                        or not isinstance(request.get("reason"), str)
                    ):
                        remaining.append(request)
                        add_note(prompts.SESSION_SPLIT_CANCEL_INVALID)
                        continue
                    try:
                        cancelled = split.cancel_task(
                            ctx.office, ctx.sid, ctx.session,
                            request["task_id"], request["reason"],
                        )
                    except (OSError, ValueError, mail.MailError, split.SplitError) as exc:
                        remaining.append(request)
                        add_note(prompts.SESSION_SPLIT_CANCEL_NOT_APPLIED % exc)
                        continue
                    manifest_changed = True
                    add_note(prompts.SPLIT_CANCELLED_NOTICE % ", ".join(cancelled))
                protocol["split_cancel"] = remaining or None

        reviews = protocol.get("split_review")
        if reviews is not None:
            if not isinstance(reviews, list):
                add_note(prompts.SESSION_SPLIT_REVIEW_INVALID)
            else:
                remaining_reviews = []
                for review in reviews:
                    if (
                        not isinstance(review, dict)
                        or set(review) != {"task_id", "generation", "decision", "reason", "evidence"}
                        or not isinstance(review.get("task_id"), str)
                        or isinstance(review.get("generation"), bool)
                        or not isinstance(review.get("generation"), int)
                        or not isinstance(review.get("decision"), str)
                        or not isinstance(review.get("reason"), str)
                        or not isinstance(review.get("evidence"), list)
                    ):
                        remaining_reviews.append(review)
                        add_note(prompts.SESSION_SPLIT_REVIEW_INVALID)
                        continue
                    try:
                        outcome = split.review_task(
                            ctx.office, ctx.sid, ctx.session,
                            review["task_id"], review["decision"],
                            review["reason"], review["evidence"],
                            expected_generation=review["generation"],
                        )
                    except (OSError, ValueError, mail.MailError, split.SplitError) as exc:
                        remaining_reviews.append(review)
                        add_note(prompts.SESSION_SPLIT_REVIEW_NOT_APPLIED % exc)
                        continue
                    manifest_changed = True
                    add_note(prompts.SESSION_SPLIT_REVIEW_APPLIED % (review["task_id"], outcome))
                    if outcome == "completed" and not is_swarm_worker(ctx):
                        # The accepted report is durable in the root DAG now.
                        # Remove only this task's disposable scratch namespace and
                        # its closed JINX worker session; busy workers are retried
                        # by root cleanup after their step lock is released.
                        try:
                            from . import swarm_cleanup
                            cleanup = swarm_cleanup.cleanup_accepted_task(
                                ctx.office, ctx.root, ctx.sid, review["task_id"],
                            )
                            if cleanup.get("scratch_removed") or cleanup.get("worker_session_removed"):
                                logger.info(
                                    "Cleaned accepted JINX task %s: scratch=%s worker_session=%s",
                                    review["task_id"], cleanup.get("scratch_removed", 0),
                                    cleanup.get("worker_session_removed", False),
                                )
                        except Exception:
                            logger.warning(
                                "Could not clean accepted JINX task %s", review["task_id"], exc_info=True,
                            )
                protocol["split_review"] = remaining_reviews or None

        if manifest_changed:
            # Queue transitions are durable before request acknowledgements are
            # cleared. A crash between these writes is safe to replay.
            try:
                mail.atomic_write(ctx.manifest, mail.dump_yaml(raw_state), ctx.office.fsync)
            except (OSError, ValueError, mail.MailError) as exc:
                add_note(prompts.SESSION_SPLIT_REQUEST_ACK_FAILED % exc)
                logger.warning(prompts.SESSION_SPLIT_REQUEST_ACK_FAILED % exc)
    except (OSError, UnicodeError, ValueError, yaml.YAMLError, mail.MailError, split.SplitError) as exc:
        note = prompts.SESSION_SPLIT_PLAN_NOT_DISPATCHED % exc
        add_note(note)
        logger.warning(note)

def split_handoff(ctx: Context, *, force: bool = False) -> Optional[Dict[str, Any]]:
    """Return a native-agent handoff only for the root coordinator."""
    if is_swarm_worker(ctx):
        return None
    try:
        parent_run_state: Dict[str, Any] = {}
        if ctx.run_state.exists() and not is_link_or_reparse_point(ctx.run_state):
            loaded = load_yaml_document(
                read_bytes(ctx.run_state, REQUEST_READ_CAP), max_bytes=REQUEST_READ_CAP,
            ) or {}
            if isinstance(loaded, dict):
                parent_run_state = loaded
        from .tools import native_team_capacity
        native_capacity = native_team_capacity(
            parent_run_state.get("host_team"),
            confirmed=parent_run_state.get("host_team_confirmed") is True,
        )
        if native_capacity < 1:
            return None
        host_team = parent_run_state.get("host_team")
        if not isinstance(host_team, dict):
            return None
        command = f'{ctx.office.cmd} --parent {ctx.sid} --split-worker "split worker"'
        return split.handoff_request(
            ctx.office, ctx.sid, command, force=force, native_capacity=native_capacity,
            native_spawn_tool=host_team.get("spawn_tool"),
            native_resume_tool=host_team.get("resume_tool"),
            native_model_policy=host_team.get("model_policy"),
            native_worker_spawn_policy=host_team.get("worker_spawn_policy"),
            native_coordinator_shell_policy=host_team.get("coordinator_shell_policy"),
            native_session_lifecycle=host_team.get("session_lifecycle"),
        )
    except (OSError, ValueError, mail.MailError, split.SplitError) as e:
        note = prompts.SESSION_SPLIT_HANDOFF_BLOCKED % e
        if note not in ctx.pending_notes:
            ctx.pending_notes.append(note)
        logger.warning(errors.LOG_MESSAGES['sessions.not_prepare_split_handoff'], ctx.sid, e)
        return None

def split_status(ctx: Context) -> str:
    """A concise parent-visible report, including work awaiting coordinator review."""
    try:
        state = split.read_plan(ctx.office, ctx.sid)
        tasks = state.get("tasks") if isinstance(state, dict) else {}
        lines = []
        for task_id, item in (tasks or {}).items():
            if not isinstance(item, dict):
                continue
            status = str(item.get("status") or "unknown")
            detail = str(item.get("result") or item.get("last_error") or "")[:SPLIT_STATUS_DETAIL_CHARS]
            if status == "submitted":
                report = item.get("report") if isinstance(item.get("report"), dict) else {}
                files = report.get("files_changed") if isinstance(report.get("files_changed"), list) else []
                unresolved = report.get("unresolved") if isinstance(report.get("unresolved"), list) else []
                detail += prompts.SPLIT_STATUS_SUBMITTED.format(files=len(files), unresolved=len(unresolved))
            review = item.get("review") if isinstance(item.get("review"), dict) else {}
            if review:
                detail += prompts.SPLIT_STATUS_REVIEW.format(
                    decision=review.get("decision"),
                    reason=str(review.get("reason") or "")[:SPLIT_REVIEW_REASON_CHARS],
                )
            generation = item.get("generation", 0)
            lines.append(prompts.SPLIT_STATUS_TASK_LINE.format(
                task_id=task_id, status=status, generation=generation, detail=detail,
            ))
        try:
            from .swarm_metrics import summary as metrics_summary
            metrics = metrics_summary(ctx.office, ctx.sid)
            lines.append(prompts.SPLIT_METRICS_SUMMARY.format(**metrics))
        except Exception:
            pass
        return prompts.SESSION_SPLIT_RESULTS % ("\n".join(lines) if lines else prompts.SESSION_SPLIT_RESULTS_EMPTY)
    except (OSError, ValueError, mail.MailError, split.SplitError) as e:
        logger.warning(errors.LOG_MESSAGES['sessions.not_read_split_status'], ctx.sid, e)
        return prompts.SESSION_SPLIT_STATUS_UNAVAILABLE % e

def round_closed(ctx: Context, rnd: int, summary: str, evidence: Optional[Dict[str, Any]] = None) -> Optional[Path]:
    """The model's round ended: record it as rounds/NNNN.mbox + NNNN.yaml and update the card.

    ``evidence`` is what the model said about the round (see runner._round_evidence). It goes into the .yaml.
    """
    out: Optional[Path] = None
    ctx.round.last_touched = []
    summary, evidence = mail.clean_text(summary), mail.clean_text(evidence)     # a lone surrogate cannot be written
    try:
        out = ctx.round.close(rnd, summary, evidence)
    except (OSError, ValueError, mail.MailError) as e:
        logger.warning(errors.LOG_MESSAGES['sessions.not_record_round_s'], rnd, e)
    _prepare_split_plan(ctx)
    _publish_round(ctx, rnd, summary)
    return out

def _publish_round(ctx: Context, rnd: int, summary: str) -> None:
    """Put on the card what the others see of this round: what it tried, and which files it changed."""
    try:
        card = ctx.session.card()
        touched = mail.touched_of(card)
        for p in ctx.round.last_touched:
            touched.pop(p, None)
            touched[p] = rnd                       # re-inserted last: the dict is ordered by recency
        while len(touched) > MAX_TOUCHED:
            touched.pop(next(iter(touched)))
        fields: Dict[str, Any] = {"touched": touched}
        if ctx.split_task and ctx.round.last_touched:
            observed = list(card.get("split_changed_files") or [])
            for path in ctx.round.last_touched:
                if path in observed:
                    observed.remove(path)
                observed.append(path)
            fields["split_changed_files"] = observed[-min(SPLIT_MAX_REPORT_FILES, MAX_TOUCHED * 4):]

            assignment = ctx.split_assignment if isinstance(ctx.split_assignment, dict) else {}
            if assignment.get("write_scope_declared", False):
                allowed = assignment.get("writes") if isinstance(assignment.get("writes"), list) else []
                allowed_keys = [split._path_key(split._path(path)) for path in allowed]
                saved_violations = card.get("split_scope_violations")
                violations = [path for path in saved_violations if isinstance(path, str)] if isinstance(saved_violations, list) else []
                seen_violations = {split._path_key(path) for path in violations}
                overflow = bool(card.get("split_scope_violations_overflow", False))
                for changed in ctx.round.last_touched:
                    try:
                        normalized = split._path(changed)
                        key = split._path_key(normalized)
                    except (TypeError, ValueError, split.SplitError):
                        normalized = errors.ERROR_MESSAGES["sessions.split_scope_invalid_observation"]
                        key = normalized
                    if not any(key == root or key.startswith(root.rstrip("/") + "/")
                               for root in allowed_keys):
                        if key not in seen_violations:
                            seen_violations.add(key)
                            violations.append(normalized)
                if len(violations) > SPLIT_MAX_REPORT_FILES:
                    overflow = True
                fields["split_scope_violations"] = violations[:SPLIT_MAX_REPORT_FILES]
                fields["split_scope_violations_overflow"] = overflow
        if summary:
            fields["doing"] = mail._short(summary, 100)
        ctx.session.beat(**fields)
    except (OSError, ValueError, mail.MailError) as e:
        logger.warning(errors.LOG_MESSAGES['sessions.not_update_session_card'], rnd, e)

def _worker_split_report(ctx: Context, fallback_summary: str) -> Dict[str, Any]:
    """Build a bounded report and check every observed path before display truncation."""
    report: Dict[str, Any] = {"summary": mail._short(fallback_summary, SPLIT_REPORT_SUMMARY_CHARS)}
    try:
        if not is_link_or_reparse_point(ctx.manifest):
            manifest = load_yaml_document(read_bytes(ctx.manifest, REQUEST_READ_CAP), max_bytes=REQUEST_READ_CAP) or {}
            protocol = manifest.get("protocol") if isinstance(manifest, dict) else None
            supplied = protocol.get("split_result") if isinstance(protocol, dict) else None
            if isinstance(supplied, dict):
                report.update(supplied)
    except (OSError, UnicodeError, ValueError, TypeError, yaml.YAMLError):
        report["unresolved"] = [errors.ERROR_MESSAGES["sessions.split_result_read_failed"]]
    if not isinstance(report.get("summary"), str) or not report.get("summary", "").strip():
        report["summary"] = mail._short(fallback_summary, SPLIT_REPORT_SUMMARY_CHARS) or errors.ERROR_MESSAGES["sessions.split_result_summary_fallback"]

    card = ctx.session.card()
    observed_raw = card.get("split_changed_files") or []
    observed_raw = observed_raw if isinstance(observed_raw, list) else []
    reported_raw = report.get("files_changed")
    if reported_raw is None:
        reported_raw = []
    elif not isinstance(reported_raw, list):
        reported_raw = []
        unresolved = report.get("unresolved") if isinstance(report.get("unresolved"), list) else []
        report["unresolved"] = [*unresolved, errors.ERROR_MESSAGES["sessions.split_result_invalid_fallback"]]

    normalized_observed: List[str] = []
    normalized_all: List[str] = []
    invalid_paths: List[str] = []
    seen_paths: set[str] = set()
    seen_observed: set[str] = set()

    def collect(values: List[Any], destination: Optional[List[str]] = None) -> None:
        for value in values:
            if not isinstance(value, str):
                diagnostic = errors.ERROR_MESSAGES["sessions.split_result_invalid_path_value"]
                invalid_paths.append(diagnostic)
                continue
            try:
                normalized = split._path(value)
            except (TypeError, ValueError, split.SplitError):
                diagnostic = errors.ERROR_MESSAGES["sessions.split_result_invalid_path"]
                invalid_paths.append(diagnostic)
                continue
            key = split._path_key(normalized)
            if destination is not None and key not in seen_observed:
                seen_observed.add(key)
                destination.append(normalized)
            if key not in seen_paths:
                seen_paths.add(key)
                normalized_all.append(normalized)

    collect(observed_raw, normalized_observed)
    collect(reported_raw)
    if invalid_paths:
        unresolved = report.get("unresolved") if isinstance(report.get("unresolved"), list) else []
        report["unresolved"] = [*unresolved, *invalid_paths]
    report["observed_files"] = normalized_observed[:SPLIT_MAX_REPORT_FILES]
    report["files_changed"] = normalized_all[:SPLIT_MAX_REPORT_FILES]

    assignment = ctx.split_assignment if isinstance(ctx.split_assignment, dict) else {}
    raw_scope_violations = report.get("scope_violations")
    if raw_scope_violations is not None and not isinstance(raw_scope_violations, list):
        unresolved = report.get("unresolved") if isinstance(report.get("unresolved"), list) else []
        report["unresolved"] = [
            *unresolved, errors.ERROR_MESSAGES["sessions.split_result_invalid_fallback"],
        ]
    violations: List[Any] = (
        list(raw_scope_violations) if isinstance(raw_scope_violations, list) else []
    )
    if assignment.get("write_scope_declared", False):
        raw_writes = assignment.get("writes")
        writes = raw_writes if isinstance(raw_writes, list) else []
        write_keys = [split._path_key(split._path(path)) for path in writes]
        persisted_violations = card.get("split_scope_violations")
        if isinstance(persisted_violations, list):
            violations.extend(persisted_violations)
        if card.get("split_scope_violations_overflow"):
            violations.append(errors.ERROR_MESSAGES["sessions.split_scope_history_overflow"])
        # Invalid paths are recorded in `unresolved` below. Do not copy their
        # diagnostic text into the path-only scope_violations field.
        for path in normalized_all:
            key = split._path_key(path)
            if not any(key == allowed or key.startswith(allowed.rstrip("/") + "/")
                       for allowed in write_keys):
                violations.append(path)
    # Scope evidence is untrusted even for a legacy task without a declared
    # write set. Validate every entry before handing it to the path normalizer.
    unique_violations: List[str] = []
    seen_violations: set[str] = set()
    invalid_scope_evidence = False
    for violation in violations:
        if not isinstance(violation, str):
            invalid_scope_evidence = True
            continue
        try:
            safe = split._path(violation)
        except (TypeError, ValueError, split.SplitError):
            invalid_scope_evidence = True
            continue
        safe = safe[:SPLIT_REPORT_ITEM_CHARS]
        if safe and safe not in seen_violations:
            seen_violations.add(safe)
            unique_violations.append(safe)
    if unique_violations or raw_scope_violations is not None:
        report["scope_violations"] = unique_violations[:SPLIT_MAX_REPORT_FILES]
    if invalid_scope_evidence:
        unresolved = report.get("unresolved") if isinstance(report.get("unresolved"), list) else []
        report["unresolved"] = [
            *unresolved, errors.ERROR_MESSAGES["sessions.split_result_invalid_fallback"],
        ]
    try:
        return split._normalize_report(report, fallback=mail._short(fallback_summary, SPLIT_REPORT_SUMMARY_CHARS))
    except split.SplitError as exc:
        # Keep the durable queue moving to the review state. The coordinator will
        # see the malformed report as an unresolved issue and must not accept it.
        return split._normalize_report({
            "summary": mail._short(fallback_summary, SPLIT_REPORT_SUMMARY_CHARS) or errors.ERROR_MESSAGES["sessions.split_result_invalid_fallback"],
            "observed_files": normalized_observed[:SPLIT_MAX_REPORT_FILES],
            "scope_violations": report.get("scope_violations", []),
            "unresolved": [errors.ERROR_MESSAGES["sessions.split_result_rejected"].format(error=exc)],
        })
