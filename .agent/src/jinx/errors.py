# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Canonical runtime diagnostic, error, log and notice message catalogues.

This module owns operational wording independently from model prompts and
CLI/help copy. Runtime modules depend on stable keys and formatting here.
"""

from __future__ import annotations

from string import Formatter
from typing import Any

# Shared installation instructions belong to the diagnostic catalog because
# both doctor messages describe the same repair procedure.
_COMMON_UV_INSTALL_COMMANDS = (
    ": macOS/Linux `curl --proto '=https' --tlsv1.2 -LsSf "
    "https://astral.sh/uv/install.sh | sh`. Windows PowerShell `powershell "
    '-NoProfile -ExecutionPolicy Bypass -Command "irm '
    'https://astral.sh/uv/install.ps1 | iex"`. Refresh PATH and rerun `jinx '
    'doctor`.'
)

ERROR_MESSAGES = {
 'sessions.task_required': 'Cannot start new session without a task description.',
 'sessions.no_session': 'no session {session!r} (known: {known})',
 'ipc.cannot_read': 'cannot read {ipc}: {error}',
 'yaml.duplicate_key': 'duplicate key {key!r}',
 'yaml.block_style_required': 'Use block-style YAML mappings and sequences',
 'yaml.input_type_required': 'YAML input must be text, bytes, or a readable stream',
 'yaml.token_limit': 'YAML document exceeds the {limit}-token limit',
 'yaml.recursive_alias': 'YAML document contains a recursive alias',
 'yaml.nesting_limit': 'YAML document exceeds the {limit}-level nesting limit',
 'yaml.collection_limit': 'YAML document exceeds the {limit}-collection limit',
 'yaml.document_limit': 'YAML stream exceeds the {limit}-document limit',
 'yaml.byte_limit': 'YAML document exceeds the {limit}-byte limit',
 'preflight.file_write_blocked': 'PREFLIGHT_GATE=file_write is unavailable until a valid '
                                 'state.preflight reaches stage=ready. Continue with read-only '
                                 'repository discovery, required research and design. Do not route '
                                 'around this gate with mutating shell commands.',
 'yaml.max_bytes_invalid': 'max_bytes must be a non-negative integer or None',
 'yaml.max_tokens_invalid': 'max_tokens must be a non-negative integer or None',
 'yaml.max_documents_invalid': 'max_documents must be a non-negative integer or None',
 'yaml.dump_width_invalid': 'YAML output width must be a positive integer',
 'knowledge.records_must_be_list': '{message}, records must be a list',
 'knowledge.serialized_store_exceeds_document_limit': 'serialized knowledge store is {size} bytes. '
                                                      'Maximum is {limit} bytes',
 'split.observer_cannot_exit_without_replacement': 'an observer assignment cannot be submitted '
                                                   'before its fault domain has another active '
                                                   'observer',
 'supervision.invalid_session_id': 'invalid supervisor session identifier',
 'supervision.unsafe_control_path': 'supervisor control path is unsafe or redirected',
 'supervision.snapshot_invalid_or_too_large': 'split queue snapshot payload is invalid or exceeds '
                                              'the configured queue size',
 'mail.round_mbox_exceeds_max_bytes': 'round mbox is {size} bytes, configured maximum is {limit} '
                                      'bytes',
 'metrics.invalid_parent_session_id': 'invalid swarm telemetry parent session id',
 'metrics.unsafe_session_directory': 'swarm telemetry session directory is unsafe or missing',
 'metrics.unsafe_event_log': 'swarm telemetry event log is a symbolic link or reparse point',
 'split.path_list_required': '{task_id}.{field} must be a list',
 'split.path_list_duplicate': '{task_id}.{field} contains duplicate paths',
 'split.max_concurrency_invalid': 'max_concurrency must be between 1 and {maximum}',
 'split.root_swarm_runtime_capacity': 'The host currently exposes only {available} free native '
                                      'worker slot(s). Retain the durable queue and dispatch the '
                                      'remaining planned tasks when capacity becomes available.',
 'split.root_swarm_requires_initial_ready_task': 'a root swarm requires at least one initially '
                                                 'ready task',
 'split.root_swarm_requires_worktree_isolation': 'a required root swarm must use isolated worktree '
                                                 'mode',
 'split.observers_must_be_read_only': 'observer tasks must be read-only and declare no writes or '
                                      'artifacts',
 'split.observer_contract_invalid': '{task_id} has an invalid observer contract: choose liveness, '
                                    'loop or communication, and declare no writes or artifacts',
 'split.observer_kind_for_non_observer': '{task_id} declares observer_kind but is not an observer '
                                         'task',
 'split.plan_extension_requires_declared_write_scopes': 'new tasks in an append-only plan '
                                                        'extension must explicitly declare their '
                                                        'write scopes',
 'split.workspace_mode_invalid': 'workspace_mode must be shared or worktree',
 'split.acceptance_duplicate': '{task_id}.acceptance contains duplicate criteria',
 'split.write_scope_required': 'every new split task must declare writes (use an empty list for a '
                               'read-only task)',
 'split.profile_invalid': '{task_id}.profile must be one of {profiles}',
 'split.model_hint_invalid': '{task_id}.model_hint must be a short provider/model identifier, not '
                             'free-form instructions',
 'split.estimate_invalid': '{task_id}.estimated_seconds must be a positive finite number',
 'split.estimate_range': '{task_id}.estimated_seconds must be between 1 and {maximum}',
 'split.review_evidence_count': 'review evidence must contain 1 to {maximum} criterion/evidence '
                                'entries',
 'split.review_evidence_shape': 'review evidence[{index}] must contain exactly criterion and '
                                'evidence',
 'split.review_evidence_unknown_criterion': 'review evidence references a criterion outside the '
                                            'task acceptance list',
 'split.review_evidence_duplicate_criterion': 'review evidence contains a duplicate criterion',
 'split.worker_result_shape': 'worker result must be a mapping or summary string',
 'split.worker_result_unknown_fields': 'unknown worker result fields: {fields}',
 'split.worker_result_list_invalid': 'result.{field} must be a list of at most {limit} items',
 'split.worker_result_duplicates': 'result.{field} contains duplicates',
 'split.worker_acceptance_limit': 'result.acceptance must contain at most {maximum} entries',
 'split.worker_acceptance_entry': 'result.acceptance[{index}] is invalid',
 'split.worker_acceptance_status': 'result.acceptance[{index}].status is invalid',
 'split.worker_acceptance_evidence': 'result.acceptance[{index}].evidence is invalid',
 'split.worker_acceptance_duplicate': 'result.acceptance contains duplicate criteria',
 'split.worker_tests_limit': 'result.tests must contain at most {maximum} entries',
 'split.worker_test_entry': 'result.tests[{index}] is invalid',
 'split.worker_test_status': 'result.tests[{index}].status is invalid',
 'split.worker_test_exit_code': 'result.tests[{index}].exit_code must be an integer or null',
 'split.worker_branch_invalid': 'result.git_branch must be a short printable string',
 'split.worker_commit_invalid': 'result.git_commit must be a 7-64 character hexadecimal commit id',
 'split.worker_root_unavailable': 'worker project root is unavailable: {error}',
 'split.worker_root_invalid': 'worker project root must be an existing directory',
 'split.worktree_root_missing': 'running worktree assignment has no durable workspace root',
 'split.worktree_resume_mismatch': 'resumed worker must use its original stored Git worktree: '
                                   '{workspace}',
 'split.worktree_outside_root': 'worker worktree must be inside the coordinator .agent/worktrees '
                                'directory',
 'split.worktree_generation_reuse': 'each worktree assignment generation requires a fresh isolated '
                                    'checkout',
 'split.worktree_already_assigned': 'two active split tasks cannot share the same Git worktree',
 'split.assignment_generation_stale': 'stale assignment generation for {task_id}: expected '
                                      '{expected}, current {current}',
 'split.worker_admission_required': 'Only a direct worker launched by the root with --parent and '
                                    '--split-worker may claim a split assignment.',
 'split.review_root_required': 'only the root coordinator may review split results',
 'split.review_decision_invalid': 'review decision must be accept or revise',
 'split.review_generation_invalid': 'review generation must be a positive integer',
 'split.review_evidence_required': 'review evidence must be a list of criterion/evidence mappings',
 'split.review_generation_stale': 'stale review generation for {task_id}: expected {expected}, '
                                  'current {current}',
 'split.review_not_pending': 'task {task_id} is not awaiting review',
 'split.accept_missing_evidence': 'cannot accept task, missing passing evidence for: {criteria}',
 'split.accept_scope_violations': 'cannot accept task with declared write-scope violations',
 'split.accept_unresolved_items': 'cannot accept task while the worker report contains unresolved '
                                  'items',
 'split.accept_worktree_commit_required': 'worktree result must include git_branch and git_commit '
                                          'before acceptance',
 'split.accept_failed_tests': 'cannot accept task while the submitted report contains failed tests',
 'split.review_evidence_incomplete': 'review evidence must cover every acceptance criterion '
                                     'exactly once',
 'sessions.split_result_read_failed': 'Structured split_result could not be read',
 'sessions.split_result_summary_fallback': 'Worker exited without a summary',
 'sessions.split_result_invalid_fallback': 'Worker submitted an invalid structured report',
 'sessions.split_result_rejected': 'Structured split_result rejected: {error}',
 'sessions.split_result_invalid_path_value': 'Worker report contains a non-text file path',
 'sessions.split_result_invalid_path': 'Worker report contains an invalid project-relative file '
                                       'path',
 'sessions.split_worker_failed': 'Worker did not provide a failure reason',
 'sessions.split_scope_invalid_observation': 'Worker observed an invalid changed-file path',
 'sessions.split_scope_history_overflow': 'The complete write-scope violation history exceeded the '
                                          'configured retention limit',
 'prompts.project_instruction_block_missing_end_marker': 'project instruction block has no end '
                                                         'marker',
 'package_data.root_mapping_required': 'packaged YAML root must be a mapping',
 'package_data.duplicate_yaml_key': 'duplicate YAML key {key!r}',
 'package_data.recursive_alias': '{source} contains a recursive YAML alias',
 'package_data.nesting_limit': '{source} exceeds the YAML nesting limit',
 'package_data.collection_limit': '{source} exceeds the YAML collection limit',
 'package_data.input_must_be_utf8_text': '{source} must contain UTF-8 text',
 'package_data.invalid_unicode_text': '{source} contains invalid Unicode text',
 'package_data.document_byte_limit': '{source} exceeds the {limit}-byte YAML data limit',
 'package_data.token_limit': '{source} exceeds the {limit}-token YAML limit',
 'package_data.parse_failed': 'cannot parse {source}: {error}',
 'config.config_defaults_contain_an_unknown_reference_or_cycle_s': 'config defaults contain an '
                                                                   'unknown reference or cycle: %s',
 'config.config_group_names_must_be_lowercase_identifiers': 'config group names must be lowercase '
                                                            'identifiers',
 'config.config_group_s_must_be_a_mapping': 'config group %s must be a mapping',
 'config.config_path_setting_s_needs_a_base': 'config path setting %s needs a base',
 'config.config_setting_names_must_be_lowercase_identifiers': 'config setting names must be '
                                                              'lowercase identifiers',
 'config.config_setting_s_boolean_environment_cast_requires_boolean': 'config setting %s boolean '
                                                                      'environment cast requires '
                                                                      'boolean type',
 'config.config_setting_s_cannot_use_environment_overrides_for_this': 'config setting %s cannot '
                                                                      'use environment overrides '
                                                                      'for this type',
 'config.config_setting_s_field_names_must_be_non_empty_strings': 'config setting %s field names '
                                                                  'must be non-empty strings',
 'config.config_setting_s_float_to_integer_cast_requires_integer_ty': 'config setting %s '
                                                                      'float-to-integer cast '
                                                                      'requires integer type',
 'config.config_setting_s_has_an_environment_cast_without_an_enviro': 'config setting %s has an '
                                                                      'environment cast without an '
                                                                      'environment variable',
 'config.config_setting_s_has_an_invalid_derived_path_suffix': 'config setting %s has an invalid '
                                                               'derived path suffix',
 'config.config_setting_s_has_an_invalid_environment_variable_name': 'config setting %s has an '
                                                                     'invalid environment variable '
                                                                     'name',
 'config.config_setting_s_has_an_invalid_export_name': 'config setting %s has an invalid export '
                                                       'name',
 'config.config_setting_s_has_an_invalid_path_base': 'config setting %s has an invalid path base',
 'config.config_setting_s_has_an_invalid_s_bound': 'config setting %s has an invalid %s bound',
 'config.config_setting_s_has_an_invalid_s_reference': 'config setting %s has an invalid %s '
                                                       'reference',
 'config.config_setting_s_has_an_unsupported_environment_cast': 'config setting %s has an '
                                                                'unsupported environment cast',
 'config.config_setting_s_has_an_unsupported_path_derivation': 'config setting %s has an '
                                                               'unsupported path derivation',
 'config.config_setting_s_has_an_unsupported_type': 'config setting %s has an unsupported type',
 'config.config_setting_s_has_conflicting_default_sources': 'config setting %s has conflicting '
                                                            'default sources',
 'config.config_setting_s_has_duplicate_field_name_s': 'config setting %s has duplicate field name '
                                                       '%s',
 'config.config_setting_s_has_inverted_runtime_bounds': 'config setting %s has inverted runtime '
                                                        'bounds',
 'config.config_setting_s_has_no_default': 'config setting %s has no default',
 'config.config_setting_s_has_unknown_fields_s': 'config setting %s has unknown fields: %s',
 'config.config_setting_s_item_d_must_be_a_field_weight_pair': 'config setting %s item %d must be '
                                                               'a (field, weight) pair',
 'config.config_setting_s_mapping_keys_must_be_non_empty_strings': 'config setting %s mapping keys '
                                                                   'must be non-empty strings',
 'config.config_setting_s_mapping_values_must_be_finite_numbers': 'config setting %s mapping '
                                                                  'values must be finite numbers',
 'config.config_setting_s_must_be_a_mapping': 'config setting %s must be a mapping',
 'config.config_setting_s_must_be_a_sequence_of_field_weights': 'config setting %s must be a '
                                                                'sequence of field weights',
 'config.config_setting_s_needs_a_short_description': 'config setting %s needs a short description',
 'config.config_setting_s_s_must_be_an_integer': 'config setting %s %s must be an integer',
 'config.config_setting_s_strip_must_be_a_boolean_on_a_string_setti': 'config setting %s strip '
                                                                      'must be a boolean on a '
                                                                      'string setting',
 'config.config_setting_s_uses_numeric_bounds_on_a_non_numeric_type': 'config setting %s uses '
                                                                      'numeric bounds on a '
                                                                      'non-numeric type',
 'config.config_setting_s_weights_must_be_finite_numbers': 'config setting %s weights must be '
                                                           'finite numbers',
 'config.duplicate_config_environment_variable_s': 'duplicate config environment variable %s',
 'config.duplicate_config_export_s': 'duplicate config export %s',
 'config.environment_override_for_s_must_be_text': 'environment override for %s must be text',
 'config.environment_override_is_not_supported_for_s': 'environment override is not supported for '
                                                       '%s',
 'config.jinx_config_contains_an_unknown_root_field': 'JINX config contains an unknown root field',
 'config.jinx_config_needs_a_description': 'JINX config needs a description',
 'config.non_finite_number': 'non-finite number',
 'config.path_setting_s_needs_base_agent_or_base_package': 'path setting %s needs base=agent or '
                                                           'base=package',
 'config.s_cannot_contain_a_nul_character': '%s cannot contain a NUL character',
 'config.s_has_inverted_resolved_bounds': '%s has inverted resolved bounds',
 'config.s_must_be_a_boolean': '%s must be a boolean',
 'config.s_must_be_a_finite_number': '%s must be a finite number',
 'config.s_must_be_a_finite_number_before_bounds_are_applied': '%s must be a finite number before '
                                                               'bounds are applied',
 'config.s_must_be_a_mapping': '%s must be a mapping',
 'config.s_must_be_a_path_string': '%s must be a path string',
 'config.s_must_be_a_string': '%s must be a string',
 'config.s_must_be_a_yaml_sequence': '%s must be a YAML sequence',
 'config.s_must_be_an_integer': '%s must be an integer',
 'config.s_must_be_an_integer_or_null': '%s must be an integer or null',
 'config.s_references_a_non_finite_s_value': '%s references a non-finite %s value',
 'config.s_references_a_non_numeric_s_value': '%s references a non-numeric %s value',
 'config.unsupported_derived_default_for_s': 'unsupported derived default for %s',
 'config.unsupported_jinx_config_format_or_schema': 'unsupported JINX config format or schema',
 'config.unsupported_type_s_for_s': 'unsupported type %s for %s',
 'export.could_not_run_git_read_tree_error': 'could not run git read-tree: {error}',
 'export.git_read_tree_timed_out_after_timeout_s': 'git read-tree timed out after {timeout}s',
 'export.git_probe_timed_out': 'git probe timed out after {timeout}s: {command}',
 'export.git_probe_could_not_run': 'could not run git probe {command}: {error}',
 'export.git_repository_probe_failed': 'cannot inspect repository before export: {error}',
 'export.git_head_state_unknown': 'cannot determine repository HEAD safely: {error}',
 'export.git_head_ref_invalid': 'symbolic HEAD reference is invalid',
 'export.git_write_tree_failed': 'git write-tree failed: {error}',
 'export.git_apply_timed_out': 'git apply timed out after {timeout}s, export applicability is '
                               'unknown',
 'export.git_apply_could_not_run': 'could not run git apply, export applicability is unknown: '
                                   '{error}',
 'export.round_timestamp_must_be_finite_and_non_negative': 'round timestamp must be finite and '
                                                           'non-negative',
 'fileops.limit_must_be_a_non_negative_integer_or_none': 'limit must be a non-negative integer or '
                                                         'None',
 'fileops.path_exceeds_the_limit_byte_read_limit': '{path} exceeds the {limit}-byte read limit',
 'fileops.path_is_not_a_regular_file': '{path} is not a regular file',
 'fileops.unreachable': 'unreachable',
 'knowledge.boolean_legacy_schema_version': 'boolean legacy schema version',
 'knowledge.boolean_schema_version': 'boolean schema version',
 'knowledge.confidence_delta_must_be_a_finite_number': 'confidence delta must be a finite number',
 'knowledge.confidence_must_be_a_finite_number': 'confidence must be a finite number',
 'knowledge.confirmations_must_be_a_non_negative_integer': 'confirmations must be a non-negative '
                                                           'integer',
 'knowledge.conflicting_schema_and_schema_version_values': 'conflicting schema and schema_version '
                                                           'values',
 'knowledge.fractional_confirmations': 'fractional confirmations',
 'knowledge.fractional_legacy_schema_version': 'fractional legacy schema version',
 'knowledge.fractional_schema_version': 'fractional schema version',
 'knowledge.jinx_knowledge_path_is_relative_but_no_installed_project_w': 'JINX_KNOWLEDGE_PATH is '
                                                                         'relative but no '
                                                                         'installed project was '
                                                                         'found. Run `jinx '
                                                                         'install` first',
 'knowledge.knowledge_lock_path_must_not_be_a_symlink_or_reparse_point': 'knowledge lock path must '
                                                                         'not be a symlink or '
                                                                         'reparse point',
 'knowledge.knowledge_store_must_be_a_regular_non_symlink_file': 'knowledge store must be a '
                                                                 'regular, non-symlink file',
 'knowledge.negative_confirmations': 'negative confirmations',
 'knowledge.no_installed_jinx_project_was_found_from_the_current_direc': 'no installed JINX '
                                                                         'project was found from '
                                                                         'the current directory. '
                                                                         'Run `jinx install` first',
 'knowledge.refusing_to_write_an_unsupported_knowledge_record_schema': 'refusing to write an '
                                                                       'unsupported knowledge '
                                                                       'record schema',
 'knowledge.refusing_to_write_an_unsupported_knowledge_store_schema': 'refusing to write an '
                                                                      'unsupported knowledge store '
                                                                      'schema',
 'knowledge.refusing_to_write_an_unvalidated_knowledge_store': 'refusing to write an unvalidated '
                                                               'knowledge store',
 'knowledge.refusing_to_write_duplicate_knowledge_record_ids': 'refusing to write duplicate '
                                                               'knowledge record IDs',
 'knowledge.stale_must_be_a_boolean': 'stale must be a boolean',
 'knowledge.unsupported_knowledge_record_schema_version': 'unsupported knowledge record schema '
                                                          'version',
 'knowledge.unsupported_knowledge_record_schema_version_value': 'unsupported knowledge record '
                                                                'schema version %r',
 'knowledge.unsupported_knowledge_store_schema_version': 'unsupported knowledge store schema '
                                                         'version',
 'knowledge.unsupported_knowledge_store_schema_version_value': 'unsupported knowledge store schema '
                                                               'version %r',
 'knowledge.unsupported_schema_version_value': 'unsupported schema version %r (supported: 1)',
 'knowledge.refusing_to_write_invalid_knowledge_data': 'refusing to write invalid knowledge data: '
                                                       '{error}',
 'learning.lesson_cap_must_be_a_non_negative_integer': 'lesson cap must be a non-negative integer',
 'learning.lesson_ledger_must_be_a_regular_file': 'lesson ledger must be a regular file',
 'learning.lesson_ledger_must_not_be_a_symlink_or_reparse_point': 'lesson ledger must not be a '
                                                                  'symlink or reparse point',
 'locking.lock_timeout_must_be_a_finite_number_or_none': 'lock timeout must be a finite number or '
                                                         'None',
 'mail.atomic_write_content_must_be_str_or_bytes': 'atomic_write content must be str or bytes',
 'mail.cannot_send_mail_from_an_unsafe_session_directory': 'cannot send mail from an unsafe '
                                                           'session directory',
 'mail.cannot_update_mail_state_in_an_unsafe_session_directory': 'cannot update mail state in an '
                                                                 'unsafe session directory',
 'mail.claim_directory_is_unsafe': 'claim directory is unsafe',
 'mail.could_not_acquire_mail_state_lock_while_saving_pending_dra': 'could not acquire mail-state '
                                                                    'lock while saving pending '
                                                                    'drafts',
 'mail.editor_fingerprint_tokens_must_be_strings_of_at_most_256_c': 'editor fingerprint tokens '
                                                                    'must be strings of at most '
                                                                    '256 characters',
 'mail.existing_inbox_entry_does_not_match_message_id_msg_id_r': 'existing inbox entry does not '
                                                                 'match message id {msg_id!r}',
 'mail.existing_message_id_msg_id_r_cannot_be_verified_error': 'existing message id {msg_id!r} '
                                                               'cannot be verified: {error}',
 'mail.extra_session_field_names_must_be_non_empty_strings_of_at': 'extra session field names must '
                                                                   'be non-empty strings of at '
                                                                   'most 80 characters',
 'mail.extra_session_fields_must_be_a_mapping': 'extra session fields must be a mapping',
 'mail.extra_session_fields_cannot_override_reserved_fields': 'extra session fields cannot '
                                                              'override reserved fields: {fields}',
 'mail.git_command_timed_out_after_timeout_s_command': 'git command timed out after {timeout}s: '
                                                       '{command}',
 'mail.git_update_index_timed_out_after_timeout_s': 'git update-index timed out after {timeout}s',
 'mail.invalid_session_id': 'invalid session id',
 'mail.ipc_office_root_must_be_a_real_directory': 'IPC office root must be a real directory',
 'mail.ipc_office_root_must_not_be_a_symlink_or_reparse_point': 'IPC office root must not be a '
                                                                'symlink or reparse point',
 'mail.ipc_root_sessions_and_claims_directories_must_be_real_dire': 'IPC root, sessions and claims '
                                                                    'directories must be real '
                                                                    'directories',
 'mail.ipc_sessions_and_claims_directories_must_be_real_directori': 'IPC sessions and claims '
                                                                    'directories must be real '
                                                                    'directories',
 'mail.lease_s_must_be_a_positive_integer': 'lease_s must be a positive integer',
 'mail.message_id_msg_id_r_points_to_an_unsafe_inbox_entry': 'message id {msg_id!r} points to an '
                                                             'unsafe inbox entry',
 'mail.message_id_must_be_stamped_with_the_sender_session_id': 'message id must be stamped with '
                                                               'the sender session id',
 'mail.room_must_be_a_non_empty_string_of_at_most_80_characters': 'room must be a non-empty string '
                                                                  'of at most 80 characters',
 'mail.round_patch_path_is_unsafe': 'round patch path is unsafe',
 'mail.sent_must_be_a_utc_timestamp_in_yyyy_mm_ddthh_mm_ssz_forma': 'sent must be a UTC timestamp '
                                                                    'in YYYY-MM-DDTHH:MM:SSZ '
                                                                    'format',
 'mail.session_directory_is_unsafe_path': 'session directory is unsafe: {path}',
 'mail.session_mail_state_lock_path_is_unsafe': 'session mail-state lock path is unsafe',
 'mail.session_mail_state_must_be_a_yaml_mapping': 'session mail state must be a YAML mapping',
 'mail.session_mail_state_path_is_unsafe': 'session mail state path is unsafe',
 'mail.stored_message_recipients_must_be_unique': 'stored message recipients must be unique',
 'mail.summary_must_be_a_string': 'summary must be a string',
 'mail.summary_must_not_be_empty': 'summary must not be empty',
 'mail.who_must_be_a_sequence_of_editor_fingerprint_tokens': 'who must be a sequence of editor '
                                                             'fingerprint tokens',
 'memory.memory_rebuild_time_must_be_a_finite_timestamp': 'memory rebuild time must be a finite '
                                                          'timestamp',
 'runner.boolean_gate_timestamp': 'boolean gate timestamp',
 'runner.gate_token_path_is_a_symlink_or_reparse_point': 'gate token path is a symlink or reparse '
                                                         'point',
 'runner.gate_token_path_is_not_a_regular_file': 'gate token path is not a regular file',
 'runner.shared_gate_path_or_lock_is_unsafe': 'shared gate path or lock is unsafe',
 'runner.yaml_path_must_be_a_regular_non_symlink_file': 'YAML path must be a regular, non-symlink '
                                                        'file',
 'scoped_learning.scoped_lesson_index_is_a_symlink_or_reparse_point': 'scoped lesson index is a '
                                                                      'symlink or reparse point',
 'scoped_learning.scoped_lesson_index_is_not_a_regular_file': 'scoped lesson index is not a '
                                                              'regular file',
 'scoped_learning.scoped_lesson_path_is_a_symlink_or_reparse_point': 'scoped lesson path is a '
                                                                     'symlink or reparse point',
 'scoped_learning.scoped_lesson_path_is_not_a_regular_file': 'scoped lesson path is not a regular '
                                                             'file',
 'sessions.session_manifest_is_not_a_regular_file': 'session manifest is not a regular file',
 'sessions.session_manifest_path_is_unsafe': 'session manifest path is unsafe',
 'sessions.session_response_path_is_unsafe': 'session response path is unsafe',
 'state.requirement_names_must_be_strings': 'requirement names must be strings',
 'state.requirement_results_must_be_literal_booleans': 'requirement results must be literal '
                                                       'booleans',
 'timeutil.timestamp_must_be_a_finite_number': 'timestamp must be a finite number',
 'timeutil.value_must_be_a_datetime': 'value must be a datetime',
 'vedic.a_symbol_coordinate_must_contain_exactly_three_digits': 'a symbol coordinate must contain '
                                                                'exactly three digits',
 'vedic.embedding_must_have_shape_rows_cols': 'embedding must have shape ({rows}, {cols})',
 'vedic.mind_field_expects_a_non_empty_rectangular_matrix': 'mind_field expects a non-empty '
                                                            'rectangular matrix',
 'vedic.sweep_trace_contains_a_duplicate_step_index': 'sweep trace contains a duplicate step index',
 'vedic.sweep_trace_contains_an_invalid_step_index': 'sweep trace contains an invalid step index',
 'vedic.sweep_trace_contains_an_invalid_trail_address': 'sweep trace contains an invalid trail '
                                                        'address',
 'vedic.sweep_trace_does_not_cover_every_sweep_step': 'sweep trace does not cover every sweep step',
 'vedic.sweep_trace_does_not_match_the_supplied_learned_embedding': 'sweep trace does not match '
                                                                    'the supplied learned '
                                                                    'embedding',
 'vedic.sweep_trace_entry_must_contain_four_fields': 'sweep trace entry must contain four fields',
 'vedic.sweep_trace_integrity_check_failed': 'sweep trace integrity check failed',
 'vedic.sweep_trace_row_count_does_not_match_the_embedding': 'sweep trace row count does not match '
                                                             'the embedding',
 'vedic.symbol_id_is_outside_the_three_digit_base_9_space': 'symbol_id is outside the three-digit '
                                                            'base-9 space',
 'vedic.symbol_id_must_be_an_integer': 'symbol_id must be an integer',
 'vedic.trace_must_be_the_immutable_trace_returned_by_sweep_learn': 'trace must be the immutable '
                                                                    'trace returned by '
                                                                    'sweep_learn_pass',
 'vedic.trace_must_contain_exactly_steps_sweep_steps': 'trace must contain exactly {steps} sweep '
                                                       'steps',
 'vedic.vedic_digits_must_be_integers_from_1_through_9': 'Vedic digits must be integers from 1 '
                                                         'through 9',
 'knowledge.operation_batch_limit': 'operation batch exceeds the {limit}-operation limit',
 'knowledge.operations_file_byte_limit': 'operations file exceeds {limit} bytes',
 'knowledge.operations_input_utf8_invalid': 'operations input is not valid UTF-8 text',
 'knowledge.operations_input_byte_limit': 'operations input exceeds {limit} bytes',
 'task_profile.tree_limit': '{path} is too large or deeply nested',
 'task_profile.non_finite_number': '{path} contains a non-finite number',
 'task_profile.invalid_string': '{path} contains an overlong or invalid string',
 'task_profile.too_many_items': '{path} contains too many items',
 'task_profile.too_many_fields': '{path} contains too many fields',
 'task_profile.invalid_mapping_key': '{path} has an invalid mapping key',
 'task_profile.unsupported_value': '{path} contains an unsupported YAML value',
 'task_profile.unknown_kind': 'unknown profile kind',
 'task_profile.root_mapping_required': 'root must be a YAML mapping',
 'task_profile.schema_version_invalid': 'schema_version must be 1',
 'task_profile.format_invalid': 'format header is missing or unsupported',
 'task_profile.top_level_key_invalid': 'profile contains an invalid top-level key',
 'task_profile.read_failed': 'cannot read {name}: {error}',
 'task_profile.render_limit': 'rendered profile exceeds {limit} characters, condense it',
 'install.duplicate_manifest_key': 'duplicate JSON manifest key: {key!r}',
 'knowledge.lock_timeout': 'another session held the knowledge store lock for {timeout}s',
 'scope.admission_lock': 'JINX could not acquire the session-admission lock. No session was '
                         'started',
 'export.git_read_tree_failed': 'git read-tree failed: {error}',
 'install.root_not_folder': 'jinx: {root} is not a folder',
 'install.root_unsafe': 'jinx: {root} is not a project folder: instruction files would route every '
                        'editor session below it through JINX, run in the project folder or pass '
                        'DIR (--force overrides)',
 'install.active_run': 'jinx: a JINX run is in progress here ({sessions}). Let it finish before '
                       'replacing the project runtime, then retry; `--force` cannot bypass this safety check',
 'install.runtime_path_unsafe': 'jinx: refusing to write runtime path outside the project-local '
                                '.agent directory: {path}',
 'install.lock_busy': 'jinx: could not acquire the project installation lock ({lock}). Another '
                      'install or doctor may be running. Wait for it to finish, then retry.',
 'install.error_prefix': 'jinx: {error}',
 'install.problems': '{count} problem(s) above. Fix them and run `jinx doctor` again.',
 'state.phase_title_blank': 'phase title must not be blank',
 'state.phase_acceptance_invalid': 'phase acceptance criteria must be non-empty strings of at most '
                                   '240 characters',
 'state.phase_acceptance_duplicate': 'phase acceptance criteria must be unique',
 'state.phase_dependencies_invalid': 'phase dependencies must be valid phase ids',
 'state.phase_dependencies_duplicate': 'phase dependencies must be unique',
 'state.phase_ids_duplicate': 'phase ids must be unique',
 'state.phase_dependency_missing': 'phase {phase_id} depends on missing phase {dependency}',
 'state.phase_dependency_self': 'phase {phase_id} cannot depend on itself',
 'state.phase_dependency_cycle': 'phase plan contains a dependency cycle',
 'state.phase_concurrent_active': 'a single-agent plan may have at most one in_progress phase',
 'state.phase_dependency_incomplete': 'phase {phase_id} cannot start before all dependencies '
                                      'complete',
 'state.phase_evidence_required': '{status} phase {phase_id} requires evidence',
 'state.phase_plan_malformed': 'existing phase plan is malformed. Refusing to overwrite its '
                               'history',
 'state.phase_plan_remove_forbidden': 'existing phases cannot be removed: {phase_ids}',
 'state.phase_terminal_immutable': 'terminal phase {phase_id} is immutable',
 'state.phase_started_reset': 'in_progress phase {phase_id} cannot be reset',
 'state.phase_pending_complete': 'phase {phase_id} must be started before completion',
 'state.phase_blocked_reset': 'blocked phase {phase_id} must be resumed or cancelled, not reset',
 'state.phase_blocked_complete': 'blocked phase {phase_id} must be resumed before completion',
 'state.phase_contract_immutable': 'active or blocked phase {phase_id} has an immutable acceptance '
                                   'contract',
 'state.phase_new_not_pending': 'new phase {phase_id} must start as pending',
 'state.control_flag_must_be_bool': 'exit_ready and deadlock must be literal YAML booleans (true '
                                    'or false), not quoted or numeric values',
 'state.task_immutable': 'state.task is the original task contract and cannot be changed during an active run',
 'state.score_requirements_must_match_preflight_acceptance': 'the current score requirement keys must exactly match every accepted schema-v3 preflight acceptance criterion; add no substitutes and omit none',
 'state.quality_review_items_invalid': 'quality review items must be non-empty strings no longer '
                                       'than 320 characters',
 'state.quality_review_items_duplicate': 'quality review lists must not contain duplicate items',
 'state.quality_review_dimensions_duplicate': 'quality review dimensions must be unique',
 'state.quality_review_rationale_too_short': 'quality review rationale must contain at least 20 '
                                             'characters',
 'state.quality_review_improvement_requires_findings': 'an improved quality review requires '
                                                       'concrete findings and implemented '
                                                       'improvements',
 'state.quality_review_plateau_cannot_list_unimplemented_improvements': 'a no_material_gap review '
                                                                        'cannot list unimplemented '
                                                                        'improvements',
 'state.quality_review_history_invalid': 'the previous quality review is invalid and cannot be '
                                         'advanced',
 'state.quality_review_iteration_invalid': 'quality review iteration must be {expected}',
 'state.quality_review_round_not_advanced': 'a new quality review must reference a newer verified '
                                            'assessment',
 'state.quality_review_first_iteration_invalid': 'the first quality review iteration must be 1',
 'state.quality_review_requires_current_passing_score': 'quality review must reference a passing '
                                                        'score for the current cycle',
 'state.quality_review_requires_prior_passing_baseline': 'quality review requires an earlier '
                                                         'passing baseline',
 'state.quality_review_basis_round_mismatch': 'quality review basis_round must be the most recent '
                                              'earlier passing score ({expected})',
 'state.quality_review_requirement_evidence_invalid': 'requirement_evidence must map each '
                                                      'criterion (up to 500 characters) to one or more unique non-empty '
                                                      'evidence references (host tool-use IDs, or '
                                                      'final_response for answer-only output)',
 'state.quality_review_requirement_evidence_score_missing': 'quality review has no current scored '
                                                            'acceptance requirements to map to '
                                                            'evidence',
 'state.quality_review_requirement_evidence_keys_mismatch': 'requirement_evidence keys must '
                                                            'exactly match the current score '
                                                            'requirement keys',
 'state.quality_review_requirement_evidence_unknown_reference': 'requirement_evidence references '
                                                                'an unknown host tool-use ID',
 'state.quality_review_requirement_evidence_not_executed': 'requirement_evidence may reference '
                                                           'only host calls explicitly confirmed '
                                                           'as executed',
 'state.quality_review_evidence_must_cover_every_required_deliverable': 'requirement_evidence must '
                                                                        'reference the verified '
                                                                        'read-back ID for every '
                                                                        'required deliverable',
 'state.quality_review_requires_each_declared_verification_command': 'quality review must cite a successful exact command receipt for every required deliverable',
 'state.phase_split_conflict': 'a run must use either the root protocol.split queue or '
                               'state.phases, not both. Clear protocol.split before switching to '
                               'sequential phases',
 'sessions.manifest_mapping_required': 'session manifest must be a mapping',
 'sessions.protocol_mapping_required': 'protocol must be a mapping',
 'fileops.validation.durable_atomic_write_bytes_requires_bytes': 'durable_atomic_write_bytes '
                                                                 'requires bytes',
 'fileops.validation.refusing_to_atomically_replace_a_symbolic_link_value': 'refusing to '
                                                                            'atomically replace a '
                                                                            'symbolic link: '
                                                                            '{target}',
 'fileops.validation.refusing_to_back_up_a_non_regular_state_file_value': 'refusing to back up a '
                                                                          'non-regular state file: '
                                                                          '{target}',
 'recovery.validation.refusing_to_write_through_a_link_reparse_point_value': 'refusing to write '
                                                                             'through a '
                                                                             'link/reparse point: '
                                                                             '{path}',
 'recovery.validation.file_write_file_read_path_must_be_a_nonblank_string': 'file_write/file_read '
                                                                            'path must be a '
                                                                            'nonblank string',
 'recovery.validation.artifact_path_traverses_a_link_reparse_point_value': 'artifact path '
                                                                           'traverses a '
                                                                           'link/reparse point: '
                                                                           '{current}',
 'recovery.validation.could_not_resolve_artifact_path_value_value': 'could not resolve artifact '
                                                                    'path {raw!r}: {exc}',
 'recovery.validation.an_in_project_artifact_path_resolves_outside_the_project_root': 'an '
                                                                                      'in-project '
                                                                                      'artifact '
                                                                                      'path '
                                                                                      'resolves '
                                                                                      'outside the '
                                                                                      'project '
                                                                                      'root',
 'recovery.validation.invalid_recovery_object_digest': 'invalid recovery object digest',
 'recovery.validation.artifact_exceeds_the_value_byte_recovery_limit_refusing_an_uncheckpointed_write': 'artifact '
                                                                                                        'exceeds '
                                                                                                        'the '
                                                                                                        '{MAX_RECOVERY_FILE_BYTES}-byte '
                                                                                                        'recovery '
                                                                                                        'limit. '
                                                                                                        'Refusing '
                                                                                                        'an '
                                                                                                        'uncheckpointed '
                                                                                                        'write',
 'recovery.validation.recovery_object_path_is_a_link_reparse_point_value': 'recovery object path '
                                                                           'is a link/reparse '
                                                                           'point: {path}',
 'recovery.validation.recovery_journal_is_a_link_reparse_point': 'recovery journal is a '
                                                                 'link/reparse point',
 'recovery.validation.recovery_journal_has_an_incomplete_final_record_preserve_it_and_inspect_before_continuing': 'recovery '
                                                                                                                  'journal '
                                                                                                                  'has '
                                                                                                                  'an '
                                                                                                                  'incomplete '
                                                                                                                  'final '
                                                                                                                  'record. '
                                                                                                                  'Preserve '
                                                                                                                  'it '
                                                                                                                  'and '
                                                                                                                  'inspect '
                                                                                                                  'before '
                                                                                                                  'continuing',
 'recovery.validation.recovery_journal_lock_is_a_link_reparse_point': 'recovery journal lock is a '
                                                                      'link/reparse point',
 'recovery.validation.unknown_recovery_artifact_id_value': 'unknown recovery artifact ID: '
                                                           '{artifact_id}',
 'recovery.validation.automatic_restore_is_limited_to_artifacts_inside_this_project_snapshot_remains_available': 'automatic '
                                                                                                                 'restore '
                                                                                                                 'is '
                                                                                                                 'limited '
                                                                                                                 'to '
                                                                                                                 'artifacts '
                                                                                                                 'inside '
                                                                                                                 'this '
                                                                                                                 'project, '
                                                                                                                 'snapshot '
                                                                                                                 'remains '
                                                                                                                 'available',
 'recovery.validation.artifact_path_is_outside_the_project': 'artifact path is outside the project',
 'recovery.validation.stored_recovery_snapshot_failed_sha256_verification': 'stored recovery '
                                                                            'snapshot failed '
                                                                            'SHA-256 verification',
 'recovery.validation.recovery_storage_path_is_not_a_real_directory_value': 'recovery storage path '
                                                                            'is not a real '
                                                                            'directory: {current}',
 'recovery.validation.recovery_storage_path_was_replaced_by_a_link_or_non_directory_value': 'recovery '
                                                                                            'storage '
                                                                                            'path '
                                                                                            'was '
                                                                                            'replaced '
                                                                                            'by a '
                                                                                            'link '
                                                                                            'or '
                                                                                            'non-directory: '
                                                                                            '{current}',
 'recovery.validation.recovery_object_path_is_not_a_regular_file_value': 'recovery object path is '
                                                                         'not a regular file: '
                                                                         '{path}',
 'recovery.validation.recovery_object_hash_mismatch_value': 'recovery object hash mismatch: {path}',
 'recovery.validation.recovery_journal_record_value_is_not_an_object': 'recovery journal record '
                                                                       '{line_number} is not an '
                                                                       'object',
 'recovery.validation.recovery_journal_integrity_check_failed_at_record_value': 'recovery journal '
                                                                                'integrity check '
                                                                                'failed at record '
                                                                                '{line_number}',
 'recovery.validation.recovery_journal_event_limit_exceeded': 'recovery journal event limit '
                                                              'exceeded',
 'recovery.validation.could_not_acquire_the_recovery_journal_lock': 'could not acquire the '
                                                                    'recovery journal lock',
 'recovery.validation.file_write_call_has_no_stable_tool_use_id': 'file_write call has no stable '
                                                                  'tool-use ID',
 'recovery.validation.file_write_value_has_no_complete_text_content': 'file_write {call_id} has no '
                                                                      'complete text content',
 'recovery.validation.file_write_value_is_value_bytes_recovery_limit_is_value': 'file_write '
                                                                                '{call_id} is '
                                                                                '{size} bytes, '
                                                                                'recovery limit is '
                                                                                '{MAX_RECOVERY_FILE_BYTES}',
 'recovery.validation.refusing_to_replace_a_link_or_non_regular_file': 'refusing to replace a link '
                                                                       'or non-regular file',
 'recovery.validation.destination_contains_different_data_refusing_to_overwrite_it': 'destination '
                                                                                     'contains '
                                                                                     'different '
                                                                                     'data. '
                                                                                     'Refusing to '
                                                                                     'overwrite it',
 'recovery.validation.recovery_journal_record_value_is_unreadable_value': 'recovery journal record '
                                                                          '{line_number} is '
                                                                          'unreadable: {exc}',
 'recovery.validation.refusing_to_overwrite_non_regular_artifact_target_value': 'refusing to '
                                                                                'overwrite '
                                                                                'non-regular '
                                                                                'artifact target: '
                                                                                '{safe_target}',
 'recovery.validation.tool_use_id_value_was_reused_for_a_different_artifact_payload': 'tool-use ID '
                                                                                      '{call_id} '
                                                                                      'was reused '
                                                                                      'for a '
                                                                                      'different '
                                                                                      'artifact '
                                                                                      'payload',
 'recovery.validation.recovery_snapshot_digest_does_not_match_the_intended_artifact': 'recovery '
                                                                                      'snapshot '
                                                                                      'digest does '
                                                                                      'not match '
                                                                                      'the '
                                                                                      'intended '
                                                                                      'artifact',
 'runner.validation.jinx_recovery_integrity_is_blocked_refusing_file_write_until_recovery_is_repaired': 'JINX '
                                                                                                        'recovery '
                                                                                                        'integrity '
                                                                                                        'is '
                                                                                                        'blocked. '
                                                                                                        'Refusing '
                                                                                                        'file_write '
                                                                                                        'until '
                                                                                                        'recovery '
                                                                                                        'is '
                                                                                                        'repaired',
 'runner.validation.jinx_recovery_checkpoint_was_not_persisted_file_write_was_not_dispatched': 'JINX '
                                                                                               'recovery '
                                                                                               'checkpoint '
                                                                                               'was '
                                                                                               'not '
                                                                                               'persisted. '
                                                                                               'File_write '
                                                                                               'was '
                                                                                               'not '
                                                                                               'dispatched',
 'split.validation.cannot_publish_swarm_plan_parent_host_evidence_is_missing_for_value': 'cannot '
                                                                                         'publish '
                                                                                         'swarm '
                                                                                         'plan: '
                                                                                         'parent '
                                                                                         'host '
                                                                                         'evidence '
                                                                                         'is '
                                                                                         'missing '
                                                                                         'for '
                                                                                         '{value}',
 'split.validation.cannot_publish_swarm_plan_parent_contract_contains_non_executed_evidence': 'cannot '
                                                                                              'publish '
                                                                                              'swarm '
                                                                                              'plan: '
                                                                                              'parent '
                                                                                              'contract '
                                                                                              'contains '
                                                                                              'non-executed '
                                                                                              'evidence',
 'split.validation.parent_preflight_contract_must_include_preflight_evidence_and_host_capabilities': 'parent '
                                                                                                     'preflight '
                                                                                                     'contract '
                                                                                                     'must '
                                                                                                     'include '
                                                                                                     'preflight, '
                                                                                                     'evidence '
                                                                                                     'and '
                                                                                                     'host_capabilities',
 'split.validation.parent_preflight_evidence_records_must_be_mappings': 'parent preflight evidence '
                                                                        'records must be mappings',
 'split.validation.parent_preflight_contract_must_be_an_accepted_schema_v3_ready_report': 'parent '
                                                                                          'preflight '
                                                                                          'contract '
                                                                                          'must be '
                                                                                          'an '
                                                                                          'accepted '
                                                                                          'schema '
                                                                                          'v3 '
                                                                                          'ready '
                                                                                          'report',
 'split.validation.parent_preflight_contract_digest_mismatch': 'parent preflight contract digest '
                                                               'mismatch',
 'split.validation.parent_preflight_contract_is_missing_evidence_referenced_by_its_report': 'parent '
                                                                                            'preflight '
                                                                                            'contract '
                                                                                            'is '
                                                                                            'missing '
                                                                                            'evidence '
                                                                                            'referenced '
                                                                                            'by '
                                                                                            'its '
                                                                                            'report',
 'split.validation.parent_preflight_contract_contains_an_unexecuted_evidence_record': 'parent '
                                                                                      'preflight '
                                                                                      'contract '
                                                                                      'contains an '
                                                                                      'unexecuted '
                                                                                      'evidence '
                                                                                      'record',
 'state.validation.preflight_depth_cannot_be_reduced_after_deep_research_begins': 'preflight depth '
                                                                                  'cannot be '
                                                                                  'reduced after '
                                                                                  'deep research '
                                                                                  'begins',
 'state.validation.preflight_depth_cannot_be_reduced_after_standard_planning_begins': 'preflight '
                                                                                      'depth '
                                                                                      'cannot be '
                                                                                      'reduced '
                                                                                      'after '
                                                                                      'standard '
                                                                                      'planning '
                                                                                      'begins',
 'state.validation.a_research_requirement_recorded_at_intake_discovery_cannot_be_downgraded': 'a '
                                                                                              'research '
                                                                                              'requirement '
                                                                                              'recorded '
                                                                                              'at '
                                                                                              'intake/discovery '
                                                                                              'cannot '
                                                                                              'be '
                                                                                              'downgraded',
 'state.validation.research_scope_is_frozen_once_design_begins_reopen_the_task_with_new_evidence': 'research '
                                                                                                   'scope '
                                                                                                   'is '
                                                                                                   'frozen '
                                                                                                   'once '
                                                                                                   'design '
                                                                                                   'begins, '
                                                                                                   'reopen '
                                                                                                   'the '
                                                                                                   'task '
                                                                                                   'with '
                                                                                                   'new '
                                                                                                   'evidence',
 'state.validation.preflight_stages_cannot_move_backwards': 'preflight stages cannot move '
                                                            'backwards',
 'state.validation.preflight_stage_transition_is_out_of_order': 'preflight stage transition is out '
                                                                'of order',
 'state.validation.schema_v3_ready_requires_exactly_one_execution_dag_phases_or_protocol_split': 'schema '
                                                                                                 'v3 '
                                                                                                 'ready '
                                                                                                 'requires '
                                                                                                 'exactly '
                                                                                                 'one '
                                                                                                 'execution '
                                                                                                 'DAG: '
                                                                                                 'state.phases '
                                                                                                 'or '
                                                                                                 'protocol.split',
 'state.validation.root_session_requires_protocol_split': 'new session-backed root schema v3 tasks '
                                                          'require protocol.split. State.phases is '
                                                          'allowed only when the host has no '
                                                          'session/team handoff capability',
 'state.validation.schema_v3_execution_dag_contains_duplicate_node_ids': 'schema v3 execution DAG '
                                                                         'contains duplicate node '
                                                                         'IDs',
 'state.validation.schema_v3_milestone_ids_must_be_unique': 'schema v3 milestone IDs must be '
                                                            'unique',
 'state.validation.every_strategic_milestone_must_have_exactly_one_execution_owner': 'every '
                                                                                     'strategic '
                                                                                     'milestone '
                                                                                     'must have '
                                                                                     'exactly one '
                                                                                     'execution '
                                                                                     'owner',
 'state.validation.large_v3_execution_estimate_requires_a_native_approval_record': 'large v3 '
                                                                                   'execution '
                                                                                   'estimate '
                                                                                   'requires a '
                                                                                   'native '
                                                                                   'approval '
                                                                                   'record',
 'state.validation.phase_milestone_ids_must_contain_normalized_milestone_identifiers': 'phase '
                                                                                       'milestone_ids '
                                                                                       'must '
                                                                                       'contain '
                                                                                       'normalized '
                                                                                       'milestone '
                                                                                       'identifiers',
 'state.validation.phase_milestone_ids_must_not_contain_duplicates': 'phase milestone_ids must not '
                                                                     'contain duplicates',
 'state.validation.preflight_source_text_must_not_be_blank': 'preflight source text must not be '
                                                             'blank',
 'state.validation.preflight_source_url_must_be_an_absolute_https_url': 'preflight source URL must '
                                                                        'be an absolute HTTP(S) '
                                                                        'URL',
 'state.validation.preflight_source_url_must_not_embed_credentials': 'preflight source URL must '
                                                                     'not embed credentials',
 'state.validation.preflight_alternative_text_must_not_be_blank': 'preflight alternative text must '
                                                                  'not be blank',
 'state.validation.preflight_alternative_lists_must_contain_short_nonblank_strings': 'preflight '
                                                                                     'alternative '
                                                                                     'lists must '
                                                                                     'contain '
                                                                                     'short '
                                                                                     'nonblank '
                                                                                     'strings',
 'state.validation.preflight_alternative_lists_must_not_contain_duplicates': 'preflight '
                                                                             'alternative lists '
                                                                             'must not contain '
                                                                             'duplicates',
 'state.validation.each_compared_alternative_requires_at_least_one_benefit_and_trade_off': 'each '
                                                                                           'compared '
                                                                                           'alternative '
                                                                                           'requires '
                                                                                           'at '
                                                                                           'least '
                                                                                           'one '
                                                                                           'benefit '
                                                                                           'and '
                                                                                           'trade-off',
 'state.validation.decision_criterion_name_must_not_be_blank': 'decision criterion name must not '
                                                               'be blank',
 'state.validation.decision_criterion_weight_must_be_an_integer_from_1_to_5': 'decision criterion '
                                                                              'weight must be an '
                                                                              'integer from 1 to 5',
 'state.validation.decision_criterion_alternative_score_keys_must_be_unique': 'decision criterion '
                                                                              'alternative score '
                                                                              'keys must be unique',
 'state.validation.decision_criterion_rationale_keys_must_be_unique': 'decision criterion '
                                                                      'rationale keys must be '
                                                                      'unique',
 'state.validation.estimate_must_be_a_numeric_hour_value': 'estimate must be a numeric hour value',
 'state.validation.estimate_basis_must_not_be_blank': 'estimate basis must not be blank',
 'state.validation.preflight_estimate_must_satisfy_optimistic_likely_conservative': 'preflight '
                                                                                    'estimate must '
                                                                                    'satisfy '
                                                                                    'optimistic <= '
                                                                                    'likely <= '
                                                                                    'conservative',
 'state.validation.execution_approval_requires_a_native_host_tool_call_id': 'execution approval '
                                                                            'requires a native '
                                                                            'host tool-call ID',
 'state.validation.native_approval_amounts_must_be_numeric_hour_values': 'native approval amounts '
                                                                         'must be numeric hour '
                                                                         'values',
 'state.validation.research_search_query_and_purpose_must_not_be_blank': 'research search query '
                                                                         'and purpose must not be '
                                                                         'blank',
 'state.validation.research_search_tool_call_ids_must_be_bounded_nonblank_strings': 'research '
                                                                                    'search '
                                                                                    'tool_call_ids '
                                                                                    'must be '
                                                                                    'bounded '
                                                                                    'nonblank '
                                                                                    'strings',
 'state.validation.research_search_tool_call_ids_must_be_unique': 'research search tool_call_ids '
                                                                  'must be unique',
 'state.validation.research_search_source_urls_must_be_unique': 'research search source_urls must '
                                                                'be unique',
 'state.validation.repository_finding_fields_must_not_be_blank': 'repository finding fields must '
                                                                 'not be blank',
 'state.validation.milestone_estimates_must_be_numeric_hour_values': 'milestone estimates must be '
                                                                     'numeric hour values',
 'state.validation.milestone_person_hour_estimate_must_be_ordered_optimistic_likely_conservative': 'milestone '
                                                                                                   'person-hour '
                                                                                                   'estimate '
                                                                                                   'must '
                                                                                                   'be '
                                                                                                   'ordered '
                                                                                                   'optimistic '
                                                                                                   '<= '
                                                                                                   'likely '
                                                                                                   '<= '
                                                                                                   'conservative',
 'state.validation.milestone_elapsed_time_estimate_must_be_ordered_optimistic_likely_conservative': 'milestone '
                                                                                                    'elapsed-time '
                                                                                                    'estimate '
                                                                                                    'must '
                                                                                                    'be '
                                                                                                    'ordered '
                                                                                                    'optimistic '
                                                                                                    '<= '
                                                                                                    'likely '
                                                                                                    '<= '
                                                                                                    'conservative',
 'state.validation.milestone_estimate_basis_must_not_be_blank': 'milestone estimate basis must not '
                                                                'be blank',
 'state.validation.milestone_title_must_not_be_blank': 'milestone title must not be blank',
 'state.validation.milestone_acceptance_criteria_must_be_bounded_nonblank_strings': 'milestone '
                                                                                    'acceptance '
                                                                                    'criteria must '
                                                                                    'be bounded '
                                                                                    'nonblank '
                                                                                    'strings',
 'state.validation.milestone_acceptance_criteria_must_be_unique': 'milestone acceptance criteria '
                                                                  'must be unique',
 'state.validation.milestone_dependencies_must_be_normalized_identifiers': 'milestone dependencies '
                                                                           'must be normalized '
                                                                           'identifiers',
 'state.validation.milestone_dependencies_must_be_unique': 'milestone dependencies must be unique',
 'state.validation.resource_fields_must_not_be_blank_when_provided': 'resource fields must not be '
                                                                     'blank when provided',
 'state.validation.resource_url_must_be_absolute_https_without_embedded_credentials': 'resource '
                                                                                      'URL must be '
                                                                                      'absolute '
                                                                                      'HTTP(S) '
                                                                                      'without '
                                                                                      'embedded '
                                                                                      'credentials',
 'state.validation.deliverable_path_purpose_and_optional_receipt_ids_must_be_nonblank': 'deliverable '
                                                                                        'path, '
                                                                                        'purpose '
                                                                                        'and '
                                                                                        'optional '
                                                                                        'receipt '
                                                                                        'IDs must '
                                                                                        'be '
                                                                                        'nonblank',
 'state.validation.deliverable_paths_must_be_normalized_project_relative_paths_without_traversal': 'deliverable '
                                                                                                   'paths '
                                                                                                   'must '
                                                                                                   'be '
                                                                                                   'normalized '
                                                                                                   'project-relative '
                                                                                                   'paths '
                                                                                                   'without '
                                                                                                   'traversal',
 'state.validation.deliverable_required_must_be_a_literal_boolean': 'deliverable required must be '
                                                                    'a literal boolean',
 'state.validation.verified_deliverables_require_read_back_tool_call_and_recovery_artifact_ids': 'verified '
                                                                                                 'deliverables '
                                                                                                 'require '
                                                                                                 'a '
                                                                                                 'read-back '
                                                                                                 'tool '
                                                                                                 'call '
                                                                                                 'and '
                                                                                                 'recovery '
                                                                                                 'artifact '
                                                                                                 'ID',
 'state.validation.planned_deliverables_cannot_claim_a_verification_receipt': 'planned '
                                                                              'deliverables cannot '
                                                                              'claim a '
                                                                              'verification '
                                                                              'receipt',
 'state.validation.preflight_lists_must_contain_bounded_nonblank_strings': 'preflight lists must '
                                                                           'contain bounded, '
                                                                           'nonblank strings',
 'state.validation.preflight_lists_must_not_contain_duplicates': 'preflight lists must not contain '
                                                                 'duplicates',
 'state.validation.research_required_must_be_a_literal_boolean': 'research_required must be a '
                                                                 'literal boolean',
 'state.validation.readiness_note_is_reserved_for_the_ready_checkpoint_clear_it_when_reopening_design': 'readiness_note '
                                                                                                        'is '
                                                                                                        'reserved '
                                                                                                        'for '
                                                                                                        'the '
                                                                                                        'ready '
                                                                                                        'checkpoint. '
                                                                                                        'Clear '
                                                                                                        'it '
                                                                                                        'when '
                                                                                                        'reopening '
                                                                                                        'design',
 'state.validation.preflight_sources_must_not_contain_duplicate_urls': 'preflight sources must not '
                                                                       'contain duplicate URLs',
 'state.validation.preflight_alternatives_must_have_unique_names': 'preflight alternatives must '
                                                                   'have unique names',
 'state.validation.decision_criterion_ids_must_be_unique': 'decision criterion IDs must be unique',
 'state.validation.decision_criterion_names_must_be_unique': 'decision criterion names must be '
                                                             'unique',
 'state.validation.every_task_preflight_must_begin_at_intake': 'every task preflight must begin at '
                                                               'intake',
 'state.validation.persisted_task_preflight_is_malformed_inspect_and_repair_it': 'persisted task '
                                                                                 'preflight is '
                                                                                 'malformed. '
                                                                                 'Inspect and '
                                                                                 'repair it',
 'state.validation.mandatory_research_must_be_completed_or_recorded_unavailable_before_design': 'mandatory '
                                                                                                'research '
                                                                                                'must '
                                                                                                'be '
                                                                                                'completed '
                                                                                                'or '
                                                                                                'recorded '
                                                                                                'unavailable '
                                                                                                'before '
                                                                                                'design',
 'state.validation.ready_must_confirm_the_persisted_design_unchanged_update_design_first_value': 'ready '
                                                                                                 'must '
                                                                                                 'confirm '
                                                                                                 'the '
                                                                                                 'persisted '
                                                                                                 'design '
                                                                                                 'unchanged. '
                                                                                                 'Update '
                                                                                                 'design '
                                                                                                 'first: '
                                                                                                 '{value}',
 'state.validation.schema_v3_phases_must_be_a_list': 'schema v3 phases must be a list',
 'state.validation.schema_v3_protocol_split_must_contain_an_execution_dag': 'schema v3 '
                                                                            'protocol.split must '
                                                                            'contain an execution '
                                                                            'DAG',
 'state.validation.schema_v3_execution_node_id_is_missing': 'schema v3 execution node ID is '
                                                            'missing',
 'state.validation.schema_v3_execution_node_milestone_ids_must_be_a_unique_list': 'schema v3 '
                                                                                  'execution node '
                                                                                  'milestone_ids '
                                                                                  'must be a '
                                                                                  'unique list',
 'state.validation.schema_v3_execution_node_acceptance_must_be_a_list': 'schema v3 execution node '
                                                                        'acceptance must be a list',
 'state.validation.schema_v3_cannot_complete_discovery_before_the_host_capability_handshake_is_confirmed': 'schema '
                                                                                                           'v3 '
                                                                                                           'cannot '
                                                                                                           'complete '
                                                                                                           'discovery '
                                                                                                           'before '
                                                                                                           'the '
                                                                                                           'host '
                                                                                                           'capability '
                                                                                                           'handshake '
                                                                                                           'is '
                                                                                                           'confirmed',
 'state.validation.preflight_host_capabilities_must_exactly_match_the_host_handshake_use_none_for_an_empty_set': 'state.preflight.host_capabilities '
                                                                                                                 'must '
                                                                                                                 'exactly '
                                                                                                                 'match '
                                                                                                                 'the '
                                                                                                                 'host '
                                                                                                                 'handshake '
                                                                                                                 '(use '
                                                                                                                 '[none] '
                                                                                                                 'for '
                                                                                                                 'an '
                                                                                                                 'empty '
                                                                                                                 'set)',
 'state.validation.parent_preflight_contract_contains_malformed_inherited_evidence': 'parent '
                                                                                     'preflight '
                                                                                     'contract '
                                                                                     'contains '
                                                                                     'malformed '
                                                                                     'inherited '
                                                                                     'evidence',
 'state.validation.parent_and_worker_host_tool_ids_collide_with_different_evidence': 'parent and '
                                                                                     'worker host '
                                                                                     'tool IDs '
                                                                                     'collide with '
                                                                                     'different '
                                                                                     'evidence',
 'state.validation.repository_findings_must_cite_a_successful_host_file_read_call': 'repository '
                                                                                    'findings must '
                                                                                    'cite a '
                                                                                    'successful '
                                                                                    'host '
                                                                                    'file_read '
                                                                                    'call',
 'state.validation.repository_finding_file_read_path_does_not_match_the_host_result': 'repository '
                                                                                      'finding '
                                                                                      'file_read '
                                                                                      'path does '
                                                                                      'not match '
                                                                                      'the host '
                                                                                      'result',
 'state.validation.research_search_source_urls_must_originate_in_its_exact_structured_host_result': 'research '
                                                                                                    'search '
                                                                                                    'source_urls '
                                                                                                    'must '
                                                                                                    'originate '
                                                                                                    'in '
                                                                                                    'its '
                                                                                                    'exact '
                                                                                                    'structured '
                                                                                                    'host '
                                                                                                    'result',
 'state.validation.completed_schema_v3_research_does_not_meet_its_distinct_search_minimum': 'completed '
                                                                                            'schema '
                                                                                            'v3 '
                                                                                            'research '
                                                                                            'does '
                                                                                            'not '
                                                                                            'meet '
                                                                                            'its '
                                                                                            'distinct-search '
                                                                                            'minimum',
 'state.validation.verified_deliverables_must_cite_a_successful_file_read_read_back': 'verified '
                                                                                      'deliverables '
                                                                                      'must cite a '
                                                                                      'successful '
                                                                                      'file_read '
                                                                                      'read-back',
 'state.validation.deliverable_read_back_path_does_not_match_its_declared_receipt': 'deliverable '
                                                                                    'read-back '
                                                                                    'path does not '
                                                                                    'match its '
                                                                                    'declared '
                                                                                    'receipt',
 'state.validation.verified_deliverable_must_reference_the_matching_durable_recovery_vault_receipt': 'verified '
                                                                                                     'deliverable '
                                                                                                     'must '
                                                                                                     'reference '
                                                                                                     'the '
                                                                                                     'matching '
                                                                                                     'durable '
                                                                                                     'recovery-vault '
                                                                                                     'receipt',
 'state.validation.execution_approval_cannot_exist_without_a_persisted_estimate': 'execution '
                                                                                  'approval cannot '
                                                                                  'exist without a '
                                                                                  'persisted '
                                                                                  'estimate',
 'state.validation.execution_estimate_approval_requires_the_negotiated_user_approval_host_capability': 'execution '
                                                                                                       'estimate '
                                                                                                       'approval '
                                                                                                       'requires '
                                                                                                       'the '
                                                                                                       'negotiated '
                                                                                                       'user_approval '
                                                                                                       'host '
                                                                                                       'capability',
 'state.validation.execution_estimate_approval_must_cite_an_actually_executed_native_user_approval_call': 'execution '
                                                                                                          'estimate '
                                                                                                          'approval '
                                                                                                          'must '
                                                                                                          'cite '
                                                                                                          'an '
                                                                                                          'actually '
                                                                                                          'executed '
                                                                                                          'native '
                                                                                                          'user_approval '
                                                                                                          'call',
 'state.validation.execution_approval_call_must_use_approval_type_execution_estimate': 'execution '
                                                                                       'approval '
                                                                                       'call must '
                                                                                       'use '
                                                                                       'approval_type=execution_estimate',
 'state.validation.native_approval_request_must_show_the_exact_likely_person_hour_and_elapsed_time_estimates': 'native '
                                                                                                               'approval '
                                                                                                               'request '
                                                                                                               'must '
                                                                                                               'show '
                                                                                                               'the '
                                                                                                               'exact '
                                                                                                               'likely '
                                                                                                               'person-hour '
                                                                                                               'and '
                                                                                                               'elapsed-time '
                                                                                                               'estimates',
 'state.validation.native_execution_approval_was_not_approved_by_the_user': 'native execution '
                                                                            'approval was not '
                                                                            'approved by the user',
 'state.validation.execution_approval_amounts_do_not_match_the_human_decision_or_do_not_cover_the_approved_estimate': 'execution '
                                                                                                                      'approval '
                                                                                                                      'amounts '
                                                                                                                      'do '
                                                                                                                      'not '
                                                                                                                      'match '
                                                                                                                      'the '
                                                                                                                      'human '
                                                                                                                      'decision '
                                                                                                                      'or '
                                                                                                                      'do '
                                                                                                                      'not '
                                                                                                                      'cover '
                                                                                                                      'the '
                                                                                                                      'approved '
                                                                                                                      'estimate',
 'state.validation.approved_resource_must_cite_an_executed_native_user_approval_call': 'approved '
                                                                                       'resource '
                                                                                       'must cite '
                                                                                       'an '
                                                                                       'executed '
                                                                                       'native '
                                                                                       'user_approval '
                                                                                       'call',
 'state.validation.resource_approval_result_does_not_contain_a_human_approve_decision': 'resource '
                                                                                        'approval '
                                                                                        'result '
                                                                                        'does not '
                                                                                        'contain a '
                                                                                        'human '
                                                                                        'approve '
                                                                                        'decision',
 'state.validation.resource_approval_call_must_use_approval_type_resource': 'resource approval '
                                                                            'call must use '
                                                                            'approval_type=resource',
 'state.validation.resource_approval_request_does_not_match_the_exact_approved_resource': 'resource '
                                                                                          'approval '
                                                                                          'request '
                                                                                          'does '
                                                                                          'not '
                                                                                          'match '
                                                                                          'the '
                                                                                          'exact '
                                                                                          'approved '
                                                                                          'resource',
 'state.validation.approved_resource_licence_version_must_be_confirmed_by_a_structured_host_source_result': 'approved '
                                                                                                            'resource '
                                                                                                            'licence/version '
                                                                                                            'must '
                                                                                                            'be '
                                                                                                            'confirmed '
                                                                                                            'by '
                                                                                                            'a '
                                                                                                            'structured '
                                                                                                            'host '
                                                                                                            'source '
                                                                                                            'result',
 'state.validation.root_preflight_cannot_claim_a_parent_contract_digest_without_an_inherited_contract': 'root '
                                                                                                        'preflight '
                                                                                                        'cannot '
                                                                                                        'claim '
                                                                                                        'a '
                                                                                                        'parent '
                                                                                                        'contract '
                                                                                                        'digest '
                                                                                                        'without '
                                                                                                        'an '
                                                                                                        'inherited '
                                                                                                        'contract',
 'state.validation.worker_preflight_does_not_match_the_immutable_parent_contract_digest': 'worker '
                                                                                          'preflight '
                                                                                          'does '
                                                                                          'not '
                                                                                          'match '
                                                                                          'the '
                                                                                          'immutable '
                                                                                          'parent '
                                                                                          'contract '
                                                                                          'digest',
 'state.validation.source_dates_must_be_iso_8601_calendar_dates': 'source dates must be ISO-8601 '
                                                                  'calendar dates',
 'state.validation.decision_criterion_score_keys_must_be_alternative_names': 'decision criterion '
                                                                             'score keys must be '
                                                                             'alternative names',
 'state.validation.decision_criterion_scores_must_be_integers_from_1_to_5': 'decision criterion '
                                                                            'scores must be '
                                                                            'integers from 1 to 5',
 'state.validation.decision_criterion_rationale_keys_must_be_alternative_names': 'decision '
                                                                                 'criterion '
                                                                                 'rationale keys '
                                                                                 'must be '
                                                                                 'alternative '
                                                                                 'names',
 'state.validation.each_alternative_score_requires_a_bounded_evidence_rationale': 'each '
                                                                                  'alternative '
                                                                                  'score requires '
                                                                                  'a bounded '
                                                                                  'evidence '
                                                                                  'rationale',
 'state.validation.elapsed_time_estimates_must_provide_all_three_range_values': 'elapsed-time '
                                                                                'estimates must '
                                                                                'provide all three '
                                                                                'range values',
 'state.validation.elapsed_time_estimate_must_satisfy_optimistic_likely_conservative': 'elapsed-time '
                                                                                       'estimate '
                                                                                       'must '
                                                                                       'satisfy '
                                                                                       'optimistic '
                                                                                       '<= likely '
                                                                                       '<= '
                                                                                       'conservative',
 'state.validation.research_search_source_urls_must_be_absolute_credential_free_https_urls': 'research '
                                                                                             'search '
                                                                                             'source_urls '
                                                                                             'must '
                                                                                             'be '
                                                                                             'absolute '
                                                                                             'credential-free '
                                                                                             'HTTP(S) '
                                                                                             'URLs',
 'state.validation.approved_resources_require_a_native_approval_request_id': 'approved resources '
                                                                             'require a native '
                                                                             'approval_request_id',
 'state.validation.approved_assets_require_destination_and_verified_licence': 'approved assets '
                                                                              'require destination '
                                                                              'and verified '
                                                                              'licence',
 'state.validation.approved_integrations_require_exact_version_and_installation_scope': 'approved '
                                                                                        'integrations '
                                                                                        'require '
                                                                                        'exact '
                                                                                        'version '
                                                                                        'and '
                                                                                        'installation '
                                                                                        'scope',
 'state.validation.intake_requires_an_objective_and_observable_acceptance_criteria': 'intake '
                                                                                     'requires an '
                                                                                     'objective '
                                                                                     'and '
                                                                                     'observable '
                                                                                     'acceptance '
                                                                                     'criteria',
 'state.validation.discovery_and_later_stages_require_repository_findings_and_observed_host_capabilities': 'discovery '
                                                                                                           'and '
                                                                                                           'later '
                                                                                                           'stages '
                                                                                                           'require '
                                                                                                           'repository '
                                                                                                           'findings '
                                                                                                           'and '
                                                                                                           'observed '
                                                                                                           'host '
                                                                                                           'capabilities',
 'state.validation.research_stage_cannot_be_entered_when_research_required_false': 'research stage '
                                                                                   'cannot be '
                                                                                   'entered when '
                                                                                   'research_required=false',
 'state.validation.research_stage_requires_in_progress_complete_or_unavailable_status': 'research '
                                                                                        'stage '
                                                                                        'requires '
                                                                                        'in_progress, '
                                                                                        'complete '
                                                                                        'or '
                                                                                        'unavailable '
                                                                                        'status',
 'state.validation.research_stage_requires_at_least_one_decision_critical_research_question': 'research '
                                                                                              'stage '
                                                                                              'requires '
                                                                                              'at '
                                                                                              'least '
                                                                                              'one '
                                                                                              'decision-critical '
                                                                                              'research '
                                                                                              'question',
 'state.validation.not_needed_research_status_requires_research_required_false': 'not_needed '
                                                                                 'research status '
                                                                                 'requires '
                                                                                 'research_required=false',
 'state.validation.not_needed_research_status_requires_a_concrete_research_reason': 'not_needed '
                                                                                    'research '
                                                                                    'status '
                                                                                    'requires a '
                                                                                    'concrete '
                                                                                    'research_reason',
 'state.validation.unavailable_research_status_requires_research_required_true': 'unavailable '
                                                                                 'research status '
                                                                                 'requires '
                                                                                 'research_required=true',
 'state.validation.unavailable_research_must_explain_its_limitations': 'unavailable research must '
                                                                       'explain its limitations',
 'state.validation.completed_external_research_must_include_at_least_one_source': 'completed '
                                                                                  'external '
                                                                                  'research must '
                                                                                  'include at '
                                                                                  'least one '
                                                                                  'source',
 'state.validation.deep_completed_research_must_cross_check_at_least_two_sources': 'deep completed '
                                                                                   'research must '
                                                                                   'cross-check at '
                                                                                   'least two '
                                                                                   'sources',
 'state.validation.design_requires_a_concrete_dependency_aware_work_plan': 'design requires a '
                                                                           'concrete '
                                                                           'dependency-aware '
                                                                           'work_plan',
 'state.validation.design_requires_a_selected_approach': 'design requires a selected approach',
 'state.validation.design_cannot_begin_before_required_research_is_complete_or_explicitly_unavailable': 'design '
                                                                                                        'cannot '
                                                                                                        'begin '
                                                                                                        'before '
                                                                                                        'required '
                                                                                                        'research '
                                                                                                        'is '
                                                                                                        'complete '
                                                                                                        'or '
                                                                                                        'explicitly '
                                                                                                        'unavailable',
 'state.validation.design_without_external_research_requires_a_reasoned_not_needed_status': 'design '
                                                                                            'without '
                                                                                            'external '
                                                                                            'research '
                                                                                            'requires '
                                                                                            'a '
                                                                                            'reasoned '
                                                                                            'not_needed '
                                                                                            'status',
 'state.validation.deep_design_requires_at_least_two_alternatives_and_an_effort_estimate': 'deep '
                                                                                           'design '
                                                                                           'requires '
                                                                                           'at '
                                                                                           'least '
                                                                                           'two '
                                                                                           'alternatives '
                                                                                           'and an '
                                                                                           'effort '
                                                                                           'estimate',
 'state.validation.deep_schema_v3_design_requires_at_least_three_weighted_decision_criteria': 'deep '
                                                                                              'schema '
                                                                                              'v3 '
                                                                                              'design '
                                                                                              'requires '
                                                                                              'at '
                                                                                              'least '
                                                                                              'three '
                                                                                              'weighted '
                                                                                              'decision '
                                                                                              'criteria',
 'state.validation.schema_v3_discovery_requires_repository_findings_tied_to_verified_file_reads': 'schema '
                                                                                                  'v3 '
                                                                                                  'discovery '
                                                                                                  'requires '
                                                                                                  'repository '
                                                                                                  'findings '
                                                                                                  'tied '
                                                                                                  'to '
                                                                                                  'verified '
                                                                                                  'file '
                                                                                                  'reads',
 'state.validation.ready_preflight_requires_a_concise_readiness_note': 'ready preflight requires a '
                                                                       'concise readiness_note',
 'state.validation.each_decision_criterion_must_score_and_explain_every_compared_alternative_exactly_once': 'each '
                                                                                                            'decision '
                                                                                                            'criterion '
                                                                                                            'must '
                                                                                                            'score '
                                                                                                            'and '
                                                                                                            'explain '
                                                                                                            'every '
                                                                                                            'compared '
                                                                                                            'alternative '
                                                                                                            'exactly '
                                                                                                            'once',
 'state.validation.a_ready_preflight_can_reopen_only_to_design_with_a_concrete_reopen_reason': 'a '
                                                                                               'ready '
                                                                                               'preflight '
                                                                                               'can '
                                                                                               'reopen '
                                                                                               'only '
                                                                                               'to '
                                                                                               'design '
                                                                                               'with '
                                                                                               'a '
                                                                                               'concrete '
                                                                                               'reopen_reason',
 'state.validation.schema_v3_phase_entries_must_be_mappings': 'schema v3 phase entries must be '
                                                              'mappings',
 'state.validation.schema_v3_protocol_split_is_not_a_valid_execution_dag_value': 'schema v3 '
                                                                                 'protocol.split '
                                                                                 'is not a valid '
                                                                                 'execution DAG: '
                                                                                 '{value}',
 'state.validation.schema_v3_split_task_entries_must_be_mappings': 'schema v3 split task entries '
                                                                   'must be mappings',
 'state.validation.execution_node_references_an_unknown_strategic_milestone': 'execution node '
                                                                              'references an '
                                                                              'unknown strategic '
                                                                              'milestone',
 'state.validation.strategic_milestone_owner_id_does_not_match_its_execution_node': 'strategic '
                                                                                    'milestone '
                                                                                    'owner_id does '
                                                                                    'not match its '
                                                                                    'execution '
                                                                                    'node',
 'state.validation.execution_node_acceptance_must_preserve_every_milestone_criterion_verbatim': 'execution '
                                                                                                'node '
                                                                                                'acceptance '
                                                                                                'must '
                                                                                                'preserve '
                                                                                                'every '
                                                                                                'milestone '
                                                                                                'criterion '
                                                                                                'verbatim',
 'state.validation.execution_dag_contains_a_dependency_on_an_unknown_node': 'execution DAG '
                                                                            'contains a dependency '
                                                                            'on an unknown node',
 'state.validation.strategic_milestone_depends_on_an_unknown_milestone': 'strategic milestone '
                                                                         'depends on an unknown '
                                                                         'milestone',
 'state.validation.execution_dag_does_not_preserve_a_strategic_milestone_dependency': 'execution '
                                                                                      'DAG does '
                                                                                      'not '
                                                                                      'preserve a '
                                                                                      'strategic '
                                                                                      'milestone '
                                                                                      'dependency',
 'state.validation.research_search_kind_is_not_declared_by_the_negotiated_host_capabilities': 'research '
                                                                                              'search '
                                                                                              'kind '
                                                                                              'is '
                                                                                              'not '
                                                                                              'declared '
                                                                                              'by '
                                                                                              'the '
                                                                                              'negotiated '
                                                                                              'host '
                                                                                              'capabilities',
 'state.validation.research_searches_must_cite_a_successful_matching_host_search_call': 'research_searches '
                                                                                        'must cite '
                                                                                        'a '
                                                                                        'successful '
                                                                                        'matching '
                                                                                        'host '
                                                                                        'search '
                                                                                        'call',
 'state.validation.research_search_query_must_match_the_exact_host_request': 'research search '
                                                                             'query must match the '
                                                                             'exact host request',
 'state.validation.host_search_results_must_be_a_structured_list': 'host search results must be a '
                                                                   'structured list',
 'state.validation.consulted_source_url_must_originate_in_a_recorded_search_result': 'consulted '
                                                                                     'source URL '
                                                                                     'must '
                                                                                     'originate in '
                                                                                     'a recorded '
                                                                                     'search '
                                                                                     'result',
 'state.validation.every_consulted_source_must_cite_a_successful_web_fetch_call': 'every consulted '
                                                                                  'source must '
                                                                                  'cite a '
                                                                                  'successful '
                                                                                  'web_fetch call',
 'state.validation.preflight_source_url_does_not_match_the_fetched_host_source': 'preflight source '
                                                                                 'URL does not '
                                                                                 'match the '
                                                                                 'fetched host '
                                                                                 'source',
 'state.validation.inherited_execution_approval_is_not_present_in_the_immutable_parent_preflight': 'inherited '
                                                                                                   'execution '
                                                                                                   'approval '
                                                                                                   'is '
                                                                                                   'not '
                                                                                                   'present '
                                                                                                   'in '
                                                                                                   'the '
                                                                                                   'immutable '
                                                                                                   'parent '
                                                                                                   'preflight',
 'state.validation.worker_execution_approval_amounts_differ_from_the_root_user_s_approved_budget': 'worker '
                                                                                                   'execution '
                                                                                                   'approval '
                                                                                                   'amounts '
                                                                                                   'differ '
                                                                                                   'from '
                                                                                                   'the '
                                                                                                   'root '
                                                                                                   "user's "
                                                                                                   'approved '
                                                                                                   'budget',
 'state.validation.worker_estimate_exceeds_the_inherited_root_execution_approval_budget': 'worker '
                                                                                          'estimate '
                                                                                          'exceeds '
                                                                                          'the '
                                                                                          'inherited '
                                                                                          'root '
                                                                                          'execution '
                                                                                          'approval '
                                                                                          'budget',
 'state.validation.native_execution_approval_must_return_approved_hours_and_approved_elapsed_hours': 'native '
                                                                                                     'execution '
                                                                                                     'approval '
                                                                                                     'must '
                                                                                                     'return '
                                                                                                     'approved_hours '
                                                                                                     'and '
                                                                                                     'approved_elapsed_hours',
 'state.validation.worker_preflight_milestones_must_exactly_match_its_assigned_milestone_scope': 'worker '
                                                                                                 'preflight '
                                                                                                 'milestones '
                                                                                                 'must '
                                                                                                 'exactly '
                                                                                                 'match '
                                                                                                 'its '
                                                                                                 'assigned '
                                                                                                 'milestone '
                                                                                                 'scope',
 'state.validation.exit_ready_is_blocked_until_every_required_deliverable_has_a_verified_durable_read_back_receipt': 'exit_ready '
                                                                                                                     'is '
                                                                                                                     'blocked '
                                                                                                                     'until '
                                                                                                                     'every '
                                                                                                                     'required '
                                                                                                                     'deliverable '
                                                                                                                     'has '
                                                                                                                     'a '
                                                                                                                     'verified '
                                                                                                                     'durable '
                                                                                                                     'read-back '
                                                                                                                     'receipt',
 'state.validation.standard_deep_design_requires_architecture_and_compared_alternatives': 'standard/deep '
                                                                                          'design '
                                                                                          'requires '
                                                                                          'architecture '
                                                                                          'and '
                                                                                          'compared '
                                                                                          'alternatives',
 'state.validation.schema_v3_design_requires_a_strategic_milestone_roadmap': 'schema v3 design '
                                                                             'requires a strategic '
                                                                             'milestone roadmap',
 'state.validation.deep_schema_v3_design_requires_at_least_two_strategic_milestones': 'deep schema '
                                                                                      'v3 design '
                                                                                      'requires at '
                                                                                      'least two '
                                                                                      'strategic '
                                                                                      'milestones',
 'state.validation.schema_v3_requires_both_person_hour_and_elapsed_time_estimate_ranges': 'schema '
                                                                                          'v3 '
                                                                                          'requires '
                                                                                          'both '
                                                                                          'person-hour '
                                                                                          'and '
                                                                                          'elapsed-time '
                                                                                          'estimate '
                                                                                          'ranges',
 'state.validation.schema_v3_estimates_of_one_working_day_or_more_require_native_user_approval_before_ready': 'schema '
                                                                                                              'v3 '
                                                                                                              'estimates '
                                                                                                              'of '
                                                                                                              'one '
                                                                                                              'working '
                                                                                                              'day '
                                                                                                              'or '
                                                                                                              'more '
                                                                                                              'require '
                                                                                                              'native '
                                                                                                              'user_approval '
                                                                                                              'before '
                                                                                                              'ready',
 'state.validation.artifact_mixed_output_requires_at_least_one_required_planned_deliverable': 'artifact/mixed '
                                                                                              'output '
                                                                                              'requires '
                                                                                              'at '
                                                                                              'least '
                                                                                              'one '
                                                                                              'required, '
                                                                                              'planned '
                                                                                              'deliverable',
 'state.validation.schema_v3_requires_an_explicit_output_mode_decision': 'schema v3 requires an '
                                                                         'explicit output_mode '
                                                                         'decision (answer, '
                                                                         'artifact or mixed)',
 'state.validation.deliverable_ids_must_be_unique': 'deliverable IDs must be unique',
 'state.validation.deliverable_paths_must_be_unique': 'deliverable paths must be unique',
 'state.validation.verification_command_must_be_nonblank_when_provided': 'verification_command must '
                                                                         'contain a nonblank command '
                                                                         'when provided',
 'state.validation.required_deliverable_verification_command_missing': 'every required deliverable must declare its exact verification_command before preflight is ready',
 'state.validation.required_deliverable_verification_receipt_missing': 'verified required deliverable has no successful host receipt for its exact declared verification_command',
 'state.validation.parent_contract_digest_must_be_lowercase_sha256': 'parent contract digest must '
                                                                     'be lowercase SHA-256',
 'state.validation.ready_deliverables_cannot_be_removed': 'ready deliverables cannot be removed',
 'state.validation.changing_a_ready_design_requires_reopening_to_design_with_a_reason': 'changing '
                                                                                        'a ready '
                                                                                        'design '
                                                                                        'requires '
                                                                                        'reopening '
                                                                                        'to design '
                                                                                        'with a '
                                                                                        'reason',
 'state.validation.preflight_source_metadata_does_not_match_the_host_fetch_result': 'preflight '
                                                                                    'source '
                                                                                    'metadata does '
                                                                                    'not match the '
                                                                                    'host fetch '
                                                                                    'result',
 'state.validation.native_execution_approval_must_cover_the_likely_person_hour_and_elapsed_time_estimates': 'native '
                                                                                                            'execution '
                                                                                                            'approval '
                                                                                                            'must '
                                                                                                            'cover '
                                                                                                            'the '
                                                                                                            'likely '
                                                                                                            'person-hour '
                                                                                                            'and '
                                                                                                            'elapsed-time '
                                                                                                            'estimates',
 'state.validation.schema_v3_completed_research_requires_distinct_executed_searches': 'schema v3 '
                                                                                      'completed '
                                                                                      'research '
                                                                                      'requires '
                                                                                      'distinct '
                                                                                      'executed '
                                                                                      'searches',
 'state.validation.ready_preflight_evidence_is_append_only_existing_records_cannot_be_changed_or_removed': 'ready '
                                                                                                           'preflight '
                                                                                                           'evidence '
                                                                                                           'is '
                                                                                                           'append-only, '
                                                                                                           'existing '
                                                                                                           'records '
                                                                                                           'cannot '
                                                                                                           'be '
                                                                                                           'changed '
                                                                                                           'or '
                                                                                                           'removed',
 'state.validation.ready_deliverable_identity_and_destination_are_immutable': 'ready deliverable '
                                                                              'identity and '
                                                                              'destination are '
                                                                              'immutable',
 'state.validation.a_verified_deliverable_receipt_is_immutable': 'a verified deliverable receipt '
                                                                 'is immutable',
 'state.validation.deliverables_may_advance_only_from_planned_to_verified': 'deliverables may '
                                                                            'advance only from '
                                                                            'planned to verified',
 'prompts.catalog_ownership': 'prompt catalog {export_name} must be defined exactly once under '
                              'catalogs.{expected_group} (found {actual})',
 'prompts.invalid_root_schema': 'built-in JINX prompt catalog has an invalid root schema',
 'prompts.unsupported_schema': 'built-in JINX prompt catalog has an unsupported format or schema',
 'prompts.description_required': 'built-in JINX prompt catalog needs a description',
 'prompts.template_format_spec_depth': 'prompt template {path} exceeds nested format-spec depth',
 'prompts.template_nul': 'prompt template {path} contains a NUL character',
 'prompts.template_invalid_conversion': 'prompt template {path} uses an invalid format conversion',
 'prompts.template_invalid_format': 'prompt template {path} has invalid format syntax: {error}',
 'prompts.template_invalid_mapping_key': 'prompt template {path} has an invalid mapping key',
 'prompts.template_text_or_mapping': 'prompt template {path} must contain text or a text mapping',
 'prompts.section_nonempty_mapping': 'built-in JINX prompt catalog section {section} must be a '
                                     'non-empty mapping',
 'prompts.group_name_invalid': 'invalid prompt group name in {section}',
 'prompts.group_nonempty_mapping': 'built-in JINX prompt catalog {section} group {group_name} must '
                                   'be a non-empty mapping',
 'prompts.export_name_invalid': 'invalid prompt export name in {section}.{group_name}',
 'prompts.duplicate_export': 'duplicate prompt export {name}',
 'prompts.catalog_nonempty_string_mapping': 'prompt catalog {name} must be a non-empty string '
                                            'mapping',
 'prompts.catalog_mapping_invalid': 'prompt catalog {name} must map NUL-free string keys to '
                                    'NUL-free string values'}



# Domain-specific aliases share their canonical wording instead of duplicating it.
ERROR_MESSAGES["task_profiles.invalid_profile"] = "INVALID OR MISSING PROFILE: {error}\nRepair this file before relying on its contents."
ERROR_MESSAGES["recovery.project_missing"] = "Project directory does not exist: {root}"
ERROR_MESSAGES["recovery.empty"] = "No JINX recovery checkpoints found."
ERROR_MESSAGES["recovery.restored"] = "Restored {artifact_id} -> {target_path}"
ERROR_MESSAGES["recovery.failed"] = "Recovery failed: {error}"



DOCTOR_TEXT = {'runtime.label': 'JINX runtime in .agent/',
 'runtime.missing': 'run `jinx install` in this folder',
 'runtime.version': 'runtime version {version}',
 'runtime.update': 'this `jinx` is {latest}: `jinx install` updates it',
 'runtime.payload.label': 'installed runtime payload',
 'runtime.payload.missing': 'required runtime files are missing or unsafe: {files}, rerun `jinx '
                            'install` to restore the release payload',
 'runtime.payload.drift': 'runtime files differ from the verified release: {files}. The installed '
                          'runtime is not safe to use; run `jinx install` to replace it from the '
                          'current source package and remove unlisted modules',
 'runtime.payload.unavailable': 'the release runtime kit is unavailable. Repair or reinstall the '
                                'global JINX package before trusting this project runtime',
 'license.label': 'the text of the JINX license is next to the runtime',
 'license.missing': '`jinx install` puts {license} into {agent}/',
 'gitignore.label': '.gitignore keeps JINX run state out of git',
 'gitignore.missing': '`jinx install` adds the lines',
 'gitignore.outdated': 'the JINX block differs from this release. Run `jinx install` to refresh '
                       'the managed block from `{path}`; text outside the block is preserved',
 'gitignore.runtime.label': 'JINX-owned editor runtime assets are excluded from git',
 'gitignore.runtime.source': 'this is JINX’s own source repository. Its source files remain '
                             'trackable',
 'gitignore.runtime.missing': 'the dedicated runtime-ignore block is missing. Add the current '
                              'block from `{path}` to `.gitignore`',
 'gitignore.runtime.outdated': 'the runtime-ignore block no longer matches the files JINX owns. '
                               'Review `{path}` and run `jinx install`. If you edited the managed '
                               'block itself, merge your changes manually or use `jinx install '
                               '--force` to replace it',
 'gitignore.runtime.tracked': 'these JINX runtime paths are already tracked by Git: {paths}. '
                              '`.gitignore` cannot untrack them. Run `git rm --cached -r '
                              '--ignore-unmatch -- {command}`, then commit the removals (the local '
                              'files stay on disk)',
 'python.minimum': 'CPython {major}.{minor}+ is required',
 'python.install': 'Install or update uv 0.13.15+, uv automatically downloads CPython 3.15 when '
                   'needed. Upgrade an existing JINX tool with `uv tool upgrade jinx --python '
                   '3.15` or install it with `uv tool install --managed-python --python 3.15 '
                   'git+https://github.com/machinegpt/agent`. Run `uv tool update-shell`, then run '
                   '`uv tool run --python 3.15 jinx install` from the project folder',
 'python.available': '`{python}` runs CPython {version}',
 'python.probe_failed': 'the configured interpreter could not be started or did not return a valid '
                        'CPython version',
 'dependencies.label': 'runtime dependencies import in {python}',
 'dependencies.repair': 'Repair the managed environment with `uv tool upgrade jinx --python 3.15`, '
                        'if the tool is missing, use `uv tool install --managed-python --python '
                        '3.15 git+https://github.com/machinegpt/agent`, then run `uv tool '
                        'update-shell` and `uv tool run --python 3.15 jinx install` from the '
                        'project folder.',
 'uv.minimum': 'uv {major}.{minor}.{patch}+ is required for managed CPython 3.15 installations',
 'uv.install': (
     'Use the editor CLI to install uv' + _COMMON_UV_INSTALL_COMMANDS
 ),
 'path.label': 'JINX CLI is available on PATH',
 'path.missing': '`{path}` is not on PATH. JINX is adding it for child processes and will update '
                 'the shell configuration with `uv tool update-shell`',
 'path.uv_missing': 'added `{path}` to child-process PATH, but `uv` is not available to update the '
                    'persistent shell configuration, install uv, run `uv tool update-shell`, then '
                    'restart the editor',
 'path.repaired': '`{path}` is available to child processes and the persistent shell configuration '
                  'is up to date, restart the editor/terminal once so its parent process inherits '
                  'the change',
 'path.repair_failed': 'added `{path}` to child-process PATH, but `uv tool update-shell` could not '
                       'update the shell configuration: {error}. Repair the persistent PATH and '
                       'restart the editor',
 'uv.available': '`uv` version {version}',
 'uv.update': (
     'Update uv to {major}.{minor}.{patch} or newer with the official installer'
     + _COMMON_UV_INSTALL_COMMANDS
 ),
 'runtime.loads': 'the runtime loads',
 'runtime.reaches': '/jinx reaches the runtime',
 'runtime.no_output': 'it printed nothing',
 'git.label': 'Git repository',
 'git.unavailable': 'not in a Git repository (or Git is unavailable): JINX still runs, but cannot '
                    'write round files (.mbox/.yaml) or export changes',
 'git.nested': 'this folder is inside the repository at {top}: round files need the top of the '
               'repository as the project root',
 'editor.label': 'an editor is on PATH',
 'editor.required': 'JINX needs an editor to drive it: Claude Code (`claude`), Codex CLI '
                    '(`codex`), OpenCode (`opencode`), Gemini CLI (`gemini`), Grok Build (`grok`) '
                    'or Kimi Code CLI (`kimi`)',
 'rules.outdated.label': 'JINX rules in {name} are not from this release',
 'rules.outdated.shared': '{name} is {note}, which `jinx install` leaves alone: copy this '
                          "release's block from {path} into that file",
 'rules.outdated.local': '`jinx install` refreshes the managed block from this release; text '
                         'outside the markers is preserved ({path})',
 'rules.current': '{name} has the JINX rules',
 'rules.legacy.label': '{name} has the JINX rules, without the markers',
 'rules.legacy.hint': 'they work, but `jinx install` cannot keep them up to date: replace them '
                      'with the block in {path} (written by `jinx install`)',
 'rules.missing.label': '{name} JINX rule block',
 'rules.missing.shared': '{name} is {note}, which `jinx install` leaves alone: copy the JINX rules '
                         'into that file by hand (`jinx install` leaves them in {path}), or '
                         'replace the link with a regular file',
 'rules.missing.local': '`jinx install` adds them',
 'rules.missing.hint': 'without them tasks are not routed through JINX in {editor}: {fix}',
 'skill.missing.label': '/jinx skill in {name}',
 'skill.missing.needed': '{editors} have no such command without it, and their rules send them to '
                         'it: {fix}',
 'skill.missing.optional': '{editors} have no /jinx without it: {fix}',
 'skill.missing.shared': '{name} is {note}, which `jinx install` leaves alone',
 'skill.missing.local': '`jinx install` writes it',
 'skill.no_command.label': '/jinx in {name} runs no JINX command',
 'skill.no_command.hint': 'it is not a valid generated entrypoint: run `jinx install` to replace '
                          'it with this release ({path})',
 'skill.outdated.label': 'the /jinx skill in {name} is not from this release',
 'skill.outdated.hint': '{editors}: `jinx install` replaces the generated skill with this '
                        'release ({path})',
 'skill.python_missing.label': '/jinx in {name} runs `{python}`, which this machine does not have',
 'skill.python_missing.hint': 'Install/update uv 0.13.15+ and CPython 3.15. Upgrade the managed '
                              'JINX tool with `uv tool upgrade jinx --python 3.15` or install it '
                              'if missing, then run `uv tool run --python 3.15 jinx install` from '
                              'the project folder` (available CPython: {usable})',
 'skill.python_old.label': '/jinx in {name} is bound to unsupported CPython {version}',
 'skill.python_old.hint': 'Upgrade the existing managed CLI with `uv tool upgrade jinx --python '
                          '3.15` or install it with `uv tool install --managed-python --python '
                          '3.15 git+https://github.com/machinegpt/agent`. Run `uv tool '
                          'update-shell`, then `uv tool run --python 3.15 jinx install` from the '
                          'project folder. If managed Python itself is stale, run `uv python '
                          'upgrade 3.15` first.',
 'skill.ready.label': '/jinx is in {name}',
 'report.ready': 'JINX is ready. Open this folder in your editor (Claude Code, Codex CLI, '
                 'OpenCode, Gemini CLI, Grok Build or Kimi Code CLI). All project/codebase '
                 'requests use FULL. DIRECT is allowed only when the user explicitly asks to '
                 'bypass JINX.'}

LOG_MESSAGES = {
    'cli.jinx_session_execution_interrupted': '\n[JINX] Session execution interrupted by user.',
    'cli.unexpected_runtime_exception_encountered': 'Unexpected runtime exception encountered: %s',
    'cli.s': '%s',
    'context.context_budget_soft_limit': 'Context budget is a soft limit: protected round/state and active exchange need %d chars (budget %d)',
    'learning.lesson_cap_d_dropped': 'lesson cap %d dropped %d lowest-scored entries',
    'learning.lesson_ledger_locked_another': 'The lesson ledger is locked by another session. This update is skipped',
    'learning.read_lessons_yaml_at': 'Failed to read lessons YAML at %s: %s',
    'learning.persist_lessons_ledger_s': 'Failed to persist lessons ledger: %s',
    'memory.ledger_rebuild_read_failed': 'Skipping lesson ledger rebuild because a source file could not be read safely: %s',
    'mail.not_update_awaiting_mail': 'Could not update awaiting mail state: %s',
    'mail.receipt_recovery_failed': 'Could not recover receipt for %s/%s: %s',
    'mail.inbox_consume_lock_failed': 'Could not acquire inbox-consume lock for session %s',
    'runner.no_valid_state_block': 'No valid state block found in response.',
    'runner.jinx_entering_recovery_stage': 'JINX entering recovery stage %d at round %d',
    'runner.malformed_tool_use_block': 'Malformed tool_use block: id=%r name=%r',
    'runner.malformed_tool_use_block_2': 'Malformed tool_use block input: %r',
    'runner.signal_s_received_cleaning': 'Signal %s received: cleaning up IPC files.',
    'runner.jinx_context_compacted_d': 'JINX context compacted %d -> %d chars (budget %d, dropped %d messages, shortened %d blocks)',
    'runner.run_state_incomplete_missing': 'Run state is incomplete. Missing keys: %s',
    'runner.jinx_host_drive_required': 'JINX_HOST_DRIVE_REQUIRED: request type=%s has no response at %s, the editor host must answer it, then resume with: %s',
    'runner.final_run_limit_d': 'The inactivity safety window expired without verified material progress. The run remains incomplete.',
    'runner.jinx_round_checkpoint_now': 'The inactivity safety window was extended because verified material progress continues.',
    'runner.tool_depth_limit_reached': 'Tool depth limit reached. Forcing state recovery.',
    'runner.not_write_jinx_gate': 'Could not write JINX gate state: %s',
    'runner.jinx_keep_ipc_signal': 'JINX_KEEP_IPC_ON_SIGNAL set: preserving IPC files (request/run-state) for inspection.',
    'runner.knowledge_injection_s': 'Knowledge injection failed: %s',
    'runner.lesson_injection_s': 'Lesson injection failed: %s',
    'runner.lesson_bookkeeping_s': 'Lesson bookkeeping failed: %s',
    'runner.load_run_state_s': 'Failed to load run state: %s',
    'runner.jinx_host_drive_required_2': 'JINX_HOST_DRIVE_REQUIRED: request type=%s timed out after %ss, reissuing in background-safe retry mode. The editor must drive the request, resume with: %s',
    'runner.read_response_yaml_s': 'Failed to read response YAML: %s',
    'runner.file_ipc_persistence_error': 'File-IPC persistence error while handling response: %s',
    'runner.state_block_rejected_ignoring': 'State block rejected, ignoring exit_ready/deadlock flags from the rejected response and continuing to the next round.',
    'runner.ipc_writing_next_llm': 'IPC failure while writing next LLM request: %s',
    'runner.unable_update_tool_result': 'Unable to update tool result cache in run_state.',
    'runner.ipc_writing_llm_request': 'IPC failure while writing LLM request after tool response: %s',
    'runner.atomic_write_s_s': 'Atomic write failed on %s: %s',
    'runner.skipping_shared_jinx_gate': 'Skipping shared JINX gate update because its process lock is unavailable',
    'runner.signal_s_received_process': 'Signal %s received in a process that does not own the JINX IPC files, leaving %s intact.',
    'runner.write_initial_llm_request': 'Failed to write initial LLM request: %s',
    'runner.ipc_writing_tool_calls': 'IPC failure while writing tool_calls request: %s',
    'runner.ipc_writing_final_summary': 'IPC failure while writing final summary request: %s',
    'runner.skipping_shared_jinx_gate_2': 'Skipping shared JINX gate cleanup because its process lock is unavailable',
    'runner.ipc_handling_llm_response': 'IPC failure while handling LLM response: %s',
    'runner.unexpected_waiting_state_s': "Unexpected waiting_for state: '%s'",
    'runner.ipc_handling_tool_response': 'IPC failure while handling tool response: %s',
    'runner.not_persist_lessons_s': 'Could not persist lessons: %s',
    'runner.ipc_handling_team_response': 'IPC failure while handling team response: %s',
    'scope.s_session_step_lock': '%s: session step lock is busy or unavailable, refusing concurrent transition',
    'scope.not_remove_s_s': 'Could not remove %s: %s',
    'scope.not_close_session_s': 'Could not close session %s: %s',
    'scoped_learning.scoped_learning_update_skipped': 'Scoped-learning update skipped to preserve existing data: %s',
    'scoped_learning.scoped_learning_outcome_update': 'Scoped-learning outcome update skipped to preserve existing data: %s',
    'scoped_learning.omitting_unavailable_scoped_learning': 'Omitting unavailable scoped-learning source: %s',
    'scoped_learning.omitting_unavailable_session_lessons': 'Omitting unavailable session lessons: %s',
    'sessions.session_s_closed_as': 'Session %s was closed as lost: nobody has driven it for a long time',
    'sessions.not_look_abandoned_runs': 'Could not look for abandoned runs: %s',
    'sessions.not_prepare_briefing_about': 'Could not prepare the briefing about %s: %s',
    'sessions.not_tell_s_s': 'Could not tell %s that %s joined: %s',
    'sessions.not_note_which_editor': 'Could not note which editor session %s belongs to: %s',
    'sessions.not_restore_split_assignment': 'Could not restore the split assignment for session %s: %s',
    'sessions.not_refresh_session_heartbeat': 'Could not refresh the session heartbeat: %s',
    'sessions.not_record_what_session': 'Could not record what session %s waits for: %s',
    'sessions.not_record_room_session': 'Could not record the room session %s asked for: %s',
    'sessions.not_reconcile_awaited_peer': 'Could not reconcile awaited peer replies for %s: %s',
    'sessions.not_check_exit_hold': 'Could not check the exit hold for session %s: %s',
    'sessions.not_build_mail_digest': 'Could not build the mail digest: %s',
    'sessions.not_mark_mail_as': 'Could not mark the mail as shown: %s',
    'sessions.auto_nudge_s': 'Auto-nudge failed: %s',
    'sessions.not_deliver_outbox_s': 'Could not deliver the outbox: %s',
    'sessions.inspecting_working_tree_took': 'Inspecting the working tree took %.1fs: shell changes are no longer attributed.',
    'sessions.not_record_pre_shell': 'Could not record the pre-shell working tree snapshot: %s',
    'sessions.not_attribute_shell_changes': 'Could not attribute the shell changes (continuing): %s',
    'sessions.not_prepare_split_handoff': 'Could not prepare split handoff for %s: %s',
    'sessions.not_read_split_status': 'Could not read split status for %s: %s',
    'sessions.not_record_round_s': 'Could not record round %s: %s',
    'sessions.not_update_session_card': 'Could not update the session card after round %s: %s',
    'sessions.not_deliver_last_drafts': 'Could not deliver the last drafts: %s',
    'sessions.not_announce_end_session': 'Could not announce the end of the session: %s',
    'sessions.closed_s_s': 'Closed with %s: %s',
    'sessions.still_being_advanced_so': 'Still being advanced, so not closed with %s: %s',
    'sessions.not_close_runs_inside': 'Could not close the runs inside %s: %s',
    'sessions.not_close_session_cleanly': 'Could not close the session cleanly: %s',
    'sessions.not_seed_s_s': 'Could not seed %s from %s: %s',
    'sessions.not_build_shared_swarm': 'Could not build the shared swarm context: %s',
    'sessions.team_handoff_s_s': 'Team handoff failed for %s: %s',
    'sessions.not_record_split_task': 'Could not record split task %s completion: %s',
    'sessions.not_discard_batch_files': 'Could not discard batch files for %s after close: %s',
    'sessions.jinx_session_s_names': 'JINX_SESSION=%s names a session that exists. The task starts a new one',
    'state.text_list_cap_d': 'text list cap %d dropped %d oldest entries',
    'state.state_validation_s_rejecting': 'State validation failed: %s. Rejecting update.',
    'state.read_jinx_yaml_at': 'Failed to read JINX.yaml at %s: %s',
    'knowledge.unsupported_record_fields': 'knowledge record at %s contains unsupported fields: %s',
    'learning.ledger_metadata_read_failed': 'could not read lesson ledger metadata from %s',
    'learning.remove_obsolete_archive_failed': 'could not remove obsolete lesson archive %s',
    'mail.close_claims_release_failed': 'could not release all claims while closing session %s: %s',
    'mail.state_lock_acquire_failed': 'could not acquire mail-state lock for session %s',
    'mail.unsafe_outbox_flush_refused': 'refusing to flush an unsafe session outbox: %s',
    'mail.outbox_lock_acquire_failed': 'could not acquire outbox lock for session %s',
    'mail.digest_state_commit_failed': 'could not commit digest state for session %s',
    'mail.digest_state_commit_exception': 'could not commit digest state for session %s: %s',
    'memory.lesson_rebuild_not_persisted': 'lesson ledger rebuild was not persisted, leaving rebuild cache unchanged',
    'runner.round_patch_tracking_inspect_failed': 'Could not inspect round patch tracking: %s',
    'sessions.vedic_focus_publish_failed': 'could not publish Vedic session focus for %s: %s',
    'sessions.file_read_record_failed': 'Could not record file read %s: %s',
    'split.queue_snapshot_write_failed': 'Could not persist last-good split queue snapshot for %s: %s',
    'runner.supervisor_tick_failed': 'Supervisor watchdog inspection failed, normal session progress remains available.',
    'runner.supervisor_daemon_start_failed': 'The independent swarm supervisor could not be started: %s',
    'supervision.daemon_unexpected_exit': 'The independent swarm supervisor loop stopped unexpectedly: %s',
    'runner.supervisor_notice_failed': 'Supervisor notice could not be injected into the worker context.',
    'runner.recovery_notice_persist_failed': 'could not persist recovery notice: %s',
    'runner.host_capability_handshake_persist_failed': 'could not persist host capability handshake: %s',
    'runner.recovery_journal_update_failed': 'JINX recovery journal could not be updated: %s',
    'recovery.directory_fsync_unavailable': 'directory fsync unavailable for %s',
    'recovery.staging_cleanup_failed': 'could not remove recovery staging file %s',
    'recovery.prepared_artifact_reconcile_failed': 'could not reconcile prepared artifact %s: %s',
    'recovery.confirmed_artifact_recovery_failed': 'could not recover confirmed artifact %s: %s',
}

RUNTIME_NOTICES = {
    'export.legacy_patch': 'a round file of an older JINX (.patch): it is not part of the export',
    'export.unrecorded': 'it changed files but could not be recorded: {error}',
    'export.missing_mbox': 'its .mbox is missing',
    'export.read_failed': 'cannot be read: {error}',
    'export.checksum_mismatch': 'the .mbox no longer matches the checksum in its .yaml: it was changed after the round wrote it',
    'mail.duplicate_annotation': 'duplicate draft: content already sent',
    'mail.rejected_annotation': 'rejected: {error}',
    'mail.duplicate_delivery': 'duplicate of an earlier message, not sent (sig {signature})',
    'mail.delivery_failed': 'could not deliver now ({error}), draft kept',
    'mail.inbox_full': 'inbox full for {targets}, draft kept, retry later',
    'mail.delivery_success': '{message_id} -> {recipients}',
    'knowledge.operation_rejected': 'knowledge op {index} ({operation}) rejected: {error}',
    'knowledge.persist_failed': 'persist failed after {count} op(s): {type}: {error}',
    'memory.expired': 'expired {label}',
    'memory.promoted': 'promoted {label}',
    'memory.seeded': 'seeded {label}',
    'memory.demoted': 'demoted {label}',
    'memory.superseded': 'superseded {label}',
    'memory.archived': 'archived {count} low-ranked',
    'team.more_lines': '... {count} more lines',
    'split.plan_held': '[split plan held] schema v3 parent preflight must be ready before workers can be assigned.',
    'preflight.exit_held': 'PREFLIGHT_GATE=implementation/exit held until a valid task preflight reaches stage=ready.',
    'quality_review.required': 'QUALITY_SWEEP_REQUIRED=acceptance currently passes, but this fresh task still needs an evidence-backed quality review for the current passing score. Inspect the actual deliverable and relevant quality dimensions, implement and verify a material in-scope improvement before recording `improved`, otherwise record `no_material_gap` only when none remains. Keep the final artifact review write-free and inspect the exact final artifact. For every required deliverable, regardless of kind or path, execute its exact declared shell verification in the final review cycle. File_read alone is insufficient. For non-required deliverables, use a fresh read or executable check when relevant. Do not discuss or optimize for round counters.',
    'tool.host_capability_unavailable': 'HOST_CAPABILITY_GATE=the requested optional tool is not declared by this editor integration.',
    'tool.resource_install_waits_for_ready_preflight': 'RESOURCE_GATE=asset downloads and integration installs are withheld until a schema v3 preflight is ready.',
    'tool.resource_request_not_approved': 'RESOURCE_GATE=download/install must exactly match an approved resource in schema v3 state.preflight.',
    'recovery.automatically_restored_count': 'JINX_RECOVERY_RESTORED: automatically restored {count} confirmed artifact(s). Read back their exact paths before claiming delivery.',
    'recovery.integrity_blocked_notice': 'JINX_RECOVERY_BLOCKED: the recovery journal failed integrity validation. Do not write or claim completion. {error}',
    'recovery.startup_head': 'JINX_RECOVERY_NOTICE: the recovery vault contains artifacts from interrupted or unverified work.',
    'recovery.startup_verify': 'Do not claim these outputs were delivered until their exact paths are read and verified.',
    'recovery.startup_actions': 'Use `jinx recover --list` to inspect preserved work and `jinx recover --restore ID` to restore a safe in-project snapshot.',
    'recovery.restored_tool_result': 'JINX_RECOVERY: restored {count} host-confirmed artifact(s) from the durable vault. Read and verify each target before claiming completion.',
    'recovery.integrity_blocked_tool_result': 'JINX_RECOVERY_BLOCKED: the durable recovery journal could not be verified. Do not issue further file_write calls or claim completion. {error}',
    'worker.parent_contract': "PARENT_PREFLIGHT_CONTRACT is immutable read-only context (digest={digest}). Use its approved architecture, research, constraints and acceptance evidence. Do not repeat completed parent research or change the parent design. The worker's own state.preflight.parent_contract_digest must equal this digest. Parent objective: {objective}",
    'worker.parent_execution_budget': "PARENT_EXECUTION_BUDGET=human-approved, person_hours={approved_hours}, elapsed_hours={approved_elapsed_hours}, parent_likely={likely_hours} person-hours / {likely_elapsed_hours} elapsed hours. If this worker's likely estimate reaches the approval threshold, copy the exact parent `execution_approval` request ID and approved amounts into its own report. Do not ask for duplicate approval. The worker estimate must fit within this approved envelope. Do not exceed it without a new native approval from the root user.",
    'team.assignment_path_sample_note': 'Only a sample is shown. Read the referenced shared split plan for the complete list when it helps understand the task. Native editor permissions govern access.',
    'split.plan_critic_prefix': '[split plan critic] ',
}

def _validate_template(template: str, message_key: str, depth: int = 0) -> None:
    if depth > 8:
        raise ValueError(f"message {message_key!r} exceeds nested format-spec depth")
    if "\x00" in template:
        raise ValueError(f"message {message_key!r} contains a NUL character")
    try:
        for _literal, _field, format_spec, conversion in Formatter().parse(template):
            if conversion not in (None, "s", "r", "a"):
                raise ValueError(f"message {message_key!r} uses an invalid format conversion")
            if format_spec:
                _validate_template(format_spec, message_key, depth + 1)
    except ValueError as exc:
        if str(exc).startswith("message "):
            raise
        raise ValueError(f"message {message_key!r} has invalid format syntax: {exc}") from exc


def _validate_message_mapping(catalogue_name: str, catalogue: Any, prefix: str = "") -> None:
    if not isinstance(catalogue, dict) or not catalogue:
        raise ValueError(f"JINX {catalogue_name} catalogue must be a non-empty mapping")
    for message_key, template in catalogue.items():
        if not isinstance(message_key, str) or "\x00" in message_key:
            raise ValueError(f"JINX {catalogue_name} catalogue keys must be NUL-free strings")
        full_key = f"{prefix}.{message_key}" if prefix else message_key
        if isinstance(template, dict):
            _validate_message_mapping(catalogue_name, template, full_key)
            continue
        if not isinstance(template, str) or "\x00" in template:
            raise ValueError(f"JINX {catalogue_name} catalogue values must be NUL-free strings")
        _validate_template(template, f"{catalogue_name}.{full_key}")


def validate_error_catalog() -> None:
    """Validate all runtime message catalogues and their formatting syntax."""
    catalogues = (
        ("ERROR_MESSAGES", ERROR_MESSAGES),
        ("LOG_MESSAGES", LOG_MESSAGES),
        ("RUNTIME_NOTICES", RUNTIME_NOTICES),
        ("DOCTOR_TEXT", DOCTOR_TEXT),
    )
    for catalogue_name, catalogue in catalogues:
        _validate_message_mapping(catalogue_name, catalogue)


def message(message_key: str, **values: Any) -> str:
    """Format one canonical error message by key."""
    return ERROR_MESSAGES[message_key].format(**values)


validate_error_catalog()

# Stable convenience exports retained for callers that used the old aliases.
YAML_BLOCK_STYLE_REQUIRED = ERROR_MESSAGES["yaml.block_style_required"]
YAML_INPUT_TYPE_REQUIRED = ERROR_MESSAGES["yaml.input_type_required"]
