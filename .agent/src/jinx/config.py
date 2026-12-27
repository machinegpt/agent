# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Typed JINX engine defaults and compatibility exports.

Engine defaults and host-level invariants are code-owned. The editable
``config.yaml`` is a task-local workspace copied into each JINX session. It
does not mutate the engine configuration or another worker session.

Defaults are loaded once per process. Operator environment overrides remain
available, and existing imports such as ``CONTEXT_BUDGET_CHARS`` stay stable.
"""

from __future__ import annotations

import copy
import math
import os
import re
from pathlib import Path
from typing import Any, Mapping, Optional

from .package_data import PackageDataError
from . import errors

# --------------------------------------------------------------------------- config_defaults (inlined)
# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.











from . import prompts


DEFAULT_CONFIG_DOCUMENT = {'schema_version': 1,
 'format': 'jinx-config',
 'description': prompts.CONFIG_TEXT['config.root.description'],
 'paths': {'knowledge_store_path': {'export': 'KNOWLEDGE_STORE_PATH',
                                    'default': 'knowledge/store.yaml',
                                    'type': 'path',
                                    'base': 'agent',
                                    'env': 'JINX_KNOWLEDGE_PATH',
                                    'description': prompts.CONFIG_TEXT['config.root.paths.knowledge_store_path.description']},
           'lessons_path': {'export': 'LESSONS_PATH',
                            'default': 'lessons.yaml',
                            'type': 'path',
                            'base': 'agent',
                            'env': 'JINX_LESSONS_PATH',
                            'description': prompts.CONFIG_TEXT['config.root.paths.lessons_path.description']},
           'lessons_archive_path': {'export': 'LESSONS_ARCHIVE_PATH',
                                    'derive_from': 'LESSONS_PATH',
                                    'derive': 'sibling_archive',
                                    'suffix': '.archive.yaml',
                                    'type': 'path',
                                    'base': 'agent',
                                    'env': 'JINX_LESSONS_ARCHIVE_PATH',
                                    'description': prompts.CONFIG_TEXT['config.root.paths.lessons_archive_path.description']},
           'scoped_lessons_dir': {'export': 'SCOPED_LESSONS_DIR',
                                  'default': 'lessons',
                                  'type': 'path',
                                  'base': 'agent',
                                  'env': 'JINX_SCOPED_LESSONS_DIR',
                                  'description': prompts.CONFIG_TEXT['config.root.paths.scoped_lessons_dir.description']}},
 'knowledge': {'knowledge_project': {'export': 'KNOWLEDGE_PROJECT',
                                     'default': '',
                                     'type': 'string',
                                     'env': 'JINX_KNOWLEDGE_PROJECT',
                                     'strip': True,
                                     'description': prompts.CONFIG_TEXT['config.root.knowledge.knowledge_project.description']},
               'knowledge_enabled': {'export': 'KNOWLEDGE_ENABLED',
                                     'default': True,
                                     'type': 'boolean',
                                     'env': 'JINX_KNOWLEDGE',
                                     'env_cast': 'boolean',
                                     'description': prompts.CONFIG_TEXT['config.root.knowledge.knowledge_enabled.description']},
               'knowledge_max_records': {'export': 'KNOWLEDGE_MAX_RECORDS',
                                         'default': 5000,
                                         'type': 'integer',
                                         'env': 'JINX_KNOWLEDGE_CAP',
                                         'minimum': 50,
                                         'description': prompts.CONFIG_TEXT['config.root.knowledge.knowledge_max_records.description']},
               'knowledge_max_history': {'export': 'KNOWLEDGE_MAX_HISTORY',
                                         'default': 500,
                                         'type': 'integer',
                                         'env': 'JINX_KNOWLEDGE_HISTORY_CAP',
                                         'minimum': 50,
                                         'description': prompts.CONFIG_TEXT['config.root.knowledge.knowledge_max_history.description']},
               'knowledge_max_relations': {'export': 'KNOWLEDGE_MAX_RELATIONS',
                                           'default': 64,
                                           'type': 'integer',
                                           'env': 'JINX_KNOWLEDGE_RELATIONS_CAP',
                                           'minimum': 4,
                                           'description': prompts.CONFIG_TEXT['config.root.knowledge.knowledge_max_relations.description']},
               'knowledge_max_tags': {'export': 'KNOWLEDGE_MAX_TAGS',
                                      'default': 24,
                                      'type': 'integer',
                                      'env': 'JINX_KNOWLEDGE_TAGS_CAP',
                                      'minimum': 4,
                                      'description': prompts.CONFIG_TEXT['config.root.knowledge.knowledge_max_tags.description']},
               'knowledge_inject_limit': {'export': 'KNOWLEDGE_INJECT_LIMIT',
                                          'default': 8,
                                          'type': 'integer',
                                          'env': 'JINX_KNOWLEDGE_INJECT_LIMIT',
                                          'minimum': 1,
                                          'description': prompts.CONFIG_TEXT['config.root.knowledge.knowledge_inject_limit.description']},
               'knowledge_budget_chars': {'export': 'KNOWLEDGE_BUDGET_CHARS',
                                          'default': 1800,
                                          'type': 'integer',
                                          'env': 'JINX_KNOWLEDGE_BUDGET_CHARS',
                                          'minimum': 200,
                                          'description': prompts.CONFIG_TEXT['config.root.knowledge.knowledge_budget_chars.description']},
               'knowledge_search_limit': {'export': 'KNOWLEDGE_SEARCH_LIMIT',
                                          'default': 10,
                                          'type': 'integer',
                                          'env': 'JINX_KNOWLEDGE_SEARCH_LIMIT',
                                          'minimum': 1,
                                          'description': prompts.CONFIG_TEXT['config.root.knowledge.knowledge_search_limit.description']},
               'knowledge_graph_depth': {'export': 'KNOWLEDGE_GRAPH_DEPTH',
                                         'default': 2,
                                         'type': 'integer',
                                         'env': 'JINX_KNOWLEDGE_GRAPH_DEPTH',
                                         'minimum': 0,
                                         'maximum': 2,
                                         'description': prompts.CONFIG_TEXT['config.root.knowledge.knowledge_graph_depth.description']},
               'knowledge_record_line_chars': {'export': 'KNOWLEDGE_RECORD_LINE_CHARS',
                                               'default': 320,
                                               'type': 'integer',
                                               'env': 'JINX_KNOWLEDGE_LINE_CHARS',
                                               'minimum': 80,
                                               'description': prompts.CONFIG_TEXT['config.root.knowledge.knowledge_record_line_chars.description']},
               'knowledge_token_match_limit': {'export': 'KNOWLEDGE_TOKEN_MATCH_LIMIT',
                                               'default': 8,
                                               'type': 'integer',
                                               'env': 'JINX_KNOWLEDGE_TOKEN_MATCH_LIMIT',
                                               'minimum': 1,
                                               'maximum': 64,
                                               'description': prompts.CONFIG_TEXT['config.root.knowledge.knowledge_token_match_limit.description']},
               'knowledge_slug_max_chars': {'export': 'KNOWLEDGE_SLUG_MAX_CHARS',
                                            'default': 40,
                                            'type': 'integer',
                                            'description': prompts.CONFIG_TEXT['config.root.knowledge.knowledge_slug_max_chars.description']},
               'knowledge_char_ngram_size': {'export': 'KNOWLEDGE_CHAR_NGRAM_SIZE',
                                             'default': 3,
                                             'type': 'integer',
                                             'description': prompts.CONFIG_TEXT['config.root.knowledge.knowledge_char_ngram_size.description']},
               'knowledge_bm25_k1': {'export': 'KNOWLEDGE_BM25_K1',
                                     'default': 1.2,
                                     'type': 'number',
                                     'description': prompts.CONFIG_TEXT['config.root.knowledge.knowledge_bm25_k1.description']},
               'knowledge_bm25_b': {'export': 'KNOWLEDGE_BM25_B',
                                    'default': 0.75,
                                    'type': 'number',
                                    'description': prompts.CONFIG_TEXT['config.root.knowledge.knowledge_bm25_b.description']},
               'knowledge_predicate_weights': {'export': 'KNOWLEDGE_PREDICATE_WEIGHTS',
                                               'default': {'confirms': 1.0,
                                                           'contradicts': 1.0,
                                                           'depends_on': 0.9,
                                                           'derived_from': 0.9,
                                                           'refines': 0.8,
                                                           'supersedes': 0.7,
                                                           'used_in': 0.6,
                                                           'related_to': 0.5},
                                               'type': 'mapping',
                                               'description': prompts.CONFIG_TEXT['config.root.knowledge.knowledge_predicate_weights.description']},
               'knowledge_status_boosts': {'export': 'KNOWLEDGE_STATUS_BOOSTS',
                                           'default': {'active': 2.0,
                                                       'disputed': 1.0,
                                                       'archived': -2.0,
                                                       'superseded': -4.0,
                                                       'retracted': -4.0},
                                           'type': 'mapping',
                                           'description': prompts.CONFIG_TEXT['config.root.knowledge.knowledge_status_boosts.description']},
               'knowledge_field_weights': {'export': 'KNOWLEDGE_FIELD_WEIGHTS',
                                           'default': [['id', 2.4],
                                                       ['subject', 3.2],
                                                       ['object', 3.0],
                                                       ['relation', 2.2],
                                                       ['tags', 2.4],
                                                       ['type', 1.2],
                                                       ['body', 1.0],
                                                       ['context', 1.1],
                                                       ['evidence', 0.65],
                                                       ['source', 0.55]],
                                           'type': 'tuple',
                                           'description': prompts.CONFIG_TEXT['config.root.knowledge.knowledge_field_weights.description']},
               'knowledge_max_batch_ops': {'export': 'MAX_BATCH_OPS',
                                           'default': 256,
                                           'type': 'integer',
                                           'env': 'JINX_KNOWLEDGE_MAX_BATCH_OPS',
                                           'minimum': 1,
                                           'maximum': 10000,
                                           'description': prompts.CONFIG_TEXT['config.root.knowledge.knowledge_max_batch_ops.description']},
               'knowledge_max_operations_bytes': {'export': 'MAX_OPERATIONS_BYTES',
                                                  'default': 2097152,
                                                  'type': 'integer',
                                                  'env': 'JINX_KNOWLEDGE_MAX_OPERATIONS_BYTES',
                                                  'minimum': 1024,
                                                  'maximum': 67108864,
                                                  'description': prompts.CONFIG_TEXT['config.root.knowledge.knowledge_max_operations_bytes.description']}},
 'protocol': {'protocol': {'export': 'PROTOCOL',
                           'default': 1,
                           'type': 'integer',
                           'description': prompts.CONFIG_TEXT['config.root.protocol.protocol.description']},
              'seq_block': {'export': 'SEQ_BLOCK',
                            'default': 1,
                            'type': 'integer',
                            'description': prompts.CONFIG_TEXT['config.root.protocol.seq_block.description']}},
 'mail': {'max_yaml_bytes': {'export': 'MAX_YAML_BYTES',
                             'default': 65536,
                             'type': 'integer',
                             'description': prompts.CONFIG_TEXT['config.root.mail.max_yaml_bytes.description']},
          'max_summary': {'export': 'MAX_SUMMARY',
                          'default': 160,
                          'type': 'integer',
                          'description': prompts.CONFIG_TEXT['config.root.mail.max_summary.description']},
          'max_unread': {'export': 'MAX_UNREAD',
                         'default': None,
                         'type': 'optional_integer',
                         'description': prompts.CONFIG_TEXT['config.root.mail.max_unread.description']},
          'tmp_max_age_s': {'export': 'TMP_MAX_AGE_S',
                            'default': 600,
                            'type': 'integer',
                            'description': prompts.CONFIG_TEXT['config.root.mail.tmp_max_age_s.description']},
          'default_lease_s': {'export': 'DEFAULT_LEASE_S',
                              'default': 900,
                              'type': 'integer',
                              'description': prompts.CONFIG_TEXT['config.root.mail.default_lease_s.description']},
          'default_ttl_s': {'export': 'DEFAULT_TTL_S',
                            'default': 3600,
                            'type': 'integer',
                            'description': prompts.CONFIG_TEXT['config.root.mail.default_ttl_s.description']},
          'max_shown': {'export': 'MAX_SHOWN',
                        'default': 3,
                        'type': 'integer',
                        'description': prompts.CONFIG_TEXT['config.root.mail.max_shown.description']},
          'dedup_window_s': {'export': 'DEDUP_WINDOW_S',
                             'default': 86400,
                             'type': 'integer',
                             'description': prompts.CONFIG_TEXT['config.root.mail.dedup_window_s.description']},
          'board_refresh_rounds': {'export': 'BOARD_REFRESH_ROUNDS',
                                   'default': 3,
                                   'type': 'integer',
                                   'description': prompts.CONFIG_TEXT['config.root.mail.board_refresh_rounds.description']},
          'max_board': {'export': 'MAX_BOARD',
                        'default': 6,
                        'type': 'integer',
                        'description': prompts.CONFIG_TEXT['config.root.mail.max_board.description']},
          'max_touched': {'export': 'MAX_TOUCHED',
                          'default': 8,
                          'type': 'integer',
                          'description': prompts.CONFIG_TEXT['config.root.mail.max_touched.description']},
          'doing_chars': {'export': 'DOING_CHARS',
                          'default': 56,
                          'type': 'integer',
                          'description': prompts.CONFIG_TEXT['config.root.mail.doing_chars.description']},
          'max_recorded_touches': {'export': 'MAX_RECORDED_TOUCHES',
                                   'default': 200,
                                   'type': 'integer',
                                   'description': prompts.CONFIG_TEXT['config.root.mail.max_recorded_touches.description']},
          'mail_names_preview_limit': {'export': 'MAIL_NAMES_PREVIEW_LIMIT',
                                       'default': 3,
                                       'type': 'integer',
                                       'description': prompts.CONFIG_TEXT['config.root.mail.mail_names_preview_limit.description']},
          'mail_blob_max_bytes': {'export': 'MAIL_BLOB_MAX_BYTES',
                                  'default': 1000000,
                                  'type': 'integer',
                                  'env': 'JINX_MAIL_BLOB_MAX_BYTES',
                                  'minimum': 1024,
                                  'maximum': 67108864,
                                  'description': prompts.CONFIG_TEXT['config.root.mail.mail_blob_max_bytes.description']},
          'mail_sweep_current_age_s': {'export': 'MAIL_SWEEP_CURRENT_AGE_S',
                                       'default': 86400.0,
                                       'type': 'number',
                                       'env': 'JINX_MAIL_SWEEP_CURRENT_AGE_S',
                                       'minimum': 0.0,
                                       'description': prompts.CONFIG_TEXT['config.root.mail.mail_sweep_current_age_s.description']},
          'mail_sweep_archive_age_s': {'export': 'MAIL_SWEEP_ARCHIVE_AGE_S',
                                       'default': 604800.0,
                                       'type': 'number',
                                       'env': 'JINX_MAIL_SWEEP_ARCHIVE_AGE_S',
                                       'minimum': 0.0,
                                       'description': prompts.CONFIG_TEXT['config.root.mail.mail_sweep_archive_age_s.description']},
          'mail_digest_limit': {'export': 'MAIL_DIGEST_LIMIT',
                                'default': 5,
                                'type': 'integer',
                                'env': 'JINX_MAIL_DIGEST_LIMIT',
                                'minimum': 1,
                                'maximum': 100,
                                'description': prompts.CONFIG_TEXT['config.root.mail.mail_digest_limit.description']},
          'mail_digest_inline_chars': {'export': 'MAIL_DIGEST_INLINE_CHARS',
                                       'default': 300,
                                       'type': 'integer',
                                       'env': 'JINX_MAIL_DIGEST_INLINE_CHARS',
                                       'minimum': 0,
                                       'maximum': 10000,
                                       'description': prompts.CONFIG_TEXT['config.root.mail.mail_digest_inline_chars.description']},
          'mail_seen_cap': {'export': 'MAIL_SEEN_CAP',
                            'default': 300,
                            'type': 'integer',
                            'env': 'JINX_MAIL_SEEN_CAP',
                            'minimum': 1,
                            'description': prompts.CONFIG_TEXT['config.root.mail.mail_seen_cap.description']},
          'mail_force_pure_yaml': {'export': 'MAIL_FORCE_PURE_YAML',
                                   'default': False,
                                   'type': 'boolean',
                                   'env': 'JINX_MAIL_PURE_YAML',
                                   'env_cast': 'boolean',
                                   'description': prompts.CONFIG_TEXT['config.root.mail.mail_force_pure_yaml.description']},
          'mail_nudge_ttl_s': {'export': 'MAIL_NUDGE_TTL_S',
                               'default': 300.0,
                               'type': 'number',
                               'env': 'JINX_MAIL_NUDGE_TTL_SEC',
                               'minimum': 0.0,
                               'description': prompts.CONFIG_TEXT['config.root.mail.mail_nudge_ttl_s.description']},
          'mail_nudge_max': {'export': 'MAIL_NUDGE_MAX',
                             'default': 1,
                             'type': 'integer',
                             'env': 'JINX_MAIL_NUDGE_MAX',
                             'minimum': 0,
                             'description': prompts.CONFIG_TEXT['config.root.mail.mail_nudge_max.description']},
          'mail_inbox_scan_limit': {'export': 'MAIL_INBOX_SCAN_LIMIT',
                                    'default': 4096,
                                    'type': 'integer',
                                    'env': 'JINX_MAIL_INBOX_SCAN_LIMIT',
                                    'minimum': 64,
                                    'maximum': 65536,
                                    'description': prompts.CONFIG_TEXT['config.root.mail.mail_inbox_scan_limit.description']},
          'mail_inbox_enumeration_limit': {'export': 'MAIL_INBOX_ENUMERATION_LIMIT',
                                           'default': 16384,
                                           'type': 'integer',
                                           'env': 'JINX_MAIL_INBOX_ENUMERATION_LIMIT',
                                           'minimum': 64,
                                           'maximum': 262144,
                                           'description': prompts.CONFIG_TEXT['config.root.mail.mail_inbox_enumeration_limit.description']},
          'mail_round_mbox_max_bytes': {'export': 'MAIL_ROUND_MBOX_MAX_BYTES',
                                        'default': 268435456,
                                        'type': 'integer',
                                        'env': 'JINX_MAIL_ROUND_MBOX_MAX_BYTES',
                                        'minimum': 5000000,
                                        'maximum': 1073741824,
                                        'description': prompts.CONFIG_TEXT['config.root.mail.mail_round_mbox_max_bytes.description']},
          'mail_receipt_recovery_limit': {'export': 'MAIL_RECEIPT_RECOVERY_LIMIT',
                                          'default': 1024,
                                          'type': 'integer',
                                          'env': 'JINX_MAIL_RECEIPT_RECOVERY_LIMIT',
                                          'minimum': 1,
                                          'maximum': 16384,
                                          'description': prompts.CONFIG_TEXT['config.root.mail.mail_receipt_recovery_limit.description']},
          'mail_send_lock_timeout_s': {'export': 'MAIL_SEND_LOCK_TIMEOUT_S',
                                       'default': 30.0,
                                       'type': 'number',
                                       'env': 'JINX_MAIL_SEND_LOCK_TIMEOUT_S',
                                       'minimum': 0.1,
                                       'maximum': 300.0,
                                       'description': prompts.CONFIG_TEXT['config.root.mail.mail_send_lock_timeout_s.description']},
          'mail_sequence_lock_timeout_s': {'export': 'MAIL_SEQUENCE_LOCK_TIMEOUT_S',
                                           'default': 10.0,
                                           'type': 'number',
                                           'env': 'JINX_MAIL_SEQUENCE_LOCK_TIMEOUT_S',
                                           'minimum': 0.1,
                                           'maximum': 120.0,
                                           'description': prompts.CONFIG_TEXT['config.root.mail.mail_sequence_lock_timeout_s.description']}},
 'yaml': {'max_document_bytes': {'export': 'MAX_YAML_DOCUMENT_BYTES',
                                 'default': 16777216,
                                 'type': 'integer',
                                 'env': 'JINX_YAML_MAX_DOCUMENT_BYTES',
                                 'minimum': 1024,
                                 'maximum': 268435456,
                                 'description': prompts.CONFIG_TEXT['config.root.yaml.max_document_bytes.description']},
          'max_collections': {'export': 'MAX_YAML_COLLECTIONS',
                              'default': 200000,
                              'type': 'integer',
                              'env': 'JINX_YAML_MAX_COLLECTIONS',
                              'minimum': 1,
                              'maximum': 2000000,
                              'description': prompts.CONFIG_TEXT['config.root.yaml.max_collections.description']},
          'max_depth': {'export': 'MAX_YAML_DEPTH',
                        'default': 128,
                        'type': 'integer',
                        'env': 'JINX_YAML_MAX_DEPTH',
                        'minimum': 1,
                        'maximum': 256,
                        'description': prompts.CONFIG_TEXT['config.root.yaml.max_depth.description']},
          'max_tokens': {'export': 'MAX_YAML_TOKENS',
                         'default': 500000,
                         'type': 'integer',
                         'env': 'JINX_YAML_MAX_TOKENS',
                         'minimum': 1,
                         'maximum': 5000000,
                         'description': prompts.CONFIG_TEXT['config.root.yaml.max_tokens.description']},
          'max_package_document_bytes': {'export': 'MAX_PACKAGE_YAML_DOCUMENT_BYTES',
                                         'default': 2097152,
                                         'type': 'integer',
                                         'env': 'JINX_PACKAGE_YAML_MAX_DOCUMENT_BYTES',
                                         'minimum': 1024,
                                         'maximum': 268435456,
                                         'description': prompts.CONFIG_TEXT['config.root.yaml.max_package_document_bytes.description']}},
 'context': {'facts_cap': {'export': 'FACTS_CAP',
                           'default': 60,
                           'type': 'integer',
                           'env': 'JINX_FACTS_CAP',
                           'minimum': 0,
                           'description': prompts.CONFIG_TEXT['config.root.context.facts_cap.description']},
             'text_item_chars': {'export': 'TEXT_ITEM_CHARS',
                                 'default': 400,
                                 'type': 'integer',
                                 'env': 'JINX_TEXT_ITEM_CHARS',
                                 'minimum': 0,
                                 'description': prompts.CONFIG_TEXT['config.root.context.text_item_chars.description']},
             'context_max_budget_chars': {'export': 'CONTEXT_MAX_BUDGET_CHARS',
                                          'default': 2000000,
                                          'type': 'integer',
                                          'description': prompts.CONFIG_TEXT['config.root.context.context_max_budget_chars.description']},
             'context_budget_chars': {'export': 'CONTEXT_BUDGET_CHARS',
                                      'default': 28000,
                                      'type': 'integer',
                                      'env': 'JINX_CONTEXT_BUDGET_CHARS',
                                      'minimum': 4000,
                                      'maximum': 2000000,
                                      'description': prompts.CONFIG_TEXT['config.root.context.context_budget_chars.description']}},
 'locking': {'default_file_lock_timeout_s': {'export': 'DEFAULT_FILE_LOCK_TIMEOUT_S',
                                             'default': 5.0,
                                             'type': 'number',
                                             'env': 'JINX_LOCK_TIMEOUT_S',
                                             'minimum': 0.0,
                                             'description': prompts.CONFIG_TEXT['config.root.locking.default_file_lock_timeout_s.description']}},
 'lessons': {'lessons_cap': {'export': 'LESSONS_CAP',
                             'default': 40,
                             'type': 'integer',
                             'env': 'JINX_LESSONS_CAP',
                             'minimum': 0,
                             'description': prompts.CONFIG_TEXT['config.root.lessons.lessons_cap.description']},
             'lessons_inject_limit': {'export': 'LESSONS_INJECT_LIMIT',
                                      'default': 12,
                                      'type': 'integer',
                                      'env': 'JINX_LESSONS_INJECT_LIMIT',
                                      'minimum': 0,
                                      'description': prompts.CONFIG_TEXT['config.root.lessons.lessons_inject_limit.description']},
             'lessons_budget_chars': {'export': 'LESSONS_BUDGET_CHARS',
                                      'default': 1200,
                                      'type': 'integer',
                                      'env': 'JINX_LESSONS_BUDGET_CHARS',
                                      'minimum': 0,
                                      'description': prompts.CONFIG_TEXT['config.root.lessons.lessons_budget_chars.description']},
             'lessons_rebuild_interval_s': {'export': 'LESSONS_REBUILD_INTERVAL_S',
                                            'default': 30,
                                            'type': 'integer',
                                            'env': 'JINX_LESSONS_REBUILD_INTERVAL_S',
                                            'minimum': 0,
                                            'description': prompts.CONFIG_TEXT['config.root.lessons.lessons_rebuild_interval_s.description']}},
 'scoped_lessons': {'scoped_lessons_enabled': {'export': 'SCOPED_LESSONS_ENABLED',
                                               'default': True,
                                               'type': 'boolean',
                                               'env': 'JINX_SCOPED_LESSONS',
                                               'env_cast': 'boolean',
                                               'description': prompts.CONFIG_TEXT['config.root.scoped_lessons.scoped_lessons_enabled.description']},
                    'scoped_session_cap': {'export': 'SCOPED_SESSION_CAP',
                                           'default': 60,
                                           'type': 'integer',
                                           'env': 'JINX_SCOPED_SESSION_CAP',
                                           'minimum': 0,
                                           'description': prompts.CONFIG_TEXT['config.root.scoped_lessons.scoped_session_cap.description']},
                    'scoped_project_cap': {'export': 'SCOPED_PROJECT_CAP',
                                           'default': 80,
                                           'type': 'integer',
                                           'env': 'JINX_SCOPED_PROJECT_CAP',
                                           'minimum': 0,
                                           'description': prompts.CONFIG_TEXT['config.root.scoped_lessons.scoped_project_cap.description']},
                    'scoped_core_cap': {'export': 'SCOPED_CORE_CAP',
                                        'default': 80,
                                        'type': 'integer',
                                        'env': 'JINX_SCOPED_CORE_CAP',
                                        'minimum': 0,
                                        'description': prompts.CONFIG_TEXT['config.root.scoped_lessons.scoped_core_cap.description']},
                    'scoped_index_shards': {'export': 'SCOPED_INDEX_SHARDS',
                                            'default': 256,
                                            'type': 'integer',
                                            'env': 'JINX_SCOPED_INDEX_SHARDS',
                                            'minimum': 1,
                                            'description': prompts.CONFIG_TEXT['config.root.scoped_lessons.scoped_index_shards.description']},
                    'scoped_index_entry_cap': {'export': 'SCOPED_INDEX_ENTRY_CAP',
                                               'default': 128,
                                               'type': 'integer',
                                               'env': 'JINX_SCOPED_INDEX_ENTRY_CAP',
                                               'minimum': 1,
                                               'description': prompts.CONFIG_TEXT['config.root.scoped_lessons.scoped_index_entry_cap.description']},
                    'scoped_project_after': {'export': 'SCOPED_PROJECT_AFTER',
                                             'default': 3,
                                             'type': 'integer',
                                             'env': 'JINX_SCOPED_PROJECT_AFTER',
                                             'minimum': 1,
                                             'description': prompts.CONFIG_TEXT['config.root.scoped_lessons.scoped_project_after.description']},
                    'scoped_core_after': {'export': 'SCOPED_CORE_AFTER',
                                          'default': 10,
                                          'type': 'integer',
                                          'env': 'JINX_SCOPED_CORE_AFTER',
                                          'minimum': 1,
                                          'minimum_from': 'SCOPED_PROJECT_AFTER',
                                          'description': prompts.CONFIG_TEXT['config.root.scoped_lessons.scoped_core_after.description']},
                    'scoped_lesson_priority': {'export': 'SCOPED_LESSON_PRIORITY',
                                               'default': {'core': 1.0,
                                                           'project': 2.0,
                                                           'session': 3.0},
                                               'type': 'mapping',
                                               'description': prompts.CONFIG_TEXT['config.root.scoped_lessons.scoped_lesson_priority.description']},
                    'scoped_inject_limit': {'export': 'SCOPED_INJECT_LIMIT',
                                            'default_from': 'LESSONS_INJECT_LIMIT',
                                            'type': 'integer',
                                            'env': 'JINX_SCOPED_INJECT_LIMIT',
                                            'minimum': 1,
                                            'description': prompts.CONFIG_TEXT['config.root.scoped_lessons.scoped_inject_limit.description']},
                    'scoped_budget_chars': {'export': 'SCOPED_BUDGET_CHARS',
                                            'default_from': 'LESSONS_BUDGET_CHARS',
                                            'type': 'integer',
                                            'env': 'JINX_SCOPED_BUDGET_CHARS',
                                            'minimum': 1,
                                            'description': prompts.CONFIG_TEXT['config.root.scoped_lessons.scoped_budget_chars.description']}},
 'memory': {'native_memory_enabled': {'export': 'NATIVE_MEMORY_ENABLED',
                                       'default': True,
                                       'type': 'boolean',
                                       'env': 'JINX_NATIVE_MEMORY',
                                       'env_cast': 'boolean',
                                       'description': prompts.CONFIG_TEXT['config.root.memory.native_memory_enabled.description']}},
 'runtime': {'sessions_enabled': {'export': 'SESSIONS_ENABLED',
                                  'default': True,
                                  'type': 'boolean',
                                  'env': 'JINX_SESSIONS',
                                  'env_cast': 'boolean',
                                  'description': prompts.CONFIG_TEXT['config.root.runtime.sessions_enabled.description']},
             'keep_ipc_on_signal': {'export': 'KEEP_IPC_ON_SIGNAL',
                                    'default': False,
                                    'type': 'boolean',
                                    'env': 'JINX_KEEP_IPC_ON_SIGNAL',
                                    'env_cast': 'boolean',
                                    'description': prompts.CONFIG_TEXT['config.root.runtime.keep_ipc_on_signal.description']},
             'signal_ttl_s': {'export': 'SIGNAL_TTL_S',
                              'default': 604800,
                              'type': 'integer',
                              'env': 'JINX_SIGNAL_TTL_S',
                              'minimum': 0,
                              'description': prompts.CONFIG_TEXT['config.root.runtime.signal_ttl_s.description']},
             'core_promotion_sources': {'export': 'CORE_PROMOTION_SOURCES',
                                        'default': 2,
                                        'type': 'integer',
                                        'env': 'JINX_CORE_PROMOTION_SOURCES',
                                        'minimum': 1,
                                        'description': prompts.CONFIG_TEXT['config.root.runtime.core_promotion_sources.description']},
             'lesson_archive_after_s': {'export': 'LESSON_ARCHIVE_AFTER_S',
                                        'default': 2592000,
                                        'type': 'integer',
                                        'env': 'JINX_LESSON_ARCHIVE_S',
                                        'minimum': 0,
                                        'description': prompts.CONFIG_TEXT['config.root.runtime.lesson_archive_after_s.description']}},
 'runner': {'run_hard_cap': {'export': 'RUN_HARD_CAP',
                             'default': 40,
                             'type': 'integer',
                             'description': prompts.CONFIG_TEXT['config.root.runner.run_hard_cap.description']},
            'run_tool_depth_cap': {'export': 'RUN_TOOL_DEPTH_CAP',
                                   'default': 20,
                                   'type': 'integer',
                                   'description': prompts.CONFIG_TEXT['config.root.runner.run_tool_depth_cap.description']},
            'run_default_min_rounds': {'export': 'RUN_DEFAULT_MIN_ROUNDS',
                                       'default': 2,
                                       'type': 'integer',
                                       'description': prompts.CONFIG_TEXT['config.root.runner.run_default_min_rounds.description']},
            'run_sizing_rounds': {'export': 'RUN_SIZING_ROUNDS',
                                  'default': 2,
                                  'type': 'integer',
                                  'description': prompts.CONFIG_TEXT['config.root.runner.run_sizing_rounds.description']},
            'run_confirm_rounds': {'export': 'RUN_CONFIRM_ROUNDS',
                                   'default': 1,
                                   'type': 'integer',
                                   'description': prompts.CONFIG_TEXT['config.root.runner.run_confirm_rounds.description']},
            'run_dead_round_cap': {'export': 'RUN_DEAD_ROUND_CAP',
                                   'default': 4,
                                   'type': 'integer',
                                   'description': prompts.CONFIG_TEXT['config.root.runner.run_dead_round_cap.description']},
            'run_no_progress_cap': {'export': 'RUN_NO_PROGRESS_CAP',
                                    'default': 4,
                                    'type': 'integer',
                                    'description': prompts.CONFIG_TEXT['config.root.runner.run_no_progress_cap.description']},
            'run_no_state_cap': {'export': 'RUN_NO_STATE_CAP',
                                 'default': 4,
                                 'type': 'integer',
                                 'description': prompts.CONFIG_TEXT['config.root.runner.run_no_state_cap.description']},
            'run_final_hard_cap': {'export': 'RUN_FINAL_HARD_CAP',
                                   'default': 120,
                                   'type': 'integer',
                                   'env': 'JINX_FINAL_HARD_CAP',
                                   'minimum_from': 'RUN_HARD_CAP',
                                   'description': prompts.CONFIG_TEXT['config.root.runner.run_final_hard_cap.description']},
            'run_repeat_notice_after': {'export': 'RUN_REPEAT_NOTICE_AFTER',
                                        'default': 3,
                                        'type': 'integer',
                                        'description': prompts.CONFIG_TEXT['config.root.runner.run_repeat_notice_after.description']},
            'run_call_ledger_cap': {'export': 'RUN_CALL_LEDGER_CAP',
                                    'default': 48,
                                    'type': 'integer',
                                    'description': prompts.CONFIG_TEXT['config.root.runner.run_call_ledger_cap.description']},
            'run_background_wait_timeout_s': {'export': 'RUN_BACKGROUND_WAIT_TIMEOUT_S',
                                              'default': 30,
                                              'type': 'integer',
                                              'env': 'JINX_BACKGROUND_WAIT_TIMEOUT',
                                              'minimum': 0,
                                              'description': prompts.CONFIG_TEXT['config.root.runner.run_background_wait_timeout_s.description']},
            'run_history_window': {'export': 'RUN_HISTORY_WINDOW',
                                   'default': 10,
                                   'type': 'integer',
                                   'env': 'JINX_HISTORY_WINDOW',
                                   'minimum': 0,
                                   'description': prompts.CONFIG_TEXT['config.root.runner.run_history_window.description']},
            'run_history_persist_window': {'export': 'RUN_HISTORY_PERSIST_WINDOW',
                                           'default': 16,
                                           'type': 'integer',
                                           'env': 'JINX_HISTORY_PERSIST_WINDOW',
                                           'minimum': 0,
                                           'description': prompts.CONFIG_TEXT['config.root.runner.run_history_persist_window.description']},
            'run_history_tool_input_chars': {'export': 'RUN_HISTORY_TOOL_INPUT_CHARS',
                                             'default': 1500,
                                             'type': 'integer',
                                             'env': 'JINX_HISTORY_TOOL_INPUT_CHARS',
                                             'minimum': 0,
                                             'description': prompts.CONFIG_TEXT['config.root.runner.run_history_tool_input_chars.description']},
            'run_history_result_chars': {'export': 'RUN_HISTORY_RESULT_CHARS',
                                         'default': 800,
                                         'type': 'integer',
                                         'env': 'JINX_HISTORY_RESULT_CHARS',
                                         'minimum': 0,
                                         'description': prompts.CONFIG_TEXT['config.root.runner.run_history_result_chars.description']},
            'run_tool_result_cache_cap': {'export': 'RUN_TOOL_RESULT_CACHE_CAP',
                                          'default': 64,
                                          'type': 'integer',
                                          'env': 'JINX_TOOL_RESULT_CACHE_CAP',
                                          'minimum': 0,
                                          'description': prompts.CONFIG_TEXT['config.root.runner.run_tool_result_cache_cap.description']}},
 'wait': {'lease_s': {'export': 'LEASE_S',
                      'default_from': 'DEFAULT_LEASE_S',
                      'type': 'integer',
                      'env': 'JINX_LEASE_S',
                      'minimum': 30,
                      'env_cast': 'float_to_integer',
                      'description': prompts.CONFIG_TEXT['config.root.wait.lease_s.description']},
          'await_timeout_s': {'export': 'AWAIT_TIMEOUT_S',
                              'default': 0.0,
                              'type': 'number',
                              'env': 'JINX_AWAIT_TIMEOUT_S',
                              'minimum': 0.0,
                              'description': prompts.CONFIG_TEXT['config.root.wait.await_timeout_s.description']},
          'await_poll_s': {'export': 'AWAIT_POLL_S',
                           'default': 2.0,
                           'type': 'number',
                           'env': 'JINX_AWAIT_POLL_S',
                           'minimum': 0.01,
                           'description': prompts.CONFIG_TEXT['config.root.wait.await_poll_s.description']},
          'await_nudge_every_s': {'export': 'AWAIT_NUDGE_EVERY_S',
                                  'default_from': 'MAIL_NUDGE_TTL_S',
                                  'type': 'number',
                                  'env': 'JINX_AWAIT_NUDGE_EVERY_S',
                                  'minimum': 0.0,
                                  'description': prompts.CONFIG_TEXT['config.root.wait.await_nudge_every_s.description']}},
 'swarm': {'swarm_context_chars': {'export': 'SWARM_CONTEXT_CHARS',
                                   'default': 10000,
                                   'type': 'integer',
                                   'env': 'JINX_SWARM_CONTEXT_CHARS',
                                   'minimum': 2500,
                                   'maximum': 100000,
                                   'description': prompts.CONFIG_TEXT['config.root.swarm.swarm_context_chars.description']}},
 'git': {'command_timeout_s': {'export': 'GIT_COMMAND_TIMEOUT_S',
                                'default': 30.0,
                                'type': 'number',
                                'env': 'JINX_GIT_COMMAND_TIMEOUT_S',
                                'minimum': 0.1,
                                'maximum': 600.0,
                                'description': prompts.CONFIG_TEXT['config.root.git.command_timeout_s.description']}},
 'export': {'export_max_detail_chars': {'export': 'EXPORT_MAX_DETAIL_CHARS',
                                        'default': 240,
                                        'type': 'integer',
                                        'description': prompts.CONFIG_TEXT['config.root.export.export_max_detail_chars.description']},
            'export_max_label_sessions': {'export': 'EXPORT_MAX_LABEL_SESSIONS',
                                          'default': 3,
                                          'type': 'integer',
                                          'description': prompts.CONFIG_TEXT['config.root.export.export_max_label_sessions.description']},
            'export_dir_name': {'export': 'EXPORT_DIR_NAME',
                                'default': 'export',
                                'type': 'string',
                                'description': prompts.CONFIG_TEXT['config.root.export.export_dir_name.description']},
            'export_uncommitted_path_cap': {'export': 'EXPORT_UNCOMMITTED_PATH_CAP',
                                            'default': 400,
                                            'type': 'integer',
                                            'env': 'JINX_EXPORT_UNCOMMITTED_PATH_CAP',
                                            'minimum': 1,
                                            'maximum': 10000,
                                            'description': prompts.CONFIG_TEXT['config.root.export.export_uncommitted_path_cap.description']}},
 'task_profiles': {'max_profile_bytes': {'export': 'MAX_PROFILE_BYTES',
                                  'default': 32768,
                                  'type': 'integer',
                                  'env': 'JINX_TASK_PROFILE_MAX_BYTES',
                                  'minimum': 1024,
                                  'maximum': 1048576,
                                  'description': prompts.CONFIG_TEXT['config.root.task_profiles.max_profile_bytes.description']},
                  'max_profile_render_chars': {'export': 'MAX_PROFILE_RENDER_CHARS',
                                                'default': 12000,
                                                'type': 'integer',
                                                'env': 'JINX_TASK_PROFILE_MAX_RENDER_CHARS',
                                                'minimum': 512,
                                                'maximum': 100000,
                                                'description': prompts.CONFIG_TEXT['config.root.task_profiles.max_profile_render_chars.description']},
                  'profile_nodes_limit': {'export': 'PROFILE_NODES_LIMIT',
                                          'default': 4000,
                                          'type': 'integer',
                                          'env': 'JINX_TASK_PROFILE_NODES_LIMIT',
                                          'minimum': 100,
                                          'maximum': 100000,
                                          'description': prompts.CONFIG_TEXT['config.root.task_profiles.profile_nodes_limit.description']},
                  'profile_depth_limit': {'export': 'PROFILE_DEPTH_LIMIT',
                                          'default': 12,
                                          'type': 'integer',
                                          'env': 'JINX_TASK_PROFILE_DEPTH_LIMIT',
                                          'minimum': 1,
                                          'maximum': 64,
                                          'description': prompts.CONFIG_TEXT['config.root.task_profiles.profile_depth_limit.description']},
                  'profile_string_chars_limit': {'export': 'PROFILE_STRING_CHARS_LIMIT',
                                                 'default': 8000,
                                                 'type': 'integer',
                                                 'env': 'JINX_TASK_PROFILE_STRING_CHARS_LIMIT',
                                                 'minimum': 64,
                                                 'maximum': 1000000,
                                                 'description': prompts.CONFIG_TEXT['config.root.task_profiles.profile_string_chars_limit.description']},
                  'profile_collection_items_limit': {'export': 'PROFILE_COLLECTION_ITEMS_LIMIT',
                                                      'default': 256,
                                                      'type': 'integer',
                                                      'env': 'JINX_TASK_PROFILE_COLLECTION_ITEMS_LIMIT',
                                                      'minimum': 1,
                                                      'maximum': 65536,
                                                      'description': prompts.CONFIG_TEXT['config.root.task_profiles.profile_collection_items_limit.description']},
                  'profile_key_chars_limit': {'export': 'PROFILE_KEY_CHARS_LIMIT',
                                              'default': 128,
                                              'type': 'integer',
                                              'env': 'JINX_TASK_PROFILE_KEY_CHARS_LIMIT',
                                              'minimum': 8,
                                              'maximum': 4096,
                                              'description': prompts.CONFIG_TEXT['config.root.task_profiles.profile_key_chars_limit.description']}},
 'scope': {'scope_task_key_min': {'export': 'TASK_KEY_MIN',
                                  'default': 12,
                                  'type': 'integer',
                                  'minimum': 1,
                                  'maximum': 60,
                                  'description': prompts.CONFIG_TEXT['config.root.scope.scope_task_key_min.description']},
           'scope_task_key_len': {'export': 'TASK_KEY_LEN',
                                  'default': 60,
                                  'type': 'integer',
                                  'minimum_from': 'TASK_KEY_MIN',
                                  'maximum': 128,
                                  'description': prompts.CONFIG_TEXT['config.root.scope.scope_task_key_len.description']},
           'scope_reap_after_s': {'export': 'SCOPE_REAP_AFTER_S',
                                  'default': 3600.0,
                                  'type': 'number',
                                  'description': prompts.CONFIG_TEXT['config.root.scope.scope_reap_after_s.description']},
           'scope_request_read_cap': {'export': 'SCOPE_REQUEST_READ_CAP',
                                      'default': 2000000,
                                      'type': 'integer',
                                      'description': prompts.CONFIG_TEXT['config.root.scope.scope_request_read_cap.description']}},
 'sessions': {'shell_stale_s': {'export': 'SHELL_STALE_S',
                                'default': 3600,
                                'type': 'integer',
                                'description': prompts.CONFIG_TEXT['config.root.sessions.shell_stale_s.description']},
              'shell_unattributed_cap': {'export': 'SHELL_UNATTRIBUTED_CAP',
                                         'default': 20,
                                         'type': 'integer',
                                         'description': prompts.CONFIG_TEXT['config.root.sessions.shell_unattributed_cap.description']},
              'shell_adopt_cap': {'export': 'SHELL_ADOPT_CAP',
                                  'default': 100,
                                  'type': 'integer',
                                  'description': prompts.CONFIG_TEXT['config.root.sessions.shell_adopt_cap.description']},
              'shell_watch_budget_s': {'export': 'SHELL_WATCH_BUDGET_S',
                                       'default': 2.5,
                                       'type': 'number',
                                       'description': prompts.CONFIG_TEXT['config.root.sessions.shell_watch_budget_s.description']},
              'shell_script_keep_chars': {'export': 'SHELL_SCRIPT_KEEP_CHARS',
                                          'default': 8000,
                                          'type': 'integer',
                                          'description': prompts.CONFIG_TEXT['config.root.sessions.shell_script_keep_chars.description']},
              'recent_reads': {'export': 'RECENT_READS',
                               'default': 12,
                               'type': 'integer',
                               'description': prompts.CONFIG_TEXT['config.root.sessions.recent_reads.description']},
              'gate_active_ttl_s': {'export': 'GATE_ACTIVE_TTL_S',
                                    'default': 3600.0,
                                    'type': 'number',
                                    'description': prompts.CONFIG_TEXT['config.root.sessions.gate_active_ttl_s.description']}},
 'evidence': {'evidence_chars': {'export': 'EVIDENCE_CHARS',
                                 'default': 300,
                                 'type': 'integer',
                                 'description': prompts.CONFIG_TEXT['config.root.evidence.evidence_chars.description']},
              'evidence_failed': {'export': 'EVIDENCE_FAILED',
                                  'default': 8,
                                  'type': 'integer',
                                  'description': prompts.CONFIG_TEXT['config.root.evidence.evidence_failed.description']},
              'state_reason_max_fields': {'export': 'STATE_REASON_MAX_FIELDS',
                                          'default': 3,
                                          'type': 'integer',
                                          'description': prompts.CONFIG_TEXT['config.root.evidence.state_reason_max_fields.description']},
              'state_reason_input_chars': {'export': 'STATE_REASON_INPUT_CHARS',
                                           'default': 40,
                                           'type': 'integer',
                                           'description': prompts.CONFIG_TEXT['config.root.evidence.state_reason_input_chars.description']},
              'state_max_task_phases': {'export': 'STATE_MAX_TASK_PHASES',
                                        'default': 32,
                                        'type': 'integer',
                                        'minimum': 2,
                                        'maximum': 64,
                                        'description': prompts.CONFIG_TEXT['config.root.evidence.state_max_task_phases.description']}},
 'cognition': {'cognitive_context_chars': {'export': 'COGNITIVE_CONTEXT_CHARS',
                                              'default': 3600,
                                              'type': 'integer',
                                              'env': 'JINX_COGNITIVE_CONTEXT_CHARS',
                                              'minimum': 512,
                                              'maximum': 12000,
                                              'description': prompts.CONFIG_TEXT['config.root.cognition.cognitive_context_chars.description']},
               'cognitive_max_items': {'export': 'COGNITIVE_MAX_ITEMS',
                                       'default': 5,
                                       'type': 'integer',
                                       'env': 'JINX_COGNITIVE_MAX_ITEMS',
                                       'minimum': 1,
                                       'maximum': 20,
                                       'description': prompts.CONFIG_TEXT['config.root.cognition.cognitive_max_items.description']},
               'cognitive_item_chars': {'export': 'COGNITIVE_ITEM_CHARS',
                                        'default': 220,
                                        'type': 'integer',
                                        'env': 'JINX_COGNITIVE_ITEM_CHARS',
                                        'minimum': 40,
                                        'maximum': 1000,
                                        'description': prompts.CONFIG_TEXT['config.root.cognition.cognitive_item_chars.description']},
               'cognitive_task_chars': {'export': 'COGNITIVE_TASK_CHARS',
                                        'default': 420,
                                        'type': 'integer',
                                        'env': 'JINX_COGNITIVE_TASK_CHARS',
                                        'minimum': 80,
                                        'maximum': 2000,
                                        'description': prompts.CONFIG_TEXT['config.root.cognition.cognitive_task_chars.description']},
               'cognitive_score_window': {'export': 'COGNITIVE_SCORE_WINDOW',
                                          'default': 8,
                                          'type': 'integer',
                                          'env': 'JINX_COGNITIVE_SCORE_WINDOW',
                                          'minimum': 1,
                                          'maximum': 64,
                                          'description': prompts.CONFIG_TEXT['config.root.cognition.cognitive_score_window.description']},
               'cognitive_tool_limit': {'export': 'COGNITIVE_TOOL_LIMIT',
                                        'default': 12,
                                        'type': 'integer',
                                        'env': 'JINX_COGNITIVE_TOOL_LIMIT',
                                        'minimum': 1,
                                        'maximum': 64,
                                        'description': prompts.CONFIG_TEXT['config.root.cognition.cognitive_tool_limit.description']},
               'cognitive_phase_acceptance_limit': {'export': 'COGNITIVE_PHASE_ACCEPTANCE_LIMIT',
                                                    'default': 3,
                                                    'type': 'integer',
                                                    'minimum': 1,
                                                    'maximum': 20,
                                                    'description': prompts.CONFIG_TEXT['config.root.cognition.cognitive_phase_acceptance_limit.description']},
               'cognitive_open_items_limit': {'export': 'COGNITIVE_OPEN_ITEMS_LIMIT',
                                              'default': 4,
                                              'type': 'integer',
                                              'minimum': 1,
                                              'maximum': 20,
                                              'description': prompts.CONFIG_TEXT['config.root.cognition.cognitive_open_items_limit.description']},
               'cognitive_debt_items_limit': {'export': 'COGNITIVE_DEBT_ITEMS_LIMIT',
                                              'default': 3,
                                              'type': 'integer',
                                              'minimum': 1,
                                              'maximum': 20,
                                              'description': prompts.CONFIG_TEXT['config.root.cognition.cognitive_debt_items_limit.description']},
               'cognitive_phase_blocker_limit': {'export': 'COGNITIVE_PHASE_BLOCKER_LIMIT',
                                                 'default': 3,
                                                 'type': 'integer',
                                                 'minimum': 1,
                                                 'maximum': 20,
                                                 'description': prompts.CONFIG_TEXT['config.root.cognition.cognitive_phase_blocker_limit.description']},
               'cognitive_dependency_preview_limit': {'export': 'COGNITIVE_DEPENDENCY_PREVIEW_LIMIT',
                                                      'default': 3,
                                                      'type': 'integer',
                                                      'minimum': 1,
                                                      'maximum': 20,
                                                      'description': prompts.CONFIG_TEXT['config.root.cognition.cognitive_dependency_preview_limit.description']},
               'cognitive_phase_id_chars': {'export': 'COGNITIVE_PHASE_ID_CHARS',
                                            'default': 40,
                                            'type': 'integer',
                                            'minimum': 8,
                                            'maximum': 160,
                                            'description': prompts.CONFIG_TEXT['config.root.cognition.cognitive_phase_id_chars.description']},
               'cognitive_phase_title_chars': {'export': 'COGNITIVE_PHASE_TITLE_CHARS',
                                               'default': 180,
                                               'type': 'integer',
                                               'minimum': 20,
                                               'maximum': 1000,
                                               'description': prompts.CONFIG_TEXT['config.root.cognition.cognitive_phase_title_chars.description']},
               'cognitive_phase_evidence_chars': {'export': 'COGNITIVE_PHASE_EVIDENCE_CHARS',
                                                  'default': 130,
                                                  'type': 'integer',
                                                  'minimum': 20,
                                                  'maximum': 1000,
                                                  'description': prompts.CONFIG_TEXT['config.root.cognition.cognitive_phase_evidence_chars.description']}},
 'identity': {'identity_env_value_cap': {'export': 'IDENTITY_ENV_VALUE_CAP',
                                         'default': 60,
                                         'type': 'integer',
                                         'description': prompts.CONFIG_TEXT['config.root.identity.identity_env_value_cap.description']}},
 'split': {'split_max_tasks': {'export': 'SPLIT_MAX_TASKS',
                               'default': 4096,
                               'type': 'integer',
                               'minimum': 1,
                               'description': prompts.CONFIG_TEXT['config.root.split.split_max_tasks.description']},
           'split_max_files_per_task': {'export': 'SPLIT_MAX_FILES_PER_TASK',
                                        'default': 128,
                                        'type': 'integer',
                                        'minimum': 1,
                                        'maximum': 512,
                                        'description': prompts.CONFIG_TEXT['config.root.split.split_max_files_per_task.description']},
           'split_max_plan_bytes': {'export': 'SPLIT_MAX_PLAN_BYTES',
                                    'default': 2097152,
                                    'type': 'integer',
                                    'minimum': 16384,
                                    'maximum': 16777216,
                                    'description': prompts.CONFIG_TEXT['config.root.split.split_max_plan_bytes.description']},
           'split_max_queue_bytes': {'export': 'SPLIT_MAX_QUEUE_BYTES',
                                     'default': 8388608,
                                     'type': 'integer',
                                     'minimum': 32768,
                                     'maximum': 67108864,
                                     'description': prompts.CONFIG_TEXT['config.root.split.split_max_queue_bytes.description']},
           'split_default_max_attempts': {'export': 'SPLIT_DEFAULT_MAX_ATTEMPTS',
                                          'default': 2,
                                          'type': 'integer',
                                          'description': prompts.CONFIG_TEXT['config.root.split.split_default_max_attempts.description']},
           'split_max_attempts': {'export': 'SPLIT_MAX_ATTEMPTS',
                                  'default': 3,
                                  'type': 'integer',
                                  'description': prompts.CONFIG_TEXT['config.root.split.split_max_attempts.description']},
           'split_max_criteria': {'export': 'SPLIT_MAX_CRITERIA',
                                  'default': 20,
                                  'type': 'integer',
                                  'description': prompts.CONFIG_TEXT['config.root.split.split_max_criteria.description']},
           'split_max_text_chars': {'export': 'SPLIT_MAX_TEXT_CHARS',
                                    'default': 8000,
                                    'type': 'integer',
                                    'description': prompts.CONFIG_TEXT['config.root.split.split_max_text_chars.description']},
           'split_lock_timeout_s': {'export': 'SPLIT_LOCK_TIMEOUT_S',
                                    'default': 60.0,
                                    'type': 'number',
                                    'description': prompts.CONFIG_TEXT['config.root.split.split_lock_timeout_s.description']},
           'split_lock_poll_max_s': {'export': 'SPLIT_LOCK_POLL_MAX_S',
                                     'default': 0.2,
                                     'type': 'number',
                                     'description': prompts.CONFIG_TEXT['config.root.split.split_lock_poll_max_s.description']},
           'split_default_estimated_seconds': {'export': 'SPLIT_DEFAULT_ESTIMATED_SECONDS',
                                               'default': 60.0,
                                               'type': 'number',
                                               'minimum': 1.0,
                                               'maximum_from': 'SPLIT_MAX_ESTIMATED_SECONDS',
                                               'env': 'JINX_SPLIT_DEFAULT_ESTIMATED_SECONDS',
                                               'description': prompts.CONFIG_TEXT['config.root.split.split_default_estimated_seconds.description']},
           'split_max_estimated_seconds': {'export': 'SPLIT_MAX_ESTIMATED_SECONDS',
                                           'default': 604800.0,
                                           'type': 'number',
                                           'minimum': 1.0,
                                           'maximum': 2592000.0,
                                           'env': 'JINX_SPLIT_MAX_ESTIMATED_SECONDS',
                                           'description': prompts.CONFIG_TEXT['config.root.split.split_max_estimated_seconds.description']},
           'split_max_model_hint_chars': {'export': 'SPLIT_MAX_MODEL_HINT_CHARS',
                                          'default': 160,
                                          'type': 'integer',
                                          'minimum': 16,
                                          'maximum': 512,
                                          'env': 'JINX_SPLIT_MAX_MODEL_HINT_CHARS',
                                          'description': prompts.CONFIG_TEXT['config.root.split.split_max_model_hint_chars.description']},
           'split_max_report_files': {'export': 'SPLIT_MAX_REPORT_FILES',
                                      'default': 512,
                                      'type': 'integer',
                                      'minimum': 1,
                                      'maximum': 4096,
                                      'env': 'JINX_SPLIT_MAX_REPORT_FILES',
                                      'description': prompts.CONFIG_TEXT['config.root.split.split_max_report_files.description']},
           'split_dependency_results_limit': {'export': 'SPLIT_DEPENDENCY_RESULTS_LIMIT',
                                              'default': 16,
                                              'type': 'integer',
                                              'minimum': 1,
                                              'maximum': 128,
                                              'env': 'JINX_SPLIT_DEPENDENCY_RESULTS_LIMIT',
                                              'description': prompts.CONFIG_TEXT['config.root.split.split_dependency_results_limit.description']},
           'split_dependency_result_chars': {'export': 'SPLIT_DEPENDENCY_RESULT_CHARS',
                                             'default': 8000,
                                             'type': 'integer',
                                             'minimum': 1000,
                                             'maximum': 65536,
                                             'env': 'JINX_SPLIT_DEPENDENCY_RESULT_CHARS',
                                             'description': prompts.CONFIG_TEXT['config.root.split.split_dependency_result_chars.description']},
           'split_report_summary_chars': {'export': 'SPLIT_REPORT_SUMMARY_CHARS',
                                          'default': 2000,
                                          'type': 'integer',
                                          'minimum': 200,
                                          'maximum': 16000,
                                          'env': 'JINX_SPLIT_REPORT_SUMMARY_CHARS',
                                          'description': prompts.CONFIG_TEXT['config.root.split.split_report_summary_chars.description']},
           'split_report_item_chars': {'export': 'SPLIT_REPORT_ITEM_CHARS',
                                       'default': 1000,
                                       'type': 'integer',
                                       'minimum': 80,
                                       'maximum': 8000,
                                       'env': 'JINX_SPLIT_REPORT_ITEM_CHARS',
                                       'description': prompts.CONFIG_TEXT['config.root.split.split_report_item_chars.description']},
           'split_report_branch_chars': {'export': 'SPLIT_REPORT_BRANCH_CHARS',
                                         'default': 255,
                                         'type': 'integer',
                                         'minimum': 32,
                                         'maximum': 1024,
                                         'env': 'JINX_SPLIT_REPORT_BRANCH_CHARS',
                                         'description': prompts.CONFIG_TEXT['config.root.split.split_report_branch_chars.description']},
           'split_report_evidence_per_criterion': {'export': 'SPLIT_REPORT_EVIDENCE_PER_CRITERION',
                                                   'default': 8,
                                                   'type': 'integer',
                                                   'minimum': 1,
                                                   'maximum': 32,
                                                   'env': 'JINX_SPLIT_REPORT_EVIDENCE_PER_CRITERION',
                                                   'description': prompts.CONFIG_TEXT['config.root.split.split_report_evidence_per_criterion.description']},
           'split_status_detail_chars': {'export': 'SPLIT_STATUS_DETAIL_CHARS',
                                         'default': 400,
                                         'type': 'integer',
                                         'minimum': 80,
                                         'maximum': 2000,
                                         'env': 'JINX_SPLIT_STATUS_DETAIL_CHARS',
                                         'description': prompts.CONFIG_TEXT['config.root.split.split_status_detail_chars.description']},
           'split_review_reason_chars': {'export': 'SPLIT_REVIEW_REASON_CHARS',
                                         'default': 160,
                                         'type': 'integer',
                                         'minimum': 40,
                                         'maximum': 1000,
                                         'env': 'JINX_SPLIT_REVIEW_REASON_CHARS',
                                         'description': prompts.CONFIG_TEXT['config.root.split.split_review_reason_chars.description']},
           'split_plan_warning_task_count': {'export': 'SPLIT_PLAN_WARNING_TASK_COUNT',
                                             'default': 128,
                                             'type': 'integer',
                                             'minimum': 2,
                                             'maximum': 128,
                                             'env': 'JINX_SPLIT_PLAN_WARNING_TASK_COUNT',
                                             'description': prompts.CONFIG_TEXT['config.root.split.split_plan_warning_task_count.description']},
           'split_plan_warning_dependency_count': {'export': 'SPLIT_PLAN_WARNING_DEPENDENCY_COUNT',
                                                   'default': 16,
                                                   'type': 'integer',
                                                   'minimum': 2,
                                                   'maximum': 128,
                                                   'env': 'JINX_SPLIT_PLAN_WARNING_DEPENDENCY_COUNT',
                                                   'description': prompts.CONFIG_TEXT['config.root.split.split_plan_warning_dependency_count.description']},
           'split_plan_diagnostics_limit': {'export': 'SPLIT_PLAN_DIAGNOSTICS_LIMIT',
                                            'default': 64,
                                            'type': 'integer',
                                            'minimum': 1,
                                            'maximum': 512,
                                            'env': 'JINX_SPLIT_PLAN_DIAGNOSTICS_LIMIT',
                                            'description': prompts.CONFIG_TEXT['config.root.split.split_plan_diagnostics_limit.description']},
           'split_dependency_path_limit': {'export': 'SPLIT_DEPENDENCY_PATH_LIMIT',
                                           'default': 24,
                                           'type': 'integer',
                                           'minimum': 1,
                                           'maximum': 256,
                                           'env': 'JINX_SPLIT_DEPENDENCY_PATH_LIMIT',
                                           'description': prompts.CONFIG_TEXT['config.root.split.split_dependency_path_limit.description']},
           'split_dependency_path_chars': {'export': 'SPLIT_DEPENDENCY_PATH_CHARS',
                                           'default': 240,
                                           'type': 'integer',
                                           'minimum': 64,
                                           'maximum': 1024,
                                           'env': 'JINX_SPLIT_DEPENDENCY_PATH_CHARS',
                                           'description': prompts.CONFIG_TEXT['config.root.split.split_dependency_path_chars.description']},
           'split_dependency_note_limit': {'export': 'SPLIT_DEPENDENCY_NOTE_LIMIT',
                                           'default': 8,
                                           'type': 'integer',
                                           'minimum': 1,
                                           'maximum': 64,
                                           'env': 'JINX_SPLIT_DEPENDENCY_NOTE_LIMIT',
                                           'description': prompts.CONFIG_TEXT['config.root.split.split_dependency_note_limit.description']},
           'split_dependency_note_chars': {'export': 'SPLIT_DEPENDENCY_NOTE_CHARS',
                                           'default': 400,
                                           'type': 'integer',
                                           'minimum': 80,
                                           'maximum': 2000,
                                           'env': 'JINX_SPLIT_DEPENDENCY_NOTE_CHARS',
                                           'description': prompts.CONFIG_TEXT['config.root.split.split_dependency_note_chars.description']},
           'split_dependency_evidence_limit': {'export': 'SPLIT_DEPENDENCY_EVIDENCE_LIMIT',
                                               'default': 8,
                                               'type': 'integer',
                                               'minimum': 1,
                                               'maximum': 32,
                                               'env': 'JINX_SPLIT_DEPENDENCY_EVIDENCE_LIMIT',
                                               'description': prompts.CONFIG_TEXT['config.root.split.split_dependency_evidence_limit.description']},
           'split_workspace_root_chars': {
               'export': 'SPLIT_WORKSPACE_ROOT_CHARS',
               'default': 4096,
               'type': 'integer',
               'minimum': 256,
               'maximum': 16384,
               'env': 'JINX_SPLIT_WORKSPACE_ROOT_CHARS',
               'description': prompts.CONFIG_TEXT['config.root.split.split_workspace_root_chars.description'],
           },
           'split_unknown_fields_limit': {
               'export': 'SPLIT_UNKNOWN_FIELDS_LIMIT',
               'default': 8,
               'type': 'integer',
               'minimum': 1,
               'maximum': 32,
               'env': 'JINX_SPLIT_UNKNOWN_FIELDS_LIMIT',
               'description': prompts.CONFIG_TEXT['config.root.split.split_unknown_fields_limit.description'],
           },
           'split_acceptance_item_chars': {
               'export': 'SPLIT_ACCEPTANCE_ITEM_CHARS',
               'default': 1000,
               'type': 'integer',
               'minimum': 80,
               'maximum': 8000,
               'env': 'JINX_SPLIT_ACCEPTANCE_ITEM_CHARS',
               'description': prompts.CONFIG_TEXT['config.root.split.split_acceptance_item_chars.description'],
           },
           'split_task_id_display_chars': {
               'export': 'SPLIT_TASK_ID_DISPLAY_CHARS',
               'default': 80,
               'type': 'integer',
               'minimum': 16,
               'maximum': 256,
               'env': 'JINX_SPLIT_TASK_ID_DISPLAY_CHARS',
               'description': prompts.CONFIG_TEXT['config.root.split.split_task_id_display_chars.description']},
           },
 'swarm_metrics': {'swarm_metrics_event_max_bytes': {'export': 'SWARM_METRICS_EVENT_MAX_BYTES',
                                                    'default': 8192,
                                                    'type': 'integer',
                                                    'minimum': 512,
                                                    'maximum': 65536,
                                                    'env': 'JINX_SWARM_METRICS_EVENT_MAX_BYTES',
                                                    'description': prompts.CONFIG_TEXT['config.root.swarm_metrics.swarm_metrics_event_max_bytes.description']},
                   'swarm_metrics_log_max_bytes': {'export': 'SWARM_METRICS_LOG_MAX_BYTES',
                                                   'default': 2097152,
                                                   'type': 'integer',
                                                   'minimum': 65536,
                                                   'maximum': 67108864,
                                                   'env': 'JINX_SWARM_METRICS_LOG_MAX_BYTES',
                                                   'description': prompts.CONFIG_TEXT['config.root.swarm_metrics.swarm_metrics_log_max_bytes.description']},
                   'swarm_metrics_summary_max_events': {'export': 'SWARM_METRICS_SUMMARY_MAX_EVENTS',
                                                        'default': 20000,
                                                        'type': 'integer',
                                                        'minimum': 100,
                                                        'maximum': 500000,
                                                        'env': 'JINX_SWARM_METRICS_SUMMARY_MAX_EVENTS',
                                                        'description': prompts.CONFIG_TEXT['config.root.swarm_metrics.swarm_metrics_summary_max_events.description']},
                   'swarm_metrics_lock_timeout_s': {'export': 'SWARM_METRICS_LOCK_TIMEOUT_S',
                                                    'default': 2.0,
                                                    'type': 'number',
                                                    'minimum': 0.01,
                                                    'maximum': 30.0,
                                                    'env': 'JINX_SWARM_METRICS_LOCK_TIMEOUT_S',
                                                    'description': prompts.CONFIG_TEXT['config.root.swarm_metrics.swarm_metrics_lock_timeout_s.description']},
                   'swarm_metrics_backup_count': {'export': 'SWARM_METRICS_BACKUP_COUNT',
                                                  'default': 1,
                                                  'type': 'integer',
                                                  'minimum': 0,
                                                  'maximum': 5,
                                                  'env': 'JINX_SWARM_METRICS_BACKUP_COUNT',
                                                  'description': prompts.CONFIG_TEXT['config.root.swarm_metrics.swarm_metrics_backup_count.description']},
                   'swarm_metrics_max_fields': {'export': 'SWARM_METRICS_MAX_FIELDS',
                                               'default': 32,
                                               'type': 'integer',
                                               'minimum': 4,
                                               'maximum': 128,
                                               'env': 'JINX_SWARM_METRICS_MAX_FIELDS',
                                               'description': prompts.CONFIG_TEXT['config.root.swarm_metrics.swarm_metrics_max_fields.description']},
                   'swarm_metrics_field_name_chars': {'export': 'SWARM_METRICS_FIELD_NAME_CHARS',
                                                      'default': 48,
                                                      'type': 'integer',
                                                      'minimum': 8,
                                                      'maximum': 128,
                                                      'env': 'JINX_SWARM_METRICS_FIELD_NAME_CHARS',
                                                      'description': prompts.CONFIG_TEXT['config.root.swarm_metrics.swarm_metrics_field_name_chars.description']},
                   'swarm_metrics_string_chars': {'export': 'SWARM_METRICS_STRING_CHARS',
                                                  'default': 500,
                                                  'type': 'integer',
                                                  'minimum': 64,
                                                  'maximum': 4096,
                                                  'env': 'JINX_SWARM_METRICS_STRING_CHARS',
                                                  'description': prompts.CONFIG_TEXT['config.root.swarm_metrics.swarm_metrics_string_chars.description']},
                   'swarm_metrics_list_items': {'export': 'SWARM_METRICS_LIST_ITEMS',
                                                'default': 24,
                                                'type': 'integer',
                                                'minimum': 1,
                                                'maximum': 256,
                                                'env': 'JINX_SWARM_METRICS_LIST_ITEMS',
                                                'description': prompts.CONFIG_TEXT['config.root.swarm_metrics.swarm_metrics_list_items.description']},
                   'swarm_metrics_list_item_chars': {'export': 'SWARM_METRICS_LIST_ITEM_CHARS',
                                                    'default': 160,
                                                    'type': 'integer',
                                                    'minimum': 32,
                                                    'maximum': 1024,
                                                    'env': 'JINX_SWARM_METRICS_LIST_ITEM_CHARS',
                                                    'description': prompts.CONFIG_TEXT['config.root.swarm_metrics.swarm_metrics_list_item_chars.description']},
                   'swarm_metrics_max_cost_usd': {'export': 'SWARM_METRICS_MAX_COST_USD',
                                                  'default': 1000000.0,
                                                  'type': 'number',
                                                  'minimum': 1.0,
                                                  'maximum': 1000000000.0,
                                                  'env': 'JINX_SWARM_METRICS_MAX_COST_USD',
                                                  'description': prompts.CONFIG_TEXT['config.root.swarm_metrics.swarm_metrics_max_cost_usd.description']},
                   'swarm_metrics_max_duration_ms': {'export': 'SWARM_METRICS_MAX_DURATION_MS',
                                                     'default': 604800000,
                                                     'type': 'integer',
                                                     'minimum': 1000,
                                                     'maximum': 2592000000,
                                                     'env': 'JINX_SWARM_METRICS_MAX_DURATION_MS',
                                                     'description': prompts.CONFIG_TEXT['config.root.swarm_metrics.swarm_metrics_max_duration_ms.description']},
                   'swarm_metrics_max_token_count': {'export': 'SWARM_METRICS_MAX_TOKEN_COUNT',
                                                    'default': 1000000000000,
                                                    'type': 'integer',
                                                    'minimum': 1000,
                                                    'maximum': 1000000000000000,
                                                    'env': 'JINX_SWARM_METRICS_MAX_TOKEN_COUNT',
                                                    'description': prompts.CONFIG_TEXT['config.root.swarm_metrics.swarm_metrics_max_token_count.description']}},
 'reasoning': {'reasoning_compact_keep_scores': {'export': 'REASONING_COMPACT_KEEP_SCORES',
                                                 'default': 1,
                                                 'type': 'integer',
                                                 'description': prompts.CONFIG_TEXT['config.root.reasoning.reasoning_compact_keep_scores.description']},
               'reasoning_deadlock_abort_clusters': {'export': 'REASONING_DEADLOCK_ABORT_CLUSTERS',
                                                     'default': 3,
                                                     'type': 'integer',
                                                     'description': prompts.CONFIG_TEXT['config.root.reasoning.reasoning_deadlock_abort_clusters.description']},
               'approach_graph_similarity_threshold': {'export': 'APPROACH_GRAPH_SIMILARITY_THRESHOLD',
                                                       'default': 0.7,
                                                       'type': 'number',
                                                       'description': prompts.CONFIG_TEXT['config.root.reasoning.approach_graph_similarity_threshold.description']},
               'approach_text_similarity_threshold': {'export': 'APPROACH_TEXT_SIMILARITY_THRESHOLD',
                                                      'default': 0.88,
                                                      'type': 'number',
                                                      'description': prompts.CONFIG_TEXT['config.root.reasoning.approach_text_similarity_threshold.description']},
               'reasoning_min_checks_for_record': {'export': 'REASONING_MIN_CHECKS_FOR_RECORD',
                                                   'default': 2,
                                                   'type': 'integer',
                                                   'description': prompts.CONFIG_TEXT['config.root.reasoning.reasoning_min_checks_for_record.description']},
               'reasoning_max_names_in_note': {'export': 'REASONING_MAX_NAMES_IN_NOTE',
                                               'default': 4,
                                               'type': 'integer',
                                               'description': prompts.CONFIG_TEXT['config.root.reasoning.reasoning_max_names_in_note.description']},
               'reasoning_history_requirements': {'export': 'REASONING_HISTORY_REQUIREMENTS',
                                                  'default': 4,
                                                  'type': 'integer',
                                                  'description': prompts.CONFIG_TEXT['config.root.reasoning.reasoning_history_requirements.description']},
               'reasoning_history_entries_per_requirement': {'export': 'REASONING_HISTORY_ENTRIES_PER_REQUIREMENT',
                                                             'default': 6,
                                                             'type': 'integer',
                                                             'description': prompts.CONFIG_TEXT['config.root.reasoning.reasoning_history_entries_per_requirement.description']},
               'reasoning_plan_max_paths': {'export': 'REASONING_PLAN_MAX_PATHS',
                                            'default': 3,
                                            'type': 'integer',
                                            'description': prompts.CONFIG_TEXT['config.root.reasoning.reasoning_plan_max_paths.description']},
               'reasoning_citation_max_files': {'export': 'REASONING_CITATION_MAX_FILES',
                                                'default': 3,
                                                'type': 'integer',
                                                'description': prompts.CONFIG_TEXT['config.root.reasoning.reasoning_citation_max_files.description']},
               'reasoning_citation_max_citations': {'export': 'REASONING_CITATION_MAX_CITATIONS',
                                                    'default': 3,
                                                    'type': 'integer',
                                                    'description': prompts.CONFIG_TEXT['config.root.reasoning.reasoning_citation_max_citations.description']},
               'reasoning_max_note_chars': {'export': 'REASONING_MAX_NOTE_CHARS',
                                            'default': 1800,
                                            'type': 'integer',
                                            'description': prompts.CONFIG_TEXT['config.root.reasoning.reasoning_max_note_chars.description']},
               'reasoning_score_contradiction_window': {'export': 'REASONING_SCORE_CONTRADICTION_WINDOW',
                                                        'default': 3,
                                                        'type': 'integer',
                                                        'description': prompts.CONFIG_TEXT['config.root.reasoning.reasoning_score_contradiction_window.description']},
               'repeat_call_hard': {'export': 'REPEAT_CALL_HARD',
                                    'default': 5,
                                    'type': 'integer',
                                    'description': prompts.CONFIG_TEXT['config.root.reasoning.repeat_call_hard.description']}},
 'locks': {'lock_poll_interval_s': {'export': 'LOCK_POLL_INTERVAL_S',
                                    'default': 0.02,
                                    'type': 'number',
                                    'description': prompts.CONFIG_TEXT['config.root.locks.lock_poll_interval_s.description']}},
 'team': {'team_stalled_min_age_s': {'export': 'TEAM_STALLED_MIN_AGE_S',
                                     'default': 30.0,
                                     'type': 'number',
                                     'env': 'JINX_TEAM_STALLED_MIN_AGE_S',
                                     'minimum': 0.0,
                                     'description': prompts.CONFIG_TEXT['config.root.team.team_stalled_min_age_s.description']},
          'team_metadata_max_bytes': {'export': 'TEAM_METADATA_MAX_BYTES',
                                      'default': 1000000,
                                      'type': 'integer',
                                      'env': 'JINX_TEAM_METADATA_MAX_BYTES',
                                      'minimum': 1024,
                                      'maximum': 67108864,
                                      'description': prompts.CONFIG_TEXT['config.root.team.team_metadata_max_bytes.description']},
          'team_swarm_member_limit': {'export': 'TEAM_SWARM_MEMBER_LIMIT',
                                      'default': 32,
                                      'type': 'integer',
                                      'env': 'JINX_TEAM_SWARM_MEMBER_LIMIT',
                                      'minimum': 1,
                                      'maximum': 4096,
                                      'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_member_limit.description']},
          'team_supervisor_stale_s': {'export': 'TEAM_SUPERVISOR_STALE_S', 'default': 240.0, 'type': 'number', 'env': 'JINX_TEAM_SUPERVISOR_STALE_S', 'minimum': 30.0, 'maximum': 3600.0, 'description': prompts.CONFIG_TEXT['config.root.team.team_supervisor_stale_s.description']},
          'team_supervisor_poll_s': {'export': 'TEAM_SUPERVISOR_POLL_S', 'default': 3.0, 'type': 'number', 'env': 'JINX_TEAM_SUPERVISOR_POLL_S', 'minimum': 1.0, 'maximum': 30.0, 'description': prompts.CONFIG_TEXT['config.root.team.team_supervisor_poll_s.description']},
          'team_supervisor_terminal_grace_s': {'export': 'TEAM_SUPERVISOR_TERMINAL_GRACE_S', 'default': 45.0, 'type': 'number', 'env': 'JINX_TEAM_SUPERVISOR_TERMINAL_GRACE_S', 'minimum': 5.0, 'maximum': 600.0, 'description': prompts.CONFIG_TEXT['config.root.team.team_supervisor_terminal_grace_s.description']},
          'team_supervisor_grace_s': {'export': 'TEAM_SUPERVISOR_GRACE_S', 'default': 90.0, 'type': 'number', 'env': 'JINX_TEAM_SUPERVISOR_GRACE_S', 'minimum': 10.0, 'maximum': 900.0, 'description': prompts.CONFIG_TEXT['config.root.team.team_supervisor_grace_s.description']},
          'team_supervisor_repeat_limit': {'export': 'TEAM_SUPERVISOR_REPEAT_LIMIT', 'default': 8, 'type': 'integer', 'env': 'JINX_TEAM_SUPERVISOR_REPEAT_LIMIT', 'minimum': 3, 'maximum': 100, 'description': prompts.CONFIG_TEXT['config.root.team.team_supervisor_repeat_limit.description']},
          'team_supervisor_repair_after': {'export': 'TEAM_SUPERVISOR_REPAIR_AFTER', 'default': 2, 'type': 'integer', 'env': 'JINX_TEAM_SUPERVISOR_REPAIR_AFTER', 'minimum': 2, 'maximum': 8, 'description': prompts.CONFIG_TEXT['config.root.team.team_supervisor_repair_after.description']},
          'team_supervisor_loop_streak': {'export': 'TEAM_SUPERVISOR_LOOP_STREAK', 'default': 6, 'type': 'integer', 'env': 'JINX_TEAM_SUPERVISOR_LOOP_STREAK', 'minimum': 3, 'maximum': 100, 'description': prompts.CONFIG_TEXT['config.root.team.team_supervisor_loop_streak.description']},
          'team_supervisor_event_limit': {'export': 'TEAM_SUPERVISOR_EVENT_LIMIT', 'default': 128, 'type': 'integer', 'env': 'JINX_TEAM_SUPERVISOR_EVENT_LIMIT', 'minimum': 16, 'maximum': 2048, 'description': prompts.CONFIG_TEXT['config.root.team.team_supervisor_event_limit.description']},
          'team_swarm_task_limit': {'export': 'TEAM_SWARM_TASK_LIMIT',
                                    'default': 256,
                                    'type': 'integer',
                                    'env': 'JINX_TEAM_SWARM_TASK_LIMIT',
                                    'minimum': 5,
                                    'maximum': 4096,
                                    'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_task_limit.description']},
          'team_swarm_queue_limit': {'export': 'TEAM_SWARM_QUEUE_LIMIT',
                                     'default': 8,
                                     'type': 'integer',
                                     'env': 'JINX_TEAM_SWARM_QUEUE_LIMIT',
                                     'minimum': 1,
                                     'maximum': 128,
                                     'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_queue_limit.description']},
          'team_swarm_assignment_paths': {'export': 'TEAM_SWARM_ASSIGNMENT_PATHS',
                                          'default': 6,
                                          'type': 'integer',
                                          'minimum': 1,
                                          'maximum': 64,
                                          'env': 'JINX_TEAM_SWARM_ASSIGNMENT_PATHS',
                                          'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_assignment_paths.description']},
          'team_swarm_dependency_results': {'export': 'TEAM_SWARM_DEPENDENCY_RESULTS',
                                            'default': 2,
                                            'type': 'integer',
                                            'minimum': 1,
                                            'maximum': 16,
                                            'env': 'JINX_TEAM_SWARM_DEPENDENCY_RESULTS',
                                            'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_dependency_results.description']},
          'team_swarm_profile_chars': {'export': 'TEAM_SWARM_PROFILE_CHARS',
                                       'default': 140,
                                       'type': 'integer',
                                       'minimum': 40,
                                       'maximum': 1000,
                                       'env': 'JINX_TEAM_SWARM_PROFILE_CHARS',
                                       'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_profile_chars.description']},
          'team_swarm_assignment_context_chars': {'export': 'TEAM_SWARM_ASSIGNMENT_CONTEXT_CHARS',
                                                  'default': 180,
                                                  'type': 'integer',
                                                  'minimum': 40,
                                                  'maximum': 2000,
                                                  'env': 'JINX_TEAM_SWARM_ASSIGNMENT_CONTEXT_CHARS',
                                                  'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_assignment_context_chars.description']},
          'team_swarm_assignment_profile_chars': {'export': 'TEAM_SWARM_ASSIGNMENT_PROFILE_CHARS',
                                                  'default': 600,
                                                  'type': 'integer',
                                                  'minimum': 80,
                                                  'maximum': 4000,
                                                  'env': 'JINX_TEAM_SWARM_ASSIGNMENT_PROFILE_CHARS',
                                                  'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_assignment_profile_chars.description']},
          'team_swarm_model_hint_chars': {'export': 'TEAM_SWARM_MODEL_HINT_CHARS',
                                          'default': 160,
                                          'type': 'integer',
                                          'minimum': 16,
                                          'maximum': 512,
                                          'env': 'JINX_TEAM_SWARM_MODEL_HINT_CHARS',
                                          'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_model_hint_chars.description']},
          'team_swarm_dependency_handoffs': {'export': 'TEAM_SWARM_DEPENDENCY_HANDOFFS',
                                             'default': 8,
                                             'type': 'integer',
                                             'minimum': 1,
                                             'maximum': 32,
                                             'env': 'JINX_TEAM_SWARM_DEPENDENCY_HANDOFFS',
                                             'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_dependency_handoffs.description']},
          'team_swarm_retry_context_chars': {'export': 'TEAM_SWARM_RETRY_CONTEXT_CHARS',
                                             'default': 500,
                                             'type': 'integer',
                                             'minimum': 80,
                                             'maximum': 4000,
                                             'env': 'JINX_TEAM_SWARM_RETRY_CONTEXT_CHARS',
                                             'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_retry_context_chars.description']},
          'team_swarm_active_tasks_initial': {
              'export': 'TEAM_SWARM_ACTIVE_TASKS_INITIAL',
              'default': 4,
              'type': 'integer',
              'minimum': 1,
              'maximum': 64,
              'env': 'JINX_TEAM_SWARM_ACTIVE_TASKS_INITIAL',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_active_tasks_initial.description'],
          },
          'team_swarm_active_tasks_compact': {
              'export': 'TEAM_SWARM_ACTIVE_TASKS_COMPACT',
              'default': 2,
              'type': 'integer',
              'minimum': 1,
              'maximum': 32,
              'env': 'JINX_TEAM_SWARM_ACTIVE_TASKS_COMPACT',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_active_tasks_compact.description'],
          },
          'team_swarm_recent_outcomes_initial': {
              'export': 'TEAM_SWARM_RECENT_OUTCOMES_INITIAL',
              'default': 4,
              'type': 'integer',
              'minimum': 0,
              'maximum': 32,
              'env': 'JINX_TEAM_SWARM_RECENT_OUTCOMES_INITIAL',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_recent_outcomes_initial.description'],
          },
          'team_swarm_recent_outcomes_compact': {
              'export': 'TEAM_SWARM_RECENT_OUTCOMES_COMPACT',
              'default': 2,
              'type': 'integer',
              'minimum': 0,
              'maximum': 16,
              'env': 'JINX_TEAM_SWARM_RECENT_OUTCOMES_COMPACT',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_recent_outcomes_compact.description'],
          },
          'team_swarm_secondary_members': {
              'export': 'TEAM_SWARM_SECONDARY_MEMBERS',
              'default': 2,
              'type': 'integer',
              'minimum': 0,
              'maximum': 32,
              'env': 'JINX_TEAM_SWARM_SECONDARY_MEMBERS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_secondary_members.description'],
          },
          'team_swarm_compact_queue_count': {
              'export': 'TEAM_SWARM_COMPACT_QUEUE_COUNT',
              'default': 2,
              'type': 'integer',
              'minimum': 1,
              'maximum': 16,
              'env': 'JINX_TEAM_SWARM_COMPACT_QUEUE_COUNT',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_compact_queue_count.description'],
          },
          'team_swarm_file_sample_paths': {
              'export': 'TEAM_SWARM_FILE_SAMPLE_PATHS',
              'default': 12,
              'type': 'integer',
              'minimum': 1,
              'maximum': 128,
              'env': 'JINX_TEAM_SWARM_FILE_SAMPLE_PATHS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_file_sample_paths.description'],
          },
          'team_swarm_dependency_display': {
              'export': 'TEAM_SWARM_DEPENDENCY_DISPLAY',
              'default': 12,
              'type': 'integer',
              'minimum': 1,
              'maximum': 128,
              'env': 'JINX_TEAM_SWARM_DEPENDENCY_DISPLAY',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_dependency_display.description'],
          },
          'team_swarm_acceptance_compact': {
              'export': 'TEAM_SWARM_ACCEPTANCE_COMPACT',
              'default': 4,
              'type': 'integer',
              'minimum': 1,
              'maximum': 32,
              'env': 'JINX_TEAM_SWARM_ACCEPTANCE_COMPACT',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_acceptance_compact.description'],
          },
          'team_swarm_assignment_context_compact_chars': {
              'export': 'TEAM_SWARM_ASSIGNMENT_CONTEXT_COMPACT_CHARS',
              'default': 360,
              'type': 'integer',
              'minimum': 80,
              'maximum': 4000,
              'env': 'JINX_TEAM_SWARM_ASSIGNMENT_CONTEXT_COMPACT_CHARS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_assignment_context_compact_chars.description'],
          },
          'team_swarm_retry_context_compact_chars': {
              'export': 'TEAM_SWARM_RETRY_CONTEXT_COMPACT_CHARS',
              'default': 220,
              'type': 'integer',
              'minimum': 40,
              'maximum': 2000,
              'env': 'JINX_TEAM_SWARM_RETRY_CONTEXT_COMPACT_CHARS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_retry_context_compact_chars.description'],
          },
          'team_swarm_mission_compact_chars': {
              'export': 'TEAM_SWARM_MISSION_COMPACT_CHARS',
              'default': 180,
              'type': 'integer',
              'minimum': 40,
              'maximum': 2000,
              'env': 'JINX_TEAM_SWARM_MISSION_COMPACT_CHARS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_mission_compact_chars.description'],
          },
          'team_swarm_task_compact_chars': {
              'export': 'TEAM_SWARM_TASK_COMPACT_CHARS',
              'default': 140,
              'type': 'integer',
              'minimum': 40,
              'maximum': 2000,
              'env': 'JINX_TEAM_SWARM_TASK_COMPACT_CHARS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_task_compact_chars.description'],
          },
          'team_swarm_mission_min_chars': {
              'export': 'TEAM_SWARM_MISSION_MIN_CHARS',
              'default': 120,
              'type': 'integer',
              'minimum': 40,
              'maximum': 1000,
              'env': 'JINX_TEAM_SWARM_MISSION_MIN_CHARS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_mission_min_chars.description'],
          },
          'team_swarm_task_min_chars': {
              'export': 'TEAM_SWARM_TASK_MIN_CHARS',
              'default': 100,
              'type': 'integer',
              'minimum': 40,
              'maximum': 1000,
              'env': 'JINX_TEAM_SWARM_TASK_MIN_CHARS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_task_min_chars.description'],
          },
          'team_swarm_minimal_assignment_paths': {
              'export': 'TEAM_SWARM_MINIMAL_ASSIGNMENT_PATHS',
              'default': 3,
              'type': 'integer',
              'minimum': 1,
              'maximum': 32,
              'env': 'JINX_TEAM_SWARM_MINIMAL_ASSIGNMENT_PATHS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_minimal_assignment_paths.description'],
          },
          'team_swarm_plan_diagnostics_shown': {
              'export': 'TEAM_SWARM_PLAN_DIAGNOSTICS_SHOWN',
              'default': 8,
              'type': 'integer',
              'minimum': 1,
              'maximum': 64,
              'env': 'JINX_TEAM_SWARM_PLAN_DIAGNOSTICS_SHOWN',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_plan_diagnostics_shown.description'],
          },
          'team_swarm_review_files': {
              'export': 'TEAM_SWARM_REVIEW_FILES',
              'default': 12,
              'type': 'integer',
              'minimum': 1,
              'maximum': 128,
              'env': 'JINX_TEAM_SWARM_REVIEW_FILES',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_review_files.description'],
          },
          'team_swarm_review_criteria': {
              'export': 'TEAM_SWARM_REVIEW_CRITERIA',
              'default': 8,
              'type': 'integer',
              'minimum': 1,
              'maximum': 32,
              'env': 'JINX_TEAM_SWARM_REVIEW_CRITERIA',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_review_criteria.description'],
          },
          'team_swarm_review_evidence': {
              'export': 'TEAM_SWARM_REVIEW_EVIDENCE',
              'default': 2,
              'type': 'integer',
              'minimum': 1,
              'maximum': 16,
              'env': 'JINX_TEAM_SWARM_REVIEW_EVIDENCE',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_review_evidence.description'],
          },
          'team_swarm_review_tests': {
              'export': 'TEAM_SWARM_REVIEW_TESTS',
              'default': 6,
              'type': 'integer',
              'minimum': 1,
              'maximum': 32,
              'env': 'JINX_TEAM_SWARM_REVIEW_TESTS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_review_tests.description'],
          },
          'team_swarm_review_decisions': {
              'export': 'TEAM_SWARM_REVIEW_DECISIONS',
              'default': 4,
              'type': 'integer',
              'minimum': 0,
              'maximum': 32,
              'env': 'JINX_TEAM_SWARM_REVIEW_DECISIONS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_review_decisions.description'],
          },
          'team_swarm_review_unresolved': {
              'export': 'TEAM_SWARM_REVIEW_UNRESOLVED',
              'default': 6,
              'type': 'integer',
              'minimum': 0,
              'maximum': 32,
              'env': 'JINX_TEAM_SWARM_REVIEW_UNRESOLVED',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_review_unresolved.description'],
          },
          'team_swarm_review_artifacts': {
              'export': 'TEAM_SWARM_REVIEW_ARTIFACTS',
              'default': 8,
              'type': 'integer',
              'minimum': 0,
              'maximum': 64,
              'env': 'JINX_TEAM_SWARM_REVIEW_ARTIFACTS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_review_artifacts.description'],
          },
          'team_swarm_review_scope_violations': {
              'export': 'TEAM_SWARM_REVIEW_SCOPE_VIOLATIONS',
              'default': 8,
              'type': 'integer',
              'minimum': 0,
              'maximum': 64,
              'env': 'JINX_TEAM_SWARM_REVIEW_SCOPE_VIOLATIONS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_review_scope_violations.description'],
          },
          'team_swarm_review_text_chars': {
              'export': 'TEAM_SWARM_REVIEW_TEXT_CHARS',
              'default': 180,
              'type': 'integer',
              'minimum': 40,
              'maximum': 2000,
              'env': 'JINX_TEAM_SWARM_REVIEW_TEXT_CHARS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_review_text_chars.description'],
          },
          'team_swarm_review_criterion_chars': {
              'export': 'TEAM_SWARM_REVIEW_CRITERION_CHARS',
              'default': 120,
              'type': 'integer',
              'minimum': 40,
              'maximum': 1000,
              'env': 'JINX_TEAM_SWARM_REVIEW_CRITERION_CHARS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_review_criterion_chars.description'],
          },
          'team_swarm_review_evidence_chars': {
              'export': 'TEAM_SWARM_REVIEW_EVIDENCE_CHARS',
              'default': 160,
              'type': 'integer',
              'minimum': 40,
              'maximum': 1000,
              'env': 'JINX_TEAM_SWARM_REVIEW_EVIDENCE_CHARS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_review_evidence_chars.description'],
          },
          'team_swarm_review_command_chars': {
              'export': 'TEAM_SWARM_REVIEW_COMMAND_CHARS',
              'default': 140,
              'type': 'integer',
              'minimum': 40,
              'maximum': 1000,
              'env': 'JINX_TEAM_SWARM_REVIEW_COMMAND_CHARS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_review_command_chars.description'],
          },
          'team_swarm_review_commit_chars': {
              'export': 'TEAM_SWARM_REVIEW_COMMIT_CHARS',
              'default': 80,
              'type': 'integer',
              'minimum': 40,
              'maximum': 256,
              'env': 'JINX_TEAM_SWARM_REVIEW_COMMIT_CHARS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_review_commit_chars.description'],
          },
          'team_swarm_review_workspace_chars': {
              'export': 'TEAM_SWARM_REVIEW_WORKSPACE_CHARS',
              'default': 320,
              'type': 'integer',
              'minimum': 80,
              'maximum': 4096,
              'env': 'JINX_TEAM_SWARM_REVIEW_WORKSPACE_CHARS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_review_workspace_chars.description'],
          },
          'team_swarm_member_read_paths': {
              'export': 'TEAM_SWARM_MEMBER_READ_PATHS',
              'default': 4,
              'type': 'integer',
              'minimum': 1,
              'maximum': 32,
              'env': 'JINX_TEAM_SWARM_MEMBER_READ_PATHS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_member_read_paths.description'],
          },
          'team_swarm_member_write_paths': {
              'export': 'TEAM_SWARM_MEMBER_WRITE_PATHS',
              'default': 5,
              'type': 'integer',
              'minimum': 1,
              'maximum': 32,
              'env': 'JINX_TEAM_SWARM_MEMBER_WRITE_PATHS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_member_write_paths.description'],
          },
          'team_swarm_member_changed_paths': {
              'export': 'TEAM_SWARM_MEMBER_CHANGED_PATHS',
              'default': 4,
              'type': 'integer',
              'minimum': 1,
              'maximum': 32,
              'env': 'JINX_TEAM_SWARM_MEMBER_CHANGED_PATHS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_member_changed_paths.description'],
          },
          'team_swarm_member_task_chars': {
              'export': 'TEAM_SWARM_MEMBER_TASK_CHARS',
              'default': 140,
              'type': 'integer',
              'minimum': 40,
              'maximum': 2000,
              'env': 'JINX_TEAM_SWARM_MEMBER_TASK_CHARS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_member_task_chars.description'],
          },
          'team_swarm_member_doing_chars': {
              'export': 'TEAM_SWARM_MEMBER_DOING_CHARS',
              'default': 100,
              'type': 'integer',
              'minimum': 40,
              'maximum': 1000,
              'env': 'JINX_TEAM_SWARM_MEMBER_DOING_CHARS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_member_doing_chars.description'],
          },
          'team_swarm_own_task_chars': {
              'export': 'TEAM_SWARM_OWN_TASK_CHARS',
              'default': 180,
              'type': 'integer',
              'minimum': 40,
              'maximum': 2000,
              'env': 'JINX_TEAM_SWARM_OWN_TASK_CHARS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_own_task_chars.description'],
          },
          'team_swarm_own_context_chars': {
              'export': 'TEAM_SWARM_OWN_CONTEXT_CHARS',
              'default': 700,
              'type': 'integer',
              'minimum': 80,
              'maximum': 4000,
              'env': 'JINX_TEAM_SWARM_OWN_CONTEXT_CHARS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_own_context_chars.description'],
          },
          'team_swarm_acceptance_context_items': {
              'export': 'TEAM_SWARM_ACCEPTANCE_CONTEXT_ITEMS',
              'default': 6,
              'type': 'integer',
              'minimum': 1,
              'maximum': 32,
              'env': 'JINX_TEAM_SWARM_ACCEPTANCE_CONTEXT_ITEMS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_acceptance_context_items.description'],
          },
          'team_swarm_acceptance_context_chars': {
              'export': 'TEAM_SWARM_ACCEPTANCE_CONTEXT_CHARS',
              'default': 180,
              'type': 'integer',
              'minimum': 40,
              'maximum': 1000,
              'env': 'JINX_TEAM_SWARM_ACCEPTANCE_CONTEXT_CHARS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_acceptance_context_chars.description'],
          },
          'team_swarm_mission_chars': {
              'export': 'TEAM_SWARM_MISSION_CHARS',
              'default': 220,
              'type': 'integer',
              'minimum': 40,
              'maximum': 4000,
              'env': 'JINX_TEAM_SWARM_MISSION_CHARS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_mission_chars.description'],
          },
          'team_swarm_retry_context_min_chars': {
              'export': 'TEAM_SWARM_RETRY_CONTEXT_MIN_CHARS',
              'default': 100,
              'type': 'integer',
              'minimum': 40,
              'maximum': 1000,
              'env': 'JINX_TEAM_SWARM_RETRY_CONTEXT_MIN_CHARS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_retry_context_min_chars.description'],
          },
          'team_swarm_task_preview_chars': {
              'export': 'TEAM_SWARM_TASK_PREVIEW_CHARS',
              'default': 110,
              'type': 'integer',
              'minimum': 40,
              'maximum': 1000,
              'env': 'JINX_TEAM_SWARM_TASK_PREVIEW_CHARS',
              'description': prompts.CONFIG_TEXT['config.root.team.team_swarm_task_preview_chars.description'],
          },
          'team_max_out_chars': {'export': 'TEAM_MAX_OUT_CHARS',
                                 'default': 12000,
                                 'type': 'integer',
                                 'description': prompts.CONFIG_TEXT['config.root.team.team_max_out_chars.description']},
          'team_max_full_chars': {'export': 'TEAM_MAX_FULL_CHARS',
                                  'default': 400000,
                                  'type': 'integer',
                                  'description': prompts.CONFIG_TEXT['config.root.team.team_max_full_chars.description']},
          'team_diff_lines': {'export': 'TEAM_DIFF_LINES',
                              'default': 160,
                              'type': 'integer',
                              'description': prompts.CONFIG_TEXT['config.root.team.team_diff_lines.description']},
          'team_file_diff_lines': {'export': 'TEAM_FILE_DIFF_LINES',
                                   'default': 80,
                                   'type': 'integer',
                                   'description': prompts.CONFIG_TEXT['config.root.team.team_file_diff_lines.description']},
          'team_diff_rounds': {'export': 'TEAM_DIFF_ROUNDS',
                               'default': 3,
                               'type': 'integer',
                               'description': prompts.CONFIG_TEXT['config.root.team.team_diff_rounds.description']},
          'team_rounds_shown': {'export': 'TEAM_ROUNDS_SHOWN',
                                'default': 8,
                                'type': 'integer',
                                'description': prompts.CONFIG_TEXT['config.root.team.team_rounds_shown.description']},
          'team_list_shown': {'export': 'TEAM_LIST_SHOWN',
                              'default': 12,
                              'type': 'integer',
                              'description': prompts.CONFIG_TEXT['config.root.team.team_list_shown.description']},
          'team_synchronize_bytes': {'export': 'TEAM_SYNCHRONIZE_BYTES',
                                     'default': 1048576,
                                     'type': 'integer',
                                     'description': prompts.CONFIG_TEXT['config.root.team.team_synchronize_bytes.description']},
          'team_max_file_bytes': {'export': 'TEAM_MAX_FILE_BYTES',
                                  'default': 400000,
                                  'type': 'integer',
                                  'description': prompts.CONFIG_TEXT['config.root.team.team_max_file_bytes.description']},
          'team_max_patch_bytes': {'export': 'TEAM_MAX_PATCH_BYTES',
                                   'default': 5000000,
                                   'type': 'integer',
                                   'description': prompts.CONFIG_TEXT['config.root.team.team_max_patch_bytes.description']}},
 'install': {'install_command_timeout_s': {'export': 'INSTALL_COMMAND_TIMEOUT_S',
                                           'default': 120,
                                           'type': 'integer',
                                           'env': 'JINX_INSTALL_COMMAND_TIMEOUT_S',
                                           'minimum': 1,
                                           'maximum': 900,
                                           'description': prompts.CONFIG_TEXT['config.root.install.install_command_timeout_s.description']},
             'install_lock_timeout_s': {'export': 'INSTALL_LOCK_TIMEOUT_S',
                                        'default': 180,
                                        'type': 'integer',
                                        'env': 'JINX_INSTALL_LOCK_TIMEOUT_S',
                                        'minimum': 1,
                                        'maximum': 900,
                                        'description': prompts.CONFIG_TEXT['config.root.install.install_lock_timeout_s.description']}}}


AGENT_DIR = Path(__file__).resolve().parent.parent.parent
PACKAGE_DIR = Path(__file__).resolve().parent
_ROOT_FIELDS = frozenset(("schema_version", "format", "description"))
_ENTRY_FIELDS = frozenset((
    "export", "default", "default_from", "derive_from", "derive", "suffix",
    "type", "base", "env", "env_cast", "minimum", "maximum",
    "minimum_from", "maximum_from", "strip", "description",
))
_TYPES = frozenset((
    "integer", "number", "boolean", "string", "path", "optional_integer",
    "mapping", "tuple",
))
_FALSE_WORDS = frozenset(("0", "false", "no", "off", "disabled"))
_TRUE_WORDS = frozenset(("1", "true", "yes", "on", "enabled"))


def _is_finite_number(value: Any) -> bool:
    """Return whether an integer/float can be represented as a finite runtime number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, TypeError, ValueError):
        return False


_MAPPING_NUMBER_SETTINGS = frozenset({
    "knowledge.knowledge_predicate_weights",
    "knowledge.knowledge_status_boosts",
    "scoped_lessons.scoped_lesson_priority",
})
_TUPLE_WEIGHT_SETTINGS = frozenset({"knowledge.knowledge_field_weights"})


def _validate_structured_default(path: str, kind: str, value: Any) -> None:
    """Validate the inner shape consumed by runtime code for structured settings.

    Mapping/tuple as an outer Python type is not enough: ranking code consumes
    these values as string-to-number maps and (field, weight) pairs. Rejecting a
    malformed inner shape here keeps an otherwise valid YAML edit from crashing
    a later transition after the configuration has already been accepted.
    """
    if path in _MAPPING_NUMBER_SETTINGS:
        if kind != "mapping" or not isinstance(value, dict):
            raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_must_be_a_mapping'] % path)
        for key, weight in value.items():
            if not isinstance(key, str) or not key.strip():
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_mapping_keys_must_be_non_empty_strings'] % path)
            if not _is_finite_number(weight):
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_mapping_values_must_be_finite_numbers'] % path)
    elif path in _TUPLE_WEIGHT_SETTINGS:
        if kind != "tuple" or not isinstance(value, (list, tuple)):
            raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_must_be_a_sequence_of_field_weights'] % path)
        seen: set[str] = set()
        for index, item in enumerate(value):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_item_d_must_be_a_field_weight_pair'] % (path, index))
            field_name, weight = item
            if not isinstance(field_name, str) or not field_name.strip():
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_field_names_must_be_non_empty_strings'] % path)
            if field_name in seen:
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_duplicate_field_name_s'] % (path, field_name))
            if not _is_finite_number(weight):
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_weights_must_be_finite_numbers'] % path)
            seen.add(field_name)


def _flatten_specs(document: Mapping[str, Any]) -> dict[str, tuple[str, dict]]:
    specs: dict[str, tuple[str, dict]] = {}
    exports: set[str] = set()
    environment_names: set[str] = set()
    for group, values in document.items():
        if group in _ROOT_FIELDS:
            continue
        if not isinstance(group, str) or not group.isidentifier() or group.lower() != group:
            raise PackageDataError(errors.ERROR_MESSAGES['config.config_group_names_must_be_lowercase_identifiers'])
        if not isinstance(values, dict):
            raise PackageDataError(errors.ERROR_MESSAGES['config.config_group_s_must_be_a_mapping'] % group)
        for key, spec in values.items():
            if not isinstance(key, str) or not key.isidentifier() or key.lower() != key:
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_names_must_be_lowercase_identifiers'])
            path = "%s.%s" % (group, key)
            if not isinstance(spec, dict):
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_must_be_a_mapping'] % path)
            export = spec.get("export")
            if not isinstance(export, str) or not export.isidentifier() or not export.isupper():
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_an_invalid_export_name'] % path)
            if export in exports:
                raise PackageDataError(errors.ERROR_MESSAGES['config.duplicate_config_export_s'] % export)
            exports.add(export)
            unknown = set(spec) - _ENTRY_FIELDS
            if unknown:
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_unknown_fields_s'] % (path, ", ".join(sorted(unknown))))
            kind = spec.get("type")
            if not isinstance(kind, str) or kind not in _TYPES:
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_an_unsupported_type'] % path)
            env_name = spec.get("env")
            if "env" in spec:
                if not isinstance(env_name, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", env_name):
                    raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_an_invalid_environment_variable_name'] % path)
                if env_name in environment_names:
                    raise PackageDataError(errors.ERROR_MESSAGES['config.duplicate_config_environment_variable_s'] % env_name)
                environment_names.add(env_name)
            env_cast = spec.get("env_cast")
            if "env_cast" in spec:
                if env_cast not in ("boolean", "float_to_integer"):
                    raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_an_unsupported_environment_cast'] % path)
                if "env" not in spec:
                    raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_an_environment_cast_without_an_enviro'] % path)
                if env_cast == "boolean" and kind != "boolean":
                    raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_boolean_environment_cast_requires_boolean'] % path)
                if env_cast == "float_to_integer" and kind != "integer":
                    raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_float_to_integer_cast_requires_integer_ty'] % path)
            if "strip" in spec and (kind != "string" or type(spec["strip"]) is not bool):
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_strip_must_be_a_boolean_on_a_string_setti'] % path)
            if "base" in spec and (kind != "path" or spec["base"] not in ("agent", "package")):
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_an_invalid_path_base'] % path)
            if kind == "path" and "default" in spec and "base" not in spec:
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_path_setting_s_needs_a_base'] % path)
            if "derive" in spec and ("derive_from" not in spec or kind != "path" or spec["derive"] != "sibling_archive"):
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_an_unsupported_path_derivation'] % path)
            if "suffix" in spec:
                suffix = spec["suffix"]
                if ("derive" not in spec or not isinstance(suffix, str) or not suffix
                    or "/" in suffix or "\\" in suffix or "\x00" in suffix):
                    raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_an_invalid_derived_path_suffix'] % path)
            for reference_field in ("default_from", "derive_from", "minimum_from", "maximum_from"):
                if reference_field in spec:
                    reference = spec[reference_field]
                    if not isinstance(reference, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", reference):
                        raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_an_invalid_s_reference'] % (path, reference_field))
            if kind in ("integer", "optional_integer"):
                for field in ("minimum", "maximum"):
                    if field in spec and spec[field] is not None and type(spec[field]) is not int:
                        raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_s_must_be_an_integer'] % (path, field))
            elif kind != "number" and any(field in spec for field in ("minimum", "maximum")):
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_uses_numeric_bounds_on_a_non_numeric_type'] % path)
            if kind in ("mapping", "tuple") and "env" in spec:
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_cannot_use_environment_overrides_for_this'] % path)
            if not isinstance(spec.get("description"), str) or not spec["description"].strip():
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_needs_a_short_description'] % path)
            for field in ("minimum", "maximum"):
                bound = spec.get(field)
                if bound is not None and not _is_finite_number(bound):
                    raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_an_invalid_s_bound'] % (path, field))
            low, high = spec.get("minimum"), spec.get("maximum")
            if low is not None and high is not None and low > high:
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_inverted_runtime_bounds'] % path)
            if "default" in spec and kind in ("mapping", "tuple"):
                _validate_structured_default(path, kind, spec["default"])
            if not any(field in spec for field in ("default", "default_from", "derive_from")):
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_no_default'] % path)
            if sum(field in spec for field in ("default", "default_from", "derive_from")) != 1:
                raise PackageDataError(errors.ERROR_MESSAGES['config.config_setting_s_has_conflicting_default_sources'] % path)
            specs[path] = (export, spec)
    return specs


def _to_tuple(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_to_tuple(item) for item in value)
    if isinstance(value, dict):
        return {key: _to_tuple(item) for key, item in value.items()}
    return value


def _expect_type(value: Any, kind: str, path: str) -> Any:
    if kind == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise PackageDataError(errors.ERROR_MESSAGES['config.s_must_be_an_integer'] % path)
        return value
    if kind == "number":
        if not _is_finite_number(value):
            raise PackageDataError(errors.ERROR_MESSAGES['config.s_must_be_a_finite_number'] % path)
        return float(value)
    if kind == "boolean":
        if not isinstance(value, bool):
            raise PackageDataError(errors.ERROR_MESSAGES['config.s_must_be_a_boolean'] % path)
        return value
    if kind == "string":
        if not isinstance(value, str):
            raise PackageDataError(errors.ERROR_MESSAGES['config.s_must_be_a_string'] % path)
        return value
    if kind == "path":
        if not isinstance(value, (str, Path)):
            raise PackageDataError(errors.ERROR_MESSAGES['config.s_must_be_a_path_string'] % path)
        result = Path(value)
        if "\x00" in str(result):
            raise PackageDataError(errors.ERROR_MESSAGES['config.s_cannot_contain_a_nul_character'] % path)
        return result
    if kind == "optional_integer":
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise PackageDataError(errors.ERROR_MESSAGES['config.s_must_be_an_integer_or_null'] % path)
        return value
    if kind == "mapping":
        if not isinstance(value, dict):
            raise PackageDataError(errors.ERROR_MESSAGES['config.s_must_be_a_mapping'] % path)
        return copy.deepcopy(value)
    if kind == "tuple":
        if not isinstance(value, (list, tuple)):
            raise PackageDataError(errors.ERROR_MESSAGES['config.s_must_be_a_yaml_sequence'] % path)
        return _to_tuple(copy.deepcopy(value))
    raise PackageDataError(errors.ERROR_MESSAGES['config.unsupported_type_s_for_s'] % (kind, path))


def _parse_boolean(raw: str) -> Optional[bool]:
    value = str(raw).strip().lower()
    if value in _TRUE_WORDS:
        return True
    if value in _FALSE_WORDS:
        return False
    return None


def _parse_env(raw: str, spec: Mapping[str, Any], export: str) -> Any:
    if not isinstance(raw, str):
        raise ValueError((errors.ERROR_MESSAGES['config.environment_override_for_s_must_be_text'] % export))
    kind = spec["type"]
    cast = spec.get("env_cast")
    if kind == "boolean" or cast == "boolean":
        return _parse_boolean(raw)
    if kind == "integer":
        if cast == "float_to_integer":
            return int(float(raw))
        return int(raw)
    if kind == "number":
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(errors.ERROR_MESSAGES['config.non_finite_number'])
        return value
    if kind == "optional_integer":
        return None if raw.strip().lower() in ("", "none", "null") else int(raw)
    if kind == "string":
        return raw.strip() if spec.get("strip") else raw
    if kind == "path":
        return Path(raw)
    raise ValueError((errors.ERROR_MESSAGES['config.environment_override_is_not_supported_for_s'] % export))


def _check_bounds(value: Any, spec: Mapping[str, Any], export: str, values: Mapping[str, Any]) -> Any:
    def referenced_bound(field: str) -> Optional[float | int]:
        reference = spec.get(field)
        if not reference:
            return None
        bound = values.get(reference)
        if isinstance(bound, bool) or not isinstance(bound, (int, float)):
            raise PackageDataError(errors.ERROR_MESSAGES['config.s_references_a_non_numeric_s_value'] % (export, field))
        if not _is_finite_number(bound):
            raise PackageDataError(errors.ERROR_MESSAGES['config.s_references_a_non_finite_s_value'] % (export, field))
        return bound

    minimum = spec.get("minimum")
    maximum = spec.get("maximum")
    dynamic_min = referenced_bound("minimum_from")
    dynamic_max = referenced_bound("maximum_from")
    if dynamic_min is not None:
        minimum = dynamic_min if minimum is None else max(minimum, dynamic_min)
    if dynamic_max is not None:
        maximum = dynamic_max if maximum is None else min(maximum, dynamic_max)
    if minimum is not None and maximum is not None and minimum > maximum:
        raise PackageDataError(errors.ERROR_MESSAGES['config.s_has_inverted_resolved_bounds'] % export)
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    if isinstance(value, float) and not math.isfinite(value):
        raise PackageDataError(errors.ERROR_MESSAGES['config.s_must_be_a_finite_number_before_bounds_are_applied'] % export)
    if minimum is not None:
        value = max(minimum, value)
    if maximum is not None:
        value = min(maximum, value)
    return value


def _resolve_path(value: Any, spec: Mapping[str, Any], export: str) -> Path:
    """Resolve relative path settings against their declared stable root."""
    path = _expect_type(value, "path", export)
    base = spec.get("base")
    root = AGENT_DIR if base == "agent" else PACKAGE_DIR if base == "package" else None
    if root is None:
        raise PackageDataError(errors.ERROR_MESSAGES['config.path_setting_s_needs_base_agent_or_base_package'] % export)
    return path if path.is_absolute() else root / path


def _default_value(spec: Mapping[str, Any], export: str, values: Mapping[str, Any]) -> Any:
    if "default_from" in spec:
        return _expect_type(values[spec["default_from"]], spec["type"], export)
    if "derive_from" in spec:
        source = values[spec["derive_from"]]
        if spec.get("derive") == "sibling_archive":
            return source.with_name(source.stem + spec.get("suffix", ".archive.yaml"))
        raise PackageDataError(errors.ERROR_MESSAGES['config.unsupported_derived_default_for_s'] % export)
    value = _expect_type(spec["default"], spec["type"], export)
    return _resolve_path(value, spec, export) if spec["type"] == "path" else value


def _load_document(document: Mapping[str, Any], environ: Mapping[str, str]) -> dict[str, Any]:
    if document.get("format") != "jinx-config" or type(document.get("schema_version")) is not int or document.get("schema_version") != 1:
        raise PackageDataError(errors.ERROR_MESSAGES['config.unsupported_jinx_config_format_or_schema'])
    if set(document) - (_ROOT_FIELDS | {key for key, value in document.items() if isinstance(value, dict)}):
        raise PackageDataError(errors.ERROR_MESSAGES['config.jinx_config_contains_an_unknown_root_field'])
    if not isinstance(document.get("description"), str) or not document["description"].strip():
        raise PackageDataError(errors.ERROR_MESSAGES['config.jinx_config_needs_a_description'])
    specs = _flatten_specs(document)
    # Defaults with references are ordered after the settings they depend on.
    values: dict[str, Any] = {}
    pending = dict(specs)
    while pending:
        progressed = False
        for path, (export, spec) in list(pending.items()):
            dependencies = [spec.get(key) for key in ("default_from", "derive_from", "minimum_from", "maximum_from") if spec.get(key)]
            if any(dependency not in values for dependency in dependencies):
                continue
            value = _default_value(spec, export, values)
            env_name = spec.get("env")
            if env_name and env_name in environ:
                try:
                    parsed = _parse_env(environ[env_name], spec, export)
                    if parsed is not None or spec["type"] == "optional_integer":
                        value = parsed
                except (TypeError, ValueError, OverflowError):
                    pass  # Preserve the last known-safe YAML default on malformed operator input.
            if spec["type"] == "string" and spec.get("strip"):
                value = value.strip()
            value = _check_bounds(value, spec, export, values)
            value = _expect_type(value, spec["type"], export)
            if spec["type"] == "path":
                value = _resolve_path(value, spec, export)
            values[export] = value
            pending.pop(path)
            progressed = True
        if not progressed:
            unresolved = ", ".join(pending)
            raise PackageDataError(errors.ERROR_MESSAGES['config.config_defaults_contain_an_unknown_reference_or_cycle_s'] % unresolved)
    values["AGENT_DIR"] = AGENT_DIR
    return values


def load_config(environ: Optional[Mapping[str, str]] = None) -> dict[str, Any]:
    """Load the code-owned engine defaults with operator environment overrides.

    ``config.yaml`` is a free-form, per-session task profile, not an engine
    settings file. Runtime invariants therefore cannot be replaced by loading
    a task profile or a project-local YAML document.
    """
    return _load_document(
        copy.deepcopy(DEFAULT_CONFIG_DOCUMENT),
        os.environ if environ is None else environ,
    )





# Stable Python exports consumed throughout JINX. The source is DEFAULT_CONFIG_DOCUMENT in this module.
CONFIG_VALUES = load_config()
globals().update(CONFIG_VALUES)
