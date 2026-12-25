# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Compatibility shim for the retired automatic helper handoff.

New workers are represented exclusively by tasks in the root coordinator's
durable split DAG. This module intentionally creates no sessions.
"""
from typing import Any, Optional


def handoff(ctx: Any) -> Optional[str]:
    """Retain the old call site without spawning hidden helper sessions."""
    return None


def hold(ctx: Any) -> Optional[str]:
    """Backward-compatible alias for the disabled automatic helper handoff."""
    return handoff(ctx)
