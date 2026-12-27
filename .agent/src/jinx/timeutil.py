# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Canonical UTC timestamp formatting for persisted JINX metadata."""

from __future__ import annotations

from datetime import datetime, timezone
import math

from . import errors, prompts


def format_utc_iso(value: datetime, timespec: str = "seconds") -> str:
    """Format a datetime as ISO-8601 UTC text ending in ``Z``.

    Naive values are treated as UTC to match JINX's persisted timestamp contract.
    """
    if not isinstance(value, datetime):
        raise TypeError(errors.ERROR_MESSAGES['timeutil.value_must_be_a_datetime'])
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    else:
        value = value.astimezone(timezone.utc)
    return value.isoformat(timespec=timespec).replace("+00:00", "Z")


def utc_now_iso(timespec: str = "seconds") -> str:
    """Return the current UTC time as an ISO-8601 string ending in ``Z``."""
    return format_utc_iso(datetime.now(timezone.utc), timespec=timespec)


def utc_timestamp_iso(timestamp: float, timespec: str = "auto") -> str:
    """Format a Unix timestamp as ISO-8601 UTC text.

    ``auto`` preserves datetime's prior default precision: fractional seconds are
    included only when present. ``seconds`` produces the compact mail format.
    """
    if isinstance(timestamp, bool):
        raise ValueError(errors.ERROR_MESSAGES['timeutil.timestamp_must_be_a_finite_number'])
    try:
        stamp = float(timestamp)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(errors.ERROR_MESSAGES['timeutil.timestamp_must_be_a_finite_number']) from exc
    if not math.isfinite(stamp):
        raise ValueError(errors.ERROR_MESSAGES['timeutil.timestamp_must_be_a_finite_number'])
    try:
        value = datetime.fromtimestamp(stamp, timezone.utc)
    except (OSError, OverflowError, ValueError) as exc:
        raise ValueError(errors.ERROR_MESSAGES['timeutil.timestamp_out_of_range']) from exc
    return format_utc_iso(value, timespec=timespec)
