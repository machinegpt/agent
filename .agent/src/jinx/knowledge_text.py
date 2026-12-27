# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Unicode normalization and lightweight text utilities for shared knowledge.

Kept separate from the store and search ranking so data validation, mutations,
and retrieval use one canonical normalization contract.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timezone
from typing import Any, List

from .config import KNOWLEDGE_SLUG_MAX_CHARS


def _norm(value: Any) -> str:
    """Case/punctuation/whitespace-insensitive text for matching and duplicate checks."""
    lowered = str(value or "").casefold()
    stripped = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in lowered)
    return " ".join(stripped.split())


def _slug(value: Any, limit: int = KNOWLEDGE_SLUG_MAX_CHARS) -> str:
    text = _norm(value).replace(" ", "_")
    text = re.sub(r"[^0-9a-zа-яё_]+", "_", text, flags=re.IGNORECASE).strip("_")
    return text[:limit] or ""


_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _tokens(text: Any) -> List[str]:
    """Unicode-normalized words. No language-dependent words are discarded."""
    normalized = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return _TOKEN_RE.findall(normalized)


def _content_tokens(text: Any) -> List[str]:
    """Compatibility name retained for callers. Returns every token."""
    return _tokens(text)


def _age_days(value: Any) -> float:
    try:
        text = str(value or "").replace("Z", "+00:00")
        parsed = datetime.fromisoformat(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return max(0.0, (datetime.now(timezone.utc) - parsed.astimezone(timezone.utc)).total_seconds() / 86400.0)
    except (TypeError, ValueError):
        return 3650.0
