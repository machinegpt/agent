# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Best-effort helper handoff for a session that is about to finish.

Always on. Never blocks exit. Prefers live unfinished hosts that have no live
helper, prioritizes hosts that look stuck or behind, records the handoff on the
host card so other finishing sessions do not duplicate help, and prints a
``[JINX_TEAM]`` line with the exact command the editor must run to drive the
helper: a helper card alone is not work, because no editor resumes it.

A live helper card without an editor-driven process is still one session: do not
create another helper for the same host. Re-print the stored resume command so
the CLI editor can pick the work up, creating additional sessions for the same
host is the failure mode this module exists to prevent.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

from . import identity, prompts, sessions

logger = logging.getLogger("jinx.barrier")

HELP_KEY = "auto_helper"
HELP_CMD_KEY = "auto_helper_cmd"


def _card(office: Any, sid: str) -> Dict[str, Any]:
    try:
        card = office.card(sid) or {}
    except Exception:
        card = {}
    return card if isinstance(card, dict) else {}


def _live_helper(office: Any, card: Dict[str, Any]) -> str:
    helper = str(card.get(HELP_KEY) or "").strip()
    if not helper:
        return ""
    try:
        if not office.alive(helper):
            return ""
        hcard = _card(office, helper)
    except Exception:
        return ""
    if hcard.get("state") == "done":
        return ""
    room = str(hcard.get("room") or helper)
    host = str(card.get("id") or "")
    return helper if not host or room == host else ""


def _has_live_helper(office: Any, card: Dict[str, Any]) -> bool:
    return bool(_live_helper(office, card))


def _helper_command(office: Any, card: Dict[str, Any], helper_sid: str) -> str:
    """Exact editor resume command for an existing or newly created helper."""
    stored = str(card.get(HELP_CMD_KEY) or "").strip()
    if stored and helper_sid and f"--session {helper_sid}" in stored:
        return stored
    return f"{office.cmd} --session {helper_sid}"


def _host_priority(office: Any, sid: str, card: Dict[str, Any]) -> Tuple[int, int, int, str]:
    """Lower tuple = more urgent host. Prefer unfinished, no helper, behind, silent."""
    state = str(card.get("state") or "")
    done = 1 if state == "done" else 0
    helper = 1 if _has_live_helper(office, card) else 0
    try:
        rnd = int(card.get("round") or 0)
    except Exception:
        rnd = 0
    # Lower round means less progress. Keep deterministic tie-break by sid.
    return (done, helper, rnd, sid)


def hosts(office: Any, sid: str) -> List[str]:
    """Unfinished room-root peers that may still need a driven helper."""
    try:
        active = set(sessions._active(office))
    except Exception:
        active = set()
    try:
        peers = {str(p.get("id") or "") for p in office.peers(exclude=sid) if isinstance(p, dict)}
    except Exception:
        peers = set()
    candidates: List[Tuple[Tuple[int, int, int, str], str]] = []
    for peer in sorted((active & peers) - {sid, ""}):
        card = _card(office, peer)
        try:
            if not office.alive(peer, card):
                continue
        except Exception:
            continue
        room = str(card.get("room") or peer)
        if room != peer:
            continue
        if str(card.get("state") or "") == "done":
            continue
        candidates.append((_host_priority(office, peer, card), peer))
    candidates.sort(key=lambda item: item[0])
    return [peer for _, peer in candidates]


def handoff(ctx: Any) -> Optional[str]:
    """Attach a completed root coordinator to one other active root room.

    This legacy collaboration bridge reuses an existing live helper when one
    is already attached. It never turns a helper into a DAG worker and never
    grants it scheduling or fan-out authority.
    """
    try:
        office = ctx.office
        sid = str(getattr(ctx, "sid", "") or "")
        card = _card(office, sid)
        if (not sessions._is_root_coordinator_card(sid, card)
                or card.get("state") == "done"
                or getattr(ctx, "split_team", "") or getattr(ctx, "split_task", "")):
            return None
        # The claim must belong to the finishing root coordinator, not the target host.
        # Claims are re-entrant for the same session id, using the host as owner
        # lets two different workers appear to be one claimant and both create a
        # helper concurrently.
        claimant = office.session(sid)
    except Exception as e:
        logger.warning(prompts.BARRIER_CONTEXT_FAILED, e)
        return None

    for host in hosts(office, sid):
        try:
            owner = office.session(host)
        except Exception as e:
            logger.warning(prompts.BARRIER_HOST_OPEN_FAILED, host, e)
            continue
        try:
            lock = office.path("sessions", host, "auto-helper")
        except Exception:
            lock = f"sessions/{host}/auto-helper"
        try:
            claim = claimant.claim(lock)
        except Exception as e:
            logger.warning(prompts.BARRIER_SLOT_CLAIM_FAILED, host, e)
            continue
        if not claim.ok:                       # another finishing agent is already helping this host
            continue
        helper_sid = ""
        command = ""
        try:
            host_card = _card(office, host)
            existing = _live_helper(office, host_card)
            if existing:
                # One live helper is enough. Re-print the stored editor command so
                # the CLI host can drive it. Do not open another session for the
                # same host (that is how a swarm request balloons into many idle
                # sessions).
                helper_sid = existing
                command = _helper_command(office, host_card, helper_sid)
                try:
                    owner.beat(**{HELP_KEY: helper_sid, HELP_CMD_KEY: command})
                except Exception:
                    pass
            else:
                helper = sessions._join(
                    office, host, None, None, identity.fingerprint(), automatic_helper_by=sid,
                )
                helper_sid = helper.sid
                command = f"{office.cmd} --session {helper_sid}"
                owner.beat(**{HELP_KEY: helper_sid, HELP_CMD_KEY: command})
        except Exception as e:
            logger.warning(prompts.BARRIER_HANDOFF_FAILED, host, e)
            continue
        finally:
            try:
                claimant.release(lock, record={"helper": helper_sid} if helper_sid else None)
            except Exception as e:
                logger.warning(prompts.BARRIER_SLOT_RELEASE_FAILED, host, e)
        if not helper_sid:
            continue
        if not command:
            command = f"{office.cmd} --session {helper_sid}"
        print(prompts.BARRIER_TEAM_HANDOFF.format(helper=helper_sid, host=host, command=command), flush=True)
        return helper_sid
    return None


def hold(ctx: Any) -> Optional[str]:
    """Backward-compatible alias: never block, only hand off."""
    return handoff(ctx)
