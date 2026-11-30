"""Best-effort helper handoff for a session that is about to finish.

Always on. Never blocks exit. Prefers live unfinished hosts that have no live
helper, prioritizes hosts that look stuck or behind, records the handoff on the
host card so other finishing sessions do not duplicate help, and prints a
``[JINX_TEAM]`` line with the exact command the editor must run to drive the
helper: a helper card alone is not work, because no editor resumes it.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

from . import identity, sessions

logger = logging.getLogger("jinx.barrier")

HELP_KEY = "auto_helper"
TEAM_LINE = "[JINX_TEAM]"        # host-parseable: the editor must drive the helper, not just see its card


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


def _host_priority(office: Any, sid: str, card: Dict[str, Any]) -> Tuple[int, int, int, str]:
    """Lower tuple = more urgent host. Prefer unfinished, no helper, behind, silent."""
    state = str(card.get("state") or "")
    done = 1 if state == "done" else 0
    helper = 1 if _has_live_helper(office, card) else 0
    try:
        rnd = int(card.get("round") or 0)
    except Exception:
        rnd = 0
    # Lower round means less progress; keep deterministic tie-break by sid.
    return (done, helper, rnd, sid)


def hosts(office: Any, sid: str) -> List[str]:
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
    try:
        office = ctx.office
        sid = str(getattr(ctx, "sid", "") or "")
    except Exception as e:
        logger.warning("Could not inspect handoff context: %s", e)
        return None

    for host in hosts(office, sid):
        try:
            owner = office.session(host)
        except Exception as e:
            logger.warning("Could not open host %s for handoff: %s", host, e)
            continue
        try:
            lock = office.path("sessions", host, "auto-helper")
        except Exception:
            lock = f"sessions/{host}/auto-helper"
        try:
            claim = owner.claim(lock)
        except Exception as e:
            logger.warning("Could not claim the helper slot of %s: %s", host, e)
            continue
        if not claim.ok:                       # another finishing agent is already helping this host
            continue
        helper_sid = ""
        try:
            if _has_live_helper(office, _card(office, host)):
                continue
            helper = sessions._join(office, host, None, None, identity.fingerprint())
            helper_sid = helper.sid
            owner.beat(**{HELP_KEY: helper_sid})
        except Exception as e:
            logger.warning("Could not hand off help to %s before exit: %s", host, e)
            continue
        finally:
            try:
                owner.release(lock, record={"helper": helper_sid} if helper_sid else None)
            except Exception as e:
                logger.warning("Could not release the helper slot of %s: %s", host, e)
        command = f"{office.cmd} --session {helper_sid}"
        print(f'{TEAM_LINE} helper={helper_sid} host={host} command="{command}"', flush=True)
        return helper_sid
    return None


def hold(ctx: Any) -> Optional[str]:
    """Backward-compatible alias: never block, only hand off."""
    return handoff(ctx)
