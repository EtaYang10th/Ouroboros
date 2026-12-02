"""Unified clock for the Ouroboros framework — all timestamps in US/Pacific (California)."""

from datetime import datetime

from zoneinfo import ZoneInfo

_TZ = ZoneInfo("America/Los_Angeles")


def now() -> datetime:
    """Get current time in California timezone."""
    return datetime.now(_TZ)


def now_iso() -> str:
    """Get current time as ISO string in California timezone."""
    return now().isoformat()
