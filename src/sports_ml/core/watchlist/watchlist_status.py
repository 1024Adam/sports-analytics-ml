"""Event status classification shared by the `--today` slate and its schedule discovery."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from sports_ml.core.watchlist.watchlist import ScheduledEvent
from sports_ml.core.watchlist.watchlist_saved import as_utc


class EventStatus(StrEnum):
    UPCOMING = "UPCOMING"
    STARTED = "STARTED"
    FINAL = "FINAL"
    POSTPONED = "POSTPONED"
    CANCELLED = "CANCELLED"
    UNKNOWN = "UNKNOWN"
    UNRELIABLE_KICKOFF = "UNRELIABLE_KICKOFF"


_FINAL_STATES = frozenset({"FINAL", "OFF", "F", "FT", "COMPLETED", "COMPLETE"})
_POSTPONED_STATES = frozenset({"POSTPONED", "PPD", "POSTPONE", "DELAYED_POSTPONED"})
_CANCELLED_STATES = frozenset({"CANCELLED", "CANCELED", "CANC", "ABANDONED"})
_LIVE_STATES = frozenset({"LIVE", "IN_PROGRESS", "INPROGRESS", "CRIT", "PROGRESS"})
_FUTURE_STATES = frozenset({"FUT", "PRE", "SCHEDULED", "NS", "PREVIEW", "PREGAME"})

# Statuses that are definitely not going to be predicted: the game started, ended or was called off.
SETTLED_STATUSES = frozenset(
    {EventStatus.STARTED, EventStatus.FINAL, EventStatus.POSTPONED, EventStatus.CANCELLED}
)


def classify_event(event: ScheduledEvent, now: datetime) -> EventStatus:
    """Status from the actual kickoff and the source state; never from `game_date` alone."""
    state = event.state.strip().upper()
    if state in _POSTPONED_STATES:
        return EventStatus.POSTPONED
    if state in _CANCELLED_STATES:
        return EventStatus.CANCELLED
    if state in _FINAL_STATES:
        return EventStatus.FINAL
    if event.kickoff_utc is None:
        return EventStatus.UNRELIABLE_KICKOFF
    started = as_utc(event.kickoff_utc) <= as_utc(now)
    if state in _LIVE_STATES:
        return EventStatus.STARTED if started else EventStatus.UNKNOWN
    if state in _FUTURE_STATES:
        return EventStatus.STARTED if started else EventStatus.UPCOMING
    return EventStatus.UNKNOWN
