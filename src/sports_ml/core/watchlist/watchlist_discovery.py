"""Decide whether `predict --watched --today` needs a sport's full live sync.

The full sync (feeds, reconciliation, Silver writes) is only required to predict a game that has
not started. A cheap live schedule read (`WatchlistSportAdapter.discover_slate`) confirms the
slate first, and the sync is skipped only when *both* the live schedule and the cached Silver
schedule agree that no watched game in the local-day window is still open. Absence is never
inferred from a missing, stale or incomplete cache; every doubt (failure, unsupported league,
missing kickoff, an open or unknown game, a live game the cache has not seen) means a full sync,
which is exactly the behaviour without discovery.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime

from sports_ml.core.watchlist.watchlist import ScheduledEvent, WatchedTeam, WatchlistSportAdapter
from sports_ml.core.watchlist.watchlist_saved import as_utc
from sports_ml.core.watchlist.watchlist_status import SETTLED_STATUSES, classify_event


@dataclass(frozen=True)
class SyncDecision:
    """Whether the full sync must run, and why (shown with `--debug`)."""

    sync_required: bool
    reason: str


def _involves_watched(event: ScheduledEvent, teams: Sequence[WatchedTeam]) -> bool:
    return any(
        t.sport == event.sport
        and t.league.lower() == event.league.lower()
        and t.team in (event.home_team, event.away_team)
        for t in teams
    )


def _open_games(
    events: Sequence[ScheduledEvent],
    teams: Sequence[WatchedTeam],
    window: tuple[date, datetime, datetime],
    now: datetime,
) -> tuple[list[ScheduledEvent], list[ScheduledEvent]]:
    """`(in_window, open)` watched events: the day's games and those not yet settled.

    A watched game without a kickoff on a neighbouring date cannot be placed on the day, so it
    counts as open (the slate builder would report it as an unreliable kickoff).
    """
    day, start, end = window
    in_window: list[ScheduledEvent] = []
    unsettled: list[ScheduledEvent] = []
    for event in events:
        if not _involves_watched(event, teams):
            continue
        if event.kickoff_utc is None:
            if event.game_date is not None and abs((event.game_date - day).days) <= 1:
                unsettled.append(event)
            continue
        if start <= as_utc(event.kickoff_utc) < end:
            in_window.append(event)
            if classify_event(event, now) not in SETTLED_STATUSES:
                unsettled.append(event)
    return in_window, unsettled


def confirm_slate_without_sync(
    adapter: WatchlistSportAdapter,
    teams: Sequence[WatchedTeam],
    window: tuple[date, datetime, datetime],
    now: datetime,
) -> SyncDecision:
    """Skip the full sync only for a slate both feeds agree has no open watched game."""
    if adapter.discover_slate is None or adapter.list_events is None:
        return SyncDecision(True, "no cheap schedule discovery")
    _, start, end = window
    try:
        live = adapter.discover_slate(teams, start, end)
    except Exception as exc:
        return SyncDecision(True, f"schedule discovery failed ({exc})")
    if live is None:
        return SyncDecision(True, "schedule discovery cannot cover every watched league")

    live_games, live_open = _open_games(live, teams, window, now)
    if live_open:
        return SyncDecision(True, f"{len(live_open)} watched game(s) still open today")
    try:
        cached = list(adapter.list_events())
    except Exception as exc:
        return SyncDecision(True, f"cached schedule unreadable ({exc})")
    _, cached_open = _open_games(cached, teams, window, now)
    if cached_open:
        return SyncDecision(True, "cached schedule has an open game the live schedule lacks")
    known = {e.identity for e in cached}
    if any(e.identity not in known for e in live_games):
        return SyncDecision(True, "live schedule has a watched game the cache has not seen")
    return SyncDecision(False, f"{len(live_games)} watched game(s) today, all started or settled")
