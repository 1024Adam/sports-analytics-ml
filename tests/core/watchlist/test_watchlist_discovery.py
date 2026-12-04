"""`predict --watched --today` skips the full sync only for a slate both schedules call settled."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any

import pytest

from sports_ml.core.data.concurrency import ConcurrencyLimits, ExecutionBudget
from sports_ml.core.watchlist.watchlist import (
    ScheduledEvent,
    WatchedTeam,
    WatchlistSportAdapter,
)
from sports_ml.core.watchlist.watchlist_today import (
    WatchlistTodayResult,
    run_watchlist_today,
)
from sports_ml.sports.watchlist import register_default_team_resolvers
from tests.core.watchlist.test_watchlist import FIXED, LA, NOW, _ev, _Fake, _row, _utc, _watched

UPCOMING = NOW + timedelta(hours=3)
STARTED = NOW - timedelta(hours=2)
TOMORROW = _utc(2026, 1, 11, 8)  # local midnight in LA: the first instant of the next day


@pytest.fixture(autouse=True)
def _resolvers() -> None:
    register_default_team_resolvers()


class _Discovery:
    """Scripted live schedule read that records its calls."""

    def __init__(
        self,
        events: Sequence[ScheduledEvent] | None,
        error: Exception | None = None,
    ) -> None:
        self.events, self.error = events, error
        self.windows: list[tuple[datetime, datetime]] = []

    def __call__(
        self, teams: Sequence[WatchedTeam], start: datetime, end: datetime
    ) -> Sequence[ScheduledEvent] | None:
        self.windows.append((start, end))
        if self.error is not None:
            raise self.error
        return self.events


def _adapter(fake: _Fake, discovery: _Discovery | None) -> WatchlistSportAdapter:
    return replace(fake.adapter(), discover_slate=discovery)


def _run(
    fake: _Fake,
    discovery: _Discovery | None,
    *,
    watched: Sequence[WatchedTeam] | None = None,
    budget: ExecutionBudget | None = None,
    messages: list[str] | None = None,
) -> WatchlistTodayResult:
    return run_watchlist_today(
        watched or _watched(("hockey", "NHL", "COL")),
        {"hockey": _adapter(fake, discovery)},
        clock=FIXED,
        tz=LA,
        on_event=messages.append if messages is not None else None,
        budget=budget,
    )


def test_empty_slate_confirmed_by_both_schedules_skips_sync_and_model() -> None:
    elsewhere = _ev(NOW + timedelta(days=2), event_id=9, game_date=None)
    fake = _Fake("hockey", [elsewhere])
    discovery = _Discovery([elsewhere])
    messages: list[str] = []
    result = _run(fake, discovery, messages=messages)
    assert result.games == [] and result.issues == [] and result.warnings == []
    assert fake.log == []  # no sync, no predictor load
    assert discovery.windows == [(_utc(2026, 1, 10, 8), TOMORROW)]
    assert any("skipping full sync" in m for m in messages)


def test_upcoming_game_keeps_full_sync_prediction_and_ledger_write() -> None:
    game = _ev(UPCOMING, event_id=1)
    fake = _Fake("hockey", [game])
    result = _run(fake, _Discovery([game]))
    assert fake.log[0] == "sync"
    assert fake.log[1:] == ["load", "predict:1:1", "persist:1-1"]
    assert len(result.generated) == 1


def test_inactive_sport_skips_sync_while_active_sport_still_syncs_concurrently() -> None:
    idle = _Fake("soccer", [])
    busy_game = _ev(UPCOMING, event_id=1)
    busy = _Fake("hockey", [busy_game])
    adapters = {
        "soccer": _adapter(idle, _Discovery([])),
        "hockey": _adapter(busy, _Discovery([busy_game])),
    }
    watched = _watched(("hockey", "NHL", "COL"), ("soccer", "EPL", "ARS"))
    budget = ExecutionBudget(ConcurrencyLimits(sport_workers=2))
    result = run_watchlist_today(watched, adapters, clock=FIXED, tz=LA, budget=budget)
    assert idle.log == []
    assert busy.log == ["sync", "load", "predict:1:1", "persist:1-1"]
    assert len(result.generated) == 1


def test_status_only_slate_skips_sync_and_matches_the_full_sync_output() -> None:
    kickoff = STARTED
    started = _ev(kickoff, event_id=1)
    ledger = [_row(kickoff - timedelta(hours=1), tag="saved")]
    skipped = _Fake("hockey", [started], ledger=ledger)
    synced = _Fake("hockey", [started], ledger=ledger)
    with_discovery = _run(skipped, _Discovery([started]))
    baseline = _run(synced, None)
    assert skipped.log == [] and synced.log == ["sync"]

    def snapshot(result: WatchlistTodayResult) -> list[Any]:
        return [
            (
                g.event.identity,
                g.status,
                g.prediction,
                g.saved.row["tag"] if g.saved and g.saved.row else None,
            )
            for g in result.games
        ] + [result.issues, result.warnings, result.exit_code]

    assert snapshot(with_discovery) == snapshot(baseline)


@pytest.mark.parametrize(
    ("live", "cached"),
    [
        pytest.param(None, [], id="league-not-covered"),
        pytest.param([_ev(UPCOMING, event_id=1)], [], id="live-game-missing-from-stale-cache"),
        pytest.param([], [_ev(UPCOMING, event_id=1)], id="cache-has-game-live-lacks"),
        pytest.param(
            [_ev(None, event_id=1, state="FUT")], [], id="live-game-without-kickoff-near-today"
        ),
        pytest.param(
            [_ev(STARTED, event_id=1, state="FINAL")], [], id="live-final-game-unknown-to-cache"
        ),
        pytest.param(
            [_ev(UPCOMING, event_id=1, state="")], [_ev(UPCOMING, event_id=1)], id="unknown-state"
        ),
    ],
)
def test_any_doubt_falls_back_to_the_full_sync(
    live: list[ScheduledEvent] | None, cached: list[ScheduledEvent]
) -> None:
    fake = _Fake("hockey", cached)
    messages: list[str] = []
    _run(fake, _Discovery(live), messages=messages)
    assert fake.log[0] == "sync"
    assert any("full sync needed" in m for m in messages)


def test_discovery_failure_falls_back_to_the_full_sync_without_hiding_sync_warnings() -> None:
    fake = _Fake("hockey", [], sync_error=ConnectionError("offline"))
    result = _run(fake, _Discovery(None, error=TimeoutError("nhl down")))
    assert fake.log == ["sync"]
    assert any("cached schedules may be incomplete" in w for w in result.warnings)


def test_rescheduled_game_is_not_trusted_from_the_cache() -> None:
    cached = _ev(UPCOMING, event_id=1)
    moved = _ev(NOW + timedelta(days=2), event_id=1, game_date=None)
    fake = _Fake("hockey", [cached])
    _run(fake, _Discovery([moved]))
    assert fake.log[0] == "sync"


def test_local_day_boundary_decides_whether_a_game_is_today() -> None:
    last_minute = _ev(TOMORROW - timedelta(minutes=1), event_id=1)  # 23:59 PST today
    first_minute = _ev(TOMORROW, event_id=2)  # 00:00 PST tomorrow
    today = _Fake("hockey", [last_minute])
    _run(today, _Discovery([last_minute]))
    assert today.log[0] == "sync"
    tomorrow = _Fake("hockey", [first_minute])
    _run(tomorrow, _Discovery([first_minute]))
    assert tomorrow.log == []


def test_missing_schedule_table_is_reported_after_the_full_sync() -> None:
    fake = _Fake("hockey", [], list_error=FileNotFoundError("games.parquet"))
    result = _run(fake, _Discovery([]))
    assert fake.log == ["sync"]
    assert [i.detail for i in result.issues] == ["schedule unavailable: games.parquet"]


def test_doubleheader_second_game_still_open_forces_sync() -> None:
    first = _ev(STARTED, event_id=1, seq=1, league="MLB", sport="baseball", home="LAD")
    second = _ev(UPCOMING, event_id=1, seq=2, league="MLB", sport="baseball", home="LAD")
    fake = _Fake("baseball", [first, second])
    watched = _watched(("baseball", "MLB", "LAD"))
    adapters = {"baseball": _adapter(fake, _Discovery([first, second]))}
    run_watchlist_today(watched, adapters, clock=FIXED, tz=LA)
    assert fake.log[0] == "sync" and "predict:1:2" in fake.log
