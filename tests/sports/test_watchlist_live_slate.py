"""Live schedule discovery behind `predict --watched --today` (per-sport `_live_slate` helpers)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from sports_ml.config import Settings
from sports_ml.core.watchlist.watchlist import WatchedTeam
from sports_ml.sports.baseball import watchlist as baseball_watchlist
from sports_ml.sports.baseball.ingestion.mlb.api import MLBStatsAPIClient
from sports_ml.sports.football import watchlist as football_watchlist
from sports_ml.sports.football.ingestion.nflverse_client import NflverseClient
from sports_ml.sports.hockey import watchlist as hockey_watchlist
from sports_ml.sports.hockey.ingestion.nhl_api import NHLWebAPIClient
from sports_ml.sports.soccer import watchlist as soccer_watchlist
from sports_ml.sports.soccer.ingestion.fpl_api import FPLAPIClient
from sports_ml.sports.watchlist import build_watchlist_adapters
from tests.fixtures.football.nflverse import game_row

START = datetime(2024, 1, 15, 5, tzinfo=UTC)
END = datetime(2024, 1, 16, 5, tzinfo=UTC)


def _cache_files(settings: Settings) -> list[Path]:
    return sorted(p for p in settings.paths.raw_dir.rglob("*") if p.is_file())


def test_hockey_reads_one_uncached_week_starting_the_day_before_the_window(
    temp_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    requested: list[str] = []

    def week(self: NHLWebAPIClient, date_str: str) -> dict[str, Any]:
        requested.append(date_str)
        game = {
            "id": 2023020900,
            "gameType": 2,
            "season": 20232024,
            "startTimeUTC": "2024-01-16T00:30:00Z",
            "gameState": "FUT",
            "homeTeam": {"abbrev": "COL"},
            "awayTeam": {"abbrev": "VGK"},
        }
        return {"gameWeek": [{"date": "2024-01-15", "games": [game]}]}

    monkeypatch.setattr(NHLWebAPIClient, "fetch_schedule_live", week)
    (event,) = hockey_watchlist._live_slate(temp_settings, START)
    assert requested == ["2024-01-14"]
    assert (event.league, event.home_team, event.away_team, event.event_id) == (
        "NHL",
        "COL",
        "VGK",
        2023020900,
    )
    assert event.kickoff_utc == datetime(2024, 1, 16, 0, 30, tzinfo=UTC)
    assert not [p for p in _cache_files(temp_settings) if p.suffix == ".gz"]


def test_soccer_refetches_fixtures_and_maps_fpl_teams(
    temp_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    ttls: list[float | None] = []

    def fixtures(self: FPLAPIClient, *, ttl_seconds: float | None = 1800.0) -> list[dict[str, Any]]:
        ttls.append(ttl_seconds)
        return [
            {
                "id": 7,
                "event": 21,
                "kickoff_time": "2024-01-15T15:00:00Z",
                "team_h": 1,
                "team_a": 2,
                "finished": False,
            }
        ]

    monkeypatch.setattr(
        FPLAPIClient,
        "fetch_bootstrap_static",
        lambda self, *, ttl_seconds=3600.0: {
            "teams": [
                {"id": 1, "short_name": "ARS"},
                {"id": 2, "short_name": "MCI"},
            ]
        },
    )
    monkeypatch.setattr(FPLAPIClient, "fetch_fixtures", fixtures)
    (event,) = soccer_watchlist._live_slate(temp_settings)
    assert ttls == [0.0]  # always a fresh fetch, never the cached copy
    assert (event.league, event.home_team, event.away_team, event.state) == (
        "EPL",
        "ARS",
        "MCI",
        "FUT",
    )


def test_baseball_reads_mlb_days_uncached_and_leaves_npb_to_the_full_sync(
    temp_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    ranges: list[tuple[date, date]] = []

    def schedule(self: MLBStatsAPIClient, start: date, end: date) -> dict[str, Any]:
        ranges.append((start, end))
        team = {"abbreviation": "LAD"}
        opp = {"abbreviation": "SD"}
        game = {
            "gamePk": 745001,
            "gameType": "R",
            "gameNumber": 2,
            "officialDate": "2024-04-15",
            "gameDate": "2024-04-15T23:10:00Z",
            "status": {"abstractGameState": "Final"},
            "teams": {"home": {"team": team, "score": 3}, "away": {"team": opp, "score": 2}},
        }
        return {"dates": [{"date": "2024-04-15", "games": [game]}]}

    monkeypatch.setattr(MLBStatsAPIClient, "fetch_schedule_live", schedule)
    mlb = [WatchedTeam(sport="baseball", league="mlb", team="LAD")]
    (event,) = baseball_watchlist._live_slate(temp_settings, mlb, START, END) or []
    assert ranges == [(date(2024, 1, 14), date(2024, 1, 16))]
    assert (event.league, event.event_id, event.event_seq, event.state) == (
        "MLB",
        745001,
        2,
        "FINAL",
    )
    ranges.clear()
    both = [*mlb, WatchedTeam(sport="baseball", league="npb", team="HAN")]
    assert baseball_watchlist._live_slate(temp_settings, both, START, END) is None
    assert ranges == []  # no request is wasted when the slate cannot be confirmed anyway


def test_football_windows_the_refetched_schedule_and_rejects_a_stale_fallback(
    temp_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    schedule = pl.DataFrame(
        [
            game_row("2023_01_DET_KC", "REG", "2024-01-15", "20:20", None, None),
            game_row("2023_02_DET_KC", "REG", "2023-09-14", "20:20", 20, 21),
        ]
    )
    fetched: list[float | None] = []

    def fetch(self: NflverseClient, *, ttl_seconds: float | None = None) -> pl.DataFrame:
        fetched.append(ttl_seconds)
        return schedule

    monkeypatch.setattr(NflverseClient, "fetch_schedule", fetch)
    (event,) = football_watchlist._live_slate(temp_settings, START, END)
    assert fetched == [0.0]
    assert (event.league, event.home_team, event.away_team, event.state) == (
        "NFL",
        "KC",
        "DET",
        "FUT",
    )

    def stale(self: NflverseClient, *, ttl_seconds: float | None = None) -> pl.DataFrame:
        self.stale_assets.append("schedules")
        return schedule

    monkeypatch.setattr(NflverseClient, "fetch_schedule", stale)
    with pytest.raises(RuntimeError, match="stale cache"):
        football_watchlist._live_slate(temp_settings, START, END)


def test_offline_adapters_never_discover_and_online_adapters_do(temp_settings: Settings) -> None:
    def adapters(offline: bool) -> dict[str, Any]:
        return build_watchlist_adapters(
            temp_settings, include_players=False, offline=offline, sync={}
        )

    assert all(a.discover_slate is None for a in adapters(True).values())
    assert all(a.discover_slate is not None for a in adapters(False).values())
