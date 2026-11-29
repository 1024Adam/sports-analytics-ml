"""Golden regression digests for `PairwiseEloEngine.compute_ratings` (Phase 5 split)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import polars as pl
import pytest

from sports_ml.core.features.ratings import EloConfig, PairwiseEloEngine
from tests.golden.digest import digest


class _Starter:
    def get_starter_elo_delta(self, event_id: int, entity_id: str) -> float:
        return 5.0 if entity_id == "AAA" else -2.5


class _Venue:
    def get_venue_elo_delta(self, event_id: int, home_entity: str, away_entity: str) -> float:
        return 3.0 if home_entity == "BBB" else 0.0


def _games() -> pl.DataFrame:
    teams = ["AAA", "BBB", "CCC", "DDD"]
    n = 16
    start = datetime(2023, 10, 1, 19, 0, tzinfo=UTC)
    seasons = [20232024] * 6 + [20242025] * 6 + [20252026] * 4
    home = [teams[i % 4] for i in range(n)]
    away = [
        teams[(i * 3 + 1) % 4] if teams[(i * 3 + 1) % 4] != home[i] else "EEE" for i in range(n)
    ]
    # DDD sits out season two (replaced by newcomer EEE) and re-enters in season three
    swap = {"DDD": "EEE"}
    home = [swap.get(t, t) if 6 <= i < 12 else t for i, t in enumerate(home)]
    away = [swap.get(t, t) if 6 <= i < 12 else t for i, t in enumerate(away)]
    h_goals = [3, 1, 2, 5, 0, 2, 2, 4, 1, 1, 3, 6, 2, 0, 1, 2]
    a_goals = [1, 2, 2, 0, 3, 1, 2, 1, 1, 4, 0, 2, 2, 1, 3, 2]
    return pl.DataFrame(
        {
            "season": seasons,
            "event_id": list(range(100, 100 + n)),
            "event_seq": [1] * n,
            "start_time_utc": [start + timedelta(days=3 * i) for i in range(n)],
            "home_team": home,
            "away_team": away,
            "home_goals": h_goals,
            "away_goals": a_goals,
            "finish_period_type": ["REG", "SO", "OT", "REG"] * 4,
            "game_state": ["FINAL"] * 14 + ["FUT", "FINAL"],
            "is_neutral_site": [False, True] * 8,
            "is_playoff": [False] * 10 + [True] * 6,
            "home_starter_elo_delta": [0.0, 4.0, None, 0.0] * 4,
        }
    ).with_columns(
        pl.when(pl.col("game_state") == "FUT")
        .then(None)
        .otherwise(pl.col("home_goals"))
        .alias("home_goals"),
        pl.when(pl.col("game_state") == "FUT")
        .then(None)
        .otherwise(pl.col("away_goals"))
        .alias("away_goals"),
    )


_CASES: list[tuple[str, dict[str, Any], dict[str, Any], str]] = [
    ("default", {}, {}, "8561e15f8f24a445"),
    ("draw", {"draw_param": 0.26}, {}, "726d0d51234f5af7"),
    (
        "promoted_draw",
        {"draw_param": 0.26, "promoted_team_rating": 1400.0, "use_mov_multiplier": True},
        {},
        "82d03b089aac7b71",
    ),
    (
        "winner_mov_playoff",
        {"mov_winner_perspective": True, "playoff_k_multiplier": 1.5},
        {},
        "55a200e3c401acc7",
    ),
    (
        "no_mov",
        {"use_mov_multiplier": False},
        {"initial_ratings": {"AAA": 1600.0}},
        "7f50e9ebcd3088f6",
    ),
    ("hooks", {}, {"hooks": True}, "d845ae5b049dfc59"),
]


@pytest.mark.parametrize(("name", "cfg", "kwargs", "expected"), _CASES)
def test_pairwise_elo_golden(
    name: str, cfg: dict[str, Any], kwargs: dict[str, Any], expected: str
) -> None:
    hooks = kwargs.get("hooks", False)
    engine = PairwiseEloEngine(
        EloConfig(**cfg),
        starter_hook=_Starter() if hooks else None,
        venue_hook=_Venue() if hooks else None,
    )
    out = engine.compute_ratings(_games(), initial_ratings=kwargs.get("initial_ratings"))
    assert digest(out) == expected, name


def test_pairwise_elo_home_win_only_and_alt_columns_golden() -> None:
    games = (
        _games()
        .head(6)
        .rename({"home_team": "home_entity", "away_team": "away_entity", "event_id": "game_id"})
        .drop("home_goals", "away_goals")
        .with_columns(pl.Series("home_win", [1, 0, None, 1, 0, 1]))
        .with_columns(pl.col("game_id").alias("event_id"))
    )
    out = PairwiseEloEngine().compute_ratings(games)
    assert digest(out) == "31059836d72a09f7"


def test_pairwise_elo_empty_golden() -> None:
    empty = _games().head(0)
    draw_engine = PairwiseEloEngine(EloConfig(draw_param=0.2))
    got = [
        digest(PairwiseEloEngine().compute_ratings(empty)),
        digest(draw_engine.compute_ratings(empty)),
    ]
    assert got == ["6bc9364f7e5d615d", "4b2624ae8868a7dc"]
