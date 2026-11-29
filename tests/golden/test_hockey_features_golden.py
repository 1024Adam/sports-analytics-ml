"""Golden digests for hockey feature builders (Phase 5 split regression guard)."""

from __future__ import annotations

from datetime import UTC, date, datetime

import polars as pl

from sports_ml.sports.hockey.features.goalie import build_goalie_rolling_features
from sports_ml.sports.hockey.features.player import build_stage2_player_features
from sports_ml.sports.hockey.features.team import (
    build_stage1_game_features,
    build_team_rolling_features,
)
from tests.golden.digest import digest
from tests.sports.hockey.features.test_hockey_features import _sample_hockey_datasets

Datasets = tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]


def _team_micro_logs(team_logs: pl.DataFrame) -> pl.DataFrame:
    """Micro logs covering only some team-games so the coalesce/default paths both run."""
    rows = team_logs.select("game_id", "team").head(4)
    n = rows.height
    return rows.with_columns(
        pl.Series("score_adj_xgf_5v5", [2.7 + 0.1 * i for i in range(n)]),
        pl.Series("score_adj_xga_5v5", [1.9 + 0.05 * i for i in range(n)]),
        pl.Series("score_adj_ff_5v5", [40.0 - i for i in range(n)]),
        pl.Series("score_adj_fa_5v5", [33.0 + i for i in range(n)]),
        pl.Series("rush_xgf_5v5", [0.3 + 0.02 * i for i in range(n)]),
        pl.Series("rebound_xgf_5v5", [0.2 + 0.01 * i for i in range(n)]),
        pl.Series("rebound_xga_5v5", [0.25 + 0.03 * i for i in range(n)]),
        pl.Series("avg_shot_distance_5v5", [30.0 + i for i in range(n)]),
        pl.Series("inner_slot_xg_share", [0.4 + 0.01 * i for i in range(n)]),
    )


def _skater_micro_logs(skater_logs: pl.DataFrame) -> pl.DataFrame:
    rows = skater_logs.select("game_id", "player_id").head(9)
    n = rows.height
    return rows.with_columns(
        pl.Series("rush_ixg_5v5", [0.05 + 0.01 * i for i in range(n)]),
        pl.Series("rebound_ixg_5v5", [0.04 + 0.01 * i for i in range(n)]),
        pl.Series("inner_slot_ixg_5v5", [0.2 + 0.01 * i for i in range(n)]),
        pl.Series("qoc_opponent_toi_share", [0.3 + 0.01 * i for i in range(n)]),
        pl.Series("qot_teammate_ixg_per_60", [0.7 + 0.01 * i for i in range(n)]),
    )


def _with_future_game(games_df: pl.DataFrame) -> pl.DataFrame:
    fut = games_df.tail(1).with_columns(
        pl.lit(2024020004, dtype=pl.Int64).alias("game_id"),
        pl.lit(date(2024, 10, 18)).alias("game_date"),
        pl.lit(datetime(2024, 10, 18, 23, 0, tzinfo=UTC)).alias("start_time_utc"),
        pl.lit("FUT").alias("game_state"),
        pl.lit(None, dtype=pl.Int64).alias("home_goals"),
        pl.lit(None, dtype=pl.Int64).alias("away_goals"),
        pl.lit(None, dtype=pl.Int64).alias("home_reg_goals"),
        pl.lit(None, dtype=pl.Int64).alias("away_reg_goals"),
        pl.lit(None, dtype=pl.Int64).alias("home_win"),
    )
    return pl.concat([games_df, fut])


def test_team_rolling_default_golden() -> None:
    _, team_logs, _, _ = _sample_hockey_datasets()
    assert digest(build_team_rolling_features(team_logs)) == "d87f70907c4de221"


def test_team_rolling_micro_custom_windows_golden() -> None:
    _, team_logs, _, _ = _sample_hockey_datasets()
    out = build_team_rolling_features(
        team_logs,
        team_pbp_micro_logs=_team_micro_logs(team_logs),
        windows=(3, 7),
        ewma_alpha=0.2,
        shrinkage_k=5.0,
    )
    assert digest(out) == "045e7b3440c4392d"


def test_team_rolling_minimal_columns_golden() -> None:
    _, team_logs, _, _ = _sample_hockey_datasets()
    minimal = team_logs.select(
        "game_id",
        "game_date",
        "start_time_utc",
        "season",
        "team",
        "opponent",
        "is_home",
        "goals_for",
        "goals_against",
        "xgf_5v5",
        "xga_5v5",
    )
    assert digest(build_team_rolling_features(minimal)) == "aeed0b0c47c793f0"


def test_stage1_full_golden() -> None:
    games, teams, skaters, goalies = _sample_hockey_datasets()
    out = build_stage1_game_features(_with_future_game(games), teams, skaters, goalies)
    assert digest(out) == "ea03f930c519b81f"


def test_stage1_teams_only_golden() -> None:
    games, teams, _, _ = _sample_hockey_datasets()
    assert digest(build_stage1_game_features(games, teams)) == "163d1d4f5c3841fb"


def test_stage1_micro_golden() -> None:
    games, teams, skaters, _ = _sample_hockey_datasets()
    out = build_stage1_game_features(
        _with_future_game(games), teams, skaters, None, team_pbp_micro_logs=_team_micro_logs(teams)
    )
    assert digest(out) == "52d9caa4cee8baae"


def test_stage2_default_golden() -> None:
    _, teams, skaters, goalies = _sample_hockey_datasets()
    team_feat = build_team_rolling_features(teams)
    goalie_feat = build_goalie_rolling_features(goalies)
    assert digest(build_stage2_player_features(skaters, team_feat, goalie_feat)) == (
        "05e3b3177abff27a"
    )


def test_stage2_micro_stage1_custom_golden() -> None:
    games, teams, skaters, goalies = _sample_hockey_datasets()
    team_feat = build_team_rolling_features(teams)
    goalie_feat = build_goalie_rolling_features(goalies)
    s1 = pl.DataFrame(
        {
            "game_id": games["game_id"].to_list(),
            "home_win_prob": [0.55, 0.48, 0.61],
            "away_win_prob": [0.45, 0.52, 0.39],
            "expected_home_goals": [3.1, 2.8, 3.4],
            "expected_away_goals": [2.9, 3.0, 2.6],
        }
    )
    out = build_stage2_player_features(
        skaters,
        team_feat,
        goalie_feat,
        skater_pbp_micro_logs=_skater_micro_logs(skaters),
        stage1_predictions=s1,
        windows=(3, 6),
        ewma_alpha=0.3,
        shrinkage_k=6.0,
    )
    assert digest(out) == "f24f95f08a73196b"


def test_stage2_empty_team_and_goalie_features_golden() -> None:
    _, teams, skaters, goalies = _sample_hockey_datasets()
    team_feat = build_team_rolling_features(teams)
    goalie_feat = build_goalie_rolling_features(goalies)
    out = build_stage2_player_features(skaters, team_feat.clear(), goalie_feat.clear())
    assert digest(out) == "8550e10bd0c0a509"


def test_stage2_schedule_fallback_golden() -> None:
    _, teams, skaters, goalies = _sample_hockey_datasets()
    team_feat = build_team_rolling_features(teams).drop("rest_days", "is_b2b", strict=False)
    goalie_feat = build_goalie_rolling_features(goalies)
    assert digest(build_stage2_player_features(skaters, team_feat, goalie_feat)) == (
        "05e3b3177abff27a"
    )
