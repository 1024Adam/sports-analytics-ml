"""Golden (before/after-refactor) digests for the baseball feature builders."""

from __future__ import annotations

import polars as pl

from sports_ml.sports.baseball.features import (
    build_baseball_stage1_game_features,
    build_bullpen_pregame_features,
    build_platoon_lineup_strength_features,
    build_starting_pitcher_rolling_features,
    resolve_batter_prior,
    resolve_game_starting_pitcher_features,
    resolve_pitcher_prior,
)
from sports_ml.sports.baseball.features.team import _compute_team_history_features_for_games
from tests.golden.digest import digest
from tests.sports.baseball.features.test_baseball_features import (
    _build_synthetic_baseball_silver_tables,
)


def _pitcher_priors() -> dict[int, object]:
    return {
        501: resolve_pitcher_prior(
            target_league="MLB",
            prev_league="NPB",
            prev_fip=1.80,
            prev_xfip=1.95,
            prev_k_pct=0.300,
            prev_bb_pct=0.050,
            prev_bf=700,
        )
    }


def _batter_priors() -> dict[int, object]:
    return {
        1001: resolve_batter_prior(
            target_league="MLB",
            prev_league="NPB",
            prev_woba=0.415,
            prev_iso=0.275,
            prev_k_pct=0.175,
            prev_bb_pct=0.135,
            prev_pa=600,
        )
    }


def test_golden_starting_pitcher_rolling() -> None:
    _, _, pitcher_df, _ = _build_synthetic_baseball_silver_tables()
    results = [
        build_starting_pitcher_rolling_features(pitcher_df),
        build_starting_pitcher_rolling_features(pitcher_df, windows=(3,), shrinkage_k_bf=150.0),
        build_starting_pitcher_rolling_features(
            pitcher_df,
            cross_league_priors=_pitcher_priors(),  # type: ignore[arg-type]
        ),
        build_starting_pitcher_rolling_features(pitcher_df.drop("league", "event_seq")),
    ]
    assert digest(results) == "967ff16543607c9d"


def test_golden_resolve_game_starting_pitcher_features() -> None:
    games_df, _, pitcher_df, _ = _build_synthetic_baseball_silver_tables()
    results = [
        resolve_game_starting_pitcher_features(games_df, pitcher_df),
        resolve_game_starting_pitcher_features(
            games_df,
            pitcher_df,
            cross_league_priors=_pitcher_priors(),  # type: ignore[arg-type]
        ),
        resolve_game_starting_pitcher_features(games_df, pl.DataFrame()),
        resolve_game_starting_pitcher_features(games_df.drop("event_seq"), pitcher_df),
        resolve_game_starting_pitcher_features(games_df.head(0), pitcher_df),
    ]
    assert digest(results) == "cad9887cea68b8c3"


def test_golden_platoon_lineup_strength() -> None:
    games_df, _, _, batter_df = _build_synthetic_baseball_silver_tables()
    flipped = games_df.with_columns(pl.lit("L").alias("away_sp_hand"))
    results = [
        build_platoon_lineup_strength_features(games_df, batter_df),
        build_platoon_lineup_strength_features(flipped, batter_df),
        build_platoon_lineup_strength_features(
            games_df,
            batter_df,
            cross_league_priors=_batter_priors(),  # type: ignore[arg-type]
            custom_lineups_by_game_team={
                (1003, 1, "LAD"): [1091, 1092, 1003, 1004, 1005, 1006, 1007, 1008, 1009]
            },
        ),
        build_platoon_lineup_strength_features(games_df, pl.DataFrame()),
        build_platoon_lineup_strength_features(
            games_df.drop("home_sp_hand", "away_sp_hand", "event_seq"), batter_df
        ),
        build_platoon_lineup_strength_features(games_df.head(0), batter_df),
    ]
    assert digest(results) == "69e3f1c1f0a1f566"


def test_golden_bullpen_pregame() -> None:
    games_df, team_df, pitcher_df, _ = _build_synthetic_baseball_silver_tables()
    results = [
        build_bullpen_pregame_features(games_df, team_df, pitcher_df),
        build_bullpen_pregame_features(games_df, team_df),
        build_bullpen_pregame_features(games_df, pl.DataFrame(), pitcher_df),
        build_bullpen_pregame_features(games_df.drop("event_seq"), team_df, pitcher_df),
        build_bullpen_pregame_features(games_df.head(0), team_df, pitcher_df),
    ]
    assert digest(results) == "a145b19b0497f285"


def test_golden_team_history_features() -> None:
    games_df, team_df, _, _ = _build_synthetic_baseball_silver_tables()
    results = [
        _compute_team_history_features_for_games(games_df, team_df),
        _compute_team_history_features_for_games(games_df, pl.DataFrame()),
        _compute_team_history_features_for_games(games_df.drop("event_seq"), team_df),
        _compute_team_history_features_for_games(games_df.head(0), team_df),
    ]
    assert digest(results) == "63648c52df7e33a6"


def test_golden_stage1_game_features() -> None:
    games_df, team_df, pitcher_df, batter_df = _build_synthetic_baseball_silver_tables()
    flipped = games_df.with_columns(
        pl.when((pl.col("game_id") == 1003) & (pl.col("event_seq") == 1))
        .then(pl.lit("L"))
        .otherwise(pl.col("away_sp_hand"))
        .alias("away_sp_hand")
    )
    results = [
        build_baseball_stage1_game_features(games_df, team_df, pitcher_df, batter_df),
        build_baseball_stage1_game_features(flipped, team_df, pitcher_df, batter_df),
        build_baseball_stage1_game_features(
            games_df,
            team_df,
            pitcher_df,
            batter_df,
            cross_league_pitcher_priors=_pitcher_priors(),  # type: ignore[arg-type]
            cross_league_batter_priors=_batter_priors(),  # type: ignore[arg-type]
            custom_lineups_by_game_team={
                (1003, 1, "LAD"): [1091, 1092, 1003, 1004, 1005, 1006, 1007, 1008, 1009]
            },
        ),
        build_baseball_stage1_game_features(games_df, team_df),
        build_baseball_stage1_game_features(
            games_df.drop("sport", "league", "event_seq", "home_score", "away_score", strict=False),
            team_df,
            pitcher_df,
            batter_df,
        ),
        build_baseball_stage1_game_features(games_df.head(0), team_df, pitcher_df, batter_df),
    ]
    assert digest(results) == "fee0cf8258ae5e6d"
