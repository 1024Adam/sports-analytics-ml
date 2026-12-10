"""Scoring the live EPL prediction ledger against completed Silver matches (`ledger_scoring.py`)."""

from __future__ import annotations

import numpy as np
import polars as pl

from sports_ml.config import Settings
from sports_ml.core.modeling.evaluation import (
    MulticlassBenchmarkReport,
    compare_multiclass_against_baselines,
)
from sports_ml.core.modeling.ledger import select_team_games
from sports_ml.core.modeling.predictor import coalesce_right_columns


def load_soccer_scored_games(
    settings: Settings,
    *,
    team: str | None = None,
    last_games: int | None = None,
) -> pl.DataFrame:
    """Join eligible soccer rows and apply optional team/recent-game selection."""
    ledger_path = settings.paths.predictions_dir / "soccer_predictions.parquet"
    matches_path = settings.paths.silver_dir / "soccer" / "matches.parquet"
    if not ledger_path.exists():
        raise FileNotFoundError(f"No soccer prediction ledger found at '{ledger_path}'.")
    if not matches_path.exists():
        raise FileNotFoundError(f"No Silver matches table found at '{matches_path}'.")
    ledger_df = pl.read_parquet(ledger_path)
    matches_df = pl.read_parquet(matches_path).filter(
        (pl.col("game_state") == "FINAL") & pl.col("outcome_1x2").is_not_null()
    )
    sel_cols = ["match_date", "home_team", "away_team", "outcome_1x2"]
    for m_col in (
        "market_prob_home",
        "market_prob_draw",
        "market_prob_away",
        "market_home_decimal_odds",
        "market_draw_decimal_odds",
        "market_away_decimal_odds",
    ):
        if m_col in matches_df.columns:
            sel_cols.append(m_col)
    if "start_time_utc" in matches_df.columns and "start_time_utc" not in ledger_df.columns:
        sel_cols.append("start_time_utc")
    joined = ledger_df.join(
        matches_df.select(sel_cols),
        on=["match_date", "home_team", "away_team"],
        how="inner",
    )
    joined = coalesce_right_columns(
        joined,
        (
            "market_prob_home",
            "market_prob_draw",
            "market_prob_away",
            "market_home_decimal_odds",
            "market_draw_decimal_odds",
            "market_away_decimal_odds",
        ),
    )
    return select_team_games(
        joined,
        team=team,
        last_games=last_games,
        date_col="match_date",
        home_col="home_team",
        away_col="away_team",
        sort_cols=("match_id",) if "match_id" in joined.columns else (),
    )


def score_soccer_prediction_ledger(
    settings: Settings,
    *,
    team: str | None = None,
    last_games: int | None = None,
) -> MulticlassBenchmarkReport:
    """Join `data/predictions/soccer_predictions.parquet` against completed `FINAL` EPL matches."""
    joined = load_soccer_scored_games(settings, team=team, last_games=last_games)
    if joined.is_empty():
        raise ValueError("No completed FINAL matches matched the soccer prediction ledger yet.")

    joined = coalesce_right_columns(
        joined,
        (
            "market_prob_home",
            "market_prob_draw",
            "market_prob_away",
            "market_home_decimal_odds",
            "market_draw_decimal_odds",
            "market_away_decimal_odds",
        ),
    )
    model_probs = np.column_stack(
        [
            joined["home_win_prob"].to_numpy(),
            joined["draw_prob"].to_numpy(),
            joined["away_win_prob"].to_numpy(),
        ]
    )
    y_true = np.asarray(joined["outcome_1x2"].cast(pl.Int64).to_numpy(), dtype=np.int64)

    market_probs = (
        np.column_stack(
            [
                joined["market_prob_home"].cast(pl.Float64).to_numpy(),
                joined["market_prob_draw"].cast(pl.Float64).to_numpy(),
                joined["market_prob_away"].cast(pl.Float64).to_numpy(),
            ]
        )
        if {"market_prob_home", "market_prob_draw", "market_prob_away"}.issubset(joined.columns)
        else None
    )
    market_odds = (
        np.column_stack(
            [
                joined["market_home_decimal_odds"].cast(pl.Float64).to_numpy(),
                joined["market_draw_decimal_odds"].cast(pl.Float64).to_numpy(),
                joined["market_away_decimal_odds"].cast(pl.Float64).to_numpy(),
            ]
        )
        if {
            "market_home_decimal_odds",
            "market_draw_decimal_odds",
            "market_away_decimal_odds",
        }.issubset(joined.columns)
        else None
    )
    return compare_multiclass_against_baselines(
        model_probs,
        y_true,
        market_probs=market_probs,
        market_decimal_odds=market_odds,
    )
