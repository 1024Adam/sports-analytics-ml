"""Live prediction-ledger scoring for baseball (`models/ledger_scoring.py`)."""

from __future__ import annotations

import numpy as np
import polars as pl

from sports_ml.config import Settings
from sports_ml.core.modeling.evaluation import (
    BenchmarkComparisonReport,
    MulticlassBenchmarkReport,
    compare_against_baselines,
    compare_multiclass_against_baselines,
)
from sports_ml.core.modeling.ledger import select_team_games


def load_baseball_scored_games(
    settings: Settings,
    *,
    team: str | None = None,
    last_games: int | None = None,
) -> pl.DataFrame:
    """Join eligible baseball rows and apply optional team/recent-game selection."""
    ledger_path = settings.paths.predictions_dir / "baseball_predictions.parquet"
    silver_games_path = settings.paths.silver_dir / "baseball" / "games.parquet"
    if not ledger_path.exists():
        raise FileNotFoundError(f"Prediction ledger not found at '{ledger_path}'.")
    if not silver_games_path.exists():
        raise FileNotFoundError(f"Silver games not found at '{silver_games_path}'.")
    ledger_df = pl.read_parquet(ledger_path).unique(
        subset=["game_date", "home_team", "away_team", "event_seq"], keep="last"
    )
    completed_df = pl.read_parquet(silver_games_path).filter(
        (pl.col("game_state") == "FINAL") & (pl.col("home_runs").is_not_null())
    )
    completed_cols = [
        "game_date",
        "home_team",
        "away_team",
        "event_seq",
        "home_runs",
        "away_runs",
        "outcome_1x2",
        "home_win",
        "market_prob_home",
        "market_prob_draw",
        "market_prob_away",
        "market_home_decimal_odds",
        "market_draw_decimal_odds",
        "market_away_decimal_odds",
    ]
    if "start_time_utc" in completed_df.columns and "start_time_utc" not in ledger_df.columns:
        completed_cols.append("start_time_utc")
    joined = ledger_df.join(
        completed_df.select(completed_cols),
        on=["game_date", "home_team", "away_team", "event_seq"],
        how="inner",
    )
    return select_team_games(
        joined,
        team=team,
        last_games=last_games,
        date_col="game_date",
        home_col="home_team",
        away_col="away_team",
        sort_cols=("event_seq", "game_id") if "game_id" in joined.columns else ("event_seq",),
    )


def score_baseball_prediction_ledger(
    settings: Settings,
    *,
    team: str | None = None,
    last_games: int | None = None,
) -> tuple[BenchmarkComparisonReport | None, MulticlassBenchmarkReport | None]:
    """Score `data/predictions/baseball_predictions.parquet` against completed Silver games."""
    joined = load_baseball_scored_games(settings, team=team, last_games=last_games)
    if joined.is_empty():
        if team is not None:
            return None, None
        raise ValueError("No completed games matched entries in baseball_predictions.parquet.")

    mlb_part = joined.filter(pl.col("league") == "MLB")
    npb_part = joined.filter(pl.col("league") == "NPB")

    mlb_rep: BenchmarkComparisonReport | None = None
    if not mlb_part.is_empty():
        p_h = np.asarray(mlb_part["home_win_prob"].to_numpy(), dtype=np.float64)
        y_h = np.asarray(mlb_part["home_win"].cast(pl.Int64).to_numpy(), dtype=np.int64)
        mlb_rep = compare_against_baselines(
            p_h,
            y_h,
            train_home_win_rate=float(np.mean(y_h)),
        )

    npb_rep: MulticlassBenchmarkReport | None = None
    if not npb_part.is_empty():
        p_1x2 = np.column_stack(
            [
                npb_part["home_win_prob"].to_numpy(),
                npb_part["draw_prob"].to_numpy(),
                npb_part["away_win_prob"].to_numpy(),
            ]
        )
        y_1x2 = np.asarray(npb_part["outcome_1x2"].cast(pl.Int64).to_numpy(), dtype=np.int64)
        npb_rep = compare_multiclass_against_baselines(p_1x2, y_1x2)

    return mlb_rep, npb_rep
