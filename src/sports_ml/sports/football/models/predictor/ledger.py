"""Prediction ledger persistence and live scoring for the football predictor.

Split out of `models/predictor.py`, which re-exports `FootballLedgerScore`,
`score_football_prediction_ledger`, and the ledger file names.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Final

import numpy as np
import polars as pl

from sports_ml.config import Settings
from sports_ml.core.modeling.evaluation import BenchmarkComparisonReport, compare_against_baselines
from sports_ml.core.modeling.ledger import select_team_games
from sports_ml.core.modeling.predictor import append_ledger_row
from sports_ml.core.modeling.registry import ModelMetadata
from sports_ml.sports.football.models.market_eval import (
    FootballMarketEvaluation,
    evaluate_football_market,
)
from sports_ml.sports.football.models.predictor.types import FootballMatchupPrediction
from sports_ml.sports.football.models.stage2_player import PROJECTION_COLUMNS

TEAM_LEDGER_NAME: Final[str] = "football_predictions.parquet"
PLAYER_LEDGER_NAME: Final[str] = "football_player_predictions.parquet"

_PLAYER_LEDGER_KEYS: Final[tuple[str, ...]] = (
    "game_id",
    "team",
    "player_id",
    "player_name",
    "position",
    "p_active",
    *PROJECTION_COLUMNS,
    "prob_anytime_td",
)


def append_prediction_ledger(
    settings: Settings,
    metadata: ModelMetadata,
    predictions: list[FootballMatchupPrediction],
    now: datetime,
) -> None:
    """Append team (and, when present, player) rows for `predictions` stamped at `now`."""
    if not predictions:
        return
    pred_dir = settings.paths.predictions_dir
    pred_dir.mkdir(parents=True, exist_ok=True)
    team_rows = pl.DataFrame(
        {
            "predicted_at_utc": [now] * len(predictions),
            "game_id": [p.game_id for p in predictions],
            "season": [p.season for p in predictions],
            "week": [p.week for p in predictions],
            "season_type": [p.season_type for p in predictions],
            "game_date": [p.game_date for p in predictions],
            "home_team": [p.home_team for p in predictions],
            "away_team": [p.away_team for p in predictions],
            "model_version": [metadata.model_version] * len(predictions),
            "home_win_prob": [p.home_win_prob for p in predictions],
            "away_win_prob": [p.away_win_prob for p in predictions],
            "expected_home_score": [p.expected_home_score for p in predictions],
            "expected_away_score": [p.expected_away_score for p in predictions],
            "expected_margin": [p.expected_margin for p in predictions],
            "expected_total": [p.expected_total for p in predictions],
            "home_qb_id": [p.home_qb.qb_id for p in predictions],
            "away_qb_id": [p.away_qb.qb_id for p in predictions],
            "home_qb_status": [p.home_qb.status for p in predictions],
            "away_qb_status": [p.away_qb.status for p in predictions],
            "warnings": [",".join(p.warnings) for p in predictions],
            "market_spread_home_at_pred": [p.market_spread_home for p in predictions],
            "market_total_at_pred": [p.market_total_points for p in predictions],
            "market_prob_home_at_pred": [p.market_prob_home for p in predictions],
        },
        schema_overrides={
            "market_spread_home_at_pred": pl.Float64,
            "market_total_at_pred": pl.Float64,
            "market_prob_home_at_pred": pl.Float64,
            "home_qb_id": pl.Int64,
            "away_qb_id": pl.Int64,
            "predicted_at_utc": pl.Datetime("us", "UTC"),
        },
    )
    append_ledger_row(pred_dir / TEAM_LEDGER_NAME, team_rows)

    player_frames = [
        side.select([c for c in _PLAYER_LEDGER_KEYS if c in side.columns])
        for p in predictions
        if p.player_projections is not None
        for side in (p.player_projections.home, p.player_projections.away)
        if not side.is_empty()
    ]
    if player_frames:
        players = pl.concat(player_frames, how="diagonal").with_columns(
            pl.lit(now).cast(pl.Datetime("us", "UTC")).alias("predicted_at_utc"),
            pl.lit(metadata.model_version).alias("model_version"),
        )
        append_ledger_row(pred_dir / PLAYER_LEDGER_NAME, players)


@dataclass(frozen=True)
class FootballLedgerScore:
    """Live-ledger scoring result: game-level benchmark report and player projection MAE."""

    report: BenchmarkComparisonReport
    n_games: int
    player_mae: dict[str, float]
    n_player_rows: int
    market: FootballMarketEvaluation | None = None


def load_football_scored_games(
    settings: Settings,
    *,
    team: str | None = None,
    last_games: int | None = None,
) -> pl.DataFrame:
    """Join eligible football rows and apply optional team/recent-game selection."""
    ledger_path = settings.paths.predictions_dir / TEAM_LEDGER_NAME
    games_path = settings.paths.silver_dir / "football" / "games.parquet"
    if not ledger_path.exists():
        raise FileNotFoundError(f"Prediction ledger not found at '{ledger_path}'.")
    if not games_path.exists():
        raise FileNotFoundError(f"Silver games table not found at '{games_path}'.")
    ledger = pl.read_parquet(ledger_path).unique(subset=["game_id"], keep="last")
    completed = pl.read_parquet(games_path).filter(
        (pl.col("game_state") == "FINAL")
        & pl.col("home_score").is_not_null()
        & (pl.col("is_tie").fill_null(0) == 0)
    )
    completed_cols = [
        "game_id",
        "game_date",
        "home_team",
        "away_team",
        "home_win",
        "market_prob_home",
    ]
    if "start_time_utc" in completed.columns and "start_time_utc" not in ledger.columns:
        completed_cols.append("start_time_utc")
    joined = ledger.join(
        completed.select(completed_cols),
        on="game_id",
        how="inner",
    )
    return select_team_games(
        joined,
        team=team,
        last_games=last_games,
        date_col="game_date",
        home_col="home_team",
        away_col="away_team",
        sort_cols=("week", "game_id") if "week" in joined.columns else ("game_id",),
    )


def score_football_prediction_ledger(
    settings: Settings,
    *,
    team: str | None = None,
    last_games: int | None = None,
) -> FootballLedgerScore:
    """Score the football ledger(s) against completed Silver games / player logs."""
    joined = load_football_scored_games(settings, team=team, last_games=last_games)
    if joined.is_empty():
        raise ValueError("No completed games matched entries in football_predictions.parquet.")
    p_home = np.asarray(joined["home_win_prob"].to_numpy(), dtype=np.float64)
    y = np.asarray(joined["home_win"].cast(pl.Int64).to_numpy(), dtype=np.int64)
    market = joined["market_prob_home"]
    market_probs = (
        np.asarray(market.to_numpy(), dtype=np.float64) if market.null_count() == 0 else None
    )
    report = compare_against_baselines(
        p_home,
        y,
        train_home_win_rate=float(np.mean(y)),
        market_probs=market_probs,
    )
    player_mae, n_players = _score_player_ledger(
        settings,
        game_ids=joined["game_id"].to_list() if team is not None else None,
    )
    games_path = settings.paths.silver_dir / "football" / "games.parquet"
    ledger = pl.read_parquet(settings.paths.predictions_dir / TEAM_LEDGER_NAME)
    if team is not None:
        ledger = ledger.filter(pl.col("game_id").is_in(joined["game_id"].to_list()))
    market_eval = evaluate_football_market(ledger, pl.read_parquet(games_path))
    return FootballLedgerScore(
        report=report,
        n_games=joined.height,
        player_mae=player_mae,
        n_player_rows=n_players,
        market=market_eval,
    )


def _score_player_ledger(
    settings: Settings,
    *,
    game_ids: list[str] | None = None,
) -> tuple[dict[str, float], int]:
    path = settings.paths.predictions_dir / PLAYER_LEDGER_NAME
    logs_path = settings.paths.silver_dir / "football" / "player_game_logs.parquet"
    if not path.exists() or not logs_path.exists():
        return {}, 0
    ledger = pl.read_parquet(path).unique(subset=["game_id", "team", "player_id"], keep="last")
    if game_ids is not None:
        ledger = ledger.filter(pl.col("game_id").is_in(game_ids))
    actual = pl.read_parquet(logs_path).select(
        "game_id",
        "team",
        "player_id",
        pl.col("pass_attempts").alias("actual_pass_att"),
        pl.col("pass_yards").alias("actual_pass_yds"),
        pl.col("carries").alias("actual_carries"),
        pl.col("rush_yards").alias("actual_rush_yds"),
        pl.col("targets").alias("actual_targets"),
        pl.col("rec_yards").alias("actual_rec_yds"),
    )
    joined = ledger.join(actual, on=["game_id", "team", "player_id"], how="inner")
    if joined.is_empty():
        return {}, 0
    mae: dict[str, float] = {}
    for pos, proj_col, act_col in (
        ("QB", "proj_pass_att", "actual_pass_att"),
        ("QB", "proj_pass_yds", "actual_pass_yds"),
        ("RB", "proj_carries", "actual_carries"),
        ("RB", "proj_rush_yds", "actual_rush_yds"),
        ("WR", "proj_targets", "actual_targets"),
        ("WR", "proj_rec_yds", "actual_rec_yds"),
        ("TE", "proj_targets", "actual_targets"),
        ("TE", "proj_rec_yds", "actual_rec_yds"),
    ):
        sub = joined.filter(pl.col("position") == pos).drop_nulls([proj_col, act_col])
        if not sub.is_empty():
            diff = sub[proj_col].cast(pl.Float64) - sub[act_col].cast(pl.Float64)
            mae[f"{pos}_{proj_col}"] = float(diff.abs().mean())  # type: ignore[arg-type]
    return mae, joined.height
