"""Out-of-fold evaluation for the baseball Stage 1 walk-forward backtest (`stage1_backtest.py`)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray

from sports_ml.core.market.market import devig_probabilities
from sports_ml.core.modeling.evaluation import (
    BenchmarkComparisonReport,
    MulticlassBenchmarkReport,
    compare_against_baselines,
    compare_multiclass_against_baselines,
    evaluate_probabilities,
)
from sports_ml.core.modeling.validation import FoldBoundaryAudit
from sports_ml.sports.baseball.models.stage1_targets import (
    extract_target_1x2,
    extract_target_binary,
)


@dataclass(frozen=True)
class BaseballStage1BacktestResult:
    """Out-of-sample walk-forward backtest output for MLB (2-way) & NPB (3-way + DNB)."""

    oof_predictions: pl.DataFrame
    mlb_benchmark_report: BenchmarkComparisonReport | None
    npb_benchmark_report: MulticlassBenchmarkReport | None
    npb_dnb_log_loss: float | None
    fold_audits: list[FoldBoundaryAudit]


def evaluate_mlb_oof(oof_df: pl.DataFrame) -> BenchmarkComparisonReport | None:
    """MLB 2-Way evaluation of out-of-fold predictions against Elo / market baselines."""
    mlb_oof = oof_df.filter(pl.col("league") == "MLB") if "league" in oof_df.columns else oof_df
    mlb_report: BenchmarkComparisonReport | None = None
    if not mlb_oof.is_empty():
        y_mlb = extract_target_binary(mlb_oof)
        p_mlb = np.asarray(mlb_oof["home_win_prob"].to_numpy(), dtype=np.float64)
        elo_mlb = (
            np.asarray(mlb_oof["elo_home_win_prob"].to_numpy(), dtype=np.float64)
            if "elo_home_win_prob" in mlb_oof.columns
            else None
        )
        mkt_p_mlb: NDArray[np.float64] | None = None
        mkt_odds_mlb: NDArray[np.float64] | None = None
        if {"market_prob_home", "market_prob_away"}.issubset(mlb_oof.columns):
            mkt_p_mlb = np.asarray(
                mlb_oof["market_prob_home"].cast(pl.Float64).to_numpy(), dtype=np.float64
            )
            if {"market_home_decimal_odds", "market_away_decimal_odds"}.issubset(mlb_oof.columns):
                mkt_odds_mlb = np.column_stack(
                    [
                        mlb_oof["market_home_decimal_odds"].cast(pl.Float64).to_numpy(),
                        mlb_oof["market_away_decimal_odds"].cast(pl.Float64).to_numpy(),
                    ]
                )
        elif {"market_home_decimal_odds", "market_away_decimal_odds"}.issubset(mlb_oof.columns):
            raw_o = np.column_stack(
                [
                    mlb_oof["market_home_decimal_odds"].cast(pl.Float64).to_numpy(),
                    mlb_oof["market_away_decimal_odds"].cast(pl.Float64).to_numpy(),
                ]
            )
            mkt_odds_mlb = raw_o
            valid_mask = np.all(np.isfinite(raw_o) & (raw_o > 1.0), axis=1)
            mkt_p_mlb = np.full(mlb_oof.height, np.nan, dtype=np.float64)
            if np.any(valid_mask):
                mkt_p_mlb[valid_mask] = devig_probabilities(raw_o[valid_mask], method="power")[:, 0]

        mlb_report = compare_against_baselines(
            p_mlb,
            y_mlb,
            train_home_win_rate=float(np.mean(y_mlb)),
            elo_probs=elo_mlb,
            market_probs=mkt_p_mlb,
            market_decimal_odds=mkt_odds_mlb,
        )
    return mlb_report


def evaluate_npb_oof(
    oof_df: pl.DataFrame,
) -> tuple[MulticlassBenchmarkReport | None, float | None]:
    """NPB 3-Way (1X2 + RPS + DNB) evaluation; returns `(report, draw-no-bet log loss)`."""
    npb_oof = (
        oof_df.filter(pl.col("league") == "NPB") if "league" in oof_df.columns else pl.DataFrame()
    )
    npb_report: MulticlassBenchmarkReport | None = None
    npb_dnb_ll: float | None = None
    if not npb_oof.is_empty():
        y_npb = extract_target_1x2(npb_oof)
        p_npb = np.column_stack(
            [
                npb_oof["home_win_prob"].to_numpy(),
                npb_oof["draw_prob"].to_numpy(),
                npb_oof["away_win_prob"].to_numpy(),
            ]
        )
        elo_npb: NDArray[np.float64] | None = None
        if {"elo_home_win_prob", "elo_draw_prob", "elo_away_win_prob"}.issubset(npb_oof.columns):
            elo_npb = np.column_stack(
                [
                    npb_oof["elo_home_win_prob"].to_numpy(),
                    npb_oof["elo_draw_prob"].to_numpy(),
                    npb_oof["elo_away_win_prob"].to_numpy(),
                ]
            )
        counts = np.bincount(y_npb, minlength=3).astype(np.float64)
        emp_prior = (counts + 0.5) / np.sum(counts + 0.5)

        mkt_p_npb: NDArray[np.float64] | None = None
        mkt_odds_npb: NDArray[np.float64] | None = None
        if {"market_prob_home", "market_prob_draw", "market_prob_away"}.issubset(npb_oof.columns):
            mkt_p_npb = np.column_stack(
                [
                    npb_oof["market_prob_home"].cast(pl.Float64).to_numpy(),
                    npb_oof["market_prob_draw"].cast(pl.Float64).to_numpy(),
                    npb_oof["market_prob_away"].cast(pl.Float64).to_numpy(),
                ]
            )
            if {
                "market_home_decimal_odds",
                "market_draw_decimal_odds",
                "market_away_decimal_odds",
            }.issubset(npb_oof.columns):
                mkt_odds_npb = np.column_stack(
                    [
                        npb_oof["market_home_decimal_odds"].cast(pl.Float64).to_numpy(),
                        npb_oof["market_draw_decimal_odds"].cast(pl.Float64).to_numpy(),
                        npb_oof["market_away_decimal_odds"].cast(pl.Float64).to_numpy(),
                    ]
                )

        npb_report = compare_multiclass_against_baselines(
            p_npb,
            y_npb,
            elo_probs=elo_npb,
            empirical_prior=(float(emp_prior[0]), float(emp_prior[1]), float(emp_prior[2])),
            market_probs=mkt_p_npb,
            market_decimal_odds=mkt_odds_npb,
        )
        decisive_mask = y_npb != 1
        if np.any(decisive_mask):
            y_dnb = (y_npb[decisive_mask] == 0).astype(np.int64)
            p_dnb = np.asarray(npb_oof["home_dnb_prob"].to_numpy()[decisive_mask], dtype=np.float64)
            npb_dnb_ll = evaluate_probabilities(p_dnb, y_dnb).log_loss
    return npb_report, npb_dnb_ll
