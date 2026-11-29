"""NFL Stage 1 walk-forward backtest (`models/stage1/game.py`).

`Stage1FootballGameModel` (blended Elo / score / classifier win probability) lives in
`stage1/model.py`; this module owns the walk-forward backtest (`FoldBoundaryAudit` per fold,
season-bootstrap confidence intervals, per-era home-win priors, playoff / Week 1-4 slices). The
`stage1` package re-exports every public name from both modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from sports_ml.config import RANDOM_SEED
from sports_ml.core.data.frames import float_column
from sports_ml.core.features.temporal import sort_events_chronologically
from sports_ml.core.modeling.calibration import BinaryCalibrationMethod, clip_probabilities
from sports_ml.core.modeling.evaluation import (
    BenchmarkComparisonReport,
    EvaluationMetrics,
    compare_against_baselines,
    evaluate_probabilities,
)
from sports_ml.core.modeling.validation import FoldBoundaryAudit
from sports_ml.sports.football.models.stage1.model import (
    ERAS,
    HOME_MONOTONE_CONSTRAINTS,
    LEVEL_MONOTONE_CONSTRAINTS,
    FitBoundaryAudit,
    Stage1FootballGameModel,
    swap_home_away_features,
)

# ----------------------------------------------------------------------------------------
# Walk-forward backtest
# ----------------------------------------------------------------------------------------


class ScoreMetrics(BaseModel):
    """Expected-score accuracy against a league-mean baseline."""

    model_config = ConfigDict(frozen=True)

    n_games: int
    home_mae: float
    away_mae: float
    margin_mae: float
    total_mae: float
    home_rmse: float
    away_rmse: float
    margin_rmse: float
    total_rmse: float
    baseline_total_mae: float
    baseline_margin_mae: float


class BootstrapInterval(BaseModel):
    """Season-level bootstrap interval for a metric difference (negative = model better)."""

    model_config = ConfigDict(frozen=True)

    mean: float
    lower: float
    upper: float
    n_units: int


class SliceReport(BaseModel):
    """Model vs. baselines on a subset of games (e.g., playoffs or Weeks 1-4)."""

    model_config = ConfigDict(frozen=True)

    name: str
    n_games: int
    model: EvaluationMetrics
    qb_elo_baseline: EvaluationMetrics | None
    home_prior_baseline: EvaluationMetrics
    coin_flip_baseline: EvaluationMetrics


@dataclass(frozen=True)
class FootballStage1BacktestResult:
    """Out-of-sample walk-forward output (non-tie metrics; scores include all completed games)."""

    oof_predictions: pl.DataFrame
    benchmark_report: BenchmarkComparisonReport
    plain_elo_metrics: EvaluationMetrics | None
    score_metrics: ScoreMetrics
    slices: dict[str, SliceReport]
    era_home_win_rates: dict[str, float]
    log_loss_vs_home_prior: BootstrapInterval
    log_loss_vs_qb_elo: BootstrapInterval | None
    fold_audits: list[FoldBoundaryAudit]
    calibration_identity_folds: list[int] = field(default_factory=list)


def era_home_win_rates(df: pl.DataFrame) -> dict[str, float]:
    """Empirical home-win rate (ties excluded) per era."""
    out: dict[str, float] = {}
    mask = Stage1FootballGameModel.classifier_mask(df)
    for name, lo, hi in ERAS:
        sub = df.filter(mask & (pl.col("season") >= lo) & (pl.col("season") <= hi))
        if sub.height > 0:
            out[name] = float(sub.select(pl.col("home_win").cast(pl.Float64).mean()).item())
    return out


def _season_bootstrap(
    seasons: NDArray[np.int64],
    loss_model: NDArray[np.float64],
    loss_base: NDArray[np.float64],
    *,
    n_bootstrap: int,
    seed: int,
) -> BootstrapInterval:
    units = np.unique(seasons)
    diff_by_unit = {int(u): (loss_model[seasons == u] - loss_base[seasons == u]) for u in units}
    point = float(np.mean(loss_model - loss_base))
    if units.size < 2:
        return BootstrapInterval(mean=point, lower=point, upper=point, n_units=int(units.size))
    rng = np.random.default_rng(seed)
    means = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        picks = rng.choice(units, size=units.size, replace=True)
        means[b] = float(np.mean(np.concatenate([diff_by_unit[int(u)] for u in picks])))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return BootstrapInterval(mean=point, lower=float(lo), upper=float(hi), n_units=int(units.size))


def _per_game_log_loss(p: NDArray[np.float64], y: NDArray[np.int64]) -> NDArray[np.float64]:
    q = clip_probabilities(p)
    return np.asarray(-(y * np.log(q) + (1 - y) * np.log(1.0 - q)), dtype=np.float64)


def _score_metrics(oof: pl.DataFrame, league_mean: float) -> ScoreMetrics:
    s = oof.filter(pl.col("home_score").is_not_null() & pl.col("away_score").is_not_null())
    hs, as_ = float_column(s, "home_score", 0.0), float_column(s, "away_score", 0.0)
    ph = float_column(s, "expected_home_score", 0.0)
    pa = float_column(s, "expected_away_score", 0.0)

    def mae(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
        return float(np.mean(np.abs(a - b)))

    def rmse(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
        return float(np.sqrt(np.mean((a - b) ** 2)))

    return ScoreMetrics(
        n_games=s.height,
        home_mae=mae(hs, ph),
        away_mae=mae(as_, pa),
        margin_mae=mae(hs - as_, ph - pa),
        total_mae=mae(hs + as_, ph + pa),
        home_rmse=rmse(hs, ph),
        away_rmse=rmse(as_, pa),
        margin_rmse=rmse(hs - as_, ph - pa),
        total_rmse=rmse(hs + as_, ph + pa),
        baseline_total_mae=mae(hs + as_, np.full(hs.size, 2.0 * league_mean)),
        baseline_margin_mae=mae(hs - as_, np.zeros(hs.size)),
    )


def _slice_report(name: str, oof: pl.DataFrame, home_rate: float) -> SliceReport | None:
    sub = oof.filter(Stage1FootballGameModel.classifier_mask(oof))
    if sub.height < 5:
        return None
    y = Stage1FootballGameModel.binary_target(sub)
    base = compare_against_baselines(
        float_column(sub, "home_win_prob", 0.5),
        y,
        train_home_win_rate=home_rate,
        elo_probs=float_column(sub, "qb_elo_home_win_prob", 0.5)
        if "qb_elo_home_win_prob" in sub.columns
        else None,
    )
    return SliceReport(
        name=name,
        n_games=sub.height,
        model=base.model,
        qb_elo_baseline=base.elo_baseline,
        home_prior_baseline=base.home_win_rate_baseline,
        coin_flip_baseline=base.coin_flip_baseline,
    )


def _make_folds(
    completed: pl.DataFrame,
    *,
    min_train_seasons: int,
    test_unit: Literal["season", "week_block"],
    week_block_size: int,
) -> list[tuple[pl.DataFrame, pl.DataFrame]]:
    seasons = sorted(set(completed["season"].to_list()))
    folds: list[tuple[pl.DataFrame, pl.DataFrame]] = []
    for idx, season in enumerate(seasons):
        if idx < min_train_seasons:
            continue
        if test_unit == "season":
            folds.append(
                (
                    completed.filter(pl.col("season") < season),
                    completed.filter(pl.col("season") == season),
                )
            )
            continue
        weeks = sorted(set(completed.filter(pl.col("season") == season)["week"].to_list()))
        for i in range(0, len(weeks), week_block_size):
            block = weeks[i : i + week_block_size]
            block_df = completed.filter((pl.col("season") == season) & pl.col("week").is_in(block))
            start = block_df["start_time_utc"].min()
            folds.append((completed.filter(pl.col("start_time_utc") < start), block_df))
    return folds


def _home_rate(df: pl.DataFrame) -> float | None:
    sub = df.filter(Stage1FootballGameModel.classifier_mask(df))
    if sub.is_empty():
        return None
    return float(sub.select(pl.col("home_win").cast(pl.Float64).mean()).item())


def _run_fold(
    fold_idx: int,
    train: pl.DataFrame,
    test: pl.DataFrame,
    *,
    calibration_method: BinaryCalibrationMethod,
    min_calibration_samples: int,
    random_seed: int,
) -> tuple[pl.DataFrame, FoldBoundaryAudit | None, bool]:
    """Fit on `train`, predict `test`: `(oof_frame, boundary_audit, calibrator_is_identity)`."""
    model = Stage1FootballGameModel(
        calibration_method=calibration_method,
        min_calibration_samples=min_calibration_samples,
        random_seed=random_seed,
    ).fit(train)
    fa = model.fit_audit_
    assert fa is not None
    test_min, test_max = test["start_time_utc"].min(), test["start_time_utc"].max()
    assert isinstance(test_min, datetime) and isinstance(test_max, datetime)
    audit: FoldBoundaryAudit | None = None
    if fa.calibrator_min_time is not None and fa.calibrator_max_time is not None:
        audit = FoldBoundaryAudit(
            fold_index=fold_idx,
            gbdt_train_max_time=fa.gbdt_train_max_time,
            calibrator_min_time=fa.calibrator_min_time,
            calibrator_max_time=fa.calibrator_max_time,
            val_min_time=test_min,
            val_max_time=test_max,
        )
    oof = model.predict(test).with_columns(pl.lit(fold_idx, dtype=pl.Int32).alias("fold_index"))
    return oof, audit, model.calibrator.is_identity


def _bootstrap_intervals(
    clf: pl.DataFrame,
    y: NDArray[np.int64],
    p: NDArray[np.float64],
    qb_elo: NDArray[np.float64] | None,
    prior_rate: float,
    *,
    n_bootstrap: int,
    random_seed: int,
) -> tuple[BootstrapInterval, BootstrapInterval | None]:
    seasons = np.asarray(clf["season"].to_numpy(), dtype=np.int64)
    loss_m = _per_game_log_loss(p, y)
    ci_prior = _season_bootstrap(
        seasons,
        loss_m,
        _per_game_log_loss(np.full(p.size, prior_rate), y),
        n_bootstrap=n_bootstrap,
        seed=random_seed,
    )
    ci_elo = (
        _season_bootstrap(
            seasons,
            loss_m,
            _per_game_log_loss(qb_elo, y),
            n_bootstrap=n_bootstrap,
            seed=random_seed,
        )
        if qb_elo is not None
        else None
    )
    return ci_prior, ci_elo


def _backtest_slices(oof: pl.DataFrame, prior_rate: float) -> dict[str, SliceReport]:
    slices: dict[str, SliceReport] = {}
    candidates = {
        "playoffs": oof.filter(pl.col("season_type") != "REG"),
        "weeks_1_4": oof.filter((pl.col("season_type") == "REG") & (pl.col("week") <= 4)),
    }
    for name, frame in candidates.items():
        rep = _slice_report(name, frame, prior_rate)
        if rep is not None:
            slices[name] = rep
    return slices


def run_football_stage1_walk_forward_backtest(
    features_df: pl.DataFrame,
    *,
    min_train_seasons: int = 3,
    test_unit: Literal["season", "week_block"] = "season",
    week_block_size: int = 6,
    calibration_method: BinaryCalibrationMethod = "platt",
    min_calibration_samples: int = 400,
    n_bootstrap: int = 1000,
    random_seed: int = RANDOM_SEED,
) -> FootballStage1BacktestResult:
    """Expanding-window, week-aligned walk-forward backtest (train -> calibrate -> test).

    Every fold trains on games strictly before the test block, calibrates on the latest pooled
    prior seasons *after* the GBDT block, and tests on whole future seasons (or week blocks).
    Ties stay in Elo and score evaluation but are excluded from probability metrics.
    """
    completed = sort_events_chronologically(
        features_df.filter(pl.col("home_score").is_not_null() & pl.col("away_score").is_not_null())
    )
    folds = _make_folds(
        completed,
        min_train_seasons=min_train_seasons,
        test_unit=test_unit,
        week_block_size=week_block_size,
    )
    if not folds:
        raise ValueError(
            f"Need more than {min_train_seasons} seasons of completed games for a backtest."
        )

    oof_frames: list[pl.DataFrame] = []
    audits: list[FoldBoundaryAudit] = []
    identity_folds: list[int] = []
    for fold_idx, (train, test) in enumerate(folds):
        fold_oof, audit, is_identity = _run_fold(
            fold_idx,
            train,
            test,
            calibration_method=calibration_method,
            min_calibration_samples=min_calibration_samples,
            random_seed=random_seed,
        )
        if audit is not None:
            audits.append(audit)
        if is_identity:
            identity_folds.append(fold_idx)
        oof_frames.append(fold_oof)
    oof = pl.concat(oof_frames, how="vertical")

    clf = oof.filter(Stage1FootballGameModel.classifier_mask(oof))
    y = Stage1FootballGameModel.binary_target(clf)
    p = float_column(clf, "home_win_prob", 0.5)
    first_test_season = int(oof.select(pl.col("season").min()).item())
    prior_rate = _home_rate(completed.filter(pl.col("season") < first_test_season))
    if prior_rate is None:
        prior_rate = float(np.mean(y))
    qb_elo = (
        float_column(clf, "qb_elo_home_win_prob", 0.5)
        if "qb_elo_home_win_prob" in clf.columns
        else None
    )
    report = compare_against_baselines(p, y, train_home_win_rate=prior_rate, elo_probs=qb_elo)
    plain_elo = (
        evaluate_probabilities(float_column(clf, "elo_home_win_prob", 0.5), y)
        if "elo_home_win_prob" in clf.columns
        else None
    )
    ci_prior, ci_elo = _bootstrap_intervals(
        clf, y, p, qb_elo, prior_rate, n_bootstrap=n_bootstrap, random_seed=random_seed
    )
    slices = _backtest_slices(oof, prior_rate)

    league_mean = float(
        completed.select(((pl.col("home_score") + pl.col("away_score")) / 2.0).mean()).item()
    )
    return FootballStage1BacktestResult(
        oof_predictions=oof,
        benchmark_report=report,
        plain_elo_metrics=plain_elo,
        score_metrics=_score_metrics(oof, league_mean),
        slices=slices,
        era_home_win_rates=era_home_win_rates(completed),
        log_loss_vs_home_prior=ci_prior,
        log_loss_vs_qb_elo=ci_elo,
        fold_audits=audits,
        calibration_identity_folds=identity_folds,
    )


__all__ = [
    "BootstrapInterval",
    "FitBoundaryAudit",
    "FootballStage1BacktestResult",
    "HOME_MONOTONE_CONSTRAINTS",
    "LEVEL_MONOTONE_CONSTRAINTS",
    "ScoreMetrics",
    "SliceReport",
    "Stage1FootballGameModel",
    "era_home_win_rates",
    "run_football_stage1_walk_forward_backtest",
    "swap_home_away_features",
]
