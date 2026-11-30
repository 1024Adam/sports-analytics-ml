"""Golden digests for hockey Stage 1 / Stage 2 models (Phase 5 split regression guard)."""

from __future__ import annotations

from dataclasses import replace

import polars as pl

from sports_ml.sports.hockey.models.stage1_game import (
    Stage1BacktestResult,
    Stage1GameOutcomeModel,
    run_stage1_walk_forward_backtest,
)
from sports_ml.sports.hockey.models.stage2_player import Stage2PlayerProjectionModel
from tests.fixtures.hockey import synthetic_directional_stage1_df, synthetic_stage2_skater_df
from tests.golden.digest import digest


def _with_market(df: pl.DataFrame, *, prob: bool, odds: bool) -> pl.DataFrame:
    n = df.height
    cols: list[pl.Series] = []
    if prob:
        cols.append(
            pl.Series("market_prob_home", [0.45 + 0.1 * ((i * 7) % 5) / 5 for i in range(n)])
        )
    if odds:
        cols.append(pl.Series("market_home_decimal_odds", [1.7 + 0.05 * (i % 6) for i in range(n)]))
        cols.append(pl.Series("market_away_decimal_odds", [2.2 - 0.04 * (i % 6) for i in range(n)]))
    return df.with_columns(cols)


def _stage1_fit_results() -> dict[str, str]:
    df = synthetic_directional_stage1_df(n_games=100)
    train_df, val_df, test_df = df.slice(0, 70), df.slice(70, 15), df.slice(85, 15)
    out: dict[str, str] = {}
    for method in ("sigmoid", "isotonic"):
        model = Stage1GameOutcomeModel(calibration_method=method)
        model.fit(train_df, val_df)
        out[f"fit_val_{method}"] = digest(
            [model.feature_columns, model.predict(test_df), model.predict(test_df.clear())]
        )

    no_val = Stage1GameOutcomeModel().fit(df.slice(0, 90))
    out["fit_no_val"] = digest([no_val.feature_columns, no_val.predict(test_df)])

    tiny = Stage1GameOutcomeModel().fit(df.slice(0, 6))
    out["fit_tiny_no_val"] = digest([tiny.feature_columns, tiny.predict(test_df)])

    no_goals = df.drop("home_reg_goals", "away_reg_goals", "home_goals", "away_goals")
    ng_model = Stage1GameOutcomeModel().fit(no_goals.slice(0, 70), no_goals.slice(70, 15))
    out["fit_no_goal_cols"] = digest(ng_model.predict(no_goals.slice(85, 15)))

    only_home_goals = df.drop("away_reg_goals", "away_goals")
    oh_model = Stage1GameOutcomeModel().fit(only_home_goals.slice(0, 70), df.slice(70, 15))
    out["fit_home_goals_only"] = digest(oh_model.predict(df.slice(85, 15)))
    return out


def _backtest_digest(result: Stage1BacktestResult) -> str:
    return digest(
        {
            "oof_predictions": result.oof_predictions,
            "benchmark_report": result.benchmark_report.model_dump(),
            "fold_audits": result.fold_audits,
        },
        decimals=6,
    )


def _stage1_backtest_results() -> dict[str, str]:
    df = synthetic_directional_stage1_df(n_games=120)
    out: dict[str, str] = {}
    variants = {
        "plain": df,
        "market_prob_and_odds": _with_market(df, prob=True, odds=True),
        "market_prob_only": _with_market(df, prob=True, odds=False),
        "market_odds_only": _with_market(df, prob=False, odds=True),
    }
    for name, frame in variants.items():
        result = run_stage1_walk_forward_backtest(frame, n_splits=3, min_train_groups=15)
        out[name] = _backtest_digest(result)
    iso = run_stage1_walk_forward_backtest(
        df, n_splits=2, min_train_groups=20, calibration_method="isotonic", elo_blend_weight=0.4
    )
    out["isotonic"] = _backtest_digest(iso)
    return out


def _stage2_results() -> dict[str, str]:
    df = synthetic_stage2_skater_df(n_games=20)
    train_df = df.filter(pl.col("game_id") < 2024020118)
    test_df = df.filter(pl.col("game_id") >= 2024020118)
    out: dict[str, str] = {}

    model = Stage2PlayerProjectionModel(reconciliation_gamma=0.50)
    model.fit(train_df)
    out["predict"] = digest([model.feature_columns, model.predict(test_df)])
    out["predict_empty"] = digest(model.predict(test_df.clear()))

    reduced = df.drop(
        "opp_xga_per_60_5v5",
        "opp_goalie_gsax_per_60_shrunk",
        "stage1_expected_team_goals",
        "team_injury_vacated_toi_f_or_d",
    )
    r_train = reduced.filter(pl.col("game_id") < 2024020118)
    r_test = reduced.filter(pl.col("game_id") >= 2024020118)
    r_model = Stage2PlayerProjectionModel(reconciliation_gamma=0.25, gbdt_blend_weight=0.3)
    r_model.fit(r_train)
    out["predict_reduced_columns"] = digest(r_model.predict(r_test))
    return out


EXPECTED_STAGE1_FIT: dict[str, str] = {
    "fit_val_sigmoid": "7d1cdf43faec705b",
    "fit_val_isotonic": "3195be6afd3040cf",
    "fit_no_val": "d8430d73dc5be09d",
    "fit_tiny_no_val": "da24ab2292037adf",
    "fit_no_goal_cols": "398e2cc348e9c611",
    "fit_home_goals_only": "f8e2e86252cdfd82",
}
EXPECTED_STAGE1_BACKTEST: dict[str, str] = {
    "plain": "7ea44dfea0d1f5fe",
    "market_prob_and_odds": "479823c6a15db774",
    "market_prob_only": "11f85907f05c1206",
    "market_odds_only": "7644b25a1b0d5cd3",
    "isotonic": "93f7ffaee9df6c3c",
}
EXPECTED_STAGE2: dict[str, str] = {
    "predict": "93ed889a1fecc4ef",
    "predict_empty": "015790462d29b379",
    "predict_reduced_columns": "960018bc893e437d",
}


def test_stage1_fit_predict_golden() -> None:
    assert _stage1_fit_results() == EXPECTED_STAGE1_FIT


def test_stage1_walk_forward_golden() -> None:
    assert _stage1_backtest_results() == EXPECTED_STAGE1_BACKTEST


def test_backtest_digest_rounds_nested_metrics_without_masking_regressions() -> None:
    result = run_stage1_walk_forward_backtest(
        synthetic_directional_stage1_df(n_games=120), n_splits=3, min_train_groups=15
    )
    report = result.benchmark_report
    tiny_change = report.model.model_copy(update={"log_loss": report.model.log_loss + 1e-10})
    real_change = report.model.model_copy(update={"log_loss": report.model.log_loss + 0.001})
    assert _backtest_digest(result) == _backtest_digest(
        replace(result, benchmark_report=report.model_copy(update={"model": tiny_change}))
    )
    assert _backtest_digest(result) != _backtest_digest(
        replace(result, benchmark_report=report.model_copy(update={"model": real_change}))
    )


def test_stage2_predict_golden() -> None:
    assert _stage2_results() == EXPECTED_STAGE2
