"""Golden regression digests for the soccer Stage 1/Stage 2 models and predictor (Phase 5 split)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from rich.console import Console

from sports_ml.config import get_settings
from sports_ml.sports.plugin import IngestRequest
from sports_ml.sports.soccer.models import (
    SoccerMatchupPredictor,
    build_and_persist_soccer_gold_features,
    score_soccer_prediction_ledger,
)
from sports_ml.sports.soccer.models.stage1 import (
    Stage1SoccerMatchModel,
    run_soccer_stage1_walk_forward_backtest,
)
from sports_ml.sports.soccer.models.stage2_player import Stage2SoccerPlayerModel
from sports_ml.sports.soccer.service import build_soccer_features, ingest_soccer, train_soccer
from tests.golden.digest import digest
from tests.sports.soccer.models.test_stage1_model import _synthetic_directional_soccer_stage1_df
from tests.sports.soccer.models.test_stage2_player import _synthetic_soccer_stage2_df
from tests.sports.soccer.test_soccer_cli_e2e import _write_offline_soccer_fixtures


def _stage1_state(model: Stage1SoccerMatchModel, test_df: pl.DataFrame) -> Any:
    return {
        "features": model.feature_columns,
        "home_default": model._default_home_goals,
        "away_default": model._default_away_goals,
        "preds": model.predict(test_df),
        "empty": model.predict(test_df.head(0)),
    }


def _case_s1_fit_with_val() -> Any:
    df = _synthetic_directional_soccer_stage1_df(n_matches=120)
    out = {}
    for method in ("sigmoid", "isotonic"):
        model = Stage1SoccerMatchModel(calibration_method=method)
        model.fit(df.slice(0, 80), df.slice(80, 20))
        out[method] = _stage1_state(model, df.slice(100, 20))
    return out


def _case_s1_fit_no_val() -> Any:
    df = _synthetic_directional_soccer_stage1_df(n_matches=120)
    model = Stage1SoccerMatchModel()
    model.fit(df.slice(0, 100))
    return _stage1_state(model, df.slice(100, 20))


def _case_s1_fit_few_timestamps() -> Any:
    df = _synthetic_directional_soccer_stage1_df(n_matches=60)
    ts = df["start_time_utc"].unique().sort().to_list()[:3]
    clustered = df.head(45).with_columns(
        pl.Series("start_time_utc", [ts[i % 3] for i in range(45)]).dt.cast_time_unit("us")
    )
    model = Stage1SoccerMatchModel()
    model.fit(clustered)
    return _stage1_state(model, df.slice(45, 10))


def _case_s1_fit_missing_class_no_goals() -> Any:
    df = _synthetic_directional_soccer_stage1_df(n_matches=120)
    train = df.slice(0, 80).filter(pl.col("outcome_1x2") != 1).drop("home_goals", "away_goals")
    model = Stage1SoccerMatchModel()
    model.fit(train, df.slice(80, 20))
    return _stage1_state(model, df.slice(100, 20).drop("home_goals", "away_goals"))


def _case_s1_fit_errors() -> Any:
    df = _synthetic_directional_soccer_stage1_df(n_matches=120)
    messages = []
    for train, val in (
        (df.head(0), None),
        (df.slice(0, 50), df.head(0)),
        (df.slice(0, 90), df.slice(70, 40)),
    ):
        try:
            Stage1SoccerMatchModel().fit(train, val)
        except ValueError as exc:
            messages.append(str(exc))
    try:
        Stage1SoccerMatchModel().predict(df)
    except RuntimeError as exc:
        messages.append(str(exc))
    return messages


def _backtest_state(df: pl.DataFrame, **kwargs: Any) -> Any:
    result = run_soccer_stage1_walk_forward_backtest(df, **kwargs)
    return {
        "oof": result.oof_predictions,
        "report": result.benchmark_report.model_dump(),
        "audits": result.fold_audits,
    }


def _with_market(df: pl.DataFrame, *, probs: bool) -> pl.DataFrame:
    n = df.height
    odds = {
        "market_home_decimal_odds": [2.0 + 0.05 * (i % 7) for i in range(n)],
        "market_draw_decimal_odds": [3.4 + 0.02 * (i % 5) for i in range(n)],
        "market_away_decimal_odds": [3.8 - 0.04 * (i % 6) for i in range(n)],
    }
    cols = {k: pl.Series(k, v) for k, v in odds.items()}
    if probs:
        cols["market_prob_home"] = pl.Series(
            "market_prob_home", [0.45 + 0.01 * (i % 4) for i in range(n)]
        )
        cols["market_prob_draw"] = pl.Series("market_prob_draw", [0.27] * n)
        cols["market_prob_away"] = pl.Series(
            "market_prob_away", [0.28 - 0.01 * (i % 4) for i in range(n)]
        )
    return df.with_columns(list(cols.values()))


def _case_s1_backtest_base() -> Any:
    df = _synthetic_directional_soccer_stage1_df(n_matches=140)
    return _backtest_state(df, n_splits=3, min_train_groups=15)


def _case_s1_backtest_isotonic_goals_only() -> Any:
    df = _synthetic_directional_soccer_stage1_df(n_matches=140)
    no_outcome = df.drop("outcome_1x2", "elo_home_win_prob", "elo_draw_prob", "elo_away_win_prob")
    return _backtest_state(
        no_outcome, n_splits=2, min_train_groups=20, calibration_method="isotonic"
    )


def _case_s1_backtest_market_probs() -> Any:
    df = _with_market(_synthetic_directional_soccer_stage1_df(n_matches=140), probs=True)
    return _backtest_state(df, n_splits=3, min_train_groups=15)


def _case_s1_backtest_market_odds_only() -> Any:
    df = _with_market(_synthetic_directional_soccer_stage1_df(n_matches=140), probs=False)
    return _backtest_state(df, n_splits=3, min_train_groups=15)


def _s2_state(model: Stage2SoccerPlayerModel, test_df: pl.DataFrame) -> Any:
    return {
        "features": model.feature_columns,
        "preds": model.predict(test_df),
        "empty": model.predict(test_df.head(0)),
    }


def _case_s2_predict_full() -> Any:
    outfield, _ = _synthetic_soccer_stage2_df(n_matches=18)
    model = Stage2SoccerPlayerModel().fit(outfield)
    test = outfield.filter(pl.col("match_id") >= 2024017)
    return {
        "base": _s2_state(model, test),
        "low_env": model.predict(
            test.with_columns(
                pl.lit(1.05, dtype=pl.Float64).alias("stage1_expected_team_goals"),
                pl.lit(0.35, dtype=pl.Float64).alias("opp_gk_gsaa_per_90_shrunk"),
                pl.lit(0.5, dtype=pl.Float64).alias("availability_weight"),
                pl.lit(25.0, dtype=pl.Float64).alias("team_injury_vacated_minutes_pos"),
            )
        ),
    }


def _case_s2_predict_minimal_columns() -> Any:
    outfield, _ = _synthetic_soccer_stage2_df(n_matches=18)
    reduced = outfield.drop(
        "team_injury_vacated_minutes_pos",
        "availability_weight",
        "is_penalty_taker",
        "is_set_piece_taker",
        "opp_xga_per_90",
        "opp_gk_gsaa_per_90_shrunk",
        "stage1_expected_team_goals",
    )
    model = Stage2SoccerPlayerModel(gbdt_blend_weight=0.3, random_seed=7).fit(reduced)
    return _s2_state(model, reduced.filter(pl.col("match_id") >= 2024017))


def _case_s2_no_scoring_signal() -> Any:
    outfield, _ = _synthetic_soccer_stage2_df(n_matches=12)
    zeroed = outfield.with_columns(
        pl.lit(0, dtype=pl.Int64).alias("goals"),
        pl.lit(0, dtype=pl.Int64).alias("assists"),
        pl.lit(0, dtype=pl.Int64).alias("shots"),
        pl.lit(0, dtype=pl.Int64).alias("sot"),
    )
    model = Stage2SoccerPlayerModel().fit(zeroed)
    return _s2_state(model, zeroed.filter(pl.col("match_id") >= 2024011))


CASES: dict[str, Callable[[], Any]] = {
    "s1_fit_with_val": _case_s1_fit_with_val,
    "s1_fit_no_val": _case_s1_fit_no_val,
    "s1_fit_few_timestamps": _case_s1_fit_few_timestamps,
    "s1_fit_missing_class_no_goals": _case_s1_fit_missing_class_no_goals,
    "s1_fit_errors": _case_s1_fit_errors,
    "s1_backtest_base": _case_s1_backtest_base,
    "s1_backtest_isotonic_goals_only": _case_s1_backtest_isotonic_goals_only,
    "s1_backtest_market_probs": _case_s1_backtest_market_probs,
    "s1_backtest_market_odds_only": _case_s1_backtest_market_odds_only,
    "s2_predict_full": _case_s2_predict_full,
    "s2_predict_minimal_columns": _case_s2_predict_minimal_columns,
    "s2_no_scoring_signal": _case_s2_no_scoring_signal,
}

EXPECTED: dict[str, str] = {
    "s1_backtest_base": "543674bcafbb06af",
    "s1_backtest_isotonic_goals_only": "61d45f5289970721",
    "s1_backtest_market_odds_only": "54b4868a450f1688",
    "s1_backtest_market_probs": "8f1c62e2d55b8b19",
    "s1_fit_errors": "c8675517fdb0ded2",
    "s1_fit_few_timestamps": "a8c3ab056e1afb4d",
    "s1_fit_missing_class_no_goals": "0ecdfc5f716f15d7",
    "s1_fit_no_val": "2d11cda4d6ebe3ec",
    "s1_fit_with_val": "e4d76e3e65e00752",
    "s2_no_scoring_signal": "077a8035f8c2f582",
    "s2_predict_full": "9fe2b964bfb0c2ad",
    "s2_predict_minimal_columns": "6d0775917cca7953",
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_soccer_model_golden_digest(name: str) -> None:
    assert digest(CASES[name]()) == EXPECTED[name]


# --- Predictor (end-to-end bundle built from the offline CLI fixtures) -----------------------


@pytest.fixture(scope="module")
def trained_root(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("soccer_predictor_golden")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SPORTS_ML_ROOT_DIR", str(root))
        _write_offline_soccer_fixtures(root / "data" / "raw")
        settings = get_settings(root_dir=root)
        console = Console(quiet=True)
        ingest_soccer(settings, IngestRequest(offline=True), console)
        build_soccer_features(settings, console)
        train_soccer(settings, version="v1", include_stage2=True, console=console)
        yield root


def _prediction_state(pred: Any) -> Any:
    state = pred.model_dump()
    return state


def _predictor(root: Path) -> SoccerMatchupPredictor:
    settings = get_settings(root_dir=root)
    return SoccerMatchupPredictor.from_artifacts(
        settings.paths.artifacts_dir / "soccer" / "latest", settings=settings
    )


def _case_predict_historical(root: Path) -> Any:
    pred = _predictor(root).predict_matchup(
        "ARS", "MCI", date(2024, 8, 20), offline=True, persist_ledger=False
    )
    return _prediction_state(pred)


def _case_predict_future_players(root: Path) -> Any:
    pred = _predictor(root).predict_matchup(
        "ARS", "MCI", date(2024, 10, 5), include_players=True, offline=True, persist_ledger=False
    )
    return _prediction_state(pred)


def _case_predict_synthesized_row(root: Path) -> Any:
    predictor = _predictor(root)
    plain = predictor.predict_matchup(
        "ARS", "LIV", date(2024, 11, 2), offline=True, persist_ledger=False
    )
    with_players = predictor.predict_matchup(
        "ARS", "LIV", date(2024, 11, 2), include_players=True, offline=True, persist_ledger=False
    )
    return _prediction_state(plain), _prediction_state(with_players)


def _case_gold_features(root: Path) -> Any:
    return build_and_persist_soccer_gold_features(get_settings(root_dir=root))


def _case_score_ledger(root: Path) -> Any:
    predictor = _predictor(root)
    predictor.predict_matchup("ARS", "MCI", date(2024, 8, 20), offline=True, persist_ledger=True)
    report = score_soccer_prediction_ledger(get_settings(root_dir=root))
    return report.model_dump()


PREDICTOR_CASES: dict[str, Callable[[Path], Any]] = {
    "predict_historical": _case_predict_historical,
    "predict_future_players": _case_predict_future_players,
    "predict_synthesized_row": _case_predict_synthesized_row,
    "gold_features": _case_gold_features,
    "score_ledger": _case_score_ledger,
}

PREDICTOR_EXPECTED: dict[str, str] = {
    "gold_features": "cbecacb887a903ad",
    "predict_future_players": "768951b1ec2cfcb4",
    "predict_historical": "14bf2dedc26d6c25",
    "predict_synthesized_row": "17a5663eb1898986",
    "score_ledger": "30cc217d10656f1b",
}


@pytest.mark.parametrize("name", sorted(PREDICTOR_CASES))
def test_soccer_predictor_golden_digest(name: str, trained_root: Path) -> None:
    assert digest(PREDICTOR_CASES[name](trained_root)) == PREDICTOR_EXPECTED[name]
