"""Golden digests for the football Stage 1 model, backtest, and predictor (Phase 5 guard)."""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from pydantic import BaseModel

from sports_ml.config import get_settings
from sports_ml.sports.football.features import (
    build_and_persist_football_gold_features,
    build_and_persist_football_stage2_features,
)
from sports_ml.sports.football.models import (
    FootballMatchupPredictor,
    Stage1FootballGameModel,
    run_football_stage1_walk_forward_backtest,
    score_football_prediction_ledger,
    train_football_stage1_bundle,
)
from tests.golden.digest import digest
from tests.sports.football.models.test_stage1_model import synthetic_gold
from tests.sports.football.synthetic import build_synthetic_silver, write_synthetic_silver


def _plain(value: Any) -> Any:
    """Expand pydantic models / dataclasses so `digest` rounds every float they hold."""
    if isinstance(value, BaseModel):
        return _plain(value.model_dump())
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    return value


@pytest.fixture(scope="module")
def gold() -> pl.DataFrame:
    return synthetic_gold()


def _fit_summary(model: Stage1FootballGameModel, test_df: pl.DataFrame) -> list[Any]:
    cal = model.calibrator
    return [
        model.predict(test_df),
        model.feature_columns,
        model.sigma_margin,
        model._season_means,
        model.fit_audit_,
        cal.is_identity,
        cal.n_fit_samples,
        cal.fallback_reason,
        [c is not None for c in (model._logit_clf, model._gbdt_clf, model._scaler)],
    ]


# ----------------------------------------------------------------------------- Stage 1 fit


def test_fit_default_season_split(gold: pl.DataFrame) -> None:
    model = Stage1FootballGameModel().fit(gold.filter(pl.col("season") < 2018))
    assert digest(_fit_summary(model, gold.filter(pl.col("season") >= 2018))) == "71c96589f5d51cca"


@pytest.mark.parametrize("kind", ["logistic", "gbdt"])
def test_fit_single_classifier(gold: pl.DataFrame, kind: str) -> None:
    model = Stage1FootballGameModel(
        classifier=kind,  # type: ignore[arg-type]
        elo_weight=0.2,
        score_weight=0.5,
        classifier_weight=0.3,
        n_estimators=40,
    ).fit(gold.filter(pl.col("season") < 2017))
    expected = {"logistic": "1d156fe0ccd7a4ba", "gbdt": "f105558e16b46aa4"}[kind]
    assert digest(_fit_summary(model, gold.filter(pl.col("season") >= 2017))) == expected


def test_fit_explicit_validation_block_and_identity_calibration(gold: pl.DataFrame) -> None:
    train = gold.filter(pl.col("season") < 2017)
    val = gold.filter(pl.col("season") == 2017)
    model = Stage1FootballGameModel(min_calibration_samples=100_000).fit(train, val)
    assert digest(_fit_summary(model, gold.filter(pl.col("season") >= 2018))) == "fd8ded08bb283a0f"


def test_fit_fallback_splits_for_short_histories(gold: pl.DataFrame) -> None:
    two = gold.filter(pl.col("season") <= 2013)
    by_block = Stage1FootballGameModel(min_calibration_samples=50).fit(two)
    one = gold.filter(pl.col("season") == 2012).with_columns(pl.col("week").cast(pl.Int16) * 0 + 1)
    by_row = Stage1FootballGameModel(min_calibration_samples=50).fit(one)
    out = [
        _fit_summary(by_block, gold.filter(pl.col("season") == 2014)),
        _fit_summary(by_row, gold.filter(pl.col("season") == 2014)),
    ]
    assert digest(out) == "ffb75bedc77270f1"


def test_fit_rejects_empty_inputs(gold: pl.DataFrame) -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        Stage1FootballGameModel().fit(gold.head(0))
    unscored = gold.filter(pl.col("season") < 2015).with_columns(
        pl.lit(None, dtype=pl.Int64).alias("home_score")
    )
    with pytest.raises(ValueError, match="No completed games with scores"):
        Stage1FootballGameModel().fit(unscored)
    with pytest.raises(ValueError, match="Temporal leakage"):
        Stage1FootballGameModel().fit(
            gold.filter(pl.col("season") < 2018), gold.filter(pl.col("season") == 2016)
        )


# ----------------------------------------------------------------------------- backtest


def test_backtest_season_folds(gold: pl.DataFrame) -> None:
    result = run_football_stage1_walk_forward_backtest(gold, min_train_seasons=3, n_bootstrap=50)
    assert digest(_plain(result)) == "f4d59c071704dbf7"


def test_backtest_week_blocks_and_identity_calibration(gold: pl.DataFrame) -> None:
    blocks = run_football_stage1_walk_forward_backtest(
        gold.filter(pl.col("season") <= 2016),
        min_train_seasons=3,
        test_unit="week_block",
        week_block_size=8,
        min_calibration_samples=200,
        n_bootstrap=20,
    )
    guarded = run_football_stage1_walk_forward_backtest(
        gold, min_train_seasons=4, min_calibration_samples=100_000, n_bootstrap=10
    )
    assert digest([_plain(blocks), _plain(guarded)]) == "1a0fb3a033f71610"


def test_backtest_requires_enough_seasons(gold: pl.DataFrame) -> None:
    with pytest.raises(ValueError, match="more than"):
        run_football_stage1_walk_forward_backtest(
            gold.filter(pl.col("season") <= 2013), min_train_seasons=3
        )


# ----------------------------------------------------------------------------- predictor


@pytest.fixture(scope="module")
def seeded_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("football_predictor_golden")
    silver = build_synthetic_silver(future_weeks=1)
    write_synthetic_silver(root, silver)
    settings = get_settings(root_dir=root)
    gold = build_and_persist_football_gold_features(settings)
    stage2 = build_and_persist_football_stage2_features(settings, stage1_df=gold)
    train_football_stage1_bundle(
        gold, settings.paths.artifacts_dir, model_version="t1", stage2_df=stage2
    )
    return root


def _predictor(root: Path) -> FootballMatchupPredictor:
    settings = get_settings(root_dir=root)
    as_of = datetime(2030, 1, 1, tzinfo=UTC)
    return FootballMatchupPredictor.from_artifacts(
        settings.paths.artifacts_dir / "football" / "latest",
        settings=settings,
        as_of_time_utc=as_of,
    )


def _ledgers(root: Path) -> list[pl.DataFrame | None]:
    pred_dir = get_settings(root_dir=root).paths.predictions_dir
    out: list[pl.DataFrame | None] = []
    for name in ("football_predictions.parquet", "football_player_predictions.parquet"):
        path = pred_dir / name
        out.append(pl.read_parquet(path).drop("predicted_at_utc") if path.exists() else None)
    return out


def _clear_ledgers(root: Path) -> None:
    pred_dir = get_settings(root_dir=root).paths.predictions_dir
    for name in ("football_predictions.parquet", "football_player_predictions.parquet"):
        (pred_dir / name).unlink(missing_ok=True)


def test_predictor_upcoming_week_with_players_and_ledgers(seeded_root: Path) -> None:
    _clear_ledgers(seeded_root)
    predictor = _predictor(seeded_root)
    upcoming = predictor.upcoming_week()
    assert upcoming is not None
    preds = predictor.predict_week(*upcoming, include_players=True)
    assert digest([_plain(preds), _ledgers(seeded_root)]) == "6dcbf3881a6b4119"


def test_predictor_entry_points_without_ledger(seeded_root: Path) -> None:
    predictor = _predictor(seeded_root)
    upcoming = predictor.upcoming_week()
    assert upcoming is not None
    matchup = predictor.predict_matchup(
        upcoming[0], upcoming[1], "KC", "BUF", include_players=True, persist_ledger=False
    )
    nxt = predictor.predict_team_next_games("KC", n_games=2, persist_ledger=False)
    day = predictor.predict_date(
        matchup.game_date, matchup_filter="KC@BUF", include_players=False, persist_ledger=False
    )
    predictor.stage2_model = None
    no_stage2 = predictor.predict_week(
        upcoming[0], upcoming[1], include_players=True, persist_ledger=False
    )
    assert digest(_plain([matchup, nxt, day, no_stage2])) == "e3f88debba058c54"


def test_predictor_retrospective_prediction_and_ledger_scoring(seeded_root: Path) -> None:
    _clear_ledgers(seeded_root)
    predictor = _predictor(seeded_root)
    done = predictor._load_silver().games.filter(pl.col("game_state") == "FINAL")
    rows = done.sort("start_time_utc").tail(3).to_dicts()
    preds = [
        predictor.predict_matchup(
            int(r["season"]),
            int(r["week"]),
            str(r["away_team"]),
            str(r["home_team"]),
            include_players=True,
        )
        for r in rows
    ]
    score = score_football_prediction_ledger(get_settings(root_dir=seeded_root))
    assert digest([_plain(preds), _plain(score), _ledgers(seeded_root)]) == "5f0ae719abda683e"


def test_predictor_with_resolver_start_offset(seeded_root: Path) -> None:
    settings = get_settings(root_dir=seeded_root)
    predictor = FootballMatchupPredictor.from_artifacts(
        settings.paths.artifacts_dir / "football" / "latest",
        settings=settings,
        as_of_time_utc=datetime(2021, 9, 1, tzinfo=UTC) + timedelta(days=1),
    )
    upcoming = predictor.upcoming_week()
    assert upcoming is not None
    preds = predictor.predict_week(*upcoming, include_players=True, persist_ledger=False)
    assert digest(_plain(preds)) == "0e00ec4b66da1e1f"
