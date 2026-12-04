"""Golden digests for baseball predictor paths: slate, matchup filter, next games, ledger."""

from __future__ import annotations

import warnings
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from sports_ml.config import get_settings
from sports_ml.core.modeling.registry import ModelRegistry
from sports_ml.sports.baseball.models import (
    BaseballMatchupPrediction,
    BaseballMatchupPredictor,
    build_and_persist_baseball_gold_features,
)
from sports_ml.sports.baseball.models.ledger_scoring import score_baseball_prediction_ledger
from tests.fixtures.baseball import build_baseball_predictor
from tests.golden.digest import digest

_KW: dict[str, Any] = {"offline": True, "persist_ledger": False}


def _dump(preds: list[BaseballMatchupPrediction]) -> str:
    return digest([p.model_dump(exclude={"start_time_utc"}) for p in preds])


def _slate_results(predictor: BaseballMatchupPredictor) -> dict[str, str]:
    out: dict[str, str] = {}
    out["slate_all"] = _dump(predictor.predict_date(date(2025, 5, 3), **_KW))
    out["slate_players"] = _dump(
        predictor.predict_date(date(2025, 5, 3), league="MLB", include_players=True, **_KW)
    )
    out["slate_event_seq"] = _dump(predictor.predict_date(date(2025, 5, 3), event_seq=2, **_KW))
    out["slate_npb"] = _dump(predictor.predict_date(date(2025, 8, 12), league="npb", **_KW))
    out["slate_other_league"] = _dump(
        predictor.predict_date(date(2025, 8, 12), league="MLB", **_KW)
    )
    out["slate_empty_day"] = _dump(predictor.predict_date(date(2025, 7, 1), **_KW))
    out["filter"] = _dump(predictor.predict_date(date(2025, 5, 2), matchup_filter="SDP@LAD", **_KW))
    out["filter_league_seq"] = _dump(
        predictor.predict_date(
            date(2025, 5, 3), league="MLB", matchup_filter="SDP@LAD", event_seq=2, **_KW
        )
    )
    out["filter_lower_npb"] = _dump(
        predictor.predict_date(
            date(2025, 8, 12), matchup_filter="yom@han", include_players=True, **_KW
        )
    )
    out["filter_padded"] = _dump(
        predictor.predict_date(date(2025, 5, 2), matchup_filter=" SDP@LAD ", **_KW)
    )
    return out


def _team_results(predictor: BaseballMatchupPredictor, silver_games: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    out["next_no_fut"] = _dump(predictor.predict_team_next_games("LAD", n_games=2, **_KW))
    out["next_no_fut_default"] = _dump(predictor.predict_team_next_games("HAN", **_KW))
    out["next_from_date"] = _dump(
        predictor.predict_team_next_games(
            "SDP", n_games=3, from_date=date(2025, 5, 2), include_players=True, **_KW
        )
    )
    out["next_from_date_past_end"] = _dump(
        predictor.predict_team_next_games("LAD", from_date=date(2030, 1, 1), **_KW)
    )
    out["next_zero_games"] = _dump(predictor.predict_team_next_games("LAD", n_games=0, **_KW))

    games_df = pl.read_parquet(silver_games)
    base = games_df.filter(pl.col("game_id") == 1002)
    fut = pl.concat(
        [
            base.with_columns(
                pl.lit(1010, dtype=base.schema["game_id"]).alias("game_id"),
                pl.lit(date(2025, 9, 1)).alias("game_date"),
                pl.lit("FUT").alias("game_state"),
            ),
            base.with_columns(
                pl.lit(1011, dtype=base.schema["game_id"]).alias("game_id"),
                pl.lit(date(2025, 9, 2)).alias("game_date"),
                pl.lit("FUT").alias("game_state"),
            ),
        ]
    )
    pl.concat([games_df, fut]).write_parquet(silver_games)
    out["next_fut"] = _dump(predictor.predict_team_next_games("LAD", n_games=2, **_KW))
    out["next_fut_from_date"] = _dump(
        predictor.predict_team_next_games("SDP", from_date=date(2025, 9, 2), **_KW)
    )
    return out


def _artifact_results(tmp_path: Path, predictor: BaseballMatchupPredictor) -> dict[str, str]:
    settings = predictor.settings
    s1_df, s2_bat, s2_pit = build_and_persist_baseball_gold_features(settings)
    assert predictor.stage2_model is not None
    bundle_dir = ModelRegistry(settings.paths.artifacts_dir).save_bundle(
        sport="baseball",
        model_version="golden",
        stage1_model=predictor.stage1_model,
        stage1_train_df=s1_df,
        stage1_feature_columns=predictor.stage1_model.feature_columns,
        validation_metrics={"log_loss": 0.5},
        stage2_model=predictor.stage2_model,
        stage2_train_df=s2_bat,
        stage2_feature_columns=predictor.stage2_model.feature_columns,
    )
    explicit = BaseballMatchupPredictor.from_artifacts(bundle_dir, settings=settings)
    implicit = BaseballMatchupPredictor.from_artifacts(bundle_dir)
    assert type(explicit) is BaseballMatchupPredictor
    assert type(implicit) is BaseballMatchupPredictor
    assert implicit.settings.paths.artifacts_dir == settings.paths.artifacts_dir
    assert explicit.metadata == implicit.metadata
    assert explicit.stage2_model is not None
    assert implicit.stage2_model is not None
    kw: dict[str, Any] = {"include_players": True, **_KW}
    return {
        # The pickle hashes were added in Phase 7 and are not part of this digest.
        "metadata": digest(
            explicit.metadata.model_dump(
                exclude={"git_commit_sha", "stage1_model_sha256", "stage2_model_sha256"}
            )
        ),
        "explicit": _dump([explicit.predict_matchup("LAD", "SDP", date(2025, 5, 2), **kw)]),
        "implicit": _dump([implicit.predict_matchup("LAD", "SDP", date(2025, 5, 2), **kw)]),
    }


def _ledger_results(predictor: BaseballMatchupPredictor) -> dict[str, str]:
    ledger_path = predictor.settings.paths.predictions_dir / "baseball_predictions.parquet"
    with pytest.raises(FileNotFoundError, match="Prediction ledger not found"):
        score_baseball_prediction_ledger(predictor.settings)
    silver_games = predictor.settings.paths.silver_dir / "baseball" / "games.parquet"
    pl.read_parquet(silver_games).with_columns(
        pl.lit(0.55).alias("market_prob_home"),
        pl.lit(0.05).alias("market_prob_draw"),
        pl.lit(0.40).alias("market_prob_away"),
        pl.lit(1.8).alias("market_home_decimal_odds"),
        pl.lit(9.0).alias("market_draw_decimal_odds"),
        pl.lit(2.4).alias("market_away_decimal_odds"),
    ).write_parquet(silver_games)
    out: dict[str, str] = {}
    predictor.predict_matchup("LAD", "SDP", date(2025, 5, 2))
    out["ledger_first"] = digest(pl.read_parquet(ledger_path).drop("predicted_at_utc"))
    predictor.predict_matchup("LAD", "SDP", date(2025, 5, 2))
    predictor.predict_matchup("LAD", "SDP", date(2025, 5, 3), event_seq=2)
    predictor.predict_matchup("HAN", "YOM", date(2025, 8, 12))
    ledger = pl.read_parquet(ledger_path)
    out["ledger_appended"] = digest(ledger.drop("predicted_at_utc"))
    out["ledger_schema"] = digest(ledger.schema)
    scored = score_baseball_prediction_ledger(predictor.settings)
    out["score"] = digest([r.model_dump() if r is not None else None for r in scored])
    return out


EXPECTED_SLATE: dict[str, str] = {
    "slate_all": "205b4c4beefe8e0f",
    "slate_players": "28e4a3c8941f5e4f",
    "slate_event_seq": "400399e4daf77f6e",
    "slate_npb": "90d0b8927a4601af",
    "slate_other_league": "4f53cda18c2baa0c",
    "slate_empty_day": "4f53cda18c2baa0c",
    "filter": "3ebcecaa5c0dc475",
    "filter_league_seq": "400399e4daf77f6e",
    "filter_lower_npb": "cb4830ed9e0e868c",
    "filter_padded": "3ebcecaa5c0dc475",
}
EXPECTED_TEAM: dict[str, str] = {
    "next_no_fut": "205b4c4beefe8e0f",
    "next_no_fut_default": "90d0b8927a4601af",
    "next_from_date": "6a8c891a63582cd9",
    "next_from_date_past_end": "4f53cda18c2baa0c",
    "next_zero_games": "4f53cda18c2baa0c",
    "next_fut": "8fc03d37a5969a37",
    "next_fut_from_date": "7f6bc43ca2252720",
}
EXPECTED_ARTIFACTS: dict[str, str] = {
    "metadata": "f55dc90b7e9d9900",
    "explicit": "de53606b8dc737c4",
    "implicit": "de53606b8dc737c4",
}
EXPECTED_LEDGER: dict[str, str] = {
    "ledger_first": "98cdeeeab54e9560",
    "ledger_appended": "74611af82146996e",
    "ledger_schema": "d903e12697776cd0",
    "score": "b6c37ade0c21f262",
}


def test_golden_predict_date_paths(tmp_path: Path) -> None:
    warnings.filterwarnings("ignore")
    predictor = build_baseball_predictor(tmp_path)
    assert _slate_results(predictor) == EXPECTED_SLATE

    with pytest.raises(ValueError) as exc_info:
        predictor.predict_date(date(2025, 5, 2), matchup_filter="SDPLAD", **_KW)
    assert str(exc_info.value) == (
        "Invalid matchup format 'SDPLAD'. Expected 'AWAY@HOME' (e.g., SDP@LAD or YOM@HAN)."
    )

    empty = BaseballMatchupPredictor(
        metadata=predictor.metadata,
        stage1_model=predictor.stage1_model,
        settings=get_settings(root_dir=tmp_path / "empty"),
    )
    assert empty.predict_date(date(2025, 5, 2), **_KW) == []
    with pytest.raises(ValueError) as exc_info:
        empty.predict_team_next_games("LAD", **_KW)
    assert str(exc_info.value) == (
        "No Silver baseball games found. Run 'sports-ml ingest --sport baseball'."
    )


def test_golden_predict_team_next_games_paths(tmp_path: Path) -> None:
    warnings.filterwarnings("ignore")
    predictor = build_baseball_predictor(tmp_path)
    silver_games = predictor.settings.paths.silver_dir / "baseball" / "games.parquet"
    assert _team_results(predictor, silver_games) == EXPECTED_TEAM


def test_golden_from_artifacts(tmp_path: Path) -> None:
    warnings.filterwarnings("ignore")
    assert _artifact_results(tmp_path, build_baseball_predictor(tmp_path)) == EXPECTED_ARTIFACTS


def test_golden_ledger_append_and_score(tmp_path: Path) -> None:
    warnings.filterwarnings("ignore")
    predictor = build_baseball_predictor(tmp_path)
    assert _ledger_results(predictor) == EXPECTED_LEDGER
