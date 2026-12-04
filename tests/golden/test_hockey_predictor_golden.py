"""Golden digests for the hockey predictor, Gold-feature builder, and ledger scoring."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from rich.console import Console

from sports_ml.config import Settings, get_settings
from sports_ml.sports.hockey.models.predictor import (
    HockeyMatchupPredictor,
    MatchupPrediction,
    build_and_persist_gold_features,
    score_prediction_ledger,
)
from sports_ml.sports.hockey.service import run_hockey_ingestion, train_hockey
from tests.fixtures.hockey import populate_raw_fixture_lakehouse
from tests.golden.digest import digest


def _prepare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("SPORTS_ML_ROOT_DIR", str(tmp_path))
    populate_raw_fixture_lakehouse(tmp_path)
    settings = get_settings(root_dir=tmp_path)
    run_hockey_ingestion(settings, offline=True)
    return settings


def _dump(pred: MatchupPrediction) -> str:
    return digest(pred.model_dump(exclude={"start_time_utc"}))


def _predictor_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    settings = _prepare(tmp_path, monkeypatch)
    out: dict[str, str] = {}
    out["gold"] = digest(build_and_persist_gold_features(settings))

    train_hockey(
        settings,
        version="golden",
        include_stage2=True,
        console=Console(quiet=True),
        auto_ingest=False,
    )
    predictor = HockeyMatchupPredictor.from_artifacts(
        tmp_path / "artifacts" / "hockey" / "latest", settings=settings
    )
    kw: dict[str, Any] = {"offline": True, "persist_ledger": False}

    out["s1_future"] = _dump(predictor.predict_matchup("BOS", "TOR", date(2024, 10, 20), **kw))
    out["s1_future_players"] = _dump(
        predictor.predict_matchup("BOS", "TOR", date(2024, 10, 20), include_players=True, **kw)
    )
    out["s1_status_override"] = _dump(
        predictor.predict_matchup(
            "BOS",
            "TOR",
            date(2024, 10, 20),
            home_goalie_status="CONFIRMED_NHL_OFFICIAL",
            away_goalie_status="EXPECTED_MORNING_SKATE",
            **kw,
        )
    )
    out["s1_one_status_override"] = _dump(
        predictor.predict_matchup(
            "TOR", "BOS", date(2024, 10, 20), home_goalie_status="CONFIRMED_NHL_OFFICIAL", **kw
        )
    )
    out["completed_game_players"] = _dump(
        predictor.predict_matchup("BOS", "TOR", date(2024, 10, 10), include_players=True, **kw)
    )
    out["scheduled_col_players"] = _dump(
        predictor.predict_matchup("COL", "BOS", date(2024, 10, 22), include_players=True, **kw)
    )
    out["predict_date"] = digest(
        [_dump(p) for p in predictor.predict_date(date(2024, 10, 22), include_players=True, **kw)]
    )
    out["predict_date_filter"] = digest(
        [
            _dump(p)
            for p in predictor.predict_date(date(2024, 10, 20), matchup_filter="TOR@BOS", **kw)
        ]
    )
    out["next_games"] = digest(
        [
            _dump(p)
            for p in predictor.predict_team_next_games(
                "COL", n_games=2, from_date=date(2024, 10, 23), **kw
            )
        ]
    )

    # Ledger persistence + scoring against completed FINAL games
    predictor.predict_matchup("BOS", "TOR", date(2024, 10, 10), offline=True)
    predictor.predict_matchup("TOR", "BOS", date(2024, 10, 12), offline=True)
    ledger = pl.read_parquet(settings.paths.predictions_dir / "hockey_predictions.parquet")
    out["ledger"] = digest(ledger.drop("predicted_at_utc", "model_version"))
    out["score"] = digest(score_prediction_ledger(settings))
    return out


EXPECTED_PREDICTOR: dict[str, str] = {
    "gold": "5747968dd7dce120",
    "s1_future": "95b0c7abc4a32ce1",
    "s1_future_players": "31b158fd09ffddb5",
    "s1_status_override": "eeb259232134287f",
    "s1_one_status_override": "97e0c8ed5b913f6c",
    "completed_game_players": "eb2fc61b6790881c",
    "scheduled_col_players": "5e89e1eb7c75d3df",
    "predict_date": "863b975f24f6d3b1",
    "predict_date_filter": "8a485ec6a4448536",
    "next_games": "72de71c12e4ade92",
    "ledger": "62d6eb7ee2088027",
    "score": "e87e902cd60706a5",
}


def test_hockey_predictor_golden(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _predictor_results(tmp_path, monkeypatch) == EXPECTED_PREDICTOR
