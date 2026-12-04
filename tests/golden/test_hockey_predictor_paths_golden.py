"""Golden/behavior checks for hockey predictor schedule paths, error branches and the ledger."""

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
    score_prediction_ledger,
)
from sports_ml.sports.hockey.service import run_hockey_ingestion, train_hockey
from tests.fixtures.hockey import populate_raw_fixture_lakehouse
from tests.golden.digest import digest


def _dump(pred: MatchupPrediction) -> str:
    return digest(pred.model_dump(exclude={"start_time_utc"}))


def _error(fn: Any, *args: Any, **kwargs: Any) -> tuple[str, str]:
    with pytest.raises(Exception) as excinfo:
        fn(*args, **kwargs)
    return type(excinfo.value).__name__, str(excinfo.value)


def _prepare_predictor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[HockeyMatchupPredictor, Settings]:
    monkeypatch.setenv("SPORTS_ML_ROOT_DIR", str(tmp_path))
    populate_raw_fixture_lakehouse(tmp_path)
    settings = get_settings(root_dir=tmp_path)
    run_hockey_ingestion(settings, offline=True)
    train_hockey(
        settings,
        version="golden",
        include_stage2=False,
        console=Console(quiet=True),
        auto_ingest=False,
    )
    predictor = HockeyMatchupPredictor.from_artifacts(
        tmp_path / "artifacts" / "hockey" / "latest", settings=settings
    )
    return predictor, settings


def _path_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    predictor, settings = _prepare_predictor(tmp_path, monkeypatch)
    kw: dict[str, Any] = {"offline": True, "persist_ledger": False}
    out: dict[str, Any] = {}

    out["next_no_from_date"] = digest(
        [_dump(p) for p in predictor.predict_team_next_games("BOS", n_games=2, **kw)]
    )
    out["next_alias_team"] = digest(
        [_dump(p) for p in predictor.predict_team_next_games("tor", n_games=1, **kw)]
    )
    out["next_from_date"] = digest(
        [
            _dump(p)
            for p in predictor.predict_team_next_games(
                "BOS", n_games=3, from_date=date(2024, 10, 12), **kw
            )
        ]
    )
    out["filter_vs"] = digest(
        [
            _dump(p)
            for p in predictor.predict_date(date(2024, 10, 20), matchup_filter="bos vs tor", **kw)
        ]
    )
    out["slate_empty_day_fallback"] = digest(
        [_dump(p) for p in predictor.predict_date(date(2030, 1, 1), **kw)]
    )

    out["err_filter_format"] = _error(
        predictor.predict_date, date(2024, 10, 20), matchup_filter="BOSTOR", **kw
    )
    out["err_n_games_zero"] = _error(predictor.predict_team_next_games, "BOS", n_games=0, **kw)
    out["err_unknown_team"] = _error(predictor.predict_team_next_games, "QQQ", n_games=1, **kw)
    out["err_from_date_after_last"] = _error(
        predictor.predict_team_next_games, "BOS", n_games=1, from_date=date(2035, 1, 1), **kw
    )

    games_path = settings.paths.silver_dir / "hockey" / "games.parquet"
    games_path.rename(games_path.with_name("games.parquet.bak"))
    out["err_missing_slate"] = _error(predictor.predict_date, date(2024, 10, 20), **kw)
    out["err_missing_next"] = _error(predictor.predict_team_next_games, "BOS", n_games=1, **kw)
    games_path.with_name("games.parquet.bak").rename(games_path)

    # Ledger: first append creates the file, later appends (diagonal_relaxed) extend it.
    for _ in range(2):
        predictor.predict_matchup("BOS", "TOR", date(2024, 10, 10), offline=True)
    predictor.predict_matchup("TOR", "BOS", date(2024, 10, 12), offline=True)
    ledger = pl.read_parquet(settings.paths.predictions_dir / "hockey_predictions.parquet")
    out["ledger"] = digest(ledger.drop("predicted_at_utc", "model_version"))
    out["ledger_rows"] = ledger.height
    out["score"] = digest(score_prediction_ledger(settings))
    return out


EXPECTED_PATHS: dict[str, Any] = {
    "next_no_from_date": "a9facd18110f7be3",
    "next_alias_team": "41d5a95994a11cea",
    "next_from_date": "a57d49c50f02c2f4",
    "filter_vs": "8a485ec6a4448536",
    "slate_empty_day_fallback": "3c4bfad213857e54",
    "err_filter_format": ("ValueError", "Invalid --matchup format 'BOSTOR'. Expected 'AWAY@HOME'."),
    "err_n_games_zero": ("ValueError", "n_games must be >= 1, got 0."),
    "err_unknown_team": ("ValueError", "No scheduled games found in Silver table for team 'QQQ'."),
    "err_from_date_after_last": (
        "ValueError",
        "No scheduled games found for team 'BOS' on or after 2035-01-01.",
    ),
    "err_missing_slate": (
        "FileNotFoundError",
        "Silver games table not found at '<GAMES>'. Run 'sports-ml ingest' first.",
    ),
    "err_missing_next": (
        "FileNotFoundError",
        "Silver games table not found at '<GAMES>'. Run 'sports-ml ingest' first.",
    ),
    "ledger": "024fb0f51c47eafd",
    "ledger_rows": 3,
    "score": "e87e902cd60706a5",
}


def test_hockey_predictor_paths_golden(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    res = _path_results(tmp_path, monkeypatch)
    games_path = str(tmp_path / "data" / "silver" / "hockey" / "games.parquet")
    for key in ("err_missing_slate", "err_missing_next"):
        kind, message = res[key]
        res[key] = (kind, message.replace(games_path, "<GAMES>"))
    assert res == EXPECTED_PATHS
