"""Baseball matchups (doubleheaders included) predicted concurrently match the sequential run."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from sports_ml.core.data.concurrency import ConcurrencyLimits
from sports_ml.core.modeling.predictor import matchup_concurrency
from sports_ml.sports.baseball.models import BaseballMatchupPredictor
from tests.fixtures.baseball import build_baseball_predictor
from tests.golden.digest import digest


@pytest.fixture(scope="module")
def predictor(tmp_path_factory: pytest.TempPathFactory) -> BaseballMatchupPredictor:
    return build_baseball_predictor(tmp_path_factory.mktemp("baseball_parallel"))


def _ledger(predictor: BaseballMatchupPredictor) -> Path:
    return predictor.settings.paths.predictions_dir / "baseball_predictions.parquet"


def _run(
    predictor: BaseballMatchupPredictor, workers: int, call: str, **kwargs: Any
) -> tuple[str, pl.DataFrame]:
    _ledger(predictor).unlink(missing_ok=True)
    with matchup_concurrency(predictor, ConcurrencyLimits(matchup_workers=workers)):
        predictions = getattr(predictor, call)(offline=True, persist_ledger=True, **kwargs)
    schedule = pl.read_parquet(predictor.settings.paths.silver_dir / "baseball" / "games.parquet")
    for prediction in predictions:
        matched = schedule.filter(
            (pl.col("game_date") == prediction.game_date)
            & (pl.col("home_team") == prediction.home_team)
            & (pl.col("away_team") == prediction.away_team)
            & (pl.col("league") == prediction.league)
            & (pl.col("event_seq") == prediction.event_seq)
        )
        assert matched.height == 1
        assert prediction.start_time_utc == matched["start_time_utc"][0]
    ledger = pl.read_parquet(_ledger(predictor)).drop("predicted_at_utc")
    return digest([p.model_dump() for p in predictions]), ledger


@pytest.mark.parametrize("include_players", [False, True])
def test_doubleheader_slate_matches_sequential_with_identical_ledger(
    predictor: BaseballMatchupPredictor, include_players: bool
) -> None:
    kwargs = {"game_date": date(2025, 5, 3), "include_players": include_players}
    sequential, sequential_ledger = _run(predictor, 1, "predict_date", **kwargs)
    parallel, parallel_ledger = _run(predictor, 4, "predict_date", **kwargs)

    assert sequential_ledger["event_seq"].to_list().count(2) >= 1  # a real doubleheader
    assert parallel == sequential
    assert parallel_ledger.equals(sequential_ledger)


def test_team_next_games_match_sequential(predictor: BaseballMatchupPredictor) -> None:
    kwargs = {"team": "SDP", "n_games": 3, "from_date": date(2025, 5, 2), "include_players": True}
    sequential, sequential_ledger = _run(predictor, 1, "predict_team_next_games", **kwargs)
    parallel, parallel_ledger = _run(predictor, 3, "predict_team_next_games", **kwargs)

    assert sequential_ledger.height == 3
    assert parallel == sequential and parallel_ledger.equals(sequential_ledger)
