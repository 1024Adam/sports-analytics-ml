"""Soccer matchups predicted concurrently match the sequential run, ledger rows included."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date
from pathlib import Path

import polars as pl
import pytest
from rich.console import Console

from sports_ml.config import get_settings
from sports_ml.core.data.concurrency import ConcurrencyLimits
from sports_ml.core.modeling.predictor import matchup_concurrency
from sports_ml.sports.plugin import IngestRequest
from sports_ml.sports.soccer.models import SoccerMatchupPredictor
from sports_ml.sports.soccer.service import build_soccer_features, ingest_soccer, train_soccer
from tests.fixtures.soccer import write_offline_soccer_fixtures
from tests.golden.digest import digest


@pytest.fixture(scope="module")
def trained_root(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("soccer_parallel_prediction")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SPORTS_ML_ROOT_DIR", str(root))
        write_offline_soccer_fixtures(root / "data" / "raw")
        settings = get_settings(root_dir=root)
        console = Console(quiet=True)
        ingest_soccer(settings, IngestRequest(offline=True), console)
        build_soccer_features(settings, console)
        train_soccer(settings, version="v1", include_stage2=True, console=console)
        yield root


def _run(root: Path, workers: int, include_players: bool) -> tuple[str, pl.DataFrame]:
    settings = get_settings(root_dir=root)
    ledger_path = settings.paths.predictions_dir / "soccer_predictions.parquet"
    ledger_path.unlink(missing_ok=True)
    predictor = SoccerMatchupPredictor.from_artifacts(
        settings.paths.artifacts_dir / "soccer" / "latest", settings=settings
    )
    with matchup_concurrency(predictor, ConcurrencyLimits(matchup_workers=workers)):
        predictions = predictor.predict_team_next_games(
            "MCI",
            n_games=4,
            from_date=date(2024, 9, 1),
            include_players=include_players,
            offline=True,
            persist_ledger=True,
        )
    schedule = pl.read_parquet(settings.paths.silver_dir / "soccer" / "matches.parquet")
    for prediction in predictions:
        matched = schedule.filter(
            (pl.col("match_date") == prediction.match_date)
            & (pl.col("home_team") == prediction.home_team)
            & (pl.col("away_team") == prediction.away_team)
        )
        assert matched.height == 1
        assert prediction.start_time_utc == matched["start_time_utc"][0]
    return (
        digest([p.model_dump() for p in predictions]),
        pl.read_parquet(ledger_path).drop("predicted_at_utc"),
    )


@pytest.mark.parametrize("include_players", [False, True])
def test_concurrent_next_matches_equal_sequential_predictions_and_ledger(
    trained_root: Path, include_players: bool
) -> None:
    sequential, sequential_ledger = _run(trained_root, 1, include_players)
    parallel, parallel_ledger = _run(trained_root, 4, include_players)

    assert sequential_ledger.height >= 2
    assert parallel == sequential
    assert parallel_ledger.equals(sequential_ledger)
