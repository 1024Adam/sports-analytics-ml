"""Hockey matchups predicted concurrently match the sequential run, ledger rows included."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from rich.console import Console

from sports_ml.config import get_settings
from sports_ml.core.data.concurrency import ConcurrencyLimits
from sports_ml.core.modeling.predictor import matchup_concurrency
from sports_ml.sports.hockey.models.predictor import HockeyMatchupPredictor
from sports_ml.sports.hockey.service import run_hockey_ingestion, train_hockey
from tests.fixtures.hockey import populate_raw_fixture_lakehouse
from tests.golden.digest import digest

_KW: dict[str, Any] = {"offline": True, "n_games": 8, "from_date": date(2024, 10, 10)}


@pytest.fixture(scope="module")
def trained_root(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("hockey_parallel_prediction")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SPORTS_ML_ROOT_DIR", str(root))
        populate_raw_fixture_lakehouse(root)
        settings = get_settings(root_dir=root)
        run_hockey_ingestion(settings, offline=True)
        train_hockey(
            settings,
            version="parallel",
            include_stage2=True,
            console=Console(quiet=True),
            auto_ingest=False,
        )
        yield root


def _predictor(root: Path) -> HockeyMatchupPredictor:
    settings = get_settings(root_dir=root)
    return HockeyMatchupPredictor.from_artifacts(
        settings.paths.artifacts_dir / "hockey" / "latest", settings=settings
    )


def _ledger(root: Path) -> Path:
    return get_settings(root_dir=root).paths.predictions_dir / "hockey_predictions.parquet"


def _run(root: Path, workers: int, include_players: bool) -> tuple[str, pl.DataFrame]:
    _ledger(root).unlink(missing_ok=True)
    predictor = _predictor(root)
    with matchup_concurrency(predictor, ConcurrencyLimits(matchup_workers=workers)):
        predictions = predictor.predict_team_next_games(
            "BOS", include_players=include_players, persist_ledger=True, **_KW
        )
    ledger = pl.read_parquet(_ledger(root)).drop("predicted_at_utc")
    return digest([p.model_dump() for p in predictions]), ledger


@pytest.mark.parametrize("include_players", [False, True])
def test_concurrent_next_games_match_sequential_predictions_and_ledger(
    trained_root: Path, include_players: bool
) -> None:
    sequential, sequential_ledger = _run(trained_root, 1, include_players)
    parallel, parallel_ledger = _run(trained_root, 4, include_players)

    assert sequential_ledger.height >= 6
    assert parallel == sequential
    assert parallel_ledger.equals(sequential_ledger)  # same rows in the same order


def test_slate_with_a_filter_and_single_games_are_unaffected(trained_root: Path) -> None:
    predictor = _predictor(trained_root)
    with matchup_concurrency(predictor, ConcurrencyLimits(matchup_workers=4)):
        single = predictor.predict_date(
            date(2024, 10, 20), matchup_filter="TOR@BOS", offline=True, persist_ledger=False
        )
        empty_day_fallback = predictor.predict_date(
            date(2030, 1, 1), offline=True, persist_ledger=False
        )

    assert len(single) == 1 and len(empty_day_fallback) == 1


def _slow_matchups(monkeypatch: pytest.MonkeyPatch, fail_on: date | None = None) -> list[int]:
    """Make each matchup take a moment, record peak overlap, and optionally fail one game."""
    original = HockeyMatchupPredictor.predict_matchup
    lock = threading.Lock()
    state = {"in_flight": 0, "peak": 0}
    peaks: list[int] = []

    def slow(self: HockeyMatchupPredictor, *args: Any, **kwargs: Any) -> Any:
        home = kwargs.get("home_team") or args[0]
        away = kwargs.get("away_team") or args[1]
        day = kwargs.get("game_date") or args[2]
        with lock:
            state["in_flight"] += 1
            state["peak"] = max(state["peak"], state["in_flight"])
            peaks[:] = [state["peak"]]
        try:
            time.sleep(0.05)
            if day == fail_on:
                raise RuntimeError(f"cannot predict {away}@{home} on {day}")
            return original(self, *args, **kwargs)
        finally:
            with lock:
                state["in_flight"] -= 1

    monkeypatch.setattr(HockeyMatchupPredictor, "predict_matchup", slow)
    return peaks


@pytest.mark.parametrize(("workers", "expected_peak"), [(1, 1), (2, 2), (4, 4)])
def test_matchups_overlap_up_to_the_configured_workers(
    trained_root: Path, monkeypatch: pytest.MonkeyPatch, workers: int, expected_peak: int
) -> None:
    peaks = _slow_matchups(monkeypatch)

    _run(trained_root, workers, include_players=False)

    assert peaks == [expected_peak]


def test_a_failing_game_leaves_the_same_ledger_and_error_as_sequential(
    trained_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _slow_matchups(monkeypatch, fail_on=date(2024, 10, 16))
    results: list[tuple[str, int]] = []
    for workers in (1, 4):
        _ledger(trained_root).unlink(missing_ok=True)
        predictor = _predictor(trained_root)
        with (
            matchup_concurrency(predictor, ConcurrencyLimits(matchup_workers=workers)),
            pytest.raises(RuntimeError, match="cannot predict") as excinfo,
        ):
            predictor.predict_team_next_games("BOS", persist_ledger=True, **_KW)
        written = pl.read_parquet(_ledger(trained_root))
        results.append((str(excinfo.value), written.height))
        assert written.filter(pl.col("game_date") >= date(2024, 10, 16)).is_empty()  # none after

    assert results[0] == results[1] and results[0][1] >= 1
