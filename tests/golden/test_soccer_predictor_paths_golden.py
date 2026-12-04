"""Golden digests for the soccer predictor's slate / team-next / ledger paths (Phase 6 safety net).

Recorded on the pre-refactor predictor; the shared `ScheduleMatchupPredictor` template and
`append_ledger_row` must reproduce them exactly (ledger rows are digested sorted by key because the
legacy `unique()` did not guarantee row order).
"""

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
from sports_ml.sports.soccer.models import SoccerMatchupPredictor
from sports_ml.sports.soccer.service import build_soccer_features, ingest_soccer, train_soccer
from tests.fixtures.soccer import write_offline_soccer_fixtures
from tests.golden.digest import digest


@pytest.fixture(scope="module")
def trained_root(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("soccer_predictor_paths_golden")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SPORTS_ML_ROOT_DIR", str(root))
        write_offline_soccer_fixtures(root / "data" / "raw")
        settings = get_settings(root_dir=root)
        console = Console(quiet=True)
        ingest_soccer(settings, IngestRequest(offline=True), console)
        build_soccer_features(settings, console)
        train_soccer(settings, version="v1", include_stage2=True, console=console)
        yield root


def _predictor(root: Path) -> SoccerMatchupPredictor:
    settings = get_settings(root_dir=root)
    return SoccerMatchupPredictor.from_artifacts(
        settings.paths.artifacts_dir / "soccer" / "latest", settings=settings
    )


def _error(root: Path, call: Callable[[], Any]) -> tuple[str, str]:
    try:
        call()
    except Exception as exc:
        return type(exc).__name__, str(exc).replace(str(root), "<ROOT>")
    raise AssertionError("expected an exception")


def _preds(preds: list[Any]) -> list[Any]:
    return [p.model_dump(exclude={"start_time_utc"}) for p in preds]


def _case_slate(root: Path) -> Any:
    predictor = _predictor(root)
    return {
        "match_day": _preds(
            predictor.predict_date(date(2024, 8, 20), offline=True, persist_ledger=False)
        ),
        "match_day_players": _preds(
            predictor.predict_date(
                date(2024, 10, 5), include_players=True, offline=True, persist_ledger=False
            )
        ),
        "no_matches_falls_back_to_last": _preds(
            predictor.predict_date(date(2030, 1, 1), offline=True, persist_ledger=False)
        ),
    }


def _case_matchup_filter(root: Path) -> Any:
    predictor = _predictor(root)
    return {
        "at": _preds(
            predictor.predict_date(
                date(2024, 8, 20), matchup_filter="MCI@ARS", offline=True, persist_ledger=False
            )
        ),
        "vs": _preds(
            predictor.predict_date(
                date(2024, 8, 20), matchup_filter="ars vs mci", offline=True, persist_ledger=False
            )
        ),
        "invalid": _error(
            root,
            lambda: predictor.predict_date(date(2024, 8, 20), matchup_filter="ARS-MCI"),
        ),
    }


def _case_team_next(root: Path) -> Any:
    predictor = _predictor(root)
    kwargs: dict[str, Any] = {"offline": True, "persist_ledger": False}
    return {
        "default": _preds(predictor.predict_team_next_games("ARS", **kwargs)),
        "three": _preds(predictor.predict_team_next_games("arsenal", 3, **kwargs)),
        "from_date": _preds(
            predictor.predict_team_next_games(
                "MCI", 2, from_date=date(2024, 9, 1), include_players=True, **kwargs
            )
        ),
        "from_date_past_end": _error(
            root,
            lambda: predictor.predict_team_next_games("ARS", from_date=date(2030, 1, 1)),
        ),
        "zero_games": _error(root, lambda: predictor.predict_team_next_games("ARS", 0)),
        "unknown_team": _error(root, lambda: predictor.predict_team_next_games("ZZZ")),
    }


def _case_missing_silver(root: Path) -> Any:
    predictor = _predictor(root)
    empty_root = root / "empty_root"
    empty_root.mkdir(exist_ok=True)
    predictor.settings = get_settings(root_dir=empty_root)
    return {
        "date": _error(root, lambda: predictor.predict_date(date(2024, 8, 20))),
        "team_next": _error(root, lambda: predictor.predict_team_next_games("ARS")),
    }


def _case_ledger_twice(root: Path) -> Any:
    predictor = _predictor(root)
    ledger = get_settings(root_dir=root).paths.predictions_dir / "soccer_predictions.parquet"
    ledger.unlink(missing_ok=True)
    try:
        for home, away, day in (
            ("ARS", "MCI", date(2024, 8, 20)),
            ("ARS", "MCI", date(2024, 8, 20)),
            ("ARS", "LIV", date(2024, 11, 2)),
            ("ARS", "MCI", date(2024, 8, 20)),
        ):
            predictor.predict_matchup(home, away, day, offline=True, persist_ledger=True)
        frame = pl.read_parquet(ledger).drop("predicted_at_utc")
        return frame.sort("match_date", "home_team", "away_team", "model_version")
    finally:
        ledger.unlink(missing_ok=True)


PATH_CASES: dict[str, Callable[[Path], Any]] = {
    "slate": _case_slate,
    "matchup_filter": _case_matchup_filter,
    "team_next": _case_team_next,
    "missing_silver": _case_missing_silver,
    "ledger_twice": _case_ledger_twice,
}

PATH_EXPECTED: dict[str, str] = {
    "ledger_twice": "90513ad3916da626",
    "matchup_filter": "536b928ed889a613",
    "missing_silver": "c6087ea5a64f4671",
    "slate": "316a7ccbc64376d6",
    "team_next": "d62e0c362a06346e",
}


@pytest.mark.parametrize("name", sorted(PATH_CASES))
def test_soccer_predictor_paths_golden_digest(name: str, trained_root: Path) -> None:
    assert digest(PATH_CASES[name](trained_root)) == PATH_EXPECTED[name]
