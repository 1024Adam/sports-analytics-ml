"""Soccer run-scoped prediction inputs: one shared Gold build per run."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from sports_ml.config import Settings, get_settings
from sports_ml.sports.plugin import IngestRequest
from sports_ml.sports.soccer.models import SoccerMatchupPredictor
from sports_ml.sports.soccer.models.gold_features import build_and_persist_soccer_gold_features
from sports_ml.sports.soccer.service import build_soccer_features, ingest_soccer, train_soccer
from tests.fixtures.soccer import write_offline_soccer_fixtures
from tests.golden.digest import digest

_BUILD_TARGET = (
    "sports_ml.sports.soccer.models.predictor.predictor.build_and_persist_soccer_gold_features"
)


@pytest.fixture(scope="module")
def trained_root(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("soccer_prediction_reuse")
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


def _run(get: Callable[[], SoccerMatchupPredictor]) -> dict[str, Any]:
    """Watched next-game predictions plus a slate; `get()` supplies the predictor for each call."""
    kw: dict[str, Any] = {"offline": True, "persist_ledger": False, "include_players": True}
    return {
        "ARS": [p.model_dump() for p in get().predict_team_next_games("ARS", 2, **kw)],
        "MCI": [p.model_dump() for p in get().predict_team_next_games("MCI", 2, **kw)],
        "slate": [p.model_dump() for p in get().predict_date(date(2024, 8, 20), **kw)],
    }


def test_watched_run_builds_gold_once_and_matches_independent_predictors(
    trained_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    def counting(settings: Settings) -> Any:
        calls.append(1)
        return build_and_persist_soccer_gold_features(settings)

    monkeypatch.setattr(_BUILD_TARGET, counting)

    predictor = _predictor(trained_root)
    shared = _run(lambda: predictor)
    assert len(calls) == 1

    reference = _run(lambda: _predictor(trained_root))
    assert digest(shared) == digest(reference)
    assert len(calls) == 4
