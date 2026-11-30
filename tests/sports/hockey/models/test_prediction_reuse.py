"""Hockey run-scoped prediction inputs: one shared Gold build, correct invalidation, no leakage."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from rich.console import Console

from sports_ml.config import Settings, get_settings
from sports_ml.sports.hockey.models.predictor import (
    HockeyMatchupPredictor,
    build_and_persist_gold_features,
)
from sports_ml.sports.hockey.service import run_hockey_ingestion, train_hockey
from tests.fixtures.hockey import populate_raw_fixture_lakehouse
from tests.golden.digest import digest

_KW: dict[str, Any] = {"offline": True, "persist_ledger": False}
_BUILD_TARGET = "sports_ml.sports.hockey.models.predictor.predictor.build_and_persist_gold_features"


@pytest.fixture(scope="module")
def trained_root(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("hockey_prediction_reuse")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SPORTS_ML_ROOT_DIR", str(root))
        populate_raw_fixture_lakehouse(root)
        settings = get_settings(root_dir=root)
        run_hockey_ingestion(settings, offline=True)
        train_hockey(
            settings,
            version="reuse",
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


def _count_builds(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []

    def counting(settings: Settings) -> Any:
        calls.append(1)
        return build_and_persist_gold_features(settings)

    monkeypatch.setattr(_BUILD_TARGET, counting)
    return calls


def _dump(preds: list[Any]) -> list[dict[str, Any]]:
    return [p.model_dump() for p in preds]


def _watched_run(predictor: HockeyMatchupPredictor, include_players: bool) -> dict[str, Any]:
    """Next-game predictions per watched team plus one `--today`-style single-event prediction."""
    kw = {**_KW, "include_players": include_players}
    out: dict[str, Any] = {
        team: _dump(predictor.predict_team_next_games(team, n_games=2, **kw))
        for team in ("BOS", "TOR", "COL")
    }
    out["event"] = predictor.predict_matchup("COL", "BOS", date(2024, 10, 22), **kw).model_dump()
    out["slate"] = _dump(predictor.predict_date(date(2024, 10, 22), **kw))
    return out


@pytest.mark.parametrize("include_players", [False, True])
def test_watched_run_builds_gold_once_and_matches_independent_predictors(
    trained_root: Path, monkeypatch: pytest.MonkeyPatch, include_players: bool
) -> None:
    calls = _count_builds(monkeypatch)
    shared = _watched_run(_predictor(trained_root), include_players)
    assert len(calls) <= 1

    # Reference: a fresh predictor (hence a fresh Gold build) for every call.
    reference: dict[str, Any] = {}
    kw = {**_KW, "include_players": include_players}
    for team in ("BOS", "TOR", "COL"):
        reference[team] = _dump(_predictor(trained_root).predict_team_next_games(team, 2, **kw))
    reference["event"] = (
        _predictor(trained_root)
        .predict_matchup("COL", "BOS", date(2024, 10, 22), **kw)
        .model_dump()
    )
    reference["slate"] = _dump(_predictor(trained_root).predict_date(date(2024, 10, 22), **kw))

    assert digest(shared) == digest(reference)
    # The private prediction bundle is reused across fresh predictor instances.
    assert len(calls) <= 1


def test_silver_change_invalidates_and_future_mutation_leaves_past_games_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SPORTS_ML_ROOT_DIR", str(tmp_path))
    populate_raw_fixture_lakehouse(tmp_path)
    settings = get_settings(root_dir=tmp_path)
    run_hockey_ingestion(settings, offline=True)
    train_hockey(
        settings,
        version="reuse",
        include_stage2=False,
        console=Console(quiet=True),
        auto_ingest=False,
    )
    calls = _count_builds(monkeypatch)
    predictor = _predictor(tmp_path)

    anchor = predictor.predict_matchup("BOS", "TOR", date(2024, 10, 14), **_KW)
    later_before = predictor.predict_matchup("BOS", "TOR", date(2024, 10, 18), **_KW)
    predictor.predict_matchup("BOS", "TOR", date(2024, 10, 14), **_KW)
    assert len(calls) == 1

    # Flip the outcome and box-score stats of every game on/after the anchor's successor.
    silver = settings.paths.silver_dir / "hockey"
    cutoff = date(2024, 10, 16)
    games = pl.read_parquet(silver / "games.parquet")
    flipped = games.with_columns(
        pl.when(pl.col("game_date") >= cutoff)
        .then(pl.col("away_goals"))
        .otherwise(pl.col("home_goals"))
        .alias("home_goals"),
        pl.when(pl.col("game_date") >= cutoff)
        .then(pl.col("home_goals"))
        .otherwise(pl.col("away_goals"))
        .alias("away_goals"),
    ).with_columns(
        pl.when(pl.col("game_date") >= cutoff)
        .then(~pl.col("home_win"))
        .otherwise(pl.col("home_win"))
        .alias("home_win")
    )
    flipped.write_parquet(silver / "games.parquet")
    logs = pl.read_parquet(silver / "team_game_logs.parquet")
    logs.with_columns(
        pl.when(pl.col("game_date") >= cutoff)
        .then(pl.col("xga_5v5") + 5.0)
        .otherwise(pl.col("xga_5v5"))
        .alias("xga_5v5")
    ).write_parquet(silver / "team_game_logs.parquet")

    anchor_after = predictor.predict_matchup("BOS", "TOR", date(2024, 10, 14), **_KW)
    later_after = predictor.predict_matchup("BOS", "TOR", date(2024, 10, 18), **_KW)

    assert len(calls) == 2
    assert anchor_after.model_dump() == anchor.model_dump()
    assert later_after.home_win_prob != pytest.approx(later_before.home_win_prob)
