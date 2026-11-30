"""Hockey run-scoped prediction inputs: one shared Gold build, correct invalidation, no leakage."""

from __future__ import annotations

import json
import multiprocessing
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from queue import Empty
from shutil import copytree, ignore_patterns
from threading import Event
from typing import Any
from unittest.mock import patch

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from rich.console import Console

from sports_ml.config import Settings, get_settings
from sports_ml.core.data.locks import file_lock
from sports_ml.sports.hockey.models.predictor import (
    HockeyMatchupPredictor,
    build_and_persist_gold_features,
    cache,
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
        mp.setenv("SPORTS_ML_HOCKEY_PREDICTION_CACHE", "1")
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

    # Each fresh predictor can reuse the same validated persistent bundle.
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


@pytest.fixture
def cache_root(trained_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "lake"
    copytree(trained_root, root, ignore=ignore_patterns(".prediction-bundle"))
    monkeypatch.setenv("SPORTS_ML_ROOT_DIR", str(root))
    monkeypatch.setenv("SPORTS_ML_HOCKEY_PREDICTION_CACHE", "1")
    return root


@pytest.mark.parametrize("damage", ["corrupt", "valid_replacement", "missing", "manifest"])
def test_cache_hit_republishes_gold_and_corruption_rebuilds(
    cache_root: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    calls = _count_builds(monkeypatch)
    cold = _predictor(cache_root).prediction_inputs()
    assert len(calls) == 1
    gold = cache_root / "data" / "gold" / "hockey"
    (gold / "stage1_game_features.parquet").unlink()
    (gold / "stage2_player_features.parquet").unlink()
    warm = _predictor(cache_root).prediction_inputs()
    assert len(calls) == 1
    for expected, actual in zip(cold, warm, strict=True):
        assert_frame_equal(expected, actual)
    assert_frame_equal(pl.read_parquet(gold / "stage1_game_features.parquet"), cold[0])
    assert_frame_equal(pl.read_parquet(gold / "stage2_player_features.parquet"), cold[1])

    cache = gold / ".prediction-bundle"
    stage1 = next(cache.glob("*-stage1.parquet"))
    if damage == "corrupt":
        stage1.write_bytes(b"corrupt")
    elif damage == "valid_replacement":
        pl.DataFrame({"wrong": [1]}).write_parquet(stage1)
    elif damage == "missing":
        stage1.unlink()
    else:
        (cache / "manifest.json").write_text("{")
    rebuilt = _predictor(cache_root).prediction_inputs()
    assert len(calls) == 2
    for expected, actual in zip(cold, rebuilt, strict=True):
        assert_frame_equal(expected, actual)


def test_persistent_cache_opt_in_is_not_enabled_by_default(
    cache_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SPORTS_ML_HOCKEY_PREDICTION_CACHE")
    calls = _count_builds(monkeypatch)
    _predictor(cache_root).prediction_inputs()
    _predictor(cache_root).prediction_inputs()
    assert len(calls) == 2
    assert not (cache_root / "data" / "gold" / "hockey" / ".prediction-bundle").exists()


def test_invalid_cache_opt_in_is_rejected(
    cache_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SPORTS_ML_HOCKEY_PREDICTION_CACHE", "yes")
    with pytest.raises(ValueError, match="SPORTS_ML_HOCKEY_PREDICTION_CACHE"):
        _predictor(cache_root).prediction_inputs()


def test_warm_cache_future_mutation_preserves_pregame_features_at_cutoff(
    cache_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _count_builds(monkeypatch)
    cutoff = date(2024, 10, 14)
    predictor = _predictor(cache_root)
    cold = predictor.prediction_inputs()
    warm = _predictor(cache_root).prediction_inputs()
    assert len(calls) == 1
    assert_frame_equal(cold[0], warm[0])

    silver = cache_root / "data" / "silver" / "hockey"
    games_path = silver / "games.parquet"
    games = pl.read_parquet(games_path)
    games.with_columns(
        pl.when(pl.col("game_date") >= cutoff)
        .then(pl.col("away_goals"))
        .otherwise(pl.col("home_goals"))
        .alias("home_goals"),
        pl.when(pl.col("game_date") >= cutoff)
        .then(pl.col("home_goals"))
        .otherwise(pl.col("away_goals"))
        .alias("away_goals"),
        pl.when(pl.col("game_date") >= cutoff)
        .then(~pl.col("home_win"))
        .otherwise(pl.col("home_win"))
        .alias("home_win"),
    ).write_parquet(games_path)
    for name, column in (
        ("team_game_logs.parquet", "xga_5v5"),
        ("skater_game_logs.parquet", "ixg_5v5"),
        ("goalie_game_logs.parquet", "gsax"),
    ):
        path = silver / name
        logs = pl.read_parquet(path)
        logs.with_columns(
            pl.when(pl.col("game_date") >= cutoff)
            .then(pl.col(column) + 5.0)
            .otherwise(pl.col(column))
            .alias(column)
        ).write_parquet(path)
    changed = _predictor(cache_root).prediction_inputs()
    assert len(calls) == 2
    columns = ["game_id", *predictor.metadata.stage1_feature_columns]
    before = cold[0].filter(pl.col("game_date") <= cutoff).select(columns).sort("game_id")
    after = changed[0].filter(pl.col("game_date") <= cutoff).select(columns).sort("game_id")
    assert not before.is_empty()
    assert_frame_equal(before, after)
    player_columns = ["game_id", "player_id", *predictor.metadata.stage2_feature_columns]
    players_before = (
        cold[1]
        .filter(pl.col("game_date") <= cutoff)
        .select(player_columns)
        .sort("game_id", "player_id")
    )
    players_after = (
        changed[1]
        .filter(pl.col("game_date") <= cutoff)
        .select(player_columns)
        .sort("game_id", "player_id")
    )
    assert not players_before.is_empty()
    assert_frame_equal(players_before, players_after)
    assert_frame_equal(changed[0], _predictor(cache_root).prediction_inputs()[0])
    assert len(calls) == 2


def test_cache_invalidates_on_version_and_settings_changes(
    cache_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _count_builds(monkeypatch)
    _predictor(cache_root).prediction_inputs()
    assert len(calls) == 1
    monkeypatch.setattr(cache, "_CACHE_VERSION", cache._CACHE_VERSION + 1)
    _predictor(cache_root).prediction_inputs()
    assert len(calls) == 2

    settings = get_settings(root_dir=cache_root).model_copy(update={"team_shrinkage_k": 9.0})
    predictor = HockeyMatchupPredictor.from_artifacts(
        settings.paths.artifacts_dir / "hockey" / "latest", settings=settings
    )
    predictor.prediction_inputs()
    assert len(calls) == 3


def test_cache_invalidates_when_builder_source_changes(
    cache_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "source" / "sports_ml"
    module = package / "sports" / "hockey" / "models" / "predictor" / "cache.py"
    module.parent.mkdir(parents=True)
    module.write_text("# cache")
    builder = package / "sports" / "hockey" / "features.py"
    builder.write_text("# first builder")
    monkeypatch.setattr(cache, "__file__", str(module))
    calls = _count_builds(monkeypatch)

    _predictor(cache_root).prediction_inputs()
    _predictor(cache_root).prediction_inputs()
    assert len(calls) == 1
    builder.write_text("# changed builder")
    _predictor(cache_root).prediction_inputs()
    assert len(calls) == 2


@pytest.mark.parametrize("source", ["schedule", "completed_game", "boxscore", "moneypuck"])
def test_source_corrections_reconcile_and_invalidate_warm_cache(
    cache_root: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    settings = get_settings(root_dir=cache_root)
    raw = settings.paths.raw_dir
    mp_path = raw / "moneypuck" / "teams_2024.csv"
    mp_path.write_text(
        "gameId,team,situation,xGoalsFor,xGoalsAgainst,shotAttemptsFor,shotAttemptsAgainst,"
        "unblockedShotAttemptsFor,unblockedShotAttemptsAgainst,highDangerxGoalsFor,"
        "highDangerxGoalsAgainst,iceTime,goalsFor,goalsAgainst\n"
        "2024020001,BOS,5on5,2.75,1.85,55,44,41,32,1.20,0.75,2940,3,1\n"
    )
    run_hockey_ingestion(settings, offline=True)
    calls = _count_builds(monkeypatch)
    before = _predictor(cache_root).prediction_inputs()
    _predictor(cache_root).prediction_inputs()
    assert len(calls) == 1

    expected: int | float | str
    if source in {"schedule", "completed_game"}:
        path = raw / "nhl_api" / "schedules" / "club_COL_20242025.json"
        payload = json.loads(path.read_text())
        game = payload["games"][0]
        if source == "schedule":
            game["startTimeUTC"] = "2024-10-22T22:00:00Z"
            table, column, game_id, expected = "games", "start_time_utc", 2024020010, 22
        else:
            game["gameState"] = "FINAL"
            game["homeTeam"]["score"] = 3
            game["awayTeam"]["score"] = 2
            game["gameOutcome"] = {"lastPeriodType": "REG"}
            table, column, game_id, expected = "games", "game_state", 2024020010, "FINAL"
        path.write_text(json.dumps(payload))
    elif source == "boxscore":
        path = raw / "nhl_api" / "boxscores" / "2024020001.json"
        payload = json.loads(path.read_text())
        payload["playerByGameStats"]["homeTeam"]["forwards"][0]["sog"] = 9
        path.write_text(json.dumps(payload))
        table, column, game_id, expected = "skater_game_logs", "sog", 2024020001, 9
    else:
        mp_path.write_text(mp_path.read_text().replace("2.75,1.85", "7.75,1.85"))
        table, column, game_id, expected = "team_game_logs", "xgf_5v5", 2024020001, 7.75

    run_hockey_ingestion(settings, offline=True)
    row = pl.read_parquet(settings.paths.silver_dir / "hockey" / f"{table}.parquet").filter(
        pl.col("game_id") == game_id
    )
    if source == "schedule":
        assert row[column][0].hour == expected
    elif source == "boxscore":
        assert row.filter(pl.col("player_id") == 8477956)[column][0] == expected
    elif source == "moneypuck":
        assert row.filter(pl.col("team") == "BOS")[column][0] == expected
    else:
        assert row[column][0] == expected

    cached_predictor = _predictor(cache_root)
    changed = cached_predictor.prediction_inputs()
    assert len(calls) == 2
    assert any(not left.equals(right) for left, right in zip(before, changed, strict=True))
    cached_prediction = cached_predictor.predict_matchup(
        "BOS", "COL", date(2024, 10, 22), include_players=True, **_KW
    )
    monkeypatch.setenv("SPORTS_ML_HOCKEY_PREDICTION_CACHE", "0")
    cold_predictor = _predictor(cache_root)
    cold = cold_predictor.prediction_inputs()
    assert len(calls) == 3
    for cached, rebuilt in zip(changed, cold, strict=True):
        assert_frame_equal(cached, rebuilt)
    cold_prediction = cold_predictor.predict_matchup(
        "BOS", "COL", date(2024, 10, 22), include_players=True, **_KW
    )
    assert digest(cached_prediction.model_dump()) == digest(cold_prediction.model_dump())


def test_removed_silver_input_invalidates_warm_cache(
    cache_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _count_builds(monkeypatch)
    original = _predictor(cache_root).prediction_inputs()
    assert not original[1].is_empty()
    (cache_root / "data" / "silver" / "hockey" / "skater_game_logs.parquet").unlink()
    changed = _predictor(cache_root).prediction_inputs()
    assert len(calls) == 2
    assert changed[1].is_empty()
    monkeypatch.setenv("SPORTS_ML_HOCKEY_PREDICTION_CACHE", "0")
    cold = _predictor(cache_root).prediction_inputs()
    for cached, rebuilt in zip(changed, cold, strict=True):
        assert_frame_equal(cached, rebuilt)


def _publish_with_pause(root: str, started: Any, release: Any, result: Any) -> None:
    write_manifest = cache._write_manifest

    def wait_before_publish(path: Path, manifest: dict[str, Any]) -> None:
        started.set()
        if not release.wait(25):
            raise TimeoutError("Reader did not release paused cache writer")
        write_manifest(path, manifest)

    with (
        patch.object(cache, "_read_bundle", return_value=None),
        patch.object(cache, "_write_manifest", side_effect=wait_before_publish),
    ):
        result.put(digest(_predictor(Path(root)).prediction_inputs()))


def _read_in_process(root: str, started: Any, result: Any) -> None:
    predictor = _predictor(Path(root))

    @contextmanager
    def observe_lock(target: Path) -> Iterator[None]:
        if target.name == ".hockey-snapshot":
            started.set()
        with file_lock(target):
            yield

    with patch.object(cache, "file_lock", observe_lock):
        result.put(digest(predictor.prediction_inputs()))


def test_reader_waits_for_cross_process_generation_publication(cache_root: Path) -> None:
    expected = digest(_predictor(cache_root).prediction_inputs())
    context = multiprocessing.get_context("spawn")
    writer_started, release_writer, reader_started = (context.Event() for _ in range(3))
    writer_result, reader_result = context.Queue(), context.Queue()
    writer = context.Process(
        target=_publish_with_pause,
        args=(str(cache_root), writer_started, release_writer, writer_result),
    )
    reader = context.Process(
        target=_read_in_process, args=(str(cache_root), reader_started, reader_result)
    )
    writer.start()
    try:
        assert writer_started.wait(60), "writer did not reach manifest publication"
        reader.start()
        assert reader_started.wait(60), "reader did not start"
        with pytest.raises(Empty):
            reader_result.get(timeout=0.5)
        release_writer.set()
        writer.join(60)
        reader.join(60)
        assert writer.exitcode == 0
        assert reader.exitcode == 0
        assert writer_result.get(timeout=5) == expected
        assert reader_result.get(timeout=5) == expected
    finally:
        release_writer.set()
        for process in (writer, reader):
            if process.is_alive():
                process.terminate()
                process.join(5)
        writer_result.close()
        reader_result.close()


def test_cache_waits_for_reconciliation_and_concurrent_readers_share_generation(
    cache_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _count_builds(monkeypatch)
    entered = Event()
    original = cache._provenance

    def observe(settings: Settings, metadata: Any) -> Any:
        entered.set()
        return original(settings, metadata)

    monkeypatch.setattr(cache, "_provenance", observe)
    silver = cache_root / "data" / "silver" / "hockey"
    with ThreadPoolExecutor(max_workers=2) as executor:
        with file_lock(silver / ".hockey-snapshot"):
            first = executor.submit(lambda: _predictor(cache_root).prediction_inputs())
            second = executor.submit(lambda: _predictor(cache_root).prediction_inputs())
            assert not entered.wait(0.25)
        first_bundle, second_bundle = first.result(), second.result()
    assert entered.is_set()
    assert len(calls) == 1
    for left, right in zip(first_bundle, second_bundle, strict=True):
        assert_frame_equal(left, right)


def test_changed_input_during_build_does_not_publish_cache(
    cache_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = get_settings(root_dir=cache_root)
    predictor = _predictor(cache_root)

    def mutate_during_build(settings: Settings) -> Any:
        bundle = build_and_persist_gold_features(settings)
        path = settings.paths.silver_dir / "hockey" / "team_game_logs.parquet"
        pl.read_parquet(path).with_columns((pl.col("xga_5v5") + 1).alias("xga_5v5")).write_parquet(
            path
        )
        return bundle

    with pytest.raises(RuntimeError, match="changed during feature construction"):
        cache.cached_prediction_bundle(settings, predictor.metadata, mutate_during_build)
    assert not (
        settings.paths.gold_dir / "hockey" / ".prediction-bundle" / "manifest.json"
    ).exists()


def test_interrupted_publication_preserves_previous_generation(
    cache_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _count_builds(monkeypatch)
    original = _predictor(cache_root).prediction_inputs()
    assert len(calls) == 1
    version = cache._CACHE_VERSION
    write_manifest = cache._write_manifest
    monkeypatch.setattr(cache, "_CACHE_VERSION", version + 1)

    def interrupted(path: Path, manifest: dict[str, Any]) -> None:
        raise OSError("interrupted publication")

    monkeypatch.setattr(cache, "_write_manifest", interrupted)
    with pytest.raises(OSError, match="interrupted publication"):
        _predictor(cache_root).prediction_inputs()
    monkeypatch.setattr(cache, "_CACHE_VERSION", version)
    monkeypatch.setattr(cache, "_write_manifest", write_manifest)
    recovered = _predictor(cache_root).prediction_inputs()
    assert len(calls) == 2
    for before, after in zip(original, recovered, strict=True):
        assert_frame_equal(before, after)
