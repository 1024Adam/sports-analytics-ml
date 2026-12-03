"""`sports-ml refresh`: dispatch, failure isolation, catch-up completeness, training contract."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import httpx
import polars as pl
import pytest
from rich.console import Console
from typer.testing import CliRunner

from sports_ml import cli
from sports_ml.cli import context as cli_context
from sports_ml.config import get_settings
from sports_ml.core.data.cache import write_cached_json
from sports_ml.core.modeling.registry import ModelRegistry
from sports_ml.orchestration.refresh import (
    IngestionReport,
    InsufficientTrainingDataError,
    TrainingSummary,
    run_refresh,
)
from sports_ml.sports import registry
from sports_ml.sports.baseball import service as baseball_service
from sports_ml.sports.football import service as football_service
from sports_ml.sports.football.ingestion.ingestor import FootballIngestionReport
from sports_ml.sports.hockey import service as hockey_service
from sports_ml.sports.hockey.ingestion.odds import NHLOddsIngestor
from sports_ml.sports.registry import get_plugin
from sports_ml.sports.soccer import service as soccer_service
from tests.fixtures.hockey import sample_boxscore_payload

runner = CliRunner()


def _summary(sport: str, tmp_path: Path) -> TrainingSummary:
    return TrainingSummary(
        bundle_dir=tmp_path / sport / "v1",
        version="v1",
        min_event_date="2020-10-01",
        max_event_date="2026-11-20",
        stage1_events=100,
        stage2_rows=500,
        stage2_trained=True,
    )


@pytest.fixture(autouse=True)
def _wide_console(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cli_context, "console", Console(width=300))
    monkeypatch.setenv("SPORTS_ML_ROOT_DIR", str(tmp_path))


class _RecordingPlugin:
    """Stands in for a built-in plugin's refresh seams and records every call."""

    def __init__(self, real: Any, recorder: _Recorder) -> None:
        self._real = real
        self._rec = recorder
        self.slug: str = real.slug
        self.leagues: tuple[str, ...] = real.leagues

    def normalize_league(self, league: str) -> str:
        return str(self._real.normalize_league(league))

    def refresh_ingest(
        self, settings: Any, *, league: str, report: IngestionReport, **_: Any
    ) -> None:
        self._rec.ingested.append((self.slug, {"league": league, "current_season": True}))
        if self.slug in self._rec.ingest_failures:
            report.fail(self._rec.ingest_failures[self.slug])

    def train(self, settings: Any, **kwargs: Any) -> TrainingSummary:
        self._rec.trained.append((self.slug, kwargs))
        if self.slug in self._rec.train_errors:
            raise self._rec.train_errors[self.slug]
        return _summary(self.slug, self._rec._tmp)


class _Recorder:
    """Swaps each built-in plugin's ingestion/training seams for recorders."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self.ingested: list[tuple[str, dict[str, Any]]] = []
        self.trained: list[tuple[str, dict[str, Any]]] = []
        self.ingest_failures: dict[str, str] = {}
        self.train_errors: dict[str, Exception] = {}
        self._tmp = tmp_path
        for sport in ("hockey", "soccer", "baseball", "football"):
            plugin = _RecordingPlugin(get_plugin(sport), self)
            monkeypatch.setitem(registry._PLUGINS, sport, plugin)


def test_refresh_all_sports_dispatch_and_request_both_stages(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rec = _Recorder(monkeypatch, tmp_path)

    result = runner.invoke(cli.app, ["refresh", "--max-concurrent-sports", "1"])

    assert result.exit_code == 0, result.output
    assert [s for s, _ in rec.ingested] == ["hockey", "soccer", "baseball", "football"]
    assert all(kw["current_season"] is True for _, kw in rec.ingested)
    assert dict(rec.ingested)["baseball"]["league"] == "all"
    assert [s for s, _ in rec.trained] == ["hockey", "soccer", "baseball", "football"]
    for _, kwargs in rec.trained:
        assert kwargs["include_stage2"] is True and kwargs["require_stage2"] is True
        assert kwargs["auto_ingest"] is False
    assert "Refresh complete" in result.output


def test_refresh_single_sport_and_league_selection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rec = _Recorder(monkeypatch, tmp_path)

    assert (
        runner.invoke(cli.app, ["refresh", "--sport", "baseball", "--league", "npb"]).exit_code == 0
    )

    assert [s for s, _ in rec.ingested] == ["baseball"]
    assert rec.ingested[0][1]["league"] == "npb"
    assert [s for s, _ in rec.trained] == ["baseball"]


@pytest.mark.parametrize(
    "args",
    [
        ["refresh", "--sport", "cricket"],
        ["refresh", "--sport", "baseball", "--league", "kbo"],
        ["refresh", "--sport", "football", "--league", "cfb"],
        ["refresh", "--league", "kbo"],
    ],
)
def test_refresh_rejects_invalid_input_before_any_work(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, args: list[str]
) -> None:
    rec = _Recorder(monkeypatch, tmp_path)

    result = runner.invoke(cli.app, args)

    assert result.exit_code != 0
    assert rec.ingested == [] and rec.trained == []
    assert not (tmp_path / "data").exists()


def test_failed_sport_is_not_trained_and_does_not_block_others(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rec = _Recorder(monkeypatch, tmp_path)
    rec.ingest_failures["soccer"] = "FPL fixtures refresh failed: boom"

    result = runner.invoke(cli.app, ["refresh", "--max-concurrent-sports", "1"])

    assert result.exit_code == 1
    assert [s for s, _ in rec.trained] == ["hockey", "baseball", "football"]
    assert "FPL fixtures refresh failed: boom" in result.output
    assert "Refresh failed for: soccer" in result.output


def test_training_failure_isolated_and_all_failing_exits_nonzero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rec = _Recorder(monkeypatch, tmp_path)
    rec.train_errors["hockey"] = RuntimeError("write failed")
    rec.train_errors["football"] = InsufficientTrainingDataError("No completed games.")

    result = runner.invoke(cli.app, ["refresh", "--max-concurrent-sports", "1"])

    assert result.exit_code == 1
    assert [s for s, _ in rec.trained] == ["hockey", "soccer", "baseball", "football"]
    assert "write failed" in result.output
    assert "Refresh failed for: hockey, football" in result.output
    # Insufficient data gets actionable backfill guidance.
    assert "sports-ml ingest --sport football --from-year" in result.output


def test_unhandled_ingestion_exception_blocks_training_and_keeps_cause(
    tmp_path: Path,
) -> None:
    def ingest(sport: str, report: IngestionReport) -> None:
        raise ConnectionError("network down")

    def train(sport: str) -> TrainingSummary:
        raise AssertionError("must not train")

    (result,) = run_refresh(["hockey"], ingest, train)

    assert not result.ok and result.training is None
    assert "ConnectionError: network down" in result.ingestion.required_failures[0]
    assert isinstance(result.ingestion.causes[0], ConnectionError)


def test_warnings_do_not_block_training(tmp_path: Path) -> None:
    def ingest(sport: str, report: IngestionReport) -> None:
        report.warn("optional feed down")

    (result,) = run_refresh(["soccer"], ingest, lambda s: _summary(s, tmp_path))

    assert result.ok and result.ingestion.outcome == "ok with warnings"


# --------------------------------------------------------------------------- hockey catch-up

ACTIVE = 20242025


class _FakeNHL:
    """Offline NHL client mimicking the permanent boxscore cache of the real one."""

    final_ids: list[int] = []
    future_ids: list[int] = []
    fail_boxscores: set[int] = set()
    fail_clubs: set[str] = set()
    boxscore_calls: list[int] = []
    club_ttls: list[float] = []

    def __init__(self, cache_dir: Path, **_: Any) -> None:
        self.cache_dir = cache_dir

    @classmethod
    def reset(cls, final_ids: list[int], future_ids: list[int] | None = None) -> None:
        cls.final_ids = final_ids
        cls.future_ids = future_ids or []
        cls.fail_boxscores = set()
        cls.fail_clubs = set()
        cls.boxscore_calls = []
        cls.club_ttls = []

    @staticmethod
    def _game(gid: int, state: str) -> dict[str, Any]:
        final = state == "FINAL"
        return {
            "id": gid,
            "season": ACTIVE,
            "gameType": 2,
            "gameDate": "2024-10-10" if final else "2099-01-01",
            "startTimeUTC": "2024-10-10T23:00:00Z" if final else "2099-01-01T23:00:00Z",
            "gameState": state,
            "homeTeam": {"abbrev": "BOS", "score": 4 if final else None},
            "awayTeam": {"abbrev": "TOR", "score": 2 if final else None},
            "gameOutcome": {"lastPeriodType": "REG"} if final else {},
        }

    def fetch_club_schedule_season(
        self, team: str, season: int, *, is_active_season: bool = False, ttl_seconds: float = 0.0
    ) -> dict[str, Any]:
        self.club_ttls.append(ttl_seconds)
        if team in self.fail_clubs:
            raise httpx.ConnectError(f"{team} unreachable")
        games = [self._game(g, "FINAL") for g in self.final_ids]
        games += [self._game(g, "FUT") for g in self.future_ids]
        return {"games": games}

    def fetch_game_boxscore(self, gid: int) -> dict[str, Any]:
        self.boxscore_calls.append(gid)
        if gid in self.fail_boxscores:
            raise httpx.ReadTimeout("slow")
        payload = sample_boxscore_payload(gid)
        write_cached_json(self.cache_dir / "boxscores" / f"{gid}.json.gz", payload)
        return payload


class _FailingMoneyPuck:
    def __init__(self, cache_dir: Path, **_: Any) -> None:
        pass

    def _fail(self, *_: Any, **__: Any) -> pl.DataFrame:
        raise httpx.ConnectError("moneypuck down")

    load_team_game_stats = load_skater_game_stats = load_goalie_game_stats = _fail


class _OfflineOdds(NHLOddsIngestor):
    def load_all_odds(self, *, offline: bool = False) -> pl.DataFrame:
        return super().load_all_odds(offline=True)


@pytest.fixture
def hockey_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    monkeypatch.setattr(hockey_service, "NHLWebAPIClient", _FakeNHL)
    monkeypatch.setattr(hockey_service, "MoneyPuckClient", _FailingMoneyPuck)
    monkeypatch.setattr(hockey_service, "NHLOddsIngestor", _OfflineOdds)
    monkeypatch.setattr(hockey_service, "derive_active_nhl_season", lambda *a, **k: ACTIVE)
    return get_settings(tmp_path)


def _silver_game_ids(tmp_path: Path) -> set[int]:
    # Skater rows exist only for ingested boxscores (team rows may be schedule-derived).
    logs = pl.read_parquet(tmp_path / "data" / "silver" / "hockey" / "skater_game_logs.parquet")
    return {int(g) for g in logs["game_id"].unique().to_list()}


def test_hockey_refresh_catches_up_long_gap_ignores_future_and_is_idempotent(
    hockey_env: Any, tmp_path: Path
) -> None:
    ids = list(range(2024020001, 2024020001 + 150))  # more than the legacy 120-game tail
    future = [2024029001, 2024029002]
    _FakeNHL.reset(ids, future)

    report = IngestionReport("hockey")
    hockey_service.run_hockey_ingestion(hockey_env, current_season=True, refresh=report)

    assert report.complete, report.required_failures
    assert set(_FakeNHL.club_ttls) == {0.0}  # active-season schedules are force-revalidated
    assert sorted(_FakeNHL.boxscore_calls) == ids
    assert _silver_game_ids(tmp_path) == set(ids)
    assert any("150 of 152" in n for n in report.notes)
    # MoneyPuck being down is an optional-feed warning, not a failure.
    assert any("MoneyPuck" in w for w in report.warnings)

    _FakeNHL.boxscore_calls = []
    second = IngestionReport("hockey")
    hockey_service.run_hockey_ingestion(hockey_env, current_season=True, refresh=second)

    assert second.complete
    assert _FakeNHL.boxscore_calls == []
    assert _silver_game_ids(tmp_path) == set(ids)


def test_hockey_refresh_detects_missing_earlier_game_despite_newer_completed(
    hockey_env: Any, tmp_path: Path
) -> None:
    ids = list(range(2024020001, 2024020011))
    _FakeNHL.reset(ids)
    _FakeNHL.fail_boxscores = {2024020002}

    broken = IngestionReport("hockey")
    hockey_service.run_hockey_ingestion(hockey_env, current_season=True, refresh=broken)

    assert not broken.complete
    assert any("2024020002" in f for f in broken.required_failures)
    assert 2024020002 not in _silver_game_ids(tmp_path)
    assert 2024020010 in _silver_game_ids(tmp_path)  # newer games must not vouch for the gap

    _FakeNHL.fail_boxscores = set()
    _FakeNHL.boxscore_calls = []
    healed = IngestionReport("hockey")
    hockey_service.run_hockey_ingestion(hockey_env, current_season=True, refresh=healed)

    assert healed.complete, healed.required_failures
    assert _FakeNHL.boxscore_calls == [2024020002]
    assert _silver_game_ids(tmp_path) == set(ids)


def test_hockey_refresh_club_schedule_failure_is_required(hockey_env: Any) -> None:
    _FakeNHL.reset([2024020001])
    _FakeNHL.fail_clubs = {"BOS"}

    report = IngestionReport("hockey")
    hockey_service.run_hockey_ingestion(hockey_env, current_season=True, refresh=report)

    assert not report.complete
    assert any("BOS" in f and "ConnectError" in f for f in report.required_failures)


def test_legacy_hockey_ingestion_still_propagates_boxscore_errors(
    hockey_env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without `refresh`, per-game fetch errors still propagate as before."""
    _FakeNHL.reset([2024020001])
    _FakeNHL.fail_boxscores = {2024020001}
    monkeypatch.setattr(_FakeNHL, "fetch_schedule_now", lambda self: {"games": []}, raising=False)
    monkeypatch.setattr(
        _FakeNHL,
        "fetch_date_range_games",
        lambda self, a, b: pl.DataFrame(),
        raising=False,
    )

    with pytest.raises(httpx.ReadTimeout):
        hockey_service.run_hockey_ingestion(hockey_env, seasons=str(ACTIVE), max_boxscores=5)


# --------------------------------------------------------------------------- soccer / baseball


class _SoccerFD:
    error: Exception | None = None

    def __init__(self, cache_dir: Path, **_: Any) -> None:
        pass

    def fetch_season_csv(self, season: int, **_: Any) -> tuple[pl.DataFrame, pl.DataFrame]:
        if self.error is not None:
            raise self.error
        return pl.DataFrame(), pl.DataFrame()


class _SoccerUS:
    error: Exception | None = None

    def __init__(self, cache_dir: Path, **_: Any) -> None:
        pass

    def fetch_season_team_matches(self, season: int, **_: Any) -> pl.DataFrame:
        if self.error is not None:
            raise self.error
        return pl.DataFrame()


class _SoccerFPL:
    error: Exception | None = None
    ttls: list[float | None] = []

    def __init__(self, cache_dir: Path, **_: Any) -> None:
        pass

    def fetch_bootstrap_static(self, *, ttl_seconds: float | None = None) -> dict[str, Any]:
        if self.error is not None:
            raise self.error
        self.ttls.append(ttl_seconds)
        return {"teams": [], "elements": []}

    def fetch_fixtures(self, *, ttl_seconds: float | None = None) -> list[dict[str, Any]]:
        self.ttls.append(ttl_seconds)
        return []


def _http_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("GET", "https://example.test/data")
    return httpx.HTTPStatusError(
        "err", request=request, response=httpx.Response(status, request=request)
    )


@pytest.fixture
def soccer_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    for fake in (_SoccerFD, _SoccerUS, _SoccerFPL):
        fake.error = None
    _SoccerFPL.ttls = []
    monkeypatch.setattr(soccer_service, "FootballDataClient", _SoccerFD)
    monkeypatch.setattr(soccer_service, "UnderstatClient", _SoccerUS)
    monkeypatch.setattr(soccer_service, "FPLAPIClient", _SoccerFPL)
    return get_settings(tmp_path)


def test_soccer_refresh_revalidates_active_season_feeds_and_ignores_dates(soccer_env: Any) -> None:
    report = IngestionReport("soccer")

    soccer_service.run_soccer_ingestion(soccer_env, current_season=True, refresh=report)

    assert report.complete and not report.warnings
    assert _SoccerFPL.ttls == [0.0, 0.0]


def test_soccer_required_feed_failure_vs_optional_and_unpublished(soccer_env: Any) -> None:
    _SoccerUS.error = httpx.ConnectError("understat down")
    optional = IngestionReport("soccer")
    soccer_service.run_soccer_ingestion(soccer_env, current_season=True, refresh=optional)
    assert optional.complete and any("Understat" in w for w in optional.warnings)

    _SoccerUS.error = None
    _SoccerFD.error = _http_error(404)
    unpublished = IngestionReport("soccer")
    soccer_service.run_soccer_ingestion(soccer_env, current_season=True, refresh=unpublished)
    assert unpublished.complete and any("not published" in w for w in unpublished.warnings)

    _SoccerFD.error = _http_error(503)
    required = IngestionReport("soccer")
    soccer_service.run_soccer_ingestion(soccer_env, current_season=True, refresh=required)
    assert not required.complete and "Football-Data" in required.required_failures[0]

    _SoccerFD.error = None
    _SoccerFPL.error = httpx.ConnectError("fpl down")
    fpl = IngestionReport("soccer")
    soccer_service.run_soccer_ingestion(soccer_env, current_season=True, refresh=fpl)
    assert not fpl.complete and "FPL" in fpl.required_failures[0]


class _BaseballMLB:
    error: Exception | None = None
    calls = 0

    def __init__(self, cache_dir: Path, **_: Any) -> None:
        pass

    def fetch_season_schedule(self, season: int, **_: Any) -> dict[str, Any]:
        type(self).calls += 1
        if self.error is not None:
            raise self.error
        return {"dates": []}


class _BaseballNPB:
    error: Exception | None = None
    scrape_errors: list[str] = []
    calls = 0

    def __init__(self, cache_dir: Path, **_: Any) -> None:
        pass

    def fetch_season_schedule(self, season: int, **_: Any) -> dict[str, Any]:
        type(self).calls += 1
        if self.error is not None:
            raise self.error
        return {"games": []}


@pytest.fixture
def baseball_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    _BaseballMLB.error = _BaseballNPB.error = None
    _BaseballMLB.calls = _BaseballNPB.calls = 0
    _BaseballNPB.scrape_errors = []
    monkeypatch.setattr(baseball_service, "MLBStatsAPIClient", _BaseballMLB)
    monkeypatch.setattr(baseball_service, "NPBClient", _BaseballNPB)
    return get_settings(tmp_path)


def test_baseball_leagues_are_refreshed_and_failed_independently(baseball_env: Any) -> None:
    ok = IngestionReport("baseball")
    baseball_service.run_baseball_ingestion(
        baseball_env, league="all", current_season=True, refresh=ok
    )
    assert ok.complete and (_BaseballMLB.calls, _BaseballNPB.calls) == (1, 1)

    _BaseballNPB.scrape_errors = ["https://npb.jp/bis/eng/2026/calendar/index_05.html -> HTTP 500"]
    partial = IngestionReport("baseball")
    baseball_service.run_baseball_ingestion(
        baseball_env, league="all", current_season=True, refresh=partial
    )
    assert not partial.complete
    assert "NPB" in partial.required_failures[0] and "incomplete" in partial.required_failures[0]
    assert not any("MLB" in f for f in partial.required_failures)

    _BaseballNPB.scrape_errors = []
    _BaseballMLB.error = httpx.ConnectError("mlb down")
    mlb = IngestionReport("baseball")
    baseball_service.run_baseball_ingestion(
        baseball_env, league="all", current_season=True, refresh=mlb
    )
    assert not mlb.complete and "MLB" in mlb.required_failures[0]
    assert not any("NPB" in f for f in mlb.required_failures)


def test_baseball_single_league_does_not_touch_the_other_source(baseball_env: Any) -> None:
    report = IngestionReport("baseball")

    baseball_service.run_baseball_ingestion(
        baseball_env, league="mlb", current_season=True, refresh=report
    )

    assert _BaseballMLB.calls == 1 and _BaseballNPB.calls == 0


# --------------------------------------------------------------------------- football


class _FBClient:
    stale: list[str] = []

    def __init__(self, cache_dir: Path, **_: Any) -> None:
        self.stale_assets = list(self.stale)


class _FBIngestor:
    report: FootballIngestionReport

    def __init__(self, client: Any, reconciler: Any, **kwargs: Any) -> None:
        assert kwargs["active_ttl_seconds"] == 0.0
        self.active_season = 2026

    def ingest(self, **_: Any) -> FootballIngestionReport:
        return self.report


class _FBReconciler:
    completed = 5

    def __init__(self, silver_dir: Path) -> None:
        self.team_logs_path = silver_dir / "team_game_logs.parquet"

    def read_games(self) -> pl.DataFrame:
        n = 8
        return pl.DataFrame(
            {
                "season": [2026] * n,
                "game_id": list(range(n)),
                "game_state": ["FINAL"] * self.completed + ["FUT"] * (n - self.completed),
                "game_date": [date(2026, 9, 10 + i) for i in range(n)],
            }
        )


class _FBOdds:
    def __init__(self, cache_dir: Path) -> None:
        pass

    def persist_to_silver(self, silver_dir: Path, *, offline: bool = False) -> None:
        return None


@pytest.fixture
def football_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    _FBClient.stale = []
    _FBReconciler.completed = 5
    monkeypatch.setattr(football_service, "NflverseClient", _FBClient)
    monkeypatch.setattr(football_service, "NflverseIngestor", _FBIngestor)
    monkeypatch.setattr(football_service, "FootballSilverReconciler", _FBReconciler)
    monkeypatch.setattr(football_service, "FootballOddsIngestor", _FBOdds)
    monkeypatch.setattr(football_service, "_sync_football_forecasts", lambda *a, **k: None)
    return get_settings(tmp_path)


def _football_refresh(settings: Any) -> IngestionReport:
    report = IngestionReport("football")
    football_service.run_football_ingestion(
        settings,
        from_year=None,
        current_season=True,
        start_date=None,
        end_date=None,
        verbose=False,
        refresh=report,
    )
    return report


def test_football_missing_required_assets_fail_only_when_games_are_complete(
    football_env: Any,
) -> None:
    _FBIngestor.report = FootballIngestionReport(
        seasons=(2026,),
        missing_assets=("pbp", "player_stats"),
        missing_assets_by_season={2026: ("pbp", "player_stats")},
    )
    failed = _football_refresh(football_env)
    assert not failed.complete
    assert any("'pbp'" in f for f in failed.required_failures)
    assert any("'player_stats'" in f for f in failed.required_failures)

    _FBReconciler.completed = 0  # pre-kickoff: nothing to publish yet is normal
    preseason = _football_refresh(football_env)
    assert preseason.complete


def test_football_optional_assets_and_stale_cache_classification(football_env: Any) -> None:
    _FBIngestor.report = FootballIngestionReport(
        seasons=(2026,),
        has_snap_counts={2026: False},
        has_injury_report={2026: True},
        has_ngs={2026: False},
    )
    _FBClient.stale = ["snap_counts_2026"]
    optional = _football_refresh(football_env)
    assert optional.complete
    assert any("snap counts" in w for w in optional.warnings)
    assert any("Next Gen" in w for w in optional.warnings)
    assert any("stale" in w for w in optional.warnings)

    _FBClient.stale = ["schedules"]
    stale_schedule = _football_refresh(football_env)
    assert not stale_schedule.complete
    assert "stale" in stale_schedule.required_failures[0]


# --------------------------------------------------------------------------- training contract


class _S1:
    """Stage 1 stand-in recording the rows it is fit on."""

    fit_seasons: list[int] = []
    feature_columns = ["f"]

    def __init__(self, random_seed: int) -> None:
        pass

    def fit(self, df: pl.DataFrame) -> _S1:
        type(self).fit_seasons = sorted(df["season"].unique().to_list())
        return self

    def predict(self, df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(pl.lit(0.55).alias("home_win_prob"))


class _S2:
    fitted = False
    feature_columns = ["f"]

    def __init__(self, random_seed: int) -> None:
        pass

    def fit(self, df: pl.DataFrame) -> _S2:
        type(self).fitted = True
        return self


def _hockey_gold(with_players: bool) -> tuple[pl.DataFrame, ...]:
    n = 12
    s1 = pl.DataFrame(
        {
            "season": [2023] * 4 + [2024] * 4 + [2025] * 4,
            "game_date": [date(2023 + i // 4, 10, 1 + i % 4) for i in range(n)],
            "f": [float(i) for i in range(n)],
            "home_win": [1, 0] * 5 + [None, None],
        },
        schema_overrides={"home_win": pl.Int64},
    )
    s2 = pl.DataFrame({"f": [1.0, 2.0]}) if with_players else pl.DataFrame()
    return s1, s2, pl.DataFrame(), pl.DataFrame()


def _train_sport(slug: str, settings: Any, **kwargs: Any) -> TrainingSummary:
    """Train through the registered plugin (the seam `sports-ml train/refresh` use)."""
    return get_plugin(slug).train(settings, league="all", console=Console(width=300), **kwargs)


@pytest.fixture
def hockey_training(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    _S1.fit_seasons = []
    _S2.fitted = False
    monkeypatch.setattr(hockey_service, "Stage1GameOutcomeModel", _S1)
    monkeypatch.setattr(hockey_service, "Stage2PlayerProjectionModel", _S2)
    monkeypatch.setattr(
        hockey_service,
        "build_stage2_player_features",
        lambda *a, **k: pl.DataFrame({"f": [1.0, 2.0]}),
    )
    settings = get_settings(tmp_path)
    skaters = tmp_path / "data" / "silver" / "hockey"
    skaters.mkdir(parents=True)
    pl.DataFrame({"x": [1]}).write_parquet(skaters / "skater_game_logs.parquet")
    return settings


def test_refresh_training_uses_all_history_and_publishes_both_stages(
    hockey_training: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        hockey_service, "build_and_persist_gold_features", lambda s: _hockey_gold(True)
    )

    summary = _train_sport(
        "hockey",
        hockey_training,
        version="v1",
        include_stage2=True,
        require_stage2=True,
        auto_ingest=False,
    )

    assert _S1.fit_seasons == [2023, 2024, 2025]
    assert _S2.fitted and summary.stage2_trained and summary.stage2_rows == 2
    assert (summary.min_event_date, summary.max_event_date) == ("2023-10-01", "2025-10-02")
    bundle = ModelRegistry.load_bundle(hockey_training.paths.artifacts_dir / "hockey" / "latest")
    assert bundle.stage2_model is not None and bundle.metadata.stage2_schema_sha256


def test_missing_stage2_inputs_fail_without_replacing_latest(
    hockey_training: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        hockey_service, "build_and_persist_gold_features", lambda s: _hockey_gold(True)
    )
    kwargs: dict[str, Any] = {"version": "v1", "include_stage2": True, "auto_ingest": False}
    _train_sport("hockey", hockey_training, require_stage2=True, **kwargs)
    latest = hockey_training.paths.artifacts_dir / "hockey" / "latest"
    before = (latest / "metadata.json").read_text()

    monkeypatch.setattr(
        hockey_service, "build_and_persist_gold_features", lambda s: _hockey_gold(False)
    )
    with pytest.raises(InsufficientTrainingDataError, match="Stage 2"):
        _train_sport("hockey", hockey_training, require_stage2=True, **kwargs)

    assert (latest / "metadata.json").read_text() == before
    assert ModelRegistry.load_bundle(latest).stage2_model is not None


def test_stage2_training_failure_leaves_previous_latest_intact(
    hockey_training: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        hockey_service, "build_and_persist_gold_features", lambda s: _hockey_gold(True)
    )
    kwargs: dict[str, Any] = {
        "version": "v1",
        "include_stage2": True,
        "require_stage2": True,
        "auto_ingest": False,
    }
    _train_sport("hockey", hockey_training, **kwargs)
    latest = hockey_training.paths.artifacts_dir / "hockey" / "latest"
    before = (latest / "metadata.json").read_text()

    def boom(self: _S2, df: pl.DataFrame) -> _S2:
        raise RuntimeError("stage 2 diverged")

    monkeypatch.setattr(_S2, "fit", boom)
    with pytest.raises(RuntimeError, match="diverged"):
        _train_sport("hockey", hockey_training, **kwargs)

    assert (latest / "metadata.json").read_text() == before


def test_no_history_gives_backfill_guidance_without_arbitrary_auto_ingest(
    hockey_training: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_silver(settings: Any) -> None:
        raise FileNotFoundError("Silver tables not found")

    monkeypatch.setattr(hockey_service, "build_and_persist_gold_features", no_silver)
    ingested: list[Any] = []
    monkeypatch.setattr(hockey_service, "run_hockey_ingestion", lambda *a, **k: ingested.append(k))

    (result,) = run_refresh(
        ["hockey"],
        lambda s, r: None,
        lambda s: _train_sport(
            s,
            hockey_training,
            version="v1",
            include_stage2=True,
            require_stage2=True,
            auto_ingest=False,
        ),
    )

    assert not result.ok and result.error is not None
    assert "ingest --sport hockey --from-year" in result.error
    assert ingested == []


def test_legacy_train_command_keeps_stage1_only_default_and_errors(
    hockey_training: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    ingestion_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        hockey_service,
        "run_hockey_ingestion",
        lambda *args, **kwargs: ingestion_calls.append(kwargs),
    )
    monkeypatch.setattr(
        hockey_service, "build_and_persist_gold_features", lambda s: _hockey_gold(True)
    )

    ok = runner.invoke(cli.app, ["train", "--sport", "hockey"])
    assert ok.exit_code == 0, ok.output
    assert "include_stage2=False" in ok.output and not _S2.fitted

    empty = pl.DataFrame(
        {"season": [2025], "game_date": [date(2025, 1, 1)], "f": [1.0], "home_win": [None]},
        schema_overrides={"home_win": pl.Int64},
    )
    monkeypatch.setattr(
        hockey_service,
        "build_and_persist_gold_features",
        lambda s: (empty, pl.DataFrame(), None, None),
    )
    bad = runner.invoke(cli.app, ["train", "--sport", "hockey"])
    assert bad.exit_code != 0 and "No completed FINAL games" in bad.output
    assert len(ingestion_calls) == 2


# --------------------------------------------------------------------------- source clients


def test_nflverse_client_records_stale_cache_fallback(tmp_path: Path) -> None:
    from sports_ml.sports.football.ingestion.nflverse_client import NflverseClient

    online = {"up": True}

    def handler(request: httpx.Request) -> httpx.Response:
        if online["up"]:
            return httpx.Response(200, content=b"game_id,season\n2026_01_A_B,2026\n")
        return httpx.Response(503)

    client = NflverseClient(
        tmp_path, transport=httpx.MockTransport(handler), retry_attempts=1, retry_min_wait=0.0
    )
    client.fetch_schedule(ttl_seconds=0.0)
    assert client.stale_assets == []

    online["up"] = False
    stale = client.fetch_schedule(ttl_seconds=0.0)

    assert stale.height == 1
    assert client.stale_assets == ["schedules"]


def test_npb_scrape_reports_failed_calendar_pages_but_not_unpublished_ones(tmp_path: Path) -> None:
    from sports_ml.sports.baseball.ingestion import NPBClient

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("index_05.html"):
            return httpx.Response(500)
        return httpx.Response(404)

    client = NPBClient(tmp_path, transport=httpx.MockTransport(handler))
    client._scrape_npb_season_calendars(2026)

    assert len(client.scrape_errors) == 1
    assert "index_05.html" in client.scrape_errors[0] and "500" in client.scrape_errors[0]


def test_mlb_boxscore_download_fetches_only_missing_final_games_of_target_seasons(
    tmp_path: Path,
) -> None:
    games = pl.DataFrame(
        {
            "game_id": [1, 2, 3, 4, 5],
            "season": [2026, 2026, 2026, 2026, 2025],
            "game_state": ["FINAL", "FINAL", "FINAL", "FUT", "FINAL"],
        }
    )
    box_dir = tmp_path / "boxscores"
    write_cached_json(box_dir / "1.json.gz", {"cached": True})
    fetched: list[int] = []

    class _Client:
        def fetch_boxscore(self, game_id: int, *, is_final: bool = True) -> dict[str, Any]:
            assert is_final
            fetched.append(game_id)
            if game_id == 3:
                raise httpx.ReadTimeout("slow")
            return {}

    report = IngestionReport("baseball")
    baseball_service._download_mlb_boxscores(
        _Client(),  # type: ignore[arg-type]
        games,
        box_dir,
        seasons={2026},
        report=report,
    )

    assert sorted(fetched) == [2, 3]  # not cached game 1, not FUT 4, not season 2025
    assert report.complete  # player logs are optional for Stage 1, so failures only warn
    assert any("1 of 2 MLB boxscore" in w for w in report.warnings)
