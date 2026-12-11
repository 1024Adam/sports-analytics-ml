"""CLI wiring through the plugin registry: a fake sport works with zero CLI edits."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

from sports_ml.cli import app
from sports_ml.config import Settings
from sports_ml.core.data.concurrency import ExecutionBudget, default_sport_workers
from sports_ml.core.data.health import DataSourceHealthResult
from sports_ml.core.errors import UserInputError
from sports_ml.core.modeling.player_report import PlayerImpactReport
from sports_ml.core.watchlist.watchlist import (
    GameSlot,
    ResolvedTeam,
    TeamResolver,
    WatchlistSportAdapter,
)
from sports_ml.orchestration.refresh import (
    IngestionReport,
    InsufficientTrainingDataError,
    TrainingSummary,
)
from sports_ml.sports.plugin import IngestRequest, PlayerReportRequest, PredictRequest
from sports_ml.sports.registry import available_sports, register_plugin, unregister_plugin

runner = CliRunner()


class _GolfResolver:
    sport = "golf"

    def resolve(self, team: str, league: str | None) -> ResolvedTeam:
        return ResolvedTeam(sport="golf", league="pga", team=team.upper(), full_name="Tiger Woods")


@dataclass
class _GolfPrediction:
    away_team: str = "TW"
    home_team: str = "RM"
    away_win_prob: float = 0.6
    home_win_prob: float = 0.4


class FakePlugin:
    """Records every call; implements the full `SportPlugin` protocol."""

    slug = "golf"
    leagues: tuple[str, ...] = ("pga",)
    team_resolver: TeamResolver = _GolfResolver()
    player_positions: tuple[str, ...] = ("C", "F")
    supports_player_report = True

    def build_watchlist_adapter(
        self,
        settings: Settings,
        *,
        include_players: bool,
        offline: bool,
        sync: Callable[[], None],
    ) -> WatchlistSportAdapter:
        kickoff = datetime.now(tz=UTC) + timedelta(days=1)
        return WatchlistSportAdapter(
            "golf",
            sync,
            lambda: object(),
            lambda predictor, entry, n: [_GolfPrediction()],
            lambda pred: GameSlot(kickoff, False),
        )

    def __init__(self, tmp_path: Path) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.refresh_budgets: list[ExecutionBudget | None] = []
        self.healthy = True
        self.train_error: Exception | None = None
        self._tmp = tmp_path

    def normalize_league(self, league: str) -> str:
        if league.lower() not in {"pga", "all"}:
            raise UserInputError(f"Unsupported golf league '{league}'.")
        return league.lower()

    def ingest(self, settings: Settings, request: IngestRequest, console: Console) -> None:
        self.calls.append(("ingest", request))
        console.print("golf ingested")

    def refresh_ingest(
        self,
        settings: Settings,
        *,
        league: str,
        report: IngestionReport,
        console: Console,
        budget: ExecutionBudget | None = None,
    ) -> None:
        self.calls.append(("refresh_ingest", league))
        self.refresh_budgets.append(budget)
        report.note("golf caught up")

    def sync_current_season(self, settings: Settings, console: Console, *, debug: bool) -> None:
        self.calls.append(("sync", debug))

    def build_features(self, settings: Settings, *, league: str, console: Console) -> None:
        self.calls.append(("features", league))

    def backtest(
        self, settings: Settings, *, league: str, stage: str, n_splits: int, console: Console
    ) -> None:
        self.calls.append(("backtest", (league, stage, n_splits)))

    def train(
        self,
        settings: Settings,
        *,
        version: str,
        include_stage2: bool,
        league: str,
        console: Console,
        require_stage2: bool = False,
        auto_ingest: bool = True,
    ) -> TrainingSummary:
        self.calls.append(("train", (version, include_stage2, require_stage2, auto_ingest)))
        if self.train_error is not None:
            raise self.train_error
        return TrainingSummary(
            bundle_dir=self._tmp / "golf",
            version=version,
            min_event_date="2024-01-01",
            max_event_date="2025-01-01",
            stage1_events=7,
            stage2_rows=3,
            stage2_trained=True,
            message="golf trained",
        )

    def predict(self, settings: Settings, request: PredictRequest, console: Console) -> None:
        self.calls.append(("predict", request))

    def player_report(
        self,
        settings: Settings,
        request: PlayerReportRequest,
        console: Console,
    ) -> PlayerImpactReport:
        self.calls.append(("player-report", request))
        console.print("golf player report")
        return PlayerImpactReport(
            sport="golf",
            position=request.position,
            team=request.team,
            rows=(),
        )

    def render_predictions(
        self,
        console: Console,
        predictions: Sequence[Any],
        *,
        verbose: bool,
        show_warnings: bool,
        show_table: bool = True,
    ) -> None:
        self.calls.append(("render", len(predictions)))

    def score(
        self,
        settings: Settings,
        console: Console,
        *,
        team: str | None = None,
        last_games: int | None = None,
    ) -> None:
        self.calls.append(("score", None))

    def check_sources(
        self, settings: Settings, *, league: str, team: str
    ) -> Sequence[DataSourceHealthResult]:
        self.calls.append(("check", (league, team)))
        return [
            DataSourceHealthResult(
                source="golf-feed",
                endpoint="https://example.test",
                healthy=self.healthy,
                latency_ms=12.0,
                details="ok",
            )
        ]


@pytest.fixture
def golf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[FakePlugin]:
    monkeypatch.setenv("SPORTS_ML_ROOT_DIR", str(tmp_path))
    plugin = FakePlugin(tmp_path)
    register_plugin(plugin)
    try:
        yield plugin
    finally:
        unregister_plugin("golf")


def test_registered_plugin_is_discoverable(golf: FakePlugin) -> None:
    assert available_sports()[-1] == "golf"
    assert {"hockey", "soccer", "baseball", "football"} <= set(available_sports())


def test_every_command_dispatches_to_the_fake_plugin(golf: FakePlugin) -> None:
    invocations = [
        ["ingest", "--sport", "golf", "--from-year", "2023", "--offline"],
        ["features", "build", "--sport", "golf", "--league", "PGA"],
        ["backtest", "--sport", "golf", "--stage", "ALL", "--splits", "4"],
        ["train", "--sport", "golf", "--include-stage2", "--version", "v9"],
        ["predict", "--sport", "golf", "--team", "TW", "--games", "2", "--date", "2025-04-10"],
        ["player-report", "--sport", "golf", "--position", "C", "--team", "TW"],
        ["score-predictions", "--sport", "golf"],
        ["check-sources", "--sport", "golf", "--team", "XYZ"],
    ]
    for args in invocations:
        result = runner.invoke(app, args)
        assert result.exit_code == 0, (args, result.output)

    by_name = {name: payload for name, payload in golf.calls}
    assert by_name["ingest"].from_year == 2023 and by_name["ingest"].offline is True
    assert by_name["features"] == "pga"
    assert by_name["backtest"] == ("all", "all", 4)
    assert by_name["train"] == ("v9", True, False, True)
    request = by_name["predict"]
    assert (request.team, request.n_games, str(request.game_date)) == ("TW", 2, "2025-04-10")
    report_request = by_name["player-report"]
    assert (report_request.position, report_request.team) == ("C", "TW")
    assert by_name["check"] == ("all", "XYZ")
    assert [name for name, _ in golf.calls] == [
        "ingest",
        "features",
        "backtest",
        "train",
        "predict",
        "player-report",
        "score",
        "check",
    ]


def test_train_prints_summary_and_maps_insufficient_data_to_usage_error(
    golf: FakePlugin,
) -> None:
    assert "golf trained" in runner.invoke(app, ["train", "--sport", "golf"]).output

    golf.train_error = InsufficientTrainingDataError("not enough rounds")
    result = runner.invoke(app, ["train", "--sport", "golf"])
    assert result.exit_code == 2
    assert "not enough rounds" in result.output


def test_unknown_sport_and_unsupported_league_are_usage_errors(golf: FakePlugin) -> None:
    for args in (
        ["ingest", "--sport", "cricket"],
        ["predict", "--sport", "cricket"],
        ["features", "build", "--sport", "golf", "--league", "lpga"],
    ):
        result = runner.invoke(app, args)
        assert result.exit_code == 2, (args, result.output)
    assert (
        "Unsupported sport 'cricket'"
        in runner.invoke(app, ["score-predictions", "--sport", "cricket"]).output
    )
    assert golf.calls == []


def test_predict_option_conflicts_are_usage_errors(golf: FakePlugin) -> None:
    for args in (
        ["predict", "--sport", "golf", "--team", "A", "--matchup", "A@B"],
        ["predict", "--sport", "golf", "--games", "2"],
        ["predict", "--sport", "golf", "--date", "not-a-date"],
        ["predict", "--today"],
    ):
        assert runner.invoke(app, args).exit_code == 2, args
    assert golf.calls == []


def test_check_sources_exits_nonzero_when_a_source_is_unhealthy(golf: FakePlugin) -> None:
    golf.healthy = False
    result = runner.invoke(app, ["check-sources", "--sport", "golf"])
    assert result.exit_code == 1
    assert "FAIL" in result.output


def test_refresh_runs_the_fake_plugin_only_when_selected(golf: FakePlugin) -> None:
    result = runner.invoke(
        app, ["refresh", "--sport", "golf", "--league", "pga", "--version", "v2"]
    )
    assert result.exit_code == 0, result.output
    assert golf.calls == [("refresh_ingest", "pga"), ("train", ("v2", True, True, False))]
    assert "golf caught up" in result.output
    assert "Refresh complete" in result.output


def test_refresh_league_applies_only_to_plugins_that_offer_it(
    golf: FakePlugin, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sports_ml.cli.commands.refresh import resolve_refresh_targets

    targets = resolve_refresh_targets(None, "pga")
    assert targets["golf"] == "pga"
    assert targets["hockey"] == "all" and targets["football"] == "all"
    with pytest.raises(UserInputError):
        resolve_refresh_targets(None, "kbo")


def test_watched_teams_work_for_a_fake_plugin_without_cli_edits(
    golf: FakePlugin, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sports_ml.core.watchlist import watchlist as core_watchlist

    monkeypatch.setattr(core_watchlist, "_RESOLVERS", dict(core_watchlist._RESOLVERS))
    monkeypatch.setenv("SPORTS_ML_WATCHLIST_FILE", str(tmp_path / "watchlist.toml"))

    added = runner.invoke(app, ["watchlist", "add", "--sport", "golf", "--team", "tw"])
    assert added.exit_code == 0, added.output
    assert "Tiger Woods" in added.output

    result = runner.invoke(app, ["predict", "--watchlist", "--offline"])
    assert result.exit_code == 0, result.output
    assert "golf" in result.output and "TW" in result.output
    assert ("render", 1) in golf.calls


def test_ingest_concurrency_is_opt_in_and_validated_before_any_work(golf: FakePlugin) -> None:
    assert runner.invoke(app, ["ingest", "--sport", "golf"]).exit_code == 0
    assert golf.calls[-1][1].concurrency.is_sequential

    assert (
        runner.invoke(
            app, ["ingest", "--sport", "golf", "--max-concurrent-requests", "3"]
        ).exit_code
        == 0
    )
    assert golf.calls[-1][1].concurrency.provider_requests == 3

    calls_before = len(golf.calls)
    for bad in ("0", "5", "-2"):
        result = runner.invoke(app, ["ingest", "--sport", "golf", "--max-concurrent-requests", bad])
        assert result.exit_code == 2, (bad, result.output)
        assert "provider_requests must be between 1 and 4" in result.output
    assert len(golf.calls) == calls_before  # the plugin was never reached


def test_predict_matchups_default_to_four_capped_by_cpus_and_can_be_forced_sequential(
    golf: FakePlugin, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sports_ml.core.data.concurrency.os.cpu_count", lambda: 16)
    assert runner.invoke(app, ["predict", "--sport", "golf"]).exit_code == 0
    assert golf.calls[-1][1].concurrency.matchup_workers == 4

    monkeypatch.setattr("sports_ml.core.data.concurrency.os.cpu_count", lambda: 2)
    assert runner.invoke(app, ["predict", "--sport", "golf"]).exit_code == 0
    assert golf.calls[-1][1].concurrency.matchup_workers == 2

    monkeypatch.setattr("sports_ml.core.data.concurrency.os.cpu_count", lambda: None)
    assert runner.invoke(app, ["predict", "--sport", "golf"]).exit_code == 0
    assert golf.calls[-1][1].concurrency.is_sequential

    assert (
        runner.invoke(
            app, ["predict", "--sport", "golf", "--max-concurrent-matchups", "1"]
        ).exit_code
        == 0
    )
    assert golf.calls[-1][1].concurrency.is_sequential
    assert (
        runner.invoke(
            app, ["predict", "--sport", "golf", "--max-concurrent-matchups", "3"]
        ).exit_code
        == 0
    )
    assert golf.calls[-1][1].concurrency.matchup_workers == 3


def test_invalid_matchup_concurrency_is_rejected_before_any_work(golf: FakePlugin) -> None:
    calls_before = len(golf.calls)
    for args in (
        ["predict", "--sport", "golf", "--max-concurrent-matchups", "0"],
        ["predict", "--sport", "golf", "--max-concurrent-matchups", "9"],
        ["predict", "--watchlist", "--max-concurrent-matchups", "5"],
    ):
        result = runner.invoke(app, args)
        assert result.exit_code == 2, (args, result.output)
        assert "matchup_workers must be between 1 and 4" in result.output
    assert len(golf.calls) == calls_before  # no sync, model load or prediction happened


def test_refresh_concurrency_defaults_and_is_validated_before_any_work(golf: FakePlugin) -> None:
    assert runner.invoke(app, ["refresh", "--sport", "golf"]).exit_code == 0
    default_budget = golf.refresh_budgets[-1]
    assert default_budget is not None
    assert default_budget.limits.sport_workers == default_sport_workers()
    assert default_budget.limits.provider_requests == 1

    assert (
        runner.invoke(app, ["refresh", "--sport", "golf", "--max-concurrent-sports", "1"]).exit_code
        == 0
    )
    assert golf.refresh_budgets[-1] is None  # forced sequential: no budget at all

    result = runner.invoke(
        app,
        [
            "refresh",
            "--sport",
            "golf",
            "--max-concurrent-sports",
            "2",
            "--max-concurrent-requests",
            "3",
        ],
    )
    assert result.exit_code == 0, result.output
    budget = golf.refresh_budgets[-1]
    assert budget is not None and budget.limits.sport_workers == 2
    assert budget.limits.provider_requests == 3

    calls_before = len(golf.calls)
    for args in (
        ["refresh", "--sport", "golf", "--max-concurrent-sports", "5"],
        ["refresh", "--sport", "golf", "--max-concurrent-sports", "0"],
        ["refresh", "--sport", "golf", "--max-concurrent-requests", "9"],
    ):
        failed = runner.invoke(app, args)
        assert failed.exit_code == 2, (args, failed.output)
        assert "must be between" in failed.output
    assert len(golf.calls) == calls_before  # nothing was ingested, trained or published


def _plain(output: str) -> str:
    """Strip ANSI colors and rich panel borders, then collapse wrapping (CI forces color)."""
    return re.sub(r"[│╭╮╰╯─\s]+", " ", re.sub(r"\x1b\[[0-9;]*m", "", output))


def test_concurrent_sports_only_apply_to_watched_predictions(golf: FakePlugin) -> None:
    result = runner.invoke(app, ["predict", "--sport", "golf", "--max-concurrent-sports", "2"])
    assert result.exit_code == 2
    assert "only applies to --watchlist" in _plain(result.output)

    bad = runner.invoke(app, ["predict", "--watchlist", "--max-concurrent-sports", "5"])
    assert bad.exit_code == 2
    assert "sport_workers must be between 1 and 4" in _plain(bad.output)
