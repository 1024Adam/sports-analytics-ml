"""NHL hockey `SportPlugin`: thin delegation to `hockey/service.py` and `hockey/reporting.py`."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from rich.console import Console

from sports_ml.config import Settings
from sports_ml.core.data.concurrency import ExecutionBudget
from sports_ml.core.data.health import DataSourceHealthResult
from sports_ml.core.modeling.player_report import PlayerImpactReport, run_saved_player_report
from sports_ml.core.watchlist.watchlist import WatchlistSportAdapter
from sports_ml.orchestration.refresh import IngestionReport, TrainingSummary
from sports_ml.sports.hockey import reporting, service, watchlist
from sports_ml.sports.plugin import IngestRequest, PlayerReportRequest, PredictRequest


class HockeyPlugin:
    """Hockey implementation of the `SportPlugin` protocol (NHL has no league concept)."""

    slug = "hockey"
    leagues: tuple[str, ...] = ()
    team_resolver = watchlist.HockeyTeamResolver()
    player_positions: tuple[str, ...] = ("F", "D", "G")
    supports_player_report = True

    def build_watchlist_adapter(
        self,
        settings: Settings,
        *,
        include_players: bool,
        offline: bool,
        sync: Callable[[], None],
    ) -> WatchlistSportAdapter:
        return watchlist.build_watchlist_adapter(
            settings, include_players=include_players, offline=offline, sync=sync
        )

    def normalize_league(self, league: str) -> str:
        return "all"

    def ingest(self, settings: Settings, request: IngestRequest, console: Console) -> None:
        service.ingest_hockey(settings, request, console)

    def refresh_ingest(
        self,
        settings: Settings,
        *,
        league: str,
        report: IngestionReport,
        console: Console,
        budget: ExecutionBudget | None = None,
    ) -> None:
        service.run_hockey_ingestion(settings, current_season=True, refresh=report, budget=budget)

    def sync_current_season(self, settings: Settings, console: Console, *, debug: bool) -> None:
        service.sync_hockey_current_season(settings, console, debug=debug)

    def build_features(self, settings: Settings, *, league: str, console: Console) -> None:
        service.build_hockey_features(settings, console)

    def backtest(
        self, settings: Settings, *, league: str, stage: str, n_splits: int, console: Console
    ) -> None:
        service.backtest_hockey(settings, stage=stage, n_splits=n_splits, console=console)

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
        return service.train_hockey(
            settings,
            version=version,
            include_stage2=include_stage2,
            console=console,
            require_stage2=require_stage2,
            auto_ingest=auto_ingest,
        )

    def predict(self, settings: Settings, request: PredictRequest, console: Console) -> None:
        service.predict_hockey(settings, request, console)

    def player_report(
        self,
        settings: Settings,
        request: PlayerReportRequest,
        console: Console,
    ) -> PlayerImpactReport:
        return run_saved_player_report(
            settings,
            console,
            sport="hockey",
            position=request.position,
            team=request.team,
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
        reporting.render_hockey_predictions(
            console,
            predictions,
            verbose=verbose,
            show_warnings=show_warnings,
            show_table=show_table,
        )

    def score(
        self,
        settings: Settings,
        console: Console,
        *,
        team: str | None = None,
        last_games: int | None = None,
    ) -> None:
        service.score_hockey(settings, console, team=team, last_games=last_games)

    def check_sources(
        self, settings: Settings, *, league: str, team: str
    ) -> Sequence[DataSourceHealthResult]:
        return service.check_hockey_sources(settings, team)


PLUGIN = HockeyPlugin()
