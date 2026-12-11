"""Football (NFL) `SportPlugin`; every method delegates to `sports.football.service`."""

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
from sports_ml.sports.football import reporting, service, watchlist
from sports_ml.sports.plugin import IngestRequest, PlayerReportRequest, PredictRequest


class FootballPlugin:
    """NFL plugin: nflverse ingestion, Elo/market-aware Stage 1, QB-aware Stage 2."""

    slug = "football"
    leagues: tuple[str, ...] = ("nfl",)
    team_resolver = watchlist.FootballTeamResolver()
    player_positions: tuple[str, ...] = ("QB", "RB", "WR", "TE")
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
        return service.normalize_football_league(league)

    def ingest(self, settings: Settings, request: IngestRequest, console: Console) -> None:
        service.ingest_football(settings, request, console)

    def refresh_ingest(
        self,
        settings: Settings,
        *,
        league: str,
        report: IngestionReport,
        console: Console,
        budget: ExecutionBudget | None = None,
    ) -> None:
        service.run_football_ingestion(
            settings,
            from_year=None,
            current_season=True,
            start_date=None,
            end_date=None,
            refresh=report,
            console=console,
            budget=budget,
        )

    def sync_current_season(self, settings: Settings, console: Console, *, debug: bool) -> None:
        service.sync_football_current_season(settings, console, debug=debug)

    def build_features(self, settings: Settings, *, league: str, console: Console) -> None:
        service.build_football_features(settings, console)

    def backtest(
        self, settings: Settings, *, league: str, stage: str, n_splits: int, console: Console
    ) -> None:
        service.backtest_football(settings, stage=stage, n_splits=n_splits, console=console)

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
        return service.train_football(
            settings,
            version=version,
            include_stage2=include_stage2,
            console=console,
            require_stage2=require_stage2,
        )

    def predict(self, settings: Settings, request: PredictRequest, console: Console) -> None:
        service.predict_football(settings, request, console)

    def player_report(
        self,
        settings: Settings,
        request: PlayerReportRequest,
        console: Console,
    ) -> PlayerImpactReport:
        return run_saved_player_report(
            settings,
            console,
            sport="football",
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
        reporting.render_football_predictions(
            console,
            list(predictions),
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
        service.score_football(settings, console, team=team, last_games=last_games)

    def check_sources(
        self, settings: Settings, *, league: str, team: str
    ) -> Sequence[DataSourceHealthResult]:
        return service.check_football_sources(settings)


PLUGIN = FootballPlugin()
