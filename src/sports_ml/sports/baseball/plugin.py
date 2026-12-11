"""Baseball (MLB + NPB) `SportPlugin` (`sports/baseball/plugin.py`)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

from rich.console import Console

from sports_ml.config import Settings
from sports_ml.core.data.concurrency import ExecutionBudget
from sports_ml.core.data.health import DataSourceHealthResult
from sports_ml.core.modeling.player_report import PlayerImpactReport, run_saved_player_report
from sports_ml.core.watchlist.watchlist import WatchlistSportAdapter
from sports_ml.orchestration.refresh import IngestionReport, TrainingSummary
from sports_ml.sports.baseball import reporting, service, watchlist
from sports_ml.sports.baseball.models import BaseballMatchupPrediction
from sports_ml.sports.plugin import IngestRequest, PlayerReportRequest, PredictRequest


class BaseballPlugin:
    """MLB 2-way and NPB 3-way baseball behind the sport-agnostic plugin contract."""

    slug = "baseball"
    leagues: tuple[str, ...] = ("mlb", "npb")
    team_resolver = watchlist.BaseballTeamResolver()
    player_positions: tuple[str, ...] = ("P", "C", "INF", "OF", "DH")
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
        return service.normalize_baseball_league(league)

    def ingest(self, settings: Settings, request: IngestRequest, console: Console) -> None:
        service.ingest_baseball(settings, request, console)

    def refresh_ingest(
        self,
        settings: Settings,
        *,
        league: str,
        report: IngestionReport,
        console: Console,
        budget: ExecutionBudget | None = None,
    ) -> None:
        service.run_baseball_ingestion(
            settings,
            league=league,
            current_season=True,
            refresh=report,
            console=console,
            budget=budget,
        )

    def sync_current_season(self, settings: Settings, console: Console, *, debug: bool) -> None:
        service.sync_baseball_current_season(settings, console, debug=debug)

    def build_features(self, settings: Settings, *, league: str, console: Console) -> None:
        service.build_baseball_features(settings, league=league, console=console)

    def backtest(
        self, settings: Settings, *, league: str, stage: str, n_splits: int, console: Console
    ) -> None:
        service.backtest_baseball(
            settings, league=league, stage=stage, n_splits=n_splits, console=console
        )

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
        return service.train_baseball(
            settings,
            version=version,
            include_stage2=include_stage2,
            league=league,
            console=console,
            require_stage2=require_stage2,
            auto_ingest=auto_ingest,
        )

    def predict(self, settings: Settings, request: PredictRequest, console: Console) -> None:
        service.predict_baseball(settings, request, console)

    def player_report(
        self,
        settings: Settings,
        request: PlayerReportRequest,
        console: Console,
    ) -> PlayerImpactReport:
        return run_saved_player_report(
            settings,
            console,
            sport="baseball",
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
        reporting.render_baseball_predictions(
            console,
            cast(list[BaseballMatchupPrediction], list(predictions)),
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
        service.score_baseball(settings, console, team=team, last_games=last_games)

    def check_sources(
        self, settings: Settings, *, league: str, team: str
    ) -> Sequence[DataSourceHealthResult]:
        return service.check_baseball_sources(settings, league=league)


PLUGIN = BaseballPlugin()
