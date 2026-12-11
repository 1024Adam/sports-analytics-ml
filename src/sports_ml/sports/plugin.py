"""Sport plugin contract (`sports/plugin.py`).

Each sport exposes one `SportPlugin` (see `sports/registry.py`). The CLI parses options into the
request dataclasses below and dispatches through the plugin, so adding a sport never edits the CLI.
Plugins render with the injected Rich `Console`, never import `sports_ml.cli`, and raise
`sports_ml.core.errors.UserInputError` for invalid user input.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Protocol, runtime_checkable

from rich.console import Console

from sports_ml.config import Settings
from sports_ml.core.data.concurrency import ConcurrencyLimits, ExecutionBudget
from sports_ml.core.data.health import DataSourceHealthResult
from sports_ml.core.modeling.player_report import PlayerImpactReport
from sports_ml.core.watchlist.watchlist import TeamResolver, WatchlistSportAdapter
from sports_ml.orchestration.refresh import IngestionReport, TrainingSummary


@dataclass(frozen=True)
class IngestRequest:
    """Parsed `sports-ml ingest` options."""

    league: str = "all"
    seasons: str | None = None
    from_year: int | None = None
    current_season: bool = False
    start_date: str | None = None
    end_date: str | None = None
    offline: bool = False
    # Opt-in bounded concurrency for provider requests; the default is the sequential path.
    concurrency: ConcurrencyLimits = ConcurrencyLimits()


@dataclass(frozen=True)
class PredictRequest:
    """Parsed `sports-ml predict` options for a single sport."""

    league: str = "all"
    game_date: date | None = None
    matchup: str | None = None
    game_seq: int | None = None
    team: str | None = None
    n_games: int | None = None
    include_players: bool = False
    verbose: bool = False
    show_warnings: bool = False
    offline: bool = False
    season: int | None = None
    week: int | None = None
    debug: bool = False
    # Opt-in bounded concurrency for matchups; the default is the sequential path.
    concurrency: ConcurrencyLimits = ConcurrencyLimits()


@dataclass(frozen=True)
class PlayerReportRequest:
    """Parsed `sports-ml player-report` options for one sport."""

    position: str
    team: str | None = None


@runtime_checkable
class SportPlugin(Protocol):
    """Everything the CLI needs from a sport; one implementation per `sports/<sport>/`."""

    slug: str
    # Concrete league filters besides "all" (empty when the sport has no league concept).
    leagues: tuple[str, ...]
    # Validates/normalizes this sport's watched teams (registered with `core.watchlist.watchlist`).
    team_resolver: TeamResolver
    player_positions: tuple[str, ...]
    supports_player_report: bool

    def build_watchlist_adapter(
        self,
        settings: Settings,
        *,
        include_players: bool,
        offline: bool,
        sync: Callable[[], None],
    ) -> WatchlistSportAdapter:
        """Watchlist hooks over this sport's predictor (`sync` is the live refresh)."""
        ...

    def normalize_league(self, league: str) -> str:
        """Validate/canonicalize `--league`; raise `UserInputError` when unsupported."""
        ...

    def ingest(self, settings: Settings, request: IngestRequest, console: Console) -> None:
        """Download/cache/reconcile feeds into Silver and print the completion line."""
        ...

    def refresh_ingest(
        self,
        settings: Settings,
        *,
        league: str,
        report: IngestionReport,
        console: Console,
        budget: ExecutionBudget | None = None,
    ) -> None:
        """Catch up the active season for `sports-ml refresh`, recording outcomes on `report`.

        `budget` is the run's opt-in shared concurrency budget (`None` means sequential).
        """
        ...

    def sync_current_season(self, settings: Settings, console: Console, *, debug: bool) -> None:
        """Best-effort live sync used before `predict --watched`."""
        ...

    def build_features(self, settings: Settings, *, league: str, console: Console) -> None:
        """Rebuild Gold feature tables and print the row-count line."""
        ...

    def backtest(
        self, settings: Settings, *, league: str, stage: str, n_splits: int, console: Console
    ) -> None:
        """Run the walk-forward backtest and render the report."""
        ...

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
        """Rebuild Gold features and publish a model bundle.

        Raises `InsufficientTrainingDataError` when history is too thin to train.
        """
        ...

    def predict(self, settings: Settings, request: PredictRequest, console: Console) -> None:
        """Sync (unless offline), predict, and render."""
        ...

    def player_report(
        self,
        settings: Settings,
        request: PlayerReportRequest,
        console: Console,
    ) -> PlayerImpactReport:
        """Build a ranked pregame player-impact report."""
        ...

    def render_predictions(
        self,
        console: Console,
        predictions: Sequence[Any],
        *,
        verbose: bool,
        show_warnings: bool,
        show_table: bool = True,
    ) -> None:
        """Render predictions already produced by this sport's predictor."""
        ...

    def score(
        self,
        settings: Settings,
        console: Console,
        *,
        team: str | None = None,
        last_games: int | None = None,
    ) -> None:
        """Score the live prediction ledger and render the report."""
        ...

    def check_sources(
        self, settings: Settings, *, league: str, team: str
    ) -> Sequence[DataSourceHealthResult]:
        """Probe upstream feed connectivity and schema contracts."""
        ...
