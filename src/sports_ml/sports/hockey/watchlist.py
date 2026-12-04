"""Watchlist support for NHL hockey: team resolver and predictor adapter."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from typing import Any

from sports_ml.config import Settings
from sports_ml.core.watchlist.watchlist import (
    LedgerSpec,
    ResolvedTeam,
    ScheduledEvent,
    WatchedTeam,
    WatchlistConfigError,
    WatchlistSportAdapter,
)
from sports_ml.core.watchlist.watchlist_silver import (
    build_silver_adapter,
    events_from_frame,
    predict_matchup_event,
    predict_next_games,
)
from sports_ml.sports.hockey.constants import get_arena_metadata, normalize_tricode


def _live_slate(settings: Settings, start: datetime) -> list[ScheduledEvent]:
    """One uncached NHL schedule-week request; the week from the day before `start` spans the
    window (NHL dates trail UTC by up to a day)."""
    from sports_ml.sports.hockey.ingestion.nhl_api import NHLWebAPIClient, parse_schedule_payload

    client = NHLWebAPIClient(cache_dir=settings.paths.raw_dir / "nhl_api")
    first = (start - timedelta(days=1)).date().isoformat()
    frame = parse_schedule_payload(client.fetch_schedule_live(first))
    return events_from_frame(
        frame, sport="hockey", league="NHL", id_col="game_id", date_col="game_date"
    )


def build_watchlist_adapter(
    settings: Settings,
    *,
    include_players: bool,
    offline: bool,
    sync: Callable[[], None],
) -> WatchlistSportAdapter:
    """Adapter over `HockeyMatchupPredictor` (same entry points as `predict --sport hockey`)."""
    from sports_ml.sports.hockey.models.predictor import HockeyMatchupPredictor

    def predict(p: HockeyMatchupPredictor, e: WatchedTeam, n: int) -> list[Any]:
        return predict_next_games(p, e, n, include_players=include_players, offline=offline)

    def predict_event(p: HockeyMatchupPredictor, ev: ScheduledEvent) -> Any:
        return predict_matchup_event(p, ev, include_players=include_players, offline=offline)

    def discover(
        teams: Sequence[WatchedTeam], start: datetime, end: datetime
    ) -> Sequence[ScheduledEvent] | None:
        return _live_slate(settings, start)

    return build_silver_adapter(
        settings,
        sport="hockey",
        league="NHL",
        table="games.parquet",
        id_col="game_id",
        date_col="game_date",
        ledger_spec=LedgerSpec(id_key="game_id", date_key="game_date"),
        sync=sync,
        load_predictor=lambda path: HockeyMatchupPredictor.from_artifacts(path, settings=settings),
        predict=predict,
        predict_event=predict_event,
        persist=lambda p, pred: p._append_to_prediction_ledger(pred),
        discover_slate=None if offline else discover,
    )


class HockeyTeamResolver:
    """Validate and normalize NHL hockey team codes/names."""

    sport = "hockey"

    def resolve(self, team: str, league: str | None) -> ResolvedTeam:
        if league not in (None, "nhl"):
            raise WatchlistConfigError(f"Unsupported hockey league '{league}'. Only 'nhl' exists.")
        code = normalize_tricode(team)
        meta = get_arena_metadata(code)
        if meta is None:
            raise WatchlistConfigError(f"Unknown NHL team '{team}'.")
        return ResolvedTeam(sport=self.sport, league="nhl", team=code, full_name=meta.team_name)
