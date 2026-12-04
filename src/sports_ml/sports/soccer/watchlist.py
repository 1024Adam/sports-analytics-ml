"""Watchlist support for EPL soccer: team resolver and predictor adapter."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime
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
from sports_ml.sports.soccer.constants import get_stadium_metadata, normalize_soccer_club


def _live_slate(settings: Settings) -> list[ScheduledEvent]:
    """The season's fixtures straight from the FPL feed (the same file a full sync refreshes)."""
    from sports_ml.sports.soccer.ingestion.fpl_api import (
        FPLAPIClient,
        derive_active_epl_season,
        parse_bootstrap_teams_map,
        parse_fixtures_payload,
    )

    client = FPLAPIClient(cache_dir=settings.paths.raw_dir / "fpl_api")
    teams_map = parse_bootstrap_teams_map(client.fetch_bootstrap_static())
    fixtures = client.fetch_fixtures(ttl_seconds=0.0)
    frame = parse_fixtures_payload(fixtures, teams_map, season=derive_active_epl_season())
    return events_from_frame(
        frame, sport="soccer", league="EPL", id_col="match_id", date_col="match_date"
    )


def build_watchlist_adapter(
    settings: Settings,
    *,
    include_players: bool,
    offline: bool,
    sync: Callable[[], None],
) -> WatchlistSportAdapter:
    """Adapter over `SoccerMatchupPredictor` (same entry points as `predict --sport soccer`)."""
    from sports_ml.sports.soccer.models.predictor import SoccerMatchupPredictor

    def predict(p: SoccerMatchupPredictor, e: WatchedTeam, n: int) -> list[Any]:
        return predict_next_games(p, e, n, include_players=include_players, offline=offline)

    def predict_event(p: SoccerMatchupPredictor, ev: ScheduledEvent) -> Any:
        return predict_matchup_event(p, ev, include_players=include_players, offline=offline)

    def discover(
        teams: Sequence[WatchedTeam], start: datetime, end: datetime
    ) -> Sequence[ScheduledEvent] | None:
        return _live_slate(settings)

    return build_silver_adapter(
        settings,
        sport="soccer",
        league="EPL",
        table="matches.parquet",
        id_col="match_id",
        date_col="match_date",
        ledger_spec=LedgerSpec(id_key="match_id", date_key="match_date"),
        sync=sync,
        load_predictor=lambda path: SoccerMatchupPredictor.from_artifacts(path, settings=settings),
        predict=predict,
        predict_event=predict_event,
        persist=lambda p, pred: p._append_to_prediction_ledger(pred),
        discover_slate=None if offline else discover,
    )


class SoccerTeamResolver:
    """Validate and normalize EPL soccer team codes/names."""

    sport = "soccer"

    def resolve(self, team: str, league: str | None) -> ResolvedTeam:
        if league not in (None, "epl"):
            raise WatchlistConfigError(f"Unsupported soccer league '{league}'. Only 'epl' exists.")
        code = normalize_soccer_club(team)
        meta = get_stadium_metadata(code)
        if meta is None:
            raise WatchlistConfigError(f"Unknown EPL club '{team}'.")
        return ResolvedTeam(sport=self.sport, league="epl", team=code, full_name=meta.team_name)
