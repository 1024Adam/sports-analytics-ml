"""Watchlist support for MLB / NPB baseball: team resolver and predictor adapter."""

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
from sports_ml.sports.baseball.constants import (
    get_baseball_club_metadata,
    normalize_baseball_team,
)


def _live_slate(
    settings: Settings, teams: Sequence[WatchedTeam], start: datetime, end: datetime
) -> list[ScheduledEvent] | None:
    """MLB days straight from StatsAPI; `None` when a watched club is outside MLB.

    NPB publishes only a scraped season calendar (no cheap per-day feed), so a watched NPB club
    always takes the full sync.
    """
    from sports_ml.sports.baseball.ingestion.mlb.api import MLBStatsAPIClient
    from sports_ml.sports.baseball.ingestion.mlb.schedule import parse_mlb_schedule_payload

    if any(t.league.lower() != "mlb" for t in teams):
        return None
    client = MLBStatsAPIClient(cache_dir=settings.paths.raw_dir / "baseball" / "mlb_api")
    payload = client.fetch_schedule_live((start - timedelta(days=1)).date(), end.date())
    return events_from_frame(
        parse_mlb_schedule_payload(payload),
        sport="baseball",
        league="MLB",
        id_col="game_id",
        date_col="game_date",
    )


def build_watchlist_adapter(
    settings: Settings,
    *,
    include_players: bool,
    offline: bool,
    sync: Callable[[], None],
) -> WatchlistSportAdapter:
    """Adapter over `BaseballMatchupPredictor` (same entry points as `predict --sport baseball`)."""
    from sports_ml.sports.baseball.models.predictor import BaseballMatchupPredictor

    def predict(p: BaseballMatchupPredictor, e: WatchedTeam, n: int) -> list[Any]:
        return predict_next_games(p, e, n, include_players=include_players, offline=offline)

    def predict_event(p: BaseballMatchupPredictor, ev: ScheduledEvent) -> Any:
        return predict_matchup_event(
            p,
            ev,
            include_players=include_players,
            offline=offline,
            league=ev.league,
            event_seq=ev.event_seq,
        )

    def discover(
        teams: Sequence[WatchedTeam], start: datetime, end: datetime
    ) -> Sequence[ScheduledEvent] | None:
        return _live_slate(settings, teams, start, end)

    return build_silver_adapter(
        settings,
        sport="baseball",
        league=None,
        table="games.parquet",
        id_col="game_id",
        date_col="game_date",
        ledger_spec=LedgerSpec(
            id_key="game_id", date_key="game_date", seq_key="event_seq", league_key="league"
        ),
        event_seq=True,
        fut_only=True,
        sort_cols=("game_date", "start_time_utc", "event_seq", "game_id"),
        sync=sync,
        load_predictor=lambda path: BaseballMatchupPredictor.from_artifacts(
            path, settings=settings
        ),
        predict=predict,
        predict_event=predict_event,
        persist=lambda p, pred: p._append_to_prediction_ledger(pred),
        discover_slate=None if offline else discover,
    )


class BaseballTeamResolver:
    """Validate and normalize MLB / NPB baseball team codes/names."""

    sport = "baseball"

    def resolve(self, team: str, league: str | None) -> ResolvedTeam:
        if league not in (None, "mlb", "npb"):
            raise WatchlistConfigError(
                f"Unsupported baseball league '{league}'. Use 'mlb' or 'npb' (or omit it)."
            )
        code = normalize_baseball_team(team)
        meta = get_baseball_club_metadata(code)
        if meta is None:
            raise WatchlistConfigError(f"Unknown MLB/NPB club '{team}'.")
        resolved = str(meta.league).lower()
        if league is not None and league != resolved:
            raise WatchlistConfigError(
                f"Club '{code}' plays in {resolved.upper()}, not {league.upper()}."
            )
        return ResolvedTeam(sport=self.sport, league=resolved, team=code, full_name=meta.team_name)
