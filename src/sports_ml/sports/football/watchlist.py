"""Watchlist support for NFL football: team resolver and predictor adapter."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from typing import Any

import polars as pl

from sports_ml.config import Settings
from sports_ml.core.watchlist.watchlist import (
    GameSlot,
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
    predict_next_games,
)
from sports_ml.sports.football.constants import get_football_team_metadata, normalize_football_team


def _live_slate(settings: Settings, start: datetime, end: datetime) -> list[ScheduledEvent]:
    """The nflverse schedule refetched now (the asset a full sync refreshes), windowed by day.

    A refresh that fell back to a stale cache is not a live read, so it raises.
    """
    from sports_ml.sports.football.ingestion.nflverse_client import NflverseClient
    from sports_ml.sports.football.ingestion.reconciler import build_games_frame

    client = NflverseClient(settings.paths.raw_dir / "football" / "nflverse")
    schedule = client.fetch_schedule(ttl_seconds=0.0)
    if client.stale_assets:
        raise RuntimeError("the nflverse schedule could not be refreshed (stale cache)")
    gameday = pl.col("gameday").cast(pl.Utf8).str.slice(0, 10)
    schedule = schedule.filter(
        (gameday >= (start - timedelta(days=2)).date().isoformat())
        & (gameday <= (end + timedelta(days=1)).date().isoformat())
    )
    return events_from_frame(
        build_games_frame(schedule),
        sport="football",
        league="NFL",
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
    """Adapter over `FootballMatchupPredictor` (same entry points as `predict --sport football`).

    Football predictions are keyed by nflverse game ID and need no `offline` flag (its live sync is
    the only network step).
    """
    from sports_ml.sports.football.models.predictor import (
        PLAYER_LEDGER_NAME,
        FootballMatchupPredictor,
    )

    def predict(p: FootballMatchupPredictor, e: WatchedTeam, n: int) -> list[Any]:
        return predict_next_games(p, e, n, include_players=include_players)

    def predict_event(p: FootballMatchupPredictor, ev: ScheduledEvent) -> Any:
        if ev.event_id is None:
            raise ValueError("football event has no game ID")
        found = p.predict_games(
            [ev.event_id], include_players=include_players, persist_ledger=False
        )
        if not found:
            raise ValueError(f"No features available for football game {ev.event_id}.")
        return found[0]

    def locate(pred: Any) -> GameSlot:
        return GameSlot(pred.start_time_utc, str(pred.game_state).upper() == "FINAL")

    def saved_players(ev: ScheduledEvent, row: dict[str, Any]) -> pl.DataFrame | None:
        """Stored player rows written in the same ledger append as `row` (same timestamp)."""
        path = settings.paths.predictions_dir / PLAYER_LEDGER_NAME
        if not path.exists() or ev.event_id is None:
            return None
        df = pl.read_parquet(path)
        if "predicted_at_utc" not in df.columns:
            return None
        rows = df.filter(
            (pl.col("game_id") == ev.event_id)
            & (pl.col("predicted_at_utc") == row["predicted_at_utc"])
        )
        return rows if not rows.is_empty() else None

    def discover(
        teams: Sequence[WatchedTeam], start: datetime, end: datetime
    ) -> Sequence[ScheduledEvent] | None:
        return _live_slate(settings, start, end)

    return build_silver_adapter(
        settings,
        sport="football",
        league="NFL",
        table="games.parquet",
        id_col="game_id",
        date_col="game_date",
        ledger_spec=LedgerSpec(id_key="game_id", date_key="game_date"),
        sync=sync,
        load_predictor=lambda path: FootballMatchupPredictor.from_artifacts(
            path, settings=settings
        ),
        predict=predict,
        predict_event=predict_event,
        persist=lambda p, pred: p._append_to_prediction_ledger([pred]),
        locate=locate,
        saved_players=saved_players,
        # The football predictor lazily builds and mutates shared Silver/Gold/starter state and
        # its Stage 2 build is Python-bound, so concurrent calls are neither safe nor faster.
        parallel_safe=False,
        discover_slate=None if offline else discover,
    )


class FootballTeamResolver:
    """Validate and normalize NFL football team codes/names."""

    sport = "football"

    def resolve(self, team: str, league: str | None) -> ResolvedTeam:
        if league not in (None, "nfl"):
            raise WatchlistConfigError(
                f"Unsupported football league '{league}'. Only 'nfl' is implemented."
            )
        code = normalize_football_team(team)
        meta = get_football_team_metadata(code)
        if meta is None:
            raise WatchlistConfigError(f"Unknown NFL team '{team}'.")
        return ResolvedTeam(sport=self.sport, league="nfl", team=code, full_name=meta.team_name)
