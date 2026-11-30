"""Watchlist support for NFL football: team resolver and predictor adapter."""

from __future__ import annotations

from collections.abc import Callable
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
from sports_ml.core.watchlist.watchlist_silver import build_silver_adapter, predict_next_games
from sports_ml.sports.football.constants import get_football_team_metadata, normalize_football_team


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
