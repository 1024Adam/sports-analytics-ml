"""Watchlist support for NHL hockey: team resolver and predictor adapter."""

from __future__ import annotations

from collections.abc import Callable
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
    predict_matchup_event,
    predict_next_games,
)
from sports_ml.sports.hockey.constants import get_arena_metadata, normalize_tricode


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
