"""Starred-teams support for EPL soccer: team resolver and predictor adapter."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from sports_ml.config import Settings
from sports_ml.core.starred import (
    LedgerSpec,
    ResolvedTeam,
    ScheduledEvent,
    StarredConfigError,
    StarredSportAdapter,
    StarredTeam,
)
from sports_ml.core.starred_silver import (
    build_silver_adapter,
    predict_matchup_event,
    predict_next_games,
)
from sports_ml.sports.soccer.constants import get_stadium_metadata, normalize_soccer_club


def build_starred_adapter(
    settings: Settings,
    *,
    include_players: bool,
    offline: bool,
    sync: Callable[[], None],
) -> StarredSportAdapter:
    """Adapter over `SoccerMatchupPredictor` (same entry points as `predict --sport soccer`)."""
    from sports_ml.sports.soccer.models.predictor import SoccerMatchupPredictor

    def predict(p: SoccerMatchupPredictor, e: StarredTeam, n: int) -> list[Any]:
        return predict_next_games(p, e, n, include_players=include_players, offline=offline)

    def predict_event(p: SoccerMatchupPredictor, ev: ScheduledEvent) -> Any:
        return predict_matchup_event(p, ev, include_players=include_players, offline=offline)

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
    )


class SoccerTeamResolver:
    """Validate and normalize EPL soccer team codes/names."""

    sport = "soccer"

    def resolve(self, team: str, league: str | None) -> ResolvedTeam:
        if league not in (None, "epl"):
            raise StarredConfigError(f"Unsupported soccer league '{league}'. Only 'epl' exists.")
        code = normalize_soccer_club(team)
        meta = get_stadium_metadata(code)
        if meta is None:
            raise StarredConfigError(f"Unknown EPL club '{team}'.")
        return ResolvedTeam(sport=self.sport, league="epl", team=code, full_name=meta.team_name)
