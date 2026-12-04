"""Structured baseball prediction result models (`baseball/models/prediction_types.py`)."""

from __future__ import annotations

from datetime import date

import polars as pl
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from sports_ml.sports.baseball.constants import BaseballLeague


class BaseballPlayerMatchupProjections(BaseModel):
    """Container for Stage 2 Starting Pitcher (`SP`) and 1-9 Lineup Batter projections."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    home_batters: pl.DataFrame
    away_batters: pl.DataFrame
    starting_pitchers: pl.DataFrame


class BaseballMatchupPrediction(BaseModel):
    """Structured Stage 1 (`2-way MLB` / `3-way NPB`) and Stage 2 baseball prediction."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    game_id: int | None = None
    event_seq: int = 1
    league: BaseballLeague = "MLB"
    game_date: date
    start_time_utc: AwareDatetime | None = None
    home_team: str
    away_team: str
    home_win_prob: float
    draw_prob: float = 0.0
    away_win_prob: float
    home_dnb_prob: float
    away_dnb_prob: float
    expected_home_runs: float
    expected_away_runs: float
    home_sp_id: int | None = None
    away_sp_id: int | None = None
    home_sp_hand: str = "R"
    away_sp_hand: str = "R"
    home_starter_status: str = "ROTATION_PROJECTED_SP"
    away_starter_status: str = "ROTATION_PROJECTED_SP"
    home_lineup_status: str = "PLATOON_PROJECTED_LINEUP"
    away_lineup_status: str = "PLATOON_PROJECTED_LINEUP"
    latest_silver_game_date: str | None = None
    has_statcast_metrics: bool = True
    warnings: list[str] = Field(default_factory=list)
    player_projections: BaseballPlayerMatchupProjections | None = None
