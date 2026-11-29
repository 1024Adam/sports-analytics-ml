"""Football Stage 1 game model and walk-forward backtest (`sports/football/models/stage1/`)."""

from __future__ import annotations

from sports_ml.sports.football.models.stage1.game import (
    BootstrapInterval,
    FootballStage1BacktestResult,
    ScoreMetrics,
    SliceReport,
    era_home_win_rates,
    run_football_stage1_walk_forward_backtest,
)
from sports_ml.sports.football.models.stage1.model import (
    ERAS,
    HOME_MONOTONE_CONSTRAINTS,
    LEVEL_MONOTONE_CONSTRAINTS,
    FitBoundaryAudit,
    Stage1FootballGameModel,
    swap_home_away_features,
)

__all__ = [
    "BootstrapInterval",
    "ERAS",
    "FitBoundaryAudit",
    "FootballStage1BacktestResult",
    "HOME_MONOTONE_CONSTRAINTS",
    "LEVEL_MONOTONE_CONSTRAINTS",
    "ScoreMetrics",
    "SliceReport",
    "Stage1FootballGameModel",
    "era_home_win_rates",
    "run_football_stage1_walk_forward_backtest",
    "swap_home_away_features",
]
