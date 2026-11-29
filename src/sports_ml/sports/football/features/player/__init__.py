"""Football Stage 2 player features (`features/player/`)."""

from __future__ import annotations

from sports_ml.sports.football.features.player.columns import (
    POSITION_ALIASES,
    STAGE2_FEATURE_COLUMNS_CANDIDATE,
    STAGE2_IDENTIFIER_COLUMNS,
    STAGE2_PLAYER_FEATURE_COLUMNS,
    STAGE2_POSITIONS,
    STAGE2_TARGET_COLUMNS,
)
from sports_ml.sports.football.features.player.player import build_football_stage2_features

__all__ = [
    "POSITION_ALIASES",
    "STAGE2_FEATURE_COLUMNS_CANDIDATE",
    "STAGE2_IDENTIFIER_COLUMNS",
    "STAGE2_PLAYER_FEATURE_COLUMNS",
    "STAGE2_POSITIONS",
    "STAGE2_TARGET_COLUMNS",
    "build_football_stage2_features",
]
