"""Causal league-average priors and defaults for NHL team rolling features."""

from __future__ import annotations

from typing import Final

TEAM_SHRINKAGE_K: Final[float] = 8.0
DEFAULT_TEAM_WINDOWS: Final[tuple[int, ...]] = (5, 10, 25)
DEFAULT_EWMA_ALPHA: Final[float] = 0.12

# Causal league-average priors for NHL team metrics
PRIOR_SHARE_50: Final[float] = 0.50
PRIOR_XGF_PER_60: Final[float] = 2.55
PRIOR_XGA_PER_60: Final[float] = 2.55
PRIOR_SA_PER_60: Final[float] = 29.5
PRIOR_PDO: Final[float] = 1.000
PRIOR_PP_XGF_PER_60: Final[float] = 7.50
PRIOR_PK_XGA_PER_60: Final[float] = 7.50
PRIOR_PP_PCT: Final[float] = 0.205
PRIOR_PK_PCT: Final[float] = 0.795
PRIOR_DRAW_RATE: Final[float] = 3.0
PRIOR_RUSH_REBOUND_XG_PER_60: Final[float] = 0.65
PRIOR_REBOUND_XGA_PER_60: Final[float] = 0.35
PRIOR_AVG_SHOT_DISTANCE: Final[float] = 34.0
PRIOR_INNER_SLOT_SHARE: Final[float] = 0.42
