"""Causal EPL priors, Elo config, and default windows for the team feature builders."""

from __future__ import annotations

from typing import Final

from sports_ml.core.features.ratings import EloConfig

SOCCER_TEAM_SHRINKAGE_K: Final[float] = 6.0
DEFAULT_SOCCER_TEAM_WINDOWS: Final[tuple[int, ...]] = (5, 10, 19)
DEFAULT_SOCCER_EWMA_ALPHA: Final[float] = 0.14

SOCCER_ELO_CONFIG: Final[EloConfig] = EloConfig(
    base_rating=1500.0,
    home_field_advantage=48.0,
    k_factor=18.0,
    offseason_retention=0.75,
    use_mov_multiplier=True,
    draw_param=0.26,
    promoted_team_rating=1390.0,
)

# Causal EPL priors (established top-flight vs. newly promoted Championship club priors)
PRIOR_NPXGF_PER_90: Final[float] = 1.35
PRIOR_NPXGA_PER_90: Final[float] = 1.35
PRIOR_PROMOTED_NPXGF_PER_90: Final[float] = 1.05
PRIOR_PROMOTED_NPXGA_PER_90: Final[float] = 1.68

PRIOR_XGF_PER_90: Final[float] = 1.45
PRIOR_XGA_PER_90: Final[float] = 1.45
PRIOR_PROMOTED_XGF_PER_90: Final[float] = 1.12
PRIOR_PROMOTED_XGA_PER_90: Final[float] = 1.78

PRIOR_SHARE_50: Final[float] = 0.50
PRIOR_PROMOTED_SHARE: Final[float] = 0.39
PRIOR_SHOTS_PER_90: Final[float] = 12.8
PRIOR_SOT_AGAINST_PER_90: Final[float] = 4.5
PRIOR_SOT_PCT: Final[float] = 0.34
PRIOR_PPDA: Final[float] = 11.5
PRIOR_DEEP_PER_90: Final[float] = 6.5
PRIOR_OPEN_PLAY_XGF_PER_90: Final[float] = 1.00
PRIOR_OPEN_PLAY_XGA_PER_90: Final[float] = 1.00
PRIOR_SET_PIECE_XGF_PER_90: Final[float] = 0.35
PRIOR_SET_PIECE_XGA_PER_90: Final[float] = 0.35
PRIOR_BOX_SHOT_SHARE: Final[float] = 0.62
PRIOR_THROUGHBALL_XGF_PER_90: Final[float] = 0.14
