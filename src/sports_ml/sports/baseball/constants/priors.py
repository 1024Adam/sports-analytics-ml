"""Sabermetric priors, shrinkage constants, slot weights, and Elo defaults."""

from __future__ import annotations

from typing import Final

from sports_ml.core.features.ratings import EloConfig
from sports_ml.sports.baseball.constants.metadata import LeagueSabermetricPriors

MLB_SABERMETRIC_PRIORS: Final[LeagueSabermetricPriors] = LeagueSabermetricPriors(
    league="MLB",
    w_ubb=0.690,
    w_hbp=0.722,
    w_1b=0.888,
    w_2b=1.271,
    w_3b=1.616,
    w_hr=2.101,
    fip_constant=3.15,
    lg_hr_per_fb=0.115,
    lg_woba=0.315,
    lg_iso=0.158,
    lg_batter_k_pct=0.226,
    lg_batter_bb_pct=0.084,
    lg_sp_fip=4.15,
    lg_sp_xfip=4.15,
    lg_sp_k_pct=0.224,
    lg_sp_bb_pct=0.078,
    lg_sp_gb_pct=0.430,
    lg_bp_xfip=4.05,
    lg_runs_per_team_game=4.45,
)

NPB_SABERMETRIC_PRIORS: Final[LeagueSabermetricPriors] = LeagueSabermetricPriors(
    league="NPB",
    w_ubb=0.692,
    w_hbp=0.724,
    w_1b=0.892,
    w_2b=1.285,
    w_3b=1.635,
    w_hr=2.125,
    fip_constant=3.05,
    lg_hr_per_fb=0.075,
    lg_woba=0.298,
    lg_iso=0.118,
    lg_batter_k_pct=0.188,
    lg_batter_bb_pct=0.079,
    lg_sp_fip=3.35,
    lg_sp_xfip=3.35,
    lg_sp_k_pct=0.195,
    lg_sp_bb_pct=0.072,
    lg_sp_gb_pct=0.455,
    lg_bp_xfip=3.25,
    lg_runs_per_team_game=3.55,
)

LEAGUE_SABERMETRIC_PRIORS: Final[dict[str, LeagueSabermetricPriors]] = {
    "MLB": MLB_SABERMETRIC_PRIORS,
    "NPB": NPB_SABERMETRIC_PRIORS,
}


def get_league_sabermetric_priors(league: str) -> LeagueSabermetricPriors:
    """Return `LeagueSabermetricPriors` for `'MLB'` or `'NPB'`."""
    key = league.strip().upper()
    if key not in LEAGUE_SABERMETRIC_PRIORS:
        raise ValueError(f"Unsupported baseball league '{league}'. Expected 'MLB' or 'NPB'.")
    return LEAGUE_SABERMETRIC_PRIORS[key]


# Bayesian Shrinkage Pseudo-Counts (k)
SHRINKAGE_K_TEAM_GAMES: Final[float] = 22.0
SHRINKAGE_K_SP_BF: Final[float] = 180.0
SHRINKAGE_K_BATTER_PA: Final[float] = 240.0
SHRINKAGE_K_PLATOON_LHB_PA: Final[float] = 1000.0
SHRINKAGE_K_PLATOON_RHB_PA: Final[float] = 2200.0

# Empirical opposite-hand wOBA platoon boost (+0.022 wOBA when batter faces opposite-hand SP)
DEFAULT_OPPOSITE_HAND_WOBA_BOOST: Final[float] = 0.014
DEFAULT_SAME_HAND_WOBA_PENALTY: Final[float] = -0.010

# Expected Plate Appearance weights across Batting Order Slots 1..9 (sums to 1.0)
BATTING_ORDER_SLOT_PA_WEIGHTS: Final[dict[int, float]] = {
    1: 0.1225,
    2: 0.1195,
    3: 0.1165,
    4: 0.1135,
    5: 0.1110,
    6: 0.1080,
    7: 0.1055,
    8: 0.1030,
    9: 0.1005,
}

# League-specific Elo configurations
MLB_ELO_CONFIG: Final[EloConfig] = EloConfig(
    base_rating=1500.0,
    home_field_advantage=24.0,
    k_factor=4.5,
    offseason_retention=0.70,
    use_mov_multiplier=True,
    draw_param=0.0,
)

NPB_ELO_CONFIG: Final[EloConfig] = EloConfig(
    base_rating=1500.0,
    home_field_advantage=26.0,
    k_factor=5.0,
    offseason_retention=0.72,
    use_mov_multiplier=True,
    draw_param=0.032,  # NPB 12-inning tie rate (~3.2%)
)
