"""Elo parameters, venue/cadence edges, play-level filters, and league seed priors."""

from __future__ import annotations

from typing import Final

from sports_ml.core.features.ratings import EloConfig
from sports_ml.sports.football.constants.metadata import (
    IMPLEMENTED_FOOTBALL_LEAGUES,
    FootballLeaguePriors,
)

# ---------------------------------------------------------------------------
# Elo & Prior Parameters
# ---------------------------------------------------------------------------

FOOTBALL_ELO_CONFIG: Final[EloConfig] = EloConfig(
    base_rating=1500.0,
    home_field_advantage=48.0,
    k_factor=20.0,
    offseason_retention=2.0 / 3.0,  # regress ~1/3 of the way to the mean each offseason
    use_mov_multiplier=True,
    draw_param=0.0,  # ties are a 2-way 0.5 update, never a third class
    playoff_k_multiplier=1.2,
    mov_winner_perspective=True,
)

# Elo points per day of rest differential (capped) and venue-environment edges.
REST_ELO_PER_DAY: Final[float] = 3.0
MAX_REST_DIFF_DAYS: Final[float] = 7.0
ALTITUDE_THRESHOLD_M: Final[float] = 1000.0
ALTITUDE_ELO_PER_KM: Final[float] = 12.0
DOME_HOME_ELO_EDGE: Final[float] = 2.0

# Play-level filters for pre-game efficiency features (garbage-time WP band, early downs).
WP_BAND_MIN: Final[float] = 0.05
WP_BAND_MAX: Final[float] = 0.95
EARLY_DOWNS: Final[tuple[int, ...]] = (1, 2)
EXPLOSIVE_PASS_YARDS: Final[float] = 20.0
EXPLOSIVE_RUSH_YARDS: Final[float] = 10.0
RED_ZONE_YARDLINE_100: Final[float] = 20.0

# Cadence thresholds (days between kickoffs).
SHORT_WEEK_MAX_DAYS: Final[float] = 5.0
MINI_BYE_MIN_DAYS: Final[float] = 9.0
POST_BYE_MIN_DAYS: Final[float] = 13.0

# Approximate era seed priors (points per team-game); Milestone 24 replaces these with
# empirical prior-season league means once Silver data exists.
_LEAGUE_PRIOR_ERAS: Final[tuple[tuple[int, int, float], ...]] = (
    (1999, 2005, 21.4),
    (2006, 2010, 22.0),
    (2011, 2017, 22.6),
    (2018, 2021, 23.4),
    (2022, 9999, 22.0),
)


def get_league_priors(season: int, league: str = "NFL") -> FootballLeaguePriors:
    """Return seed league-average priors for `season` (passing-era drift by era table)."""
    if league.upper() not in IMPLEMENTED_FOOTBALL_LEAGUES:
        raise ValueError(f"Unsupported football league '{league}'.")
    for first, last, ppg in _LEAGUE_PRIOR_ERAS:
        if first <= season <= last:
            return FootballLeaguePriors(points_per_team_game=ppg)
    return FootballLeaguePriors(points_per_team_game=_LEAGUE_PRIOR_ERAS[0][2])
