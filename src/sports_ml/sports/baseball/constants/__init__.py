"""MLB (30 clubs) & NPB (12 clubs) registries, ballpark factors, priors, and Silver schemas.

Data lives in sibling modules (`venues`, `teams`, `aliases`, `priors`, `schemas`, `lookup`,
`metadata`); every public name is re-exported here so imports from
`sports_ml.sports.baseball.constants` keep working.
"""

from __future__ import annotations

from sports_ml.sports.baseball.constants.aliases import BASEBALL_CLUB_ALIASES
from sports_ml.sports.baseball.constants.lookup import (
    get_ballpark_metadata,
    get_baseball_club_metadata,
    normalize_baseball_team,
    resolve_team_league,
)
from sports_ml.sports.baseball.constants.metadata import (
    BallparkMetadata,
    BaseballClubMetadata,
    BaseballLeague,
    BaseballSubLeague,
    LeagueSabermetricPriors,
    RoofType,
)
from sports_ml.sports.baseball.constants.priors import (
    BATTING_ORDER_SLOT_PA_WEIGHTS,
    DEFAULT_OPPOSITE_HAND_WOBA_BOOST,
    DEFAULT_SAME_HAND_WOBA_PENALTY,
    LEAGUE_SABERMETRIC_PRIORS,
    MLB_ELO_CONFIG,
    MLB_SABERMETRIC_PRIORS,
    NPB_ELO_CONFIG,
    NPB_SABERMETRIC_PRIORS,
    SHRINKAGE_K_BATTER_PA,
    SHRINKAGE_K_PLATOON_LHB_PA,
    SHRINKAGE_K_PLATOON_RHB_PA,
    SHRINKAGE_K_SP_BF,
    SHRINKAGE_K_TEAM_GAMES,
    get_league_sabermetric_priors,
)
from sports_ml.sports.baseball.constants.schemas import (
    SILVER_BASEBALL_BATTER_LOGS_SCHEMA,
    SILVER_BASEBALL_GAMES_SCHEMA,
    SILVER_BASEBALL_PITCHER_LOGS_SCHEMA,
    SILVER_BASEBALL_TEAM_LOGS_SCHEMA,
)
from sports_ml.sports.baseball.constants.teams import (
    ALL_BASEBALL_CLUBS,
    MLB_CLUBS_30,
    NPB_CLUBS_12,
)
from sports_ml.sports.baseball.constants.venues import BASEBALL_BALLPARKS

__all__ = [
    "ALL_BASEBALL_CLUBS",
    "BASEBALL_BALLPARKS",
    "BASEBALL_CLUB_ALIASES",
    "BATTING_ORDER_SLOT_PA_WEIGHTS",
    "DEFAULT_OPPOSITE_HAND_WOBA_BOOST",
    "DEFAULT_SAME_HAND_WOBA_PENALTY",
    "LEAGUE_SABERMETRIC_PRIORS",
    "MLB_CLUBS_30",
    "MLB_ELO_CONFIG",
    "MLB_SABERMETRIC_PRIORS",
    "NPB_CLUBS_12",
    "NPB_ELO_CONFIG",
    "NPB_SABERMETRIC_PRIORS",
    "SHRINKAGE_K_BATTER_PA",
    "SHRINKAGE_K_PLATOON_LHB_PA",
    "SHRINKAGE_K_PLATOON_RHB_PA",
    "SHRINKAGE_K_SP_BF",
    "SHRINKAGE_K_TEAM_GAMES",
    "SILVER_BASEBALL_BATTER_LOGS_SCHEMA",
    "SILVER_BASEBALL_GAMES_SCHEMA",
    "SILVER_BASEBALL_PITCHER_LOGS_SCHEMA",
    "SILVER_BASEBALL_TEAM_LOGS_SCHEMA",
    "BallparkMetadata",
    "BaseballClubMetadata",
    "BaseballLeague",
    "BaseballSubLeague",
    "LeagueSabermetricPriors",
    "RoofType",
    "get_ballpark_metadata",
    "get_baseball_club_metadata",
    "get_league_sabermetric_priors",
    "normalize_baseball_team",
    "resolve_team_league",
]
