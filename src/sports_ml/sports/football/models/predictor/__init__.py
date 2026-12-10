"""Football two-stage matchup predictor (`sports/football/models/predictor/`)."""

from __future__ import annotations

from sports_ml.sports.football.models.predictor.ledger import (
    PLAYER_LEDGER_NAME,
    TEAM_LEDGER_NAME,
    FootballLedgerScore,
    append_prediction_ledger,
    load_football_scored_games,
    score_football_prediction_ledger,
)
from sports_ml.sports.football.models.predictor.predictor import (
    FootballMatchupPredictor,
    parse_matchup,
)
from sports_ml.sports.football.models.predictor.qb import (
    CONFIRMED_SOURCES,
    PROBABLE_QB_MIN_P,
    qb_card,
    resolve_starters,
)
from sports_ml.sports.football.models.predictor.silver import SilverBundle, load_silver
from sports_ml.sports.football.models.predictor.stage2 import (
    EARLY_SEASON_GAMES,
    KEY_CARRY_SHARE,
    KEY_PASS_SHARE,
    KEY_TARGET_SHARE,
    OUT_P_ACTIVE,
    build_warnings,
    stage2_projection,
)
from sports_ml.sports.football.models.predictor.types import (
    FootballMatchupPrediction,
    FootballPlayerMatchupProjections,
    FootballQBCard,
)

__all__ = [
    "CONFIRMED_SOURCES",
    "EARLY_SEASON_GAMES",
    "KEY_CARRY_SHARE",
    "KEY_PASS_SHARE",
    "KEY_TARGET_SHARE",
    "OUT_P_ACTIVE",
    "PLAYER_LEDGER_NAME",
    "PROBABLE_QB_MIN_P",
    "TEAM_LEDGER_NAME",
    "FootballLedgerScore",
    "FootballMatchupPrediction",
    "FootballMatchupPredictor",
    "FootballPlayerMatchupProjections",
    "FootballQBCard",
    "SilverBundle",
    "append_prediction_ledger",
    "build_warnings",
    "load_silver",
    "load_football_scored_games",
    "parse_matchup",
    "qb_card",
    "resolve_starters",
    "score_football_prediction_ledger",
    "stage2_projection",
]
