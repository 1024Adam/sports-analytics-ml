"""EPL Soccer matchup predictor package (`src/sports_ml/sports/soccer/models/predictor/`)."""

from sports_ml.sports.soccer.models.predictor.inputs import (
    MarketOdds,
    collect_confidence_warnings,
    resolve_matchup_market_odds,
)
from sports_ml.sports.soccer.models.predictor.predictor import (
    SoccerMatchupPrediction,
    SoccerMatchupPredictor,
    SoccerPlayerMatchupProjections,
    build_and_persist_soccer_gold_features,
    load_soccer_scored_games,
    score_soccer_prediction_ledger,
)

__all__ = [
    "MarketOdds",
    "SoccerMatchupPrediction",
    "SoccerMatchupPredictor",
    "SoccerPlayerMatchupProjections",
    "build_and_persist_soccer_gold_features",
    "collect_confidence_warnings",
    "load_soccer_scored_games",
    "resolve_matchup_market_odds",
    "score_soccer_prediction_ledger",
]
