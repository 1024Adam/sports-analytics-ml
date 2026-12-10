"""Baseball two-stage matchup predictor package (`baseball/models/predictor/`)."""

from __future__ import annotations

from sports_ml.sports.baseball.models.predictor.assembly import (
    assemble_prediction,
    prediction_warnings,
    resolve_pregame_lineups,
)
from sports_ml.sports.baseball.models.predictor.players import (
    build_player_projections,
    team_batter_preds,
)
from sports_ml.sports.baseball.models.predictor.predictor import (
    BaseballMatchupPrediction,
    BaseballMatchupPredictor,
    BaseballPlayerMatchupProjections,
    build_and_persist_baseball_gold_features,
    load_baseball_scored_games,
    score_baseball_prediction_ledger,
)

__all__ = [
    "BaseballMatchupPrediction",
    "BaseballMatchupPredictor",
    "BaseballPlayerMatchupProjections",
    "assemble_prediction",
    "build_and_persist_baseball_gold_features",
    "build_player_projections",
    "load_baseball_scored_games",
    "prediction_warnings",
    "resolve_pregame_lineups",
    "score_baseball_prediction_ledger",
    "team_batter_preds",
]
