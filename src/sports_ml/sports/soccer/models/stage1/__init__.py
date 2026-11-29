"""EPL Soccer Stage 1 `1X2` model package (`src/sports_ml/sports/soccer/models/stage1/`)."""

from sports_ml.sports.soccer.models.stage1.columns import SOCCER_STAGE1_CANDIDATE_FEATURE_COLS
from sports_ml.sports.soccer.models.stage1.match import (
    SoccerStage1BacktestResult,
    Stage1SoccerMatchModel,
    compute_dixon_coles_1x2_probabilities,
    run_soccer_stage1_walk_forward_backtest,
)

__all__ = [
    "SOCCER_STAGE1_CANDIDATE_FEATURE_COLS",
    "SoccerStage1BacktestResult",
    "Stage1SoccerMatchModel",
    "compute_dixon_coles_1x2_probabilities",
    "run_soccer_stage1_walk_forward_backtest",
]
