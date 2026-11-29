"""Baseball Stage 1 game-outcome model package (`baseball/models/stage1/`)."""

from __future__ import annotations

from sports_ml.sports.baseball.models.stage1.backtest import (
    BaseballStage1BacktestResult,
    evaluate_mlb_oof,
    evaluate_npb_oof,
)
from sports_ml.sports.baseball.models.stage1.fit import (
    fit_binary_mlb_classifier,
    fit_multiclass_npb_classifier,
    fit_team_run_regressors,
    split_gbdt_and_calibration,
)
from sports_ml.sports.baseball.models.stage1.game import (
    Stage1BaseballGameModel,
    compute_negative_binomial_game_probabilities,
    run_baseball_stage1_walk_forward_backtest,
)
from sports_ml.sports.baseball.models.stage1.targets import (
    extract_target_1x2,
    extract_target_binary,
)

__all__ = [
    "BaseballStage1BacktestResult",
    "Stage1BaseballGameModel",
    "compute_negative_binomial_game_probabilities",
    "evaluate_mlb_oof",
    "evaluate_npb_oof",
    "extract_target_1x2",
    "extract_target_binary",
    "fit_binary_mlb_classifier",
    "fit_multiclass_npb_classifier",
    "fit_team_run_regressors",
    "run_baseball_stage1_walk_forward_backtest",
    "split_gbdt_and_calibration",
]
