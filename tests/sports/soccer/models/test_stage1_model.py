"""Stage 1 Mandatory Calibrated 3-Way (`1X2`) & Goals Environment model tests."""

from __future__ import annotations

import numpy as np
import pytest

from sports_ml.config import RANDOM_SEED
from sports_ml.sports.soccer.models.stage1 import (
    Stage1SoccerMatchModel,
    compute_dixon_coles_1x2_probabilities,
    run_soccer_stage1_walk_forward_backtest,
)
from tests.fixtures.soccer import synthetic_directional_soccer_stage1_df


def test_dixon_coles_and_stage1_probability_bounds_and_sum_to_one() -> None:
    """Verify Dixon-Coles low-score draw adjustment and Stage 1 P_H + P_D + P_A == 1.0."""
    # Negative rho increases draw probability relative to independent Poisson (rho == 0)
    ph_ind, pd_ind, pa_ind = compute_dixon_coles_1x2_probabilities(1.35, 1.35, rho=0.0)
    ph_dc, pd_dc, pa_dc = compute_dixon_coles_1x2_probabilities(1.35, 1.35, rho=-0.12)
    assert ph_ind + pd_ind + pa_ind == pytest.approx(1.0)
    assert ph_dc + pd_dc + pa_dc == pytest.approx(1.0)
    assert pd_dc > pd_ind

    df = synthetic_directional_soccer_stage1_df(n_matches=120)
    train_df = df.slice(0, 80)
    val_df = df.slice(80, 20)
    test_df = df.slice(100, 20)

    for method in ("sigmoid", "isotonic"):
        model = Stage1SoccerMatchModel(calibration_method=method, random_seed=RANDOM_SEED)
        model.fit(train_df, val_df)
        preds = model.predict(test_df)

        p_h = preds["home_win_prob"].to_numpy()
        p_d = preds["draw_prob"].to_numpy()
        p_a = preds["away_win_prob"].to_numpy()
        exp_h = preds["expected_home_goals"].to_numpy()
        exp_a = preds["expected_away_goals"].to_numpy()

        assert np.all((p_h > 0.0) & (p_h < 1.0))
        assert np.all((p_d > 0.0) & (p_d < 1.0))
        assert np.all((p_a > 0.0) & (p_a < 1.0))
        np.testing.assert_allclose(p_h + p_d + p_a, 1.0, rtol=0.0, atol=1e-9)
        assert np.all(exp_h > 0.0)
        assert np.all(exp_a > 0.0)


def test_soccer_walk_forward_never_fits_on_validation_dates() -> None:
    """Verify walk-forward training strictly isolates GBDT train, calibrator val, and test folds."""
    df = synthetic_directional_soccer_stage1_df(n_matches=140)

    overlapping_train = df.slice(0, 90)
    overlapping_val = df.slice(70, 40)
    model = Stage1SoccerMatchModel()
    with pytest.raises(ValueError, match="Temporal leakage detected"):
        model.fit(overlapping_train, overlapping_val)

    bt_result = run_soccer_stage1_walk_forward_backtest(
        df,
        n_splits=3,
        min_train_groups=15,
        calibration_method="sigmoid",
    )
    assert len(bt_result.fold_audits) == 3

    for audit in bt_result.fold_audits:
        assert audit.gbdt_train_max_time < audit.calibrator_min_time
        assert audit.calibrator_min_time <= audit.calibrator_max_time
        assert audit.calibrator_max_time < audit.val_min_time
        assert audit.val_min_time <= audit.val_max_time


def test_calibrated_soccer_stage1_beats_epl_baselines() -> None:
    """Verify calibrated 1X2 model achieves lower RPS, Brier Score, and Log Loss than baselines."""
    df = synthetic_directional_soccer_stage1_df(n_matches=160)
    bt_result = run_soccer_stage1_walk_forward_backtest(
        df,
        n_splits=3,
        min_train_groups=20,
        calibration_method="sigmoid",
    )

    report = bt_result.benchmark_report
    assert report.model.rps < report.empirical_prior_baseline.rps
    assert report.model.brier_score < report.empirical_prior_baseline.brier_score
    assert report.model.log_loss < report.empirical_prior_baseline.log_loss
    assert report.model.rps < report.uniform_baseline.rps
    assert report.model.brier_score < report.uniform_baseline.brier_score
    assert report.model.log_loss < report.uniform_baseline.log_loss
    assert 0.0 <= report.model.ece < 0.25
