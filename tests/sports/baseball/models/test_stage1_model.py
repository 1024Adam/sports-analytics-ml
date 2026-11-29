"""Offline unit tests for Stage 1 MLB (2-Way) & NPB (3-Way 12-Inning) outcome models."""

from __future__ import annotations

import pytest

from sports_ml.sports.baseball.models import (
    Stage1BaseballGameModel,
    compute_negative_binomial_game_probabilities,
    run_baseball_stage1_walk_forward_backtest,
)
from tests.fixtures.baseball import generate_synthetic_directional_baseball_features


def test_negative_binomial_mlb_2way_and_npb_12_inning_tie_physics() -> None:
    """Verify MLB has draw_prob==0 and NPB draw_prob rises in low-run pitching duels."""
    # 1. MLB unlimited extra innings: draw_prob == 0.0, p_home + p_away == 1.0
    mlb_ph, mlb_pd, mlb_pa = compute_negative_binomial_game_probabilities(4.6, 4.2, league="MLB")
    assert mlb_pd == 0.0
    assert 0.0 < mlb_ph < 1.0
    assert 0.0 < mlb_pa < 1.0
    assert pytest.approx(mlb_ph + mlb_pa, abs=1e-9) == 1.0
    assert mlb_ph > 0.50

    # 2. NPB 12-inning cap: low-scoring pitcher's duel (2.8 vs 2.8) vs slugfest (5.5 vs 5.5)
    npb_low_ph, npb_low_pd, npb_low_pa = compute_negative_binomial_game_probabilities(
        2.8, 2.8, league="NPB"
    )
    npb_high_ph, npb_high_pd, npb_high_pa = compute_negative_binomial_game_probabilities(
        5.5, 5.5, league="NPB"
    )
    npb_mismatch_ph, npb_mismatch_pd, npb_mismatch_pa = (
        compute_negative_binomial_game_probabilities(5.8, 2.2, league="NPB")
    )

    assert pytest.approx(npb_low_ph + npb_low_pd + npb_low_pa, abs=1e-9) == 1.0
    assert pytest.approx(npb_high_ph + npb_high_pd + npb_high_pa, abs=1e-9) == 1.0
    assert pytest.approx(npb_mismatch_ph + npb_mismatch_pd + npb_mismatch_pa, abs=1e-9) == 1.0

    # Low-run pitching duel must have strictly higher 12-inning tie probability than slugfest
    assert npb_low_pd > npb_high_pd > npb_mismatch_pd > 0.0


def test_stage1_baseball_model_probability_invariants_and_leak_guard() -> None:
    """Verify MLB 2-way and NPB 3-way probability sum-to-one invariants and temporal guard."""
    df = generate_synthetic_directional_baseball_features(n_mlb=60, n_npb=50)
    model = Stage1BaseballGameModel()
    model.fit(df.head(85), df.slice(85, 25))

    preds = model.predict(df.tail(25))
    for r in preds.iter_rows(named=True):
        ph = float(r["home_win_prob"])
        pd = float(r["draw_prob"])
        pa = float(r["away_win_prob"])
        ph_dnb = float(r["home_dnb_prob"])
        pa_dnb = float(r["away_dnb_prob"])
        assert 0.0 < ph < 1.0
        assert 0.0 < pa < 1.0
        assert pytest.approx(ph_dnb + pa_dnb, abs=1e-9) == 1.0
        assert 1.0 <= float(r["expected_home_runs"]) <= 11.0
        assert 1.0 <= float(r["expected_away_runs"]) <= 11.0

        if r["league"] == "MLB":
            assert pd == 0.0
            assert pytest.approx(ph + pa, abs=1e-9) == 1.0
            assert pytest.approx(ph_dnb, abs=1e-9) == ph
        else:
            assert 0.0 < pd < 1.0
            assert pytest.approx(ph + pd + pa, abs=1e-9) == 1.0
            assert pytest.approx(ph_dnb, abs=1e-9) == ph / (ph + pa)

    # Verify explicit temporal overlap rejection between train_df and val_df
    with pytest.raises(ValueError, match="Temporal leakage detected"):
        Stage1BaseballGameModel().fit(df.tail(30), df.head(30))


def test_walk_forward_backtest_temporal_audit_and_directional_skill() -> None:
    """Verify walk-forward fold boundary audit and benchmark skill across MLB & NPB."""
    df = generate_synthetic_directional_baseball_features(n_mlb=80, n_npb=60)
    res = run_baseball_stage1_walk_forward_backtest(
        df,
        n_splits=3,
        min_train_groups=20,
    )

    assert len(res.fold_audits) >= 2
    for audit in res.fold_audits:
        assert audit.gbdt_train_max_time < audit.calibrator_min_time
        assert audit.calibrator_min_time <= audit.calibrator_max_time
        assert audit.calibrator_max_time < audit.val_min_time

    assert res.mlb_benchmark_report is not None
    assert res.npb_benchmark_report is not None
    assert res.npb_dnb_log_loss is not None

    # Calibrated MLB model beats constant home-win-rate baseline on Brier Score and Log Loss
    assert (
        res.mlb_benchmark_report.model.brier_score
        < res.mlb_benchmark_report.home_win_rate_baseline.brier_score
    )
    assert (
        res.mlb_benchmark_report.model.log_loss
        < res.mlb_benchmark_report.home_win_rate_baseline.log_loss
    )

    # Calibrated NPB 3-way model beats empirical 1X2 prior on RPS, Brier Score, and Log Loss
    assert (
        res.npb_benchmark_report.model.rps < res.npb_benchmark_report.empirical_prior_baseline.rps
    )
    assert (
        res.npb_benchmark_report.model.brier_score
        < res.npb_benchmark_report.empirical_prior_baseline.brier_score
    )
    assert (
        res.npb_benchmark_report.model.log_loss
        < res.npb_benchmark_report.empirical_prior_baseline.log_loss
    )
