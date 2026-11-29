"""Stage 2 EPL outfield & goalkeeper projection model tests (`test_stage2_player.py`)."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from sports_ml.config import RANDOM_SEED
from sports_ml.sports.soccer.models.stage2_player import (
    Stage2SoccerPlayerModel,
    reconcile_outfield_team_goals,
)
from tests.fixtures.soccer import synthetic_soccer_stage2_df


def test_stage2_soccer_bounds_and_stage_conditioning_monotonicity() -> None:
    """Verify non-negativity, minutes in [0, 90], probability bounds, and Stage 1 monotonicity."""
    outfield_df, gk_df = synthetic_soccer_stage2_df(n_matches=18)
    model = Stage2SoccerPlayerModel(reconciliation_gamma=0.50, random_seed=RANDOM_SEED)
    model.fit(outfield_df)

    test_match = outfield_df.filter(pl.col("match_id") == 2024018)
    preds_low = model.predict(
        test_match.with_columns(
            pl.lit(1.05, dtype=pl.Float64).alias("stage1_expected_team_goals"),
            pl.lit(0.35, dtype=pl.Float64).alias("opp_gk_gsaa_per_90_shrunk"),
        )
    )
    preds_high = model.predict(
        test_match.with_columns(
            pl.lit(2.40, dtype=pl.Float64).alias("stage1_expected_team_goals"),
            pl.lit(-0.35, dtype=pl.Float64).alias("opp_gk_gsaa_per_90_shrunk"),
        )
    )

    for df in (preds_low, preds_high):
        min_arr = df["proj_minutes"].to_numpy()
        assert np.all((min_arr >= 0.0) & (min_arr <= 90.0))
        assert np.all(df["proj_goals"].to_numpy() >= 0.0)
        assert np.all(df["proj_assists"].to_numpy() >= 0.0)
        assert np.all(df["proj_goal_involvements"].to_numpy() >= 0.0)
        assert np.all(df["proj_shots"].to_numpy() >= 0.0)
        assert np.all(df["proj_sot"].to_numpy() >= 0.0)
        for p_col in ("prob_1plus_goal", "prob_1plus_assist", "prob_1plus_gi"):
            arr = df[p_col].to_numpy()
            assert np.all((arr >= 0.0) & (arr <= 1.0))

    # Stage-conditioning monotonicity: higher Stage 1 team goals + weaker opp GK increases goals
    assert float(preds_high["proj_goals"].sum()) > float(preds_low["proj_goals"].sum())
    assert float(preds_high["proj_goal_involvements"].sum()) > float(
        preds_low["proj_goal_involvements"].sum()
    )

    # Goalkeeper clean-sheet monotonicity: higher opponent expected goals lowers P(Clean Sheet)
    test_gk = gk_df.filter(pl.col("match_id") == 2024018)
    s1_low_opp = pl.DataFrame(
        {
            "match_id": [2024018],
            "expected_home_goals": [0.85],
            "expected_away_goals": [0.85],
        }
    )
    s1_high_opp = pl.DataFrame(
        {
            "match_id": [2024018],
            "expected_home_goals": [2.45],
            "expected_away_goals": [2.45],
        }
    )
    gk_low_opp = model.predict_goalkeepers(
        test_gk, outfield_projections_df=preds_low, stage1_predictions_df=s1_low_opp
    )
    gk_high_opp = model.predict_goalkeepers(
        test_gk, outfield_projections_df=preds_high, stage1_predictions_df=s1_high_opp
    )

    for g_df in (gk_low_opp, gk_high_opp):
        assert np.all(g_df["proj_saves"].to_numpy() >= 0.0)
        assert np.all(g_df["proj_goals_against"].to_numpy() >= 0.0)
        sv_arr = g_df["proj_save_pct"].to_numpy()
        assert np.all((sv_arr >= 0.0) & (sv_arr <= 1.0))
        assert np.all(
            (g_df["prob_clean_sheet"].to_numpy() >= 0.0)
            & (g_df["prob_clean_sheet"].to_numpy() <= 1.0)
        )

    assert np.all(
        gk_low_opp["prob_clean_sheet"].to_numpy() > gk_high_opp["prob_clean_sheet"].to_numpy()
    )

    # Verify reconcile_outfield_team_goals gamma validation
    with pytest.raises(ValueError, match="gamma"):
        reconcile_outfield_team_goals(preds_low, gamma=1.5)
    _ = date(2024, 8, 17)
