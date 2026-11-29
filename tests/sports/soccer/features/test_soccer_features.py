"""Strict anti-leakage, cold-start/promoted-club, and lineup/injury tests for EPL features."""

from __future__ import annotations

from datetime import UTC, datetime

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from sports_ml.sports.soccer.features import (
    GoalkeeperStarterEloHook,
    build_goalkeeper_rolling_features,
    build_soccer_roster_strength_features,
    build_soccer_stage1_match_features,
    build_soccer_stage2_player_features,
    build_soccer_team_rolling_features,
)
from tests.fixtures.soccer import synthetic_epl_dataset


def test_soccer_features_future_mutation_invariance() -> None:
    """Mutating match goals, xG, cards, or player stats at >= t must not alter features at < t."""
    matches_df, team_logs_df, outfield_logs_df, gk_logs_df = synthetic_epl_dataset()

    base_team = build_soccer_team_rolling_features(team_logs_df)
    base_gk = build_goalkeeper_rolling_features(gk_logs_df)
    base_roster = build_soccer_roster_strength_features(outfield_logs_df)
    base_stage1 = build_soccer_stage1_match_features(
        matches_df, team_logs_df, outfield_logs_df, gk_logs_df
    )
    base_stage2 = build_soccer_stage2_player_features(outfield_logs_df, base_team, base_gk)

    # Corrupt all matches at or after double-gameweek event_seq == 2 on 2024-08-24 16:30 UTC
    cutoff_utc = datetime(2024, 8, 24, 16, 30, tzinfo=UTC)
    corrupted_matches = matches_df.with_columns(
        pl.when(pl.col("start_time_utc") >= cutoff_utc)
        .then(pl.lit(9, dtype=pl.Int16))
        .otherwise(pl.col("home_goals"))
        .alias("home_goals"),
        pl.when(pl.col("start_time_utc") >= cutoff_utc)
        .then(pl.lit(8, dtype=pl.Int16))
        .otherwise(pl.col("away_goals"))
        .alias("away_goals"),
    )
    corrupted_team_logs = team_logs_df.with_columns(
        pl.when(pl.col("start_time_utc") >= cutoff_utc)
        .then(pl.lit(9, dtype=pl.Int16))
        .otherwise(pl.col("goals_for"))
        .alias("goals_for"),
        pl.when(pl.col("start_time_utc") >= cutoff_utc)
        .then(pl.lit(7.5, dtype=pl.Float64))
        .otherwise(pl.col("npxgf"))
        .alias("npxgf"),
        pl.when(pl.col("start_time_utc") >= cutoff_utc)
        .then(pl.lit(3, dtype=pl.Int16))
        .otherwise(pl.col("red_cards"))
        .alias("red_cards"),
    )
    corrupted_outfield = outfield_logs_df.with_columns(
        pl.when(pl.col("start_time_utc") >= cutoff_utc)
        .then(pl.lit(5, dtype=pl.Int16))
        .otherwise(pl.col("goals"))
        .alias("goals"),
        pl.when(pl.col("start_time_utc") >= cutoff_utc)
        .then(pl.lit(4.2, dtype=pl.Float64))
        .otherwise(pl.col("npxg"))
        .alias("npxg"),
    )
    corrupted_gk = gk_logs_df.with_columns(
        pl.when(pl.col("start_time_utc") >= cutoff_utc)
        .then(pl.lit(8, dtype=pl.Int16))
        .otherwise(pl.col("goals_against"))
        .alias("goals_against"),
        pl.when(pl.col("start_time_utc") >= cutoff_utc)
        .then(pl.lit(-5.0, dtype=pl.Float64))
        .otherwise(pl.col("gsaa"))
        .alias("gsaa"),
    )

    mut_team = build_soccer_team_rolling_features(corrupted_team_logs)
    mut_gk = build_goalkeeper_rolling_features(corrupted_gk)
    mut_roster = build_soccer_roster_strength_features(corrupted_outfield)
    mut_stage1 = build_soccer_stage1_match_features(
        corrupted_matches, corrupted_team_logs, corrupted_outfield, corrupted_gk
    )
    mut_stage2 = build_soccer_stage2_player_features(corrupted_outfield, mut_team, mut_gk)

    # All pre-match features strictly before cutoff_utc (including double-GW match 1 at 11:30 UTC)
    # must be bit-for-bit identical!
    assert_frame_equal(
        base_team.filter(pl.col("start_time_utc") < cutoff_utc),
        mut_team.filter(pl.col("start_time_utc") < cutoff_utc),
    )
    assert_frame_equal(
        base_gk.filter(pl.col("start_time_utc") < cutoff_utc),
        mut_gk.filter(pl.col("start_time_utc") < cutoff_utc),
    )
    assert_frame_equal(
        base_roster.filter(pl.col("match_id") != 2024003),
        mut_roster.filter(pl.col("match_id") != 2024003),
    )
    pre_s1_cols = [
        c
        for c in base_stage1.columns
        if c not in {"home_goals", "away_goals", "elo_home_post", "elo_away_post"}
    ]
    assert_frame_equal(
        base_stage1.filter(pl.col("start_time_utc") <= cutoff_utc).select(pre_s1_cols),
        mut_stage1.filter(pl.col("start_time_utc") <= cutoff_utc).select(pre_s1_cols),
    )
    pre_s2_cols = [
        c for c in base_stage2.columns if c not in {"goals", "npxg", "assists", "shots", "sot"}
    ]
    assert_frame_equal(
        base_stage2.filter(pl.col("start_time_utc") <= cutoff_utc).select(pre_s2_cols),
        mut_stage2.filter(pl.col("start_time_utc") <= cutoff_utc).select(pre_s2_cols),
    )


def test_cold_start_and_promoted_club_priors() -> None:
    """Verify Matchweek 1, promoted clubs, and debuting players produce finite shrunk features."""
    matches_df, team_logs_df, outfield_logs_df, gk_logs_df = synthetic_epl_dataset()
    stage1_df = build_soccer_stage1_match_features(
        matches_df, team_logs_df, outfield_logs_df, gk_logs_df
    )
    team_feat = build_soccer_team_rolling_features(team_logs_df)
    gk_feat = build_goalkeeper_rolling_features(gk_logs_df)
    stage2_df = build_soccer_stage2_player_features(outfield_logs_df, team_feat, gk_feat)

    # Zero nulls across all numeric feature columns on Matchweek 1 and promoted-club debuts
    for col, dtype in stage1_df.schema.items():
        if dtype.is_numeric():
            assert stage1_df[col].null_count() == 0, f"Nulls found in Stage 1 column {col}"

    for col, dtype in stage2_df.schema.items():
        if dtype.is_numeric():
            assert stage2_df[col].null_count() == 0, f"Nulls found in Stage 2 column {col}"

    # Verify IPS is flagged as a promoted club in 20242025 (since it did not play in 20232024)
    m_2024001 = stage1_df.filter(pl.col("match_id") == 2024001).to_dicts()[0]
    assert m_2024001["is_promoted_team_home"] is False  # ARS
    assert m_2024001["is_promoted_team_away"] is True  # IPS
    assert m_2024001["elo_away_pre"] == pytest.approx(1390.0)
    assert m_2024001["npxgf_per_90_w10_away"] < m_2024001["npxgf_per_90_w10_home"]

    # Verify GoalkeeperStarterEloHook returns finite Elo adjustment
    hook = GoalkeeperStarterEloHook(gk_feat)
    assert isinstance(hook.get_starter_elo_delta(2024001, "ARS"), float)


def test_injury_and_suspension_redistribution_in_roster_and_stage2() -> None:
    """Verify marking a striker/penalty taker unavailable updates missing minutes & set pieces."""
    _, team_logs_df, outfield_logs_df, gk_logs_df = synthetic_epl_dataset()
    team_feat = build_soccer_team_rolling_features(team_logs_df)
    gk_feat = build_goalkeeper_rolling_features(gk_logs_df)

    squad_meta = pl.DataFrame(
        {
            "player_id": [1002, 1003, 1004],
            "team": ["ARS", "ARS", "ARS"],
            "chance_of_playing_next_round": [0, 100, 100],  # 1002 (ARS FWD, pen order 1) suspended
            "penalties_order": [1, 2, 99],
            "direct_freekicks_order": [2, 1, 99],
            "corners_order": [99, 1, 99],
        }
    )

    excluded_map = {(2024003, "ARS"): [1002]}
    roster_normal = build_soccer_roster_strength_features(outfield_logs_df)
    roster_missing = build_soccer_roster_strength_features(
        outfield_logs_df, excluded_ids_by_match_team=excluded_map
    )

    norm_row = roster_normal.filter(
        (pl.col("match_id") == 2024003) & (pl.col("team") == "ARS")
    ).to_dicts()[0]
    miss_row = roster_missing.filter(
        (pl.col("match_id") == 2024003) & (pl.col("team") == "ARS")
    ).to_dicts()[0]

    assert norm_row["missing_regular_minutes"] == pytest.approx(0.0)
    assert miss_row["missing_regular_minutes"] > 60.0
    assert miss_row["missing_regular_minutes_fwd"] > 60.0

    # Stage 2 set-piece redistribution: with player 1002 out, player 1003 becomes penalty taker
    s2_df = build_soccer_stage2_player_features(
        outfield_logs_df,
        team_feat,
        gk_feat,
        squad_metadata_df=squad_meta,
        excluded_ids_by_match_team=excluded_map,
    )
    m3_ars = s2_df.filter((pl.col("match_id") == 2024003) & (pl.col("team") == "ARS"))
    p1002 = m3_ars.filter(pl.col("player_id") == 1002).to_dicts()[0]
    p1003 = m3_ars.filter(pl.col("player_id") == 1003).to_dicts()[0]

    assert p1002["availability_weight"] == pytest.approx(0.0)
    assert p1002["is_penalty_taker"] is False
    assert p1002["team_injury_vacated_minutes_pos"] > 60.0
    assert p1003["is_penalty_taker"] is True
    assert p1003["is_set_piece_taker"] is True
