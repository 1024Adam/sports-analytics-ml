"""EPL Stage 1 pre-match team feature matrix (`team/team.py`).

Assembles leak-free pre-match rolling (5, 10, 19 matches) and EWMA (alpha=0.14) team features
(see `team/rolling.py`), cross-competition fatigue (see `team/fatigue.py`), goalkeeper and
roster strength joins, and the 3-way Elo base into the `Home` / `Away` / `Diff` matrix.
"""

from __future__ import annotations

import polars as pl

from sports_ml.core.features.ratings import PairwiseEloEngine
from sports_ml.core.features.temporal import sort_events_chronologically
from sports_ml.sports.soccer.constants import normalize_soccer_club
from sports_ml.sports.soccer.features.goalkeeper import (
    PRIOR_GK_CLEAN_SHEET_RATE,
    PRIOR_GK_GSAA_PER_90,
    PRIOR_GK_SAVE_PCT,
    GoalkeeperStarterEloHook,
    build_goalkeeper_rolling_features,
    resolve_team_starting_gk_features,
)
from sports_ml.sports.soccer.features.roster import (
    PRIOR_NPXG_PER_90_FWD,
    PRIOR_NPXG_PER_90_MID,
    PRIOR_XA_PER_90_FWD,
    PRIOR_XA_PER_90_MID,
    PRIOR_XGBUILDUP_PER_90_DEF,
    PRIOR_XGCHAIN_PER_90_MID,
    build_soccer_roster_strength_features,
)
from sports_ml.sports.soccer.features.team.fatigue import compute_cross_competition_fatigue_features
from sports_ml.sports.soccer.features.team.priors import (
    DEFAULT_SOCCER_EWMA_ALPHA,
    DEFAULT_SOCCER_TEAM_WINDOWS,
    PRIOR_BOX_SHOT_SHARE,
    PRIOR_DEEP_PER_90,
    PRIOR_NPXGA_PER_90,
    PRIOR_NPXGF_PER_90,
    PRIOR_OPEN_PLAY_XGA_PER_90,
    PRIOR_OPEN_PLAY_XGF_PER_90,
    PRIOR_PPDA,
    PRIOR_PROMOTED_NPXGA_PER_90,
    PRIOR_PROMOTED_NPXGF_PER_90,
    PRIOR_PROMOTED_SHARE,
    PRIOR_PROMOTED_XGA_PER_90,
    PRIOR_PROMOTED_XGF_PER_90,
    PRIOR_SET_PIECE_XGA_PER_90,
    PRIOR_SET_PIECE_XGF_PER_90,
    PRIOR_SHARE_50,
    PRIOR_SHOTS_PER_90,
    PRIOR_SOT_AGAINST_PER_90,
    PRIOR_SOT_PCT,
    PRIOR_THROUGHBALL_XGF_PER_90,
    PRIOR_XGA_PER_90,
    PRIOR_XGF_PER_90,
    SOCCER_ELO_CONFIG,
    SOCCER_TEAM_SHRINKAGE_K,
)
from sports_ml.sports.soccer.features.team.rolling import (
    _compute_postmatch_team_features,
    build_soccer_team_rolling_features,
)
from sports_ml.sports.soccer.ingestion.non_league_fixtures import normalize_competition_type

__all__ = [
    "DEFAULT_SOCCER_EWMA_ALPHA",
    "DEFAULT_SOCCER_TEAM_WINDOWS",
    "PRIOR_BOX_SHOT_SHARE",
    "PRIOR_DEEP_PER_90",
    "PRIOR_NPXGA_PER_90",
    "PRIOR_NPXGF_PER_90",
    "PRIOR_OPEN_PLAY_XGA_PER_90",
    "PRIOR_OPEN_PLAY_XGF_PER_90",
    "PRIOR_PPDA",
    "PRIOR_PROMOTED_NPXGA_PER_90",
    "PRIOR_PROMOTED_NPXGF_PER_90",
    "PRIOR_PROMOTED_SHARE",
    "PRIOR_PROMOTED_XGA_PER_90",
    "PRIOR_PROMOTED_XGF_PER_90",
    "PRIOR_SET_PIECE_XGA_PER_90",
    "PRIOR_SET_PIECE_XGF_PER_90",
    "PRIOR_SHARE_50",
    "PRIOR_SHOTS_PER_90",
    "PRIOR_SOT_AGAINST_PER_90",
    "PRIOR_SOT_PCT",
    "PRIOR_THROUGHBALL_XGF_PER_90",
    "PRIOR_XGA_PER_90",
    "PRIOR_XGF_PER_90",
    "SOCCER_ELO_CONFIG",
    "SOCCER_TEAM_SHRINKAGE_K",
    "build_soccer_stage1_match_features",
    "build_soccer_team_rolling_features",
    "compute_cross_competition_fatigue_features",
]

_CORE_TEAM_COLS = [
    "npxgf_per_90_w10",
    "npxga_per_90_w10",
    "npxgd_per_90_w10",
    "open_play_xgf_per_90_w10",
    "open_play_xga_per_90_w10",
    "open_play_npxgd_per_90_w10",
    "set_piece_xgf_per_90_w10",
    "set_piece_xga_per_90_w10",
    "tied_state_npxgd_per_90_w10",
    "box_shot_share_w10",
    "throughball_xgf_per_90_w10",
    "npxgf_pct_w10",
    "npxgf_pct_ewma",
    "npxgd_per_90_ewma",
    "xgf_per_90_w10",
    "xga_per_90_w10",
    "shots_per_90_w10",
    "sot_pct_w10",
    "ppda_w10",
    "opp_ppda_w10",
    "deep_completions_per_90_w10",
    "corner_share_w10",
    "finishing_above_xg_w10",
    "defensive_ga_above_xga_w10",
    "rest_days",
    "true_all_comp_rest_days",
    "is_midweek_turnaround",
    "had_midweek_european_match",
    "had_midweek_away_european_match",
    "european_travel_km_last_7d",
    "matches_last_14d",
    "all_comp_matches_last_14d",
    "all_comp_matches_last_28d",
    "cup_extra_time_last_7d",
    "travel_km_prev_game",
    "is_promoted_team",
]

# Cold-start defaults applied to both home and away team feature columns
_DEFAULT_TEAM_FILLS: list[tuple[str, float | int | bool]] = [
    ("npxgf_per_90_w10", PRIOR_NPXGF_PER_90),
    ("npxga_per_90_w10", PRIOR_NPXGA_PER_90),
    ("npxgd_per_90_w10", 0.0),
    ("open_play_xgf_per_90_w10", PRIOR_OPEN_PLAY_XGF_PER_90),
    ("open_play_xga_per_90_w10", PRIOR_OPEN_PLAY_XGA_PER_90),
    ("open_play_npxgd_per_90_w10", 0.0),
    ("set_piece_xgf_per_90_w10", PRIOR_SET_PIECE_XGF_PER_90),
    ("set_piece_xga_per_90_w10", PRIOR_SET_PIECE_XGA_PER_90),
    ("tied_state_npxgd_per_90_w10", 0.0),
    ("box_shot_share_w10", PRIOR_BOX_SHOT_SHARE),
    ("throughball_xgf_per_90_w10", PRIOR_THROUGHBALL_XGF_PER_90),
    ("npxgf_pct_w10", PRIOR_SHARE_50),
    ("npxgf_pct_ewma", PRIOR_SHARE_50),
    ("npxgd_per_90_ewma", 0.0),
    ("xgf_per_90_w10", PRIOR_XGF_PER_90),
    ("xga_per_90_w10", PRIOR_XGA_PER_90),
    ("shots_per_90_w10", PRIOR_SHOTS_PER_90),
    ("sot_pct_w10", PRIOR_SOT_PCT),
    ("ppda_w10", PRIOR_PPDA),
    ("opp_ppda_w10", PRIOR_PPDA),
    ("deep_completions_per_90_w10", PRIOR_DEEP_PER_90),
    ("corner_share_w10", PRIOR_SHARE_50),
    ("finishing_above_xg_w10", 0.0),
    ("defensive_ga_above_xga_w10", 0.0),
    ("rest_days", 6),
    ("true_all_comp_rest_days", 7.0),
    ("is_midweek_turnaround", False),
    ("had_midweek_european_match", 0),
    ("had_midweek_away_european_match", 0),
    ("european_travel_km_last_7d", 0.0),
    ("matches_last_14d", 2),
    ("all_comp_matches_last_14d", 2),
    ("all_comp_matches_last_28d", 3),
    ("cup_extra_time_last_7d", 0),
    ("travel_km_prev_game", 0.0),
    ("is_promoted_team", False),
]

_CROSS_COMP_COLS = [
    "true_all_comp_rest_days",
    "had_midweek_european_match",
    "had_midweek_away_european_match",
    "european_travel_km_last_7d",
    "all_comp_matches_last_14d",
    "all_comp_matches_last_28d",
    "cup_extra_time_last_7d",
]


def _prepare_epl_matches(matches_df: pl.DataFrame) -> tuple[pl.DataFrame, str]:
    """Keep EPL fixtures only, normalise club codes, and resolve the event-id column."""
    working_matches = matches_df
    if "competition_type" in working_matches.columns:
        working_matches = working_matches.filter(
            pl.col("competition_type").map_elements(
                normalize_competition_type, return_dtype=pl.Utf8
            )
            == "EPL"
        )
    working_matches = working_matches.with_columns(
        pl.col("home_team").map_elements(normalize_soccer_club, return_dtype=pl.Utf8),
        pl.col("away_team").map_elements(normalize_soccer_club, return_dtype=pl.Utf8),
    )
    if "match_id" in working_matches.columns and "event_id" not in working_matches.columns:
        working_matches = working_matches.with_columns(
            pl.col("match_id").cast(pl.Int64).alias("event_id")
        )
    event_col = "match_id" if "match_id" in working_matches.columns else "event_id"
    return working_matches, event_col


def _join_team_form(
    elo_df: pl.DataFrame, team_feat: pl.DataFrame, event_col: str, t_ev_col: str
) -> pl.DataFrame:
    """Join each side's pre-match team rolling features onto the Elo frame."""
    avail_cols = [c for c in _CORE_TEAM_COLS if c in team_feat.columns]

    home_lookup = team_feat.select(
        [
            pl.col(t_ev_col).alias(event_col),
            pl.col("team").alias("home_team"),
            *[pl.col(c).alias(f"{c}_home") for c in avail_cols],
        ]
    ).unique(subset=[event_col, "home_team"], keep="last")
    away_lookup = team_feat.select(
        [
            pl.col(t_ev_col).alias(event_col),
            pl.col("team").alias("away_team"),
            *[pl.col(c).alias(f"{c}_away") for c in avail_cols],
        ]
    ).unique(subset=[event_col, "away_team"], keep="last")

    return elo_df.join(home_lookup, on=[event_col, "home_team"], how="left").join(
        away_lookup, on=[event_col, "away_team"], how="left"
    )


def _fill_from_latest_team_state(matchup: pl.DataFrame, team_feat: pl.DataFrame) -> pl.DataFrame:
    """Causal backward join_asof for upcoming FUT fixtures not yet in team_match_logs."""
    asof_source = team_feat.sort("start_time_utc").select(
        [
            pl.col("start_time_utc"),
            pl.col("team"),
            pl.col("_post_npxgf_per_90_w10").alias("npxgf_per_90_w10"),
            pl.col("_post_npxga_per_90_w10").alias("npxga_per_90_w10"),
            pl.col("_post_npxgd_per_90_w10").alias("npxgd_per_90_w10"),
            pl.col("_post_npxgf_pct_w10").alias("npxgf_pct_w10"),
            pl.col("npxgf_pct_ewma"),
            pl.col("npxgd_per_90_ewma"),
            pl.col("_post_xgf_per_90_w10").alias("xgf_per_90_w10"),
            pl.col("_post_xga_per_90_w10").alias("xga_per_90_w10"),
            pl.col("shots_per_90_w10"),
            pl.col("sot_pct_w10"),
            pl.col("ppda_w10"),
            pl.col("opp_ppda_w10"),
            pl.col("deep_completions_per_90_w10"),
            pl.col("corner_share_w10"),
            pl.col("finishing_above_xg_w10"),
            pl.col("defensive_ga_above_xga_w10"),
            pl.col("is_promoted_team"),
        ]
    )
    asof_cols = [c for c in asof_source.columns if c not in {"start_time_utc", "team"}]
    matchup = (
        matchup.sort(["home_team", "start_time_utc"])
        .join_asof(
            asof_source.sort(["team", "start_time_utc"]).rename(
                {"team": "home_team", **{c: f"_asof_{c}_home" for c in asof_cols}}
            ),
            on="start_time_utc",
            by="home_team",
            strategy="backward",
            check_sortedness=False,
        )
        .sort(["away_team", "start_time_utc"])
        .join_asof(
            asof_source.sort(["team", "start_time_utc"]).rename(
                {"team": "away_team", **{c: f"_asof_{c}_away" for c in asof_cols}}
            ),
            on="start_time_utc",
            by="away_team",
            strategy="backward",
            check_sortedness=False,
        )
        .sort("start_time_utc")
    )
    fill_exprs: list[pl.Expr] = []
    for c in asof_cols:
        for side in ("home", "away"):
            col_s = f"{c}_{side}"
            asof_s = f"_asof_{c}_{side}"
            if col_s in matchup.columns and asof_s in matchup.columns:
                fill_exprs.append(pl.col(col_s).fill_null(pl.col(asof_s)).alias(col_s))
    return matchup.with_columns(fill_exprs).drop(
        [f"_asof_{c}_{side}" for c in asof_cols for side in ("home", "away")]
    )


def _fill_team_cold_start_defaults(matchup: pl.DataFrame) -> pl.DataFrame:
    """Ensure non-null defaults on cold start."""
    for base_c, default_v in _DEFAULT_TEAM_FILLS:
        for side in ("home", "away"):
            col_name = f"{base_c}_{side}"
            if col_name in matchup.columns:
                matchup = matchup.with_columns(pl.col(col_name).fill_null(default_v))
            else:
                matchup = matchup.with_columns(pl.lit(default_v).alias(col_name))
    return matchup


def _join_goalkeeper_features(
    matchup: pl.DataFrame, gk_feat: pl.DataFrame, event_col: str
) -> pl.DataFrame:
    """Join starting goalkeeper features (or priors when no GK logs exist)."""
    if not gk_feat.is_empty():
        starters = resolve_team_starting_gk_features(gk_feat)
        g_ev_col = "match_id" if "match_id" in starters.columns else "event_id"
        gk_cols = [
            "gsaa_per_90_shrunk",
            "save_pct_shrunk",
            "clean_sheet_rate_shrunk",
            "gk_days_rest",
        ]
        h_gk = starters.select(
            [
                pl.col(g_ev_col).alias(event_col),
                pl.col("team").alias("home_team"),
                *[pl.col(c).alias(f"{c}_home") for c in gk_cols],
            ]
        )
        a_gk = starters.select(
            [
                pl.col(g_ev_col).alias(event_col),
                pl.col("team").alias("away_team"),
                *[pl.col(c).alias(f"{c}_away") for c in gk_cols],
            ]
        )
        matchup = matchup.join(h_gk, on=[event_col, "home_team"], how="left").join(
            a_gk, on=[event_col, "away_team"], how="left"
        )
    else:
        for side in ("home", "away"):
            matchup = matchup.with_columns(
                pl.lit(PRIOR_GK_GSAA_PER_90).alias(f"gsaa_per_90_shrunk_{side}"),
                pl.lit(PRIOR_GK_SAVE_PCT).alias(f"save_pct_shrunk_{side}"),
                pl.lit(PRIOR_GK_CLEAN_SHEET_RATE).alias(f"clean_sheet_rate_shrunk_{side}"),
                pl.lit(7, dtype=pl.Int32).alias(f"gk_days_rest_{side}"),
            )

    return matchup.with_columns(
        pl.col("gsaa_per_90_shrunk_home").fill_null(PRIOR_GK_GSAA_PER_90),
        pl.col("gsaa_per_90_shrunk_away").fill_null(PRIOR_GK_GSAA_PER_90),
        pl.col("save_pct_shrunk_home").fill_null(PRIOR_GK_SAVE_PCT),
        pl.col("save_pct_shrunk_away").fill_null(PRIOR_GK_SAVE_PCT),
        pl.col("clean_sheet_rate_shrunk_home").fill_null(PRIOR_GK_CLEAN_SHEET_RATE),
        pl.col("clean_sheet_rate_shrunk_away").fill_null(PRIOR_GK_CLEAN_SHEET_RATE),
        pl.col("gk_days_rest_home").fill_null(7),
        pl.col("gk_days_rest_away").fill_null(7),
    )


def _join_roster_features(
    matchup: pl.DataFrame,
    outfield_match_logs: pl.DataFrame | None,
    all_comp_schedule_df: pl.DataFrame | None,
    event_col: str,
) -> pl.DataFrame:
    """Join active squad minutes-weighted features (or priors when no outfield logs exist)."""
    if outfield_match_logs is not None and not outfield_match_logs.is_empty():
        roster_df = build_soccer_roster_strength_features(
            outfield_match_logs, all_comp_schedule_df=all_comp_schedule_df
        )
        r_ev_col = "match_id" if "match_id" in roster_df.columns else "event_id"
        r_cols = [
            "fwd_weighted_npxg_per_90",
            "fwd_weighted_xa_per_90",
            "mid_weighted_npxg_per_90",
            "mid_weighted_xa_per_90",
            "mid_weighted_xg_chain_per_90",
            "def_weighted_xg_buildup_per_90",
            "missing_regular_minutes",
            "active_xi_14d_all_comp_minutes",
        ]
        h_ros = roster_df.select(
            [
                pl.col(r_ev_col).alias(event_col),
                pl.col("team").alias("home_team"),
                *[pl.col(c).alias(f"{c}_home") for c in r_cols],
            ]
        )
        a_ros = roster_df.select(
            [
                pl.col(r_ev_col).alias(event_col),
                pl.col("team").alias("away_team"),
                *[pl.col(c).alias(f"{c}_away") for c in r_cols],
            ]
        )
        matchup = matchup.join(h_ros, on=[event_col, "home_team"], how="left").join(
            a_ros, on=[event_col, "away_team"], how="left"
        )
    else:
        for side in ("home", "away"):
            matchup = matchup.with_columns(
                pl.lit(PRIOR_NPXG_PER_90_FWD).alias(f"fwd_weighted_npxg_per_90_{side}"),
                pl.lit(PRIOR_XA_PER_90_FWD).alias(f"fwd_weighted_xa_per_90_{side}"),
                pl.lit(PRIOR_NPXG_PER_90_MID).alias(f"mid_weighted_npxg_per_90_{side}"),
                pl.lit(PRIOR_XA_PER_90_MID).alias(f"mid_weighted_xa_per_90_{side}"),
                pl.lit(PRIOR_XGCHAIN_PER_90_MID).alias(f"mid_weighted_xg_chain_per_90_{side}"),
                pl.lit(PRIOR_XGBUILDUP_PER_90_DEF).alias(f"def_weighted_xg_buildup_per_90_{side}"),
                pl.lit(0.0).alias(f"missing_regular_minutes_{side}"),
                pl.lit(0.0).alias(f"active_xi_14d_all_comp_minutes_{side}"),
            )

    return matchup.with_columns(
        pl.col("fwd_weighted_npxg_per_90_home").fill_null(PRIOR_NPXG_PER_90_FWD),
        pl.col("fwd_weighted_npxg_per_90_away").fill_null(PRIOR_NPXG_PER_90_FWD),
        pl.col("fwd_weighted_xa_per_90_home").fill_null(PRIOR_XA_PER_90_FWD),
        pl.col("fwd_weighted_xa_per_90_away").fill_null(PRIOR_XA_PER_90_FWD),
        pl.col("mid_weighted_npxg_per_90_home").fill_null(PRIOR_NPXG_PER_90_MID),
        pl.col("mid_weighted_npxg_per_90_away").fill_null(PRIOR_NPXG_PER_90_MID),
        pl.col("mid_weighted_xa_per_90_home").fill_null(PRIOR_XA_PER_90_MID),
        pl.col("mid_weighted_xa_per_90_away").fill_null(PRIOR_XA_PER_90_MID),
        pl.col("mid_weighted_xg_chain_per_90_home").fill_null(PRIOR_XGCHAIN_PER_90_MID),
        pl.col("mid_weighted_xg_chain_per_90_away").fill_null(PRIOR_XGCHAIN_PER_90_MID),
        pl.col("def_weighted_xg_buildup_per_90_home").fill_null(PRIOR_XGBUILDUP_PER_90_DEF),
        pl.col("def_weighted_xg_buildup_per_90_away").fill_null(PRIOR_XGBUILDUP_PER_90_DEF),
        pl.col("missing_regular_minutes_home").fill_null(0.0),
        pl.col("missing_regular_minutes_away").fill_null(0.0),
        pl.col("active_xi_14d_all_comp_minutes_home").fill_null(0.0),
        pl.col("active_xi_14d_all_comp_minutes_away").fill_null(0.0),
    )


def _override_cross_competition_fatigue(
    matchup: pl.DataFrame,
    working_matches: pl.DataFrame,
    all_comp_schedule_df: pl.DataFrame,
    event_col: str,
) -> pl.DataFrame:
    """Recompute cross-competition fatigue directly on `working_matches` for both sides.

    Upcoming FUT matches (or minimal test fixtures) then always reflect exact cross-competition
    rest, UEFA travel, and density.
    """
    h_sched_in = working_matches.select(
        pl.col(event_col),
        pl.col("season"),
        pl.col("match_date")
        if "match_date" in working_matches.columns
        else pl.col("start_time_utc").dt.date().alias("match_date"),
        pl.col("start_time_utc"),
        pl.col("home_team").alias("team"),
        pl.col("away_team").alias("opponent"),
        pl.lit(True).alias("is_home"),
    )
    a_sched_in = working_matches.select(
        pl.col(event_col),
        pl.col("season"),
        pl.col("match_date")
        if "match_date" in working_matches.columns
        else pl.col("start_time_utc").dt.date().alias("match_date"),
        pl.col("start_time_utc"),
        pl.col("away_team").alias("team"),
        pl.col("home_team").alias("opponent"),
        pl.lit(False).alias("is_home"),
    )
    cc_all = compute_cross_competition_fatigue_features(
        pl.concat([h_sched_in, a_sched_in], how="vertical"),
        all_comp_schedule_df,
    )
    cc_cols = _CROSS_COMP_COLS
    h_cc = cc_all.select(
        [
            pl.col(event_col),
            pl.col("team").alias("home_team"),
            *[pl.col(c).alias(f"_cc_{c}_home") for c in cc_cols],
        ]
    ).unique(subset=[event_col, "home_team"], keep="last")
    a_cc = cc_all.select(
        [
            pl.col(event_col),
            pl.col("team").alias("away_team"),
            *[pl.col(c).alias(f"_cc_{c}_away") for c in cc_cols],
        ]
    ).unique(subset=[event_col, "away_team"], keep="last")
    return (
        matchup.join(h_cc, on=[event_col, "home_team"], how="left")
        .join(a_cc, on=[event_col, "away_team"], how="left")
        .with_columns(
            [
                pl.coalesce([pl.col(f"_cc_{c}_{s}"), pl.col(f"{c}_{s}")]).alias(f"{c}_{s}")
                for c in cc_cols
                for s in ("home", "away")
            ]
        )
        .drop([f"_cc_{c}_{s}" for c in cc_cols for s in ("home", "away")])
        .with_columns(
            pl.col("true_all_comp_rest_days_home").round(0).cast(pl.Int32).alias("rest_days_home"),
            pl.col("true_all_comp_rest_days_away").round(0).cast(pl.Int32).alias("rest_days_away"),
            (pl.col("true_all_comp_rest_days_home") <= 3.5).alias("is_midweek_turnaround_home"),
            (pl.col("true_all_comp_rest_days_away") <= 3.5).alias("is_midweek_turnaround_away"),
            pl.col("all_comp_matches_last_14d_home").alias("matches_last_14d_home"),
            pl.col("all_comp_matches_last_14d_away").alias("matches_last_14d_away"),
        )
    )


def _add_matchup_differentials(matchup: pl.DataFrame) -> pl.DataFrame:
    """Matchup differentials (Home - Away)."""
    return matchup.with_columns(
        (pl.col("npxgd_per_90_w10_home") - pl.col("npxgd_per_90_w10_away")).alias(
            "npxgd_per_90_w10_diff"
        ),
        (
            pl.col("open_play_npxgd_per_90_w10_home") - pl.col("open_play_npxgd_per_90_w10_away")
        ).alias("diff_open_play_npxgd_90"),
        (
            (pl.col("set_piece_xgf_per_90_w10_home") - pl.col("set_piece_xga_per_90_w10_away"))
            - (pl.col("set_piece_xgf_per_90_w10_away") - pl.col("set_piece_xga_per_90_w10_home"))
        ).alias("diff_set_piece_xg_edge"),
        (pl.col("npxgf_pct_w10_home") - pl.col("npxgf_pct_w10_away")).alias("npxgf_pct_w10_diff"),
        (pl.col("ppda_w10_away") - pl.col("ppda_w10_home")).alias("pressing_intensity_diff"),
        (
            pl.col("deep_completions_per_90_w10_home") - pl.col("deep_completions_per_90_w10_away")
        ).alias("deep_completions_per_90_w10_diff"),
        (pl.col("rest_days_home") - pl.col("rest_days_away")).alias("rest_advantage"),
        (pl.col("gsaa_per_90_shrunk_home") - pl.col("gsaa_per_90_shrunk_away")).alias(
            "gk_gsaa_per_90_diff"
        ),
        (pl.col("fwd_weighted_npxg_per_90_home") - pl.col("fwd_weighted_npxg_per_90_away")).alias(
            "fwd_npxg_per_90_diff"
        ),
        (
            pl.col("mid_weighted_xg_chain_per_90_home")
            - pl.col("mid_weighted_xg_chain_per_90_away")
        ).alias("mid_xg_chain_per_90_diff"),
    )


def build_soccer_stage1_match_features(
    matches_df: pl.DataFrame,
    team_match_logs: pl.DataFrame,
    outfield_match_logs: pl.DataFrame | None = None,
    gk_match_logs: pl.DataFrame | None = None,
    *,
    all_comp_schedule_df: pl.DataFrame | None = None,
    team_shot_micro_logs: pl.DataFrame | None = None,
    team_rolling_features: pl.DataFrame | None = None,
    gk_rolling_features: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Assemble the complete Stage 1 pre-match EPL feature matrix (`Home`, `Away`, and `Diff`).

    Combines 3-way (`1X2`) Elo with promotion/relegation priors, team rolling `npxG`/`xG`/`PPDA`/
    deep completions/finishing regression, open-play vs. set-piece xG splits, cross-competition
    schedule congestion/UEFA travel, starting GK `GSAA/90`, and minutes-weighted squad strength.

    `team_rolling_features` / `gk_rolling_features` accept the already-built outputs of
    `build_soccer_team_rolling_features(...)` / `build_goalkeeper_rolling_features(...)` for the
    same inputs so a caller that needs both does not compute them twice.
    """
    working_matches, event_col = _prepare_epl_matches(matches_df)

    if gk_rolling_features is not None:
        gk_feat = gk_rolling_features
    elif gk_match_logs is not None and not gk_match_logs.is_empty():
        gk_feat = build_goalkeeper_rolling_features(gk_match_logs)
    else:
        gk_feat = pl.DataFrame()
    starter_hook = GoalkeeperStarterEloHook(gk_feat) if not gk_feat.is_empty() else None
    elo_df = PairwiseEloEngine(config=SOCCER_ELO_CONFIG, starter_hook=starter_hook).compute_ratings(
        working_matches
    )

    team_feat = _compute_postmatch_team_features(
        team_rolling_features
        if team_rolling_features is not None
        else build_soccer_team_rolling_features(
            team_match_logs,
            all_comp_schedule_df=all_comp_schedule_df,
            team_shot_micro_logs=team_shot_micro_logs,
        )
    )
    t_ev_col = "match_id" if "match_id" in team_feat.columns else "event_id"

    matchup = _join_team_form(elo_df, team_feat, event_col, t_ev_col)
    if not team_feat.is_empty():
        matchup = _fill_from_latest_team_state(matchup, team_feat)
    matchup = _fill_team_cold_start_defaults(matchup)
    matchup = _join_goalkeeper_features(matchup, gk_feat, event_col)
    matchup = _join_roster_features(matchup, outfield_match_logs, all_comp_schedule_df, event_col)

    if all_comp_schedule_df is not None and not all_comp_schedule_df.is_empty():
        matchup = _override_cross_competition_fatigue(
            matchup, working_matches, all_comp_schedule_df, event_col
        )

    return sort_events_chronologically(_add_matchup_differentials(matchup))
