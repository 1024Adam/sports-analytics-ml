"""Team 5v5 process, shot quality, PDO, and special teams features (`features/team/team.py`).

Computes strictly leak-free pre-game rolling (5, 10, 25 games) and EWMA (alpha=0.12)
features for 5v5 xGF%, xGF/60, xGA/60, CF%, FF%, HD-xGF%, PDO, Finishing Above Expected,
and Special Teams (PP/PK) with Bayesian prior shrinkage (`k = 8.0`).
"""

from __future__ import annotations

from typing import Final

import polars as pl

from sports_ml.core.features.ratings import PairwiseEloEngine
from sports_ml.core.features.schedule import compute_schedule_features
from sports_ml.core.features.shrinkage import bayesian_shrinkage
from sports_ml.core.features.temporal import sort_events_chronologically
from sports_ml.sports.hockey.features.goalie import (
    PRIOR_GOALIE_SAVE_PCT,
    PRIOR_GOALIE_GSAx_PER_60,
    build_goalie_rolling_features,
    resolve_team_starting_goalie_features,
)
from sports_ml.sports.hockey.features.roster import (
    PRIOR_GAMESCORE_PER_60_D,
    PRIOR_GAMESCORE_PER_60_F,
    PRIOR_IXG_PER_60_D,
    PRIOR_IXG_PER_60_F,
    build_roster_strength_features,
)
from sports_ml.sports.hockey.features.team.priors import (
    DEFAULT_EWMA_ALPHA,
    DEFAULT_TEAM_WINDOWS,
    PRIOR_AVG_SHOT_DISTANCE,
    PRIOR_DRAW_RATE,
    PRIOR_INNER_SLOT_SHARE,
    PRIOR_PDO,
    PRIOR_PK_PCT,
    PRIOR_PK_XGA_PER_60,
    PRIOR_PP_PCT,
    PRIOR_PP_XGF_PER_60,
    PRIOR_REBOUND_XGA_PER_60,
    PRIOR_RUSH_REBOUND_XG_PER_60,
    PRIOR_SA_PER_60,
    PRIOR_SHARE_50,
    PRIOR_XGA_PER_60,
    PRIOR_XGF_PER_60,
    TEAM_SHRINKAGE_K,
)
from sports_ml.sports.hockey.features.team.rolling import (
    _ensure_team_log_columns,
    build_team_rolling_features,
)

__all__ = [
    "DEFAULT_EWMA_ALPHA",
    "DEFAULT_TEAM_WINDOWS",
    "PRIOR_AVG_SHOT_DISTANCE",
    "PRIOR_DRAW_RATE",
    "PRIOR_INNER_SLOT_SHARE",
    "PRIOR_PDO",
    "PRIOR_PK_PCT",
    "PRIOR_PK_XGA_PER_60",
    "PRIOR_PP_PCT",
    "PRIOR_PP_XGF_PER_60",
    "PRIOR_REBOUND_XGA_PER_60",
    "PRIOR_RUSH_REBOUND_XG_PER_60",
    "PRIOR_SA_PER_60",
    "PRIOR_SHARE_50",
    "PRIOR_XGA_PER_60",
    "PRIOR_XGF_PER_60",
    "TEAM_SHRINKAGE_K",
    "_ensure_team_log_columns",
    "build_stage1_game_features",
    "build_team_rolling_features",
    "compute_special_teams_net_edge",
]


def compute_special_teams_net_edge(
    home_pp_xgf_per_60: str | float | pl.Expr,
    away_pk_xga_per_60: str | float | pl.Expr,
    home_draw_rate: str | float | pl.Expr,
    away_pp_xgf_per_60: str | float | pl.Expr,
    home_pk_xga_per_60: str | float | pl.Expr,
    away_draw_rate: str | float | pl.Expr,
) -> pl.Expr:
    """Compute Special Teams Net Edge `(PP_H - PK_A) * Draw_H - (PP_A - PK_H) * Draw_A`."""
    h_pp = (
        pl.col(home_pp_xgf_per_60)
        if isinstance(home_pp_xgf_per_60, str)
        else pl.lit(home_pp_xgf_per_60)
    )
    a_pk = (
        pl.col(away_pk_xga_per_60)
        if isinstance(away_pk_xga_per_60, str)
        else pl.lit(away_pk_xga_per_60)
    )
    h_draw = pl.col(home_draw_rate) if isinstance(home_draw_rate, str) else pl.lit(home_draw_rate)
    a_pp = (
        pl.col(away_pp_xgf_per_60)
        if isinstance(away_pp_xgf_per_60, str)
        else pl.lit(away_pp_xgf_per_60)
    )
    h_pk = (
        pl.col(home_pk_xga_per_60)
        if isinstance(home_pk_xga_per_60, str)
        else pl.lit(home_pk_xga_per_60)
    )
    a_draw = pl.col(away_draw_rate) if isinstance(away_draw_rate, str) else pl.lit(away_draw_rate)

    home_edge = (h_pp - a_pk) * (h_draw / 60.0)
    away_edge = (a_pp - h_pk) * (a_draw / 60.0)
    return home_edge - away_edge


def _compute_postgame_team_features(team_with_sched: pl.DataFrame) -> pl.DataFrame:
    """Compute post-game rolling team metrics so upcoming (`FUT`) games can inherit latest state."""
    sorted_t = sort_events_chronologically(team_with_sched, extra_tiebreakers=["team"])
    w = 10
    f_xg = pl.col("xgf_5v5").cast(pl.Float64).rolling_sum(window_size=w, min_samples=1).over("team")
    a_xg = pl.col("xga_5v5").cast(pl.Float64).rolling_sum(window_size=w, min_samples=1).over("team")
    f_cf = pl.col("cf_5v5").cast(pl.Float64).rolling_sum(window_size=w, min_samples=1).over("team")
    a_cf = pl.col("ca_5v5").cast(pl.Float64).rolling_sum(window_size=w, min_samples=1).over("team")
    f_ff = pl.col("ff_5v5").cast(pl.Float64).rolling_sum(window_size=w, min_samples=1).over("team")
    a_ff = pl.col("fa_5v5").cast(pl.Float64).rolling_sum(window_size=w, min_samples=1).over("team")
    f_hd = (
        pl.col("hd_xgf_5v5").cast(pl.Float64).rolling_sum(window_size=w, min_samples=1).over("team")
    )
    a_hd = (
        pl.col("hd_xga_5v5").cast(pl.Float64).rolling_sum(window_size=w, min_samples=1).over("team")
    )
    toi_5v5 = (
        pl.col("toi_5v5_minutes")
        .cast(pl.Float64)
        .rolling_sum(window_size=w, min_samples=1)
        .over("team")
    )
    n_post = (
        pl.col("xgf_5v5")
        .is_not_null()
        .cast(pl.Int32)
        .rolling_sum(window_size=w, min_samples=1)
        .over("team")
    )

    return sorted_t.with_columns(
        bayesian_shrinkage(f_xg / (f_xg + a_xg), n_post, PRIOR_SHARE_50, TEAM_SHRINKAGE_K).alias(
            "_post_xgf_pct_5v5_w10"
        ),
        bayesian_shrinkage(60.0 * f_xg / toi_5v5, n_post, PRIOR_XGF_PER_60, TEAM_SHRINKAGE_K).alias(
            "_post_xgf_per_60_5v5_w10"
        ),
        bayesian_shrinkage(60.0 * a_xg / toi_5v5, n_post, PRIOR_XGA_PER_60, TEAM_SHRINKAGE_K).alias(
            "_post_xga_per_60_5v5_w10"
        ),
        bayesian_shrinkage(f_cf / (f_cf + a_cf), n_post, PRIOR_SHARE_50, TEAM_SHRINKAGE_K).alias(
            "_post_cf_pct_5v5_w10"
        ),
        bayesian_shrinkage(f_ff / (f_ff + a_ff), n_post, PRIOR_SHARE_50, TEAM_SHRINKAGE_K).alias(
            "_post_ff_pct_5v5_w10"
        ),
        bayesian_shrinkage(f_hd / (f_hd + a_hd), n_post, PRIOR_SHARE_50, TEAM_SHRINKAGE_K).alias(
            "_post_hd_xgf_pct_5v5_w10"
        ),
    )


_CORE_TEAM_COLS: Final[tuple[str, ...]] = (
    "xgf_pct_5v5_w10",
    "score_adj_xgf_pct_5v5_w10",
    "score_adj_ff_pct_5v5_w10",
    "rush_rebound_xg_per_60_w10",
    "rebound_xga_per_60_w10",
    "avg_shot_distance_5v5_w10",
    "inner_slot_xg_share_w10",
    "xgf_pct_5v5_ewma",
    "xgf_per_60_5v5_w10",
    "xga_per_60_5v5_w10",
    "cf_pct_5v5_w10",
    "ff_pct_5v5_w10",
    "hd_xgf_pct_5v5_w10",
    "pdo_5v5_w10",
    "pdo_regression_signal",
    "finishing_above_xg_w10",
    "pp_xgf_per_60",
    "pk_xga_per_60",
    "pp_pct_w10",
    "pk_pct_w10",
    "pp_draw_rate",
    "rest_days",
    "is_b2b",
    "games_last_4d",
    "games_last_6d",
)


def _join_team_lookups(
    elo_df: pl.DataFrame, team_with_sched: pl.DataFrame, event_col: str
) -> pl.DataFrame:
    """Join each side's pre-game team features onto the Elo matchup frame."""
    t_ev_col = "game_id" if "game_id" in team_with_sched.columns else "event_id"
    available_team_cols = [c for c in _CORE_TEAM_COLS if c in team_with_sched.columns]

    home_team_lookup = team_with_sched.select(
        [
            pl.col(t_ev_col).alias(event_col),
            pl.col("team").alias("home_team"),
            *[pl.col(c).alias(f"{c}_home") for c in available_team_cols],
        ]
    ).unique(subset=[event_col, "home_team"], keep="last")
    away_team_lookup = team_with_sched.select(
        [
            pl.col(t_ev_col).alias(event_col),
            pl.col("team").alias("away_team"),
            *[pl.col(c).alias(f"{c}_away") for c in available_team_cols],
        ]
    ).unique(subset=[event_col, "away_team"], keep="last")

    return elo_df.join(home_team_lookup, on=[event_col, "home_team"], how="left").join(
        away_team_lookup, on=[event_col, "away_team"], how="left"
    )


def _backfill_team_asof(matchup: pl.DataFrame, team_with_sched: pl.DataFrame) -> pl.DataFrame:
    # For upcoming FUT games missing from team_game_logs, backfill via causal backward join_asof
    if not team_with_sched.is_empty():
        asof_source = team_with_sched.sort("start_time_utc").select(
            [
                pl.col("start_time_utc"),
                pl.col("team"),
                pl.col("_post_xgf_pct_5v5_w10").alias("xgf_pct_5v5_w10"),
                pl.col("xgf_pct_5v5_ewma"),
                pl.col("_post_xgf_per_60_5v5_w10").alias("xgf_per_60_5v5_w10"),
                pl.col("_post_xga_per_60_5v5_w10").alias("xga_per_60_5v5_w10"),
                pl.col("_post_cf_pct_5v5_w10").alias("cf_pct_5v5_w10"),
                pl.col("_post_ff_pct_5v5_w10").alias("ff_pct_5v5_w10"),
                pl.col("_post_hd_xgf_pct_5v5_w10").alias("hd_xgf_pct_5v5_w10"),
                pl.col("pdo_5v5_w10"),
                pl.col("pdo_regression_signal"),
                pl.col("finishing_above_xg_w10"),
                pl.col("pp_xgf_per_60"),
                pl.col("pk_xga_per_60"),
                pl.col("pp_pct_w10"),
                pl.col("pk_pct_w10"),
                pl.col("pp_draw_rate"),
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
        matchup = matchup.with_columns(fill_exprs).drop(
            [f"_asof_{c}_{side}" for c in asof_cols for side in ("home", "away")]
        )
    return matchup


def _backfill_schedule_context(
    matchup: pl.DataFrame, team_with_sched: pl.DataFrame, games_df: pl.DataFrame, event_col: str
) -> pl.DataFrame:
    if not team_with_sched.is_empty():
        # Backfill schedule context (rest_days, B2B, density) for upcoming FUT games from games_df
        sched_home_in = games_df.select(
            pl.col(event_col),
            pl.col("game_date"),
            pl.col("start_time_utc"),
            pl.col("season"),
            pl.col("home_team").alias("team"),
        )
        sched_away_in = games_df.select(
            pl.col(event_col),
            pl.col("game_date"),
            pl.col("start_time_utc"),
            pl.col("season"),
            pl.col("away_team").alias("team"),
        )
        sched_all = compute_schedule_features(
            pl.concat([sched_home_in, sched_away_in], how="vertical").unique(
                subset=[event_col, "team"], keep="last"
            )
        )
        sched_cols = ["rest_days", "is_b2b", "games_last_4d", "games_last_6d"]
        sched_h_lookup = sched_all.select(
            pl.col(event_col),
            pl.col("team").alias("home_team"),
            *[pl.col(c).alias(f"_sched_{c}_home") for c in sched_cols],
        )
        sched_a_lookup = sched_all.select(
            pl.col(event_col),
            pl.col("team").alias("away_team"),
            *[pl.col(c).alias(f"_sched_{c}_away") for c in sched_cols],
        )
        matchup = (
            matchup.join(sched_h_lookup, on=[event_col, "home_team"], how="left")
            .join(sched_a_lookup, on=[event_col, "away_team"], how="left")
            .with_columns(
                [
                    pl.col(f"{c}_{s}").fill_null(pl.col(f"_sched_{c}_{s}")).alias(f"{c}_{s}")
                    for c in sched_cols
                    for s in ("home", "away")
                ]
            )
            .drop([f"_sched_{c}_{s}" for c in sched_cols for s in ("home", "away")])
            .with_columns(
                pl.col("rest_days_home").fill_null(2),
                pl.col("rest_days_away").fill_null(2),
                pl.col("is_b2b_home").fill_null(False),
                pl.col("is_b2b_away").fill_null(False),
                pl.col("games_last_4d_home").fill_null(2),
                pl.col("games_last_4d_away").fill_null(2),
                pl.col("games_last_6d_home").fill_null(3),
                pl.col("games_last_6d_away").fill_null(3),
            )
        )

    return matchup


def _add_goalie_features(
    matchup: pl.DataFrame,
    goalie_game_logs: pl.DataFrame | None,
    event_col: str,
    goalie_rolling_features: pl.DataFrame | None = None,
) -> pl.DataFrame:
    if goalie_game_logs is not None and not goalie_game_logs.is_empty():
        g_feat = resolve_team_starting_goalie_features(
            goalie_rolling_features
            if goalie_rolling_features is not None
            else build_goalie_rolling_features(goalie_game_logs)
        )
        g_ev_col = "game_id" if "game_id" in g_feat.columns else "event_id"
        g_cols = [
            "gsax_per_60_shrunk",
            "save_pct_shrunk",
            "goalie_days_rest",
            "goalie_starts_last_7d",
        ]
        home_g = g_feat.select(
            [
                pl.col(g_ev_col).alias(event_col),
                pl.col("team").alias("home_team"),
                *[pl.col(c).alias(f"{c}_home") for c in g_cols],
            ]
        )
        away_g = g_feat.select(
            [
                pl.col(g_ev_col).alias(event_col),
                pl.col("team").alias("away_team"),
                *[pl.col(c).alias(f"{c}_away") for c in g_cols],
            ]
        )
        matchup = matchup.join(home_g, on=[event_col, "home_team"], how="left").join(
            away_g, on=[event_col, "away_team"], how="left"
        )
        g_asof_src = g_feat.sort(["team", "start_time_utc"]).select(
            ["start_time_utc", "team", *g_cols]
        )
        matchup = (
            matchup.sort(["home_team", "start_time_utc"])
            .join_asof(
                g_asof_src.rename({"team": "home_team", **{c: f"_g_{c}_home" for c in g_cols}}),
                on="start_time_utc",
                by="home_team",
                strategy="backward",
                check_sortedness=False,
            )
            .sort(["away_team", "start_time_utc"])
            .join_asof(
                g_asof_src.rename({"team": "away_team", **{c: f"_g_{c}_away" for c in g_cols}}),
                on="start_time_utc",
                by="away_team",
                strategy="backward",
                check_sortedness=False,
            )
            .with_columns(
                [
                    pl.col(f"{c}_{s}").fill_null(pl.col(f"_g_{c}_{s}")).alias(f"{c}_{s}")
                    for c in g_cols
                    for s in ("home", "away")
                ]
            )
            .drop([f"_g_{c}_{s}" for c in g_cols for s in ("home", "away")])
            .with_columns(
                pl.col("gsax_per_60_shrunk_home").fill_null(PRIOR_GOALIE_GSAx_PER_60),
                pl.col("gsax_per_60_shrunk_away").fill_null(PRIOR_GOALIE_GSAx_PER_60),
                pl.col("save_pct_shrunk_home").fill_null(PRIOR_GOALIE_SAVE_PCT),
                pl.col("save_pct_shrunk_away").fill_null(PRIOR_GOALIE_SAVE_PCT),
                pl.col("goalie_days_rest_home").fill_null(7),
                pl.col("goalie_days_rest_away").fill_null(7),
                pl.col("goalie_starts_last_7d_home").fill_null(0),
                pl.col("goalie_starts_last_7d_away").fill_null(0),
            )
        )
    else:
        matchup = matchup.with_columns(
            pl.lit(PRIOR_GOALIE_GSAx_PER_60).alias("gsax_per_60_shrunk_home"),
            pl.lit(PRIOR_GOALIE_GSAx_PER_60).alias("gsax_per_60_shrunk_away"),
            pl.lit(PRIOR_GOALIE_SAVE_PCT).alias("save_pct_shrunk_home"),
            pl.lit(PRIOR_GOALIE_SAVE_PCT).alias("save_pct_shrunk_away"),
            pl.lit(7, dtype=pl.Int32).alias("goalie_days_rest_home"),
            pl.lit(7, dtype=pl.Int32).alias("goalie_days_rest_away"),
            pl.lit(0, dtype=pl.Int32).alias("goalie_starts_last_7d_home"),
            pl.lit(0, dtype=pl.Int32).alias("goalie_starts_last_7d_away"),
        )

    return matchup


def _add_roster_features(
    matchup: pl.DataFrame, skater_game_logs: pl.DataFrame | None, event_col: str
) -> pl.DataFrame:
    if skater_game_logs is not None and not skater_game_logs.is_empty():
        r_feat = build_roster_strength_features(skater_game_logs)
        r_ev_col = "game_id" if "game_id" in r_feat.columns else "event_id"
        r_cols = [
            "forward_weighted_ixg_per_60",
            "forward_weighted_xgd_per_60",
            "forward_weighted_gs_per_60",
            "defense_weighted_ixg_per_60",
            "defense_weighted_xgd_per_60",
            "defense_weighted_gs_per_60",
            "missing_regular_toi",
        ]
        home_r = r_feat.select(
            [
                pl.col(r_ev_col).alias(event_col),
                pl.col("team").alias("home_team"),
                *[pl.col(c).alias(f"{c}_home") for c in r_cols],
            ]
        )
        away_r = r_feat.select(
            [
                pl.col(r_ev_col).alias(event_col),
                pl.col("team").alias("away_team"),
                *[pl.col(c).alias(f"{c}_away") for c in r_cols],
            ]
        )
        matchup = matchup.join(home_r, on=[event_col, "home_team"], how="left").join(
            away_r, on=[event_col, "away_team"], how="left"
        )
        r_asof_src = r_feat.sort(["team", "start_time_utc"]).select(
            ["start_time_utc", "team", *r_cols]
        )
        matchup = (
            matchup.sort(["home_team", "start_time_utc"])
            .join_asof(
                r_asof_src.rename({"team": "home_team", **{c: f"_r_{c}_home" for c in r_cols}}),
                on="start_time_utc",
                by="home_team",
                strategy="backward",
                check_sortedness=False,
            )
            .sort(["away_team", "start_time_utc"])
            .join_asof(
                r_asof_src.rename({"team": "away_team", **{c: f"_r_{c}_away" for c in r_cols}}),
                on="start_time_utc",
                by="away_team",
                strategy="backward",
                check_sortedness=False,
            )
            .with_columns(
                [
                    pl.col(f"{c}_{s}").fill_null(pl.col(f"_r_{c}_{s}")).alias(f"{c}_{s}")
                    for c in r_cols
                    for s in ("home", "away")
                ]
            )
            .drop([f"_r_{c}_{s}" for c in r_cols for s in ("home", "away")])
            .with_columns(
                pl.col("forward_weighted_ixg_per_60_home").fill_null(PRIOR_IXG_PER_60_F),
                pl.col("forward_weighted_ixg_per_60_away").fill_null(PRIOR_IXG_PER_60_F),
                pl.col("forward_weighted_xgd_per_60_home").fill_null(0.0),
                pl.col("forward_weighted_xgd_per_60_away").fill_null(0.0),
                pl.col("forward_weighted_gs_per_60_home").fill_null(PRIOR_GAMESCORE_PER_60_F),
                pl.col("forward_weighted_gs_per_60_away").fill_null(PRIOR_GAMESCORE_PER_60_F),
                pl.col("defense_weighted_ixg_per_60_home").fill_null(PRIOR_IXG_PER_60_D),
                pl.col("defense_weighted_ixg_per_60_away").fill_null(PRIOR_IXG_PER_60_D),
                pl.col("defense_weighted_xgd_per_60_home").fill_null(0.0),
                pl.col("defense_weighted_xgd_per_60_away").fill_null(0.0),
                pl.col("defense_weighted_gs_per_60_home").fill_null(PRIOR_GAMESCORE_PER_60_D),
                pl.col("defense_weighted_gs_per_60_away").fill_null(PRIOR_GAMESCORE_PER_60_D),
                pl.col("missing_regular_toi_home").fill_null(0.0),
                pl.col("missing_regular_toi_away").fill_null(0.0),
            )
        )
        matchup = sort_events_chronologically(matchup)
    else:
        matchup = matchup.with_columns(
            pl.lit(PRIOR_IXG_PER_60_F).alias("forward_weighted_ixg_per_60_home"),
            pl.lit(PRIOR_IXG_PER_60_F).alias("forward_weighted_ixg_per_60_away"),
            pl.lit(0.0).alias("forward_weighted_xgd_per_60_home"),
            pl.lit(0.0).alias("forward_weighted_xgd_per_60_away"),
            pl.lit(PRIOR_GAMESCORE_PER_60_F).alias("forward_weighted_gs_per_60_home"),
            pl.lit(PRIOR_GAMESCORE_PER_60_F).alias("forward_weighted_gs_per_60_away"),
            pl.lit(PRIOR_IXG_PER_60_D).alias("defense_weighted_ixg_per_60_home"),
            pl.lit(PRIOR_IXG_PER_60_D).alias("defense_weighted_ixg_per_60_away"),
            pl.lit(0.0).alias("defense_weighted_xgd_per_60_home"),
            pl.lit(0.0).alias("defense_weighted_xgd_per_60_away"),
            pl.lit(PRIOR_GAMESCORE_PER_60_D).alias("defense_weighted_gs_per_60_home"),
            pl.lit(PRIOR_GAMESCORE_PER_60_D).alias("defense_weighted_gs_per_60_away"),
            pl.lit(0.0).alias("missing_regular_toi_home"),
            pl.lit(0.0).alias("missing_regular_toi_away"),
        )

    return matchup


def _fill_micro_priors(matchup: pl.DataFrame) -> pl.DataFrame:
    for side in ("home", "away"):
        matchup = matchup.with_columns(
            pl.col(f"score_adj_xgf_pct_5v5_w10_{side}").fill_null(PRIOR_SHARE_50),
            pl.col(f"score_adj_ff_pct_5v5_w10_{side}").fill_null(PRIOR_SHARE_50),
            pl.col(f"rush_rebound_xg_per_60_w10_{side}").fill_null(PRIOR_RUSH_REBOUND_XG_PER_60),
            pl.col(f"rebound_xga_per_60_w10_{side}").fill_null(PRIOR_REBOUND_XGA_PER_60),
            pl.col(f"avg_shot_distance_5v5_w10_{side}").fill_null(PRIOR_AVG_SHOT_DISTANCE),
            pl.col(f"inner_slot_xg_share_w10_{side}").fill_null(PRIOR_INNER_SLOT_SHARE),
        )
    return matchup


def _add_matchup_diffs(matchup: pl.DataFrame) -> pl.DataFrame:
    return matchup.with_columns(
        compute_special_teams_net_edge(
            "pp_xgf_per_60_home",
            "pk_xga_per_60_away",
            "pp_draw_rate_home",
            "pp_xgf_per_60_away",
            "pk_xga_per_60_home",
            "pp_draw_rate_away",
        ).alias("st_net_edge_home_vs_away"),
        (pl.col("rest_days_home") - pl.col("rest_days_away")).alias("rest_advantage"),
        (pl.col("xgf_pct_5v5_w10_home") - pl.col("xgf_pct_5v5_w10_away")).alias(
            "xgf_pct_5v5_w10_diff"
        ),
        (pl.col("score_adj_xgf_pct_5v5_w10_home") - pl.col("score_adj_xgf_pct_5v5_w10_away")).alias(
            "diff_score_adj_xgf_pct_5v5"
        ),
        (
            pl.col("rush_rebound_xg_per_60_w10_home") - pl.col("rush_rebound_xg_per_60_w10_away")
        ).alias("diff_rush_rebound_xg_rate"),
        (pl.col("cf_pct_5v5_w10_home") - pl.col("cf_pct_5v5_w10_away")).alias(
            "cf_pct_5v5_w10_diff"
        ),
        (pl.col("gsax_per_60_shrunk_home") - pl.col("gsax_per_60_shrunk_away")).alias(
            "goalie_gsax_per_60_diff"
        ),
        (
            pl.col("forward_weighted_ixg_per_60_home") - pl.col("forward_weighted_ixg_per_60_away")
        ).alias("forward_ixg_per_60_diff"),
        (
            pl.col("defense_weighted_xgd_per_60_home") - pl.col("defense_weighted_xgd_per_60_away")
        ).alias("defense_xgd_per_60_diff"),
    )


def build_stage1_game_features(
    games_df: pl.DataFrame,
    team_game_logs: pl.DataFrame,
    skater_game_logs: pl.DataFrame | None = None,
    goalie_game_logs: pl.DataFrame | None = None,
    *,
    team_pbp_micro_logs: pl.DataFrame | None = None,
    team_rolling_features: pl.DataFrame | None = None,
    goalie_rolling_features: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Assemble the complete Stage 1 pre-game matchup feature matrix (`Home`, `Away`, and `Diff`).

    Combines Dynamic Elo, schedule/rest/travel, team 5v5 process/PDO/Special Teams Net Edge,
    score-venue adjusted 5v5 xGF%, rush/rebound xG creation, starting goalie shrunk GSAx/60,
    and TOI-weighted active roster strength.

    `team_rolling_features` / `goalie_rolling_features` accept the already-built outputs of
    `build_team_rolling_features(team_game_logs, ...)` / `build_goalie_rolling_features(
    goalie_game_logs)` so a caller that needs both does not compute them twice.
    """
    event_col = "game_id" if "game_id" in games_df.columns else "event_id"
    elo_df = PairwiseEloEngine().compute_ratings(games_df)

    team_feat = (
        team_rolling_features
        if team_rolling_features is not None
        else build_team_rolling_features(team_game_logs, team_pbp_micro_logs=team_pbp_micro_logs)
    )
    team_with_sched = _compute_postgame_team_features(compute_schedule_features(team_feat))

    matchup = _join_team_lookups(elo_df, team_with_sched, event_col)
    matchup = _backfill_team_asof(matchup, team_with_sched)
    matchup = _backfill_schedule_context(matchup, team_with_sched, games_df, event_col)
    matchup = _add_goalie_features(matchup, goalie_game_logs, event_col, goalie_rolling_features)
    matchup = _add_roster_features(matchup, skater_game_logs, event_col)
    matchup = _fill_micro_priors(matchup)
    return _add_matchup_diffs(matchup)
