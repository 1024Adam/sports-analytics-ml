"""Leak-free pre-game team rolling/EWMA feature builder (`features/team_rolling.py`)."""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl

from sports_ml.core.features.shrinkage import bayesian_shrinkage
from sports_ml.core.features.temporal import (
    pregame_ewma,
    pregame_exposure_rate,
    pregame_rolling_mean,
    pregame_sample_count,
    sort_events_chronologically,
)
from sports_ml.core.features.temporal import pregame_share_expr as _pregame_share_expr
from sports_ml.sports.hockey.features.team_priors import (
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

_WindowSpec = tuple[str, pl.Expr, float]


def _ensure_team_log_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Populate optional team game-log columns with defaults so minimal fixtures work cleanly."""
    defaults: list[tuple[str, float | int, pl.DataType]] = [
        ("sog_for", 30, pl.Int16()),
        ("sog_against", 30, pl.Int16()),
        ("cf_5v5", 50, pl.Int16()),
        ("ca_5v5", 50, pl.Int16()),
        ("ff_5v5", 38, pl.Int16()),
        ("fa_5v5", 38, pl.Int16()),
        ("hd_xgf_5v5", 1.0, pl.Float64()),
        ("hd_xga_5v5", 1.0, pl.Float64()),
        ("toi_5v5_minutes", 50.0, pl.Float64()),
        ("pp_goals", 0.6, pl.Float64()),
        ("pp_opportunities", 3.0, pl.Float64()),
        ("pp_xgf", 0.6, pl.Float64()),
        ("pp_toi_min", 4.8, pl.Float64()),
        ("pk_goals_against", 0.6, pl.Float64()),
        ("pk_times_shorthanded", 3.0, pl.Float64()),
        ("pk_xga", 0.6, pl.Float64()),
        ("pk_toi_min", 4.8, pl.Float64()),
    ]
    missing_exprs = [
        pl.lit(val, dtype=dtype).alias(col) for col, val, dtype in defaults if col not in df.columns
    ]
    return df.with_columns(missing_exprs) if missing_exprs else df


def _merge_team_pbp_micro_logs(
    prepared: pl.DataFrame, team_pbp_micro_logs: pl.DataFrame, event_col: str
) -> pl.DataFrame:
    """Left-join explicit PBP micro logs, preferring them over any pre-existing columns."""
    m_ev_col = "game_id" if "game_id" in team_pbp_micro_logs.columns else "event_id"
    m_cols = [
        "score_adj_xgf_5v5",
        "score_adj_xga_5v5",
        "score_adj_ff_5v5",
        "score_adj_fa_5v5",
        "rush_xgf_5v5",
        "rebound_xgf_5v5",
        "rebound_xga_5v5",
        "avg_shot_distance_5v5",
        "inner_slot_xg_share",
    ]
    avail_m = [c for c in m_cols if c in team_pbp_micro_logs.columns]
    m_lookup = team_pbp_micro_logs.select(
        [
            pl.col(m_ev_col).cast(pl.Int64).alias(event_col),
            pl.col("team"),
            *[pl.col(c).cast(pl.Float64).alias(f"_pbp_{c}") for c in avail_m],
        ]
    ).unique(subset=[event_col, "team"], keep="last")
    prepared = prepared.join(m_lookup, on=[event_col, "team"], how="left")
    for c in avail_m:
        if c in prepared.columns:
            prepared = prepared.with_columns(
                pl.coalesce([pl.col(f"_pbp_{c}"), pl.col(c).cast(pl.Float64)]).alias(c)
            )
        else:
            prepared = prepared.with_columns(pl.col(f"_pbp_{c}").alias(c))
    return prepared.drop([f"_pbp_{c}" for c in avail_m])


def _fill_team_micro_defaults(prepared: pl.DataFrame) -> pl.DataFrame:
    """Populate micro defaults from 5v5 xG/FF when explicit PBP micro logs are absent."""
    micro_defaults: list[tuple[str, pl.Expr]] = [
        ("score_adj_xgf_5v5", pl.col("xgf_5v5").cast(pl.Float64)),
        ("score_adj_xga_5v5", pl.col("xga_5v5").cast(pl.Float64)),
        ("score_adj_ff_5v5", pl.col("ff_5v5").cast(pl.Float64)),
        ("score_adj_fa_5v5", pl.col("fa_5v5").cast(pl.Float64)),
        ("rush_xgf_5v5", (0.14 * pl.col("xgf_5v5").cast(pl.Float64))),
        ("rebound_xgf_5v5", (0.14 * pl.col("xgf_5v5").cast(pl.Float64))),
        ("rebound_xga_5v5", (0.14 * pl.col("xga_5v5").cast(pl.Float64))),
        ("avg_shot_distance_5v5", pl.lit(PRIOR_AVG_SHOT_DISTANCE, dtype=pl.Float64)),
        ("inner_slot_xg_share", pl.lit(PRIOR_INNER_SLOT_SHARE, dtype=pl.Float64)),
    ]
    for col_name, fallback_expr in micro_defaults:
        if col_name in prepared.columns:
            prepared = prepared.with_columns(
                pl.col(col_name).cast(pl.Float64).fill_null(fallback_expr).alias(col_name)
            )
        else:
            prepared = prepared.with_columns(fallback_expr.alias(col_name))
    return prepared


def _add_game_derived_columns(sorted_df: pl.DataFrame) -> pl.DataFrame:
    """Per-game derived series, consumed strictly through the shift(1) helpers in
    core/features/temporal."""
    return sorted_df.with_columns(
        (pl.col("goals_for").cast(pl.Float64) - pl.col("xgf_5v5").cast(pl.Float64)).alias(
            "_game_finishing_above_xg"
        ),
        (
            pl.col("xgf_5v5").cast(pl.Float64)
            / pl.when((pl.col("xgf_5v5") + pl.col("xga_5v5")) > 0.0)
            .then(pl.col("xgf_5v5") + pl.col("xga_5v5"))
            .otherwise(0.50)
        ).alias("_game_xgf_share_5v5"),
        (
            pl.col("rush_xgf_5v5").cast(pl.Float64) + pl.col("rebound_xgf_5v5").cast(pl.Float64)
        ).alias("_game_rush_rebound_xgf_5v5"),
        pregame_sample_count("xgf_5v5", group_by="team").alias("team_prior_games_n"),
    )


def _shot_quality_window_specs(w: int) -> list[_WindowSpec]:
    """Score-adjusted shares and shot-location micro features: (name, raw, prior)."""
    raw_score_adj_xgf_pct = _pregame_share_expr(
        "score_adj_xgf_5v5", "score_adj_xga_5v5", window=w, group_by="team"
    )
    raw_score_adj_ff_pct = _pregame_share_expr(
        "score_adj_ff_5v5", "score_adj_fa_5v5", window=w, group_by="team"
    )
    raw_rush_reb_60 = pregame_exposure_rate(
        "_game_rush_rebound_xgf_5v5",
        "toi_5v5_minutes",
        window=w,
        group_by="team",
        scale_factor=60.0,
    )
    raw_reb_xga_60 = pregame_exposure_rate(
        "rebound_xga_5v5",
        "toi_5v5_minutes",
        window=w,
        group_by="team",
        scale_factor=60.0,
    )
    raw_avg_dist = pregame_rolling_mean("avg_shot_distance_5v5", window=w, group_by="team")
    raw_slot_share = pregame_rolling_mean("inner_slot_xg_share", window=w, group_by="team")
    return [
        (f"score_adj_xgf_pct_5v5_w{w}", raw_score_adj_xgf_pct, PRIOR_SHARE_50),
        (f"score_adj_ff_pct_5v5_w{w}", raw_score_adj_ff_pct, PRIOR_SHARE_50),
        (f"rush_rebound_xg_per_60_w{w}", raw_rush_reb_60, PRIOR_RUSH_REBOUND_XG_PER_60),
        (f"rebound_xga_per_60_w{w}", raw_reb_xga_60, PRIOR_REBOUND_XGA_PER_60),
        (f"avg_shot_distance_5v5_w{w}", raw_avg_dist, PRIOR_AVG_SHOT_DISTANCE),
        (f"inner_slot_xg_share_w{w}", raw_slot_share, PRIOR_INNER_SLOT_SHARE),
    ]


def _process_window_specs(w: int) -> list[_WindowSpec]:
    """5v5 process, PDO, and finishing features: (name, raw, prior)."""
    raw_cf_pct = _pregame_share_expr("cf_5v5", "ca_5v5", window=w, group_by="team")
    raw_ff_pct = _pregame_share_expr("ff_5v5", "fa_5v5", window=w, group_by="team")
    raw_hd_pct = _pregame_share_expr("hd_xgf_5v5", "hd_xga_5v5", window=w, group_by="team")

    raw_xgf_60 = pregame_exposure_rate(
        "xgf_5v5", "toi_5v5_minutes", window=w, group_by="team", scale_factor=60.0
    )
    raw_xga_60 = pregame_exposure_rate(
        "xga_5v5", "toi_5v5_minutes", window=w, group_by="team", scale_factor=60.0
    )
    raw_sa_60 = pregame_exposure_rate(
        "sog_against", "toi_5v5_minutes", window=w, group_by="team", scale_factor=60.0
    )

    # PDO = (GF / SOG_F) + (1 - GA / SOG_A)
    raw_sh_pct = pregame_exposure_rate(
        "goals_for", "sog_for", window=w, group_by="team", scale_factor=1.0
    )
    raw_ga_rate = pregame_exposure_rate(
        "goals_against", "sog_against", window=w, group_by="team", scale_factor=1.0
    )
    raw_pdo = raw_sh_pct + (1.0 - raw_ga_rate)

    raw_finishing = pregame_rolling_mean("_game_finishing_above_xg", window=w, group_by="team")
    return [
        (f"xgf_per_60_5v5_w{w}", raw_xgf_60, PRIOR_XGF_PER_60),
        (f"xga_per_60_5v5_w{w}", raw_xga_60, PRIOR_XGA_PER_60),
        (f"sa_per_60_5v5_w{w}", raw_sa_60, PRIOR_SA_PER_60),
        (f"cf_pct_5v5_w{w}", raw_cf_pct, PRIOR_SHARE_50),
        (f"ff_pct_5v5_w{w}", raw_ff_pct, PRIOR_SHARE_50),
        (f"hd_xgf_pct_5v5_w{w}", raw_hd_pct, PRIOR_SHARE_50),
        (f"pdo_5v5_w{w}", raw_pdo, PRIOR_PDO),
        (f"finishing_above_xg_w{w}", raw_finishing, 0.0),
    ]


def _special_teams_window_specs(w: int) -> list[_WindowSpec]:
    """Power-play / penalty-kill / penalty-draw features: (name, raw, prior)."""
    raw_pp_xgf_60 = pregame_exposure_rate(
        "pp_xgf", "pp_toi_min", window=w, group_by="team", scale_factor=60.0
    )
    raw_pk_xga_60 = pregame_exposure_rate(
        "pk_xga", "pk_toi_min", window=w, group_by="team", scale_factor=60.0
    )
    raw_pp_pct = pregame_exposure_rate(
        "pp_goals", "pp_opportunities", window=w, group_by="team", scale_factor=1.0
    )
    raw_pk_kill = 1.0 - pregame_exposure_rate(
        "pk_goals_against",
        "pk_times_shorthanded",
        window=w,
        group_by="team",
        scale_factor=1.0,
    )
    raw_draw_rate = pregame_rolling_mean("pp_opportunities", window=w, group_by="team")
    raw_penalties_taken = pregame_rolling_mean("pk_times_shorthanded", window=w, group_by="team")
    return [
        (f"pp_xgf_per_60_w{w}", raw_pp_xgf_60, PRIOR_PP_XGF_PER_60),
        (f"pk_xga_per_60_w{w}", raw_pk_xga_60, PRIOR_PK_XGA_PER_60),
        (f"pp_pct_w{w}", raw_pp_pct, PRIOR_PP_PCT),
        (f"pk_pct_w{w}", raw_pk_kill, PRIOR_PK_PCT),
        (f"pp_draw_rate_w{w}", raw_draw_rate, PRIOR_DRAW_RATE),
        (f"penalties_taken_per_60_w{w}", raw_penalties_taken, PRIOR_DRAW_RATE),
    ]


def _window_feature_exprs(w: int, shrinkage_k: float) -> list[pl.Expr]:
    """All shrunk rolling-window expressions for a single window length `w`."""
    raw_xgf_pct = _pregame_share_expr("xgf_5v5", "xga_5v5", window=w, group_by="team")
    n_w_expr = pregame_sample_count("xgf_5v5", group_by="team", window=w)
    specs: list[_WindowSpec] = [
        (f"xgf_pct_5v5_w{w}", raw_xgf_pct, PRIOR_SHARE_50),
        *_shot_quality_window_specs(w),
        *_process_window_specs(w),
        *_special_teams_window_specs(w),
    ]
    return [
        n_w_expr.alias(f"_n_w{w}"),
        *[
            bayesian_shrinkage(raw, n_w_expr, prior, shrinkage_k).alias(name)
            for name, raw, prior in specs
        ],
    ]


def _ewma_feature_exprs(ewma_alpha: float, shrinkage_k: float) -> list[pl.Expr]:
    """EWMA features (shrunk by total prior games n)."""
    raw_ewma_xgf_share = pregame_ewma("_game_xgf_share_5v5", alpha=ewma_alpha, group_by="team")
    raw_ewma_xgf = pregame_ewma("xgf_5v5", alpha=ewma_alpha, group_by="team")
    raw_ewma_xga = pregame_ewma("xga_5v5", alpha=ewma_alpha, group_by="team")
    n_total = pl.col("team_prior_games_n")
    return [
        bayesian_shrinkage(raw_ewma_xgf_share, n_total, PRIOR_SHARE_50, shrinkage_k).alias(
            "xgf_pct_5v5_ewma"
        ),
        bayesian_shrinkage(raw_ewma_xgf, n_total, 2.10, shrinkage_k).alias("xgf_5v5_ewma"),
        bayesian_shrinkage(raw_ewma_xga, n_total, 2.10, shrinkage_k).alias("xga_5v5_ewma"),
    ]


def _alias_reference_window(result: pl.DataFrame, ref_w: int) -> pl.DataFrame:
    """Alias canonical rolling metrics for downstream matchup and Stage 2 builders."""
    return result.with_columns(
        (pl.col(f"pdo_5v5_w{ref_w}") - PRIOR_PDO).alias("pdo_regression_signal"),
        pl.col(f"xga_per_60_5v5_w{ref_w}").alias("xga_per_60_5v5"),
        pl.col(f"sa_per_60_5v5_w{ref_w}").alias("sa_per_60_5v5"),
        pl.col(f"pk_xga_per_60_w{ref_w}").alias("pk_xga_per_60"),
        pl.col(f"pp_xgf_per_60_w{ref_w}").alias("pp_xgf_per_60"),
        pl.col(f"penalties_taken_per_60_w{ref_w}").alias("penalties_taken_per_60"),
        pl.col(f"pp_draw_rate_w{ref_w}").alias("pp_draw_rate"),
    )


def _drop_temp_team_columns(result: pl.DataFrame, windows: Sequence[int]) -> pl.DataFrame:
    drop_temp = [
        "_game_finishing_above_xg",
        "_game_xgf_share_5v5",
        "_game_rush_rebound_xgf_5v5",
        "score_adj_xgf_5v5",
        "score_adj_xga_5v5",
        "score_adj_ff_5v5",
        "score_adj_fa_5v5",
        "rush_xgf_5v5",
        "rebound_xgf_5v5",
        "rebound_xga_5v5",
        "avg_shot_distance_5v5",
        "inner_slot_xg_share",
        *[f"_n_w{w}" for w in windows],
    ]
    return result.drop([c for c in drop_temp if c in result.columns])


def build_team_rolling_features(
    team_game_logs: pl.DataFrame,
    *,
    team_pbp_micro_logs: pl.DataFrame | None = None,
    windows: Sequence[int] = DEFAULT_TEAM_WINDOWS,
    ewma_alpha: float = DEFAULT_EWMA_ALPHA,
    shrinkage_k: float = TEAM_SHRINKAGE_K,
) -> pl.DataFrame:
    """Compute leak-free pre-game team process, special-teams, and PBP micro rolling features."""
    prepared = _ensure_team_log_columns(team_game_logs)
    event_col = "game_id" if "game_id" in prepared.columns else "event_id"

    if team_pbp_micro_logs is not None and not team_pbp_micro_logs.is_empty():
        prepared = _merge_team_pbp_micro_logs(prepared, team_pbp_micro_logs, event_col)

    prepared = _fill_team_micro_defaults(prepared)
    sorted_df = sort_events_chronologically(prepared, extra_tiebreakers=["team"])
    with_game_derived = _add_game_derived_columns(sorted_df)

    window_exprs: list[pl.Expr] = []
    for w in windows:
        window_exprs.extend(_window_feature_exprs(w, shrinkage_k))
    window_exprs.extend(_ewma_feature_exprs(ewma_alpha, shrinkage_k))

    result = with_game_derived.with_columns(window_exprs)
    ref_w = 10 if 10 in windows else windows[0]
    result = _alias_reference_window(result, ref_w)
    return _drop_temp_team_columns(result, windows)
