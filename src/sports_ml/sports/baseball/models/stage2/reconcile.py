"""Cross-stage coherence reconciler for baseball Stage 2 projections (`stage2/reconcile.py`).

Soft-scales batter `proj_runs`/`proj_rbi`/`proj_total_bases` and pitcher `proj_er` toward the
Stage 1 team run environment (`gamma = 0.50`), then refreshes derived milestone probabilities.
"""

from __future__ import annotations

import math

import polars as pl


def _poisson_tail_prob(lam: float, min_k: int) -> float:
    """Compute Poisson `P(X >= min_k)` for rate `lam >= 0`."""
    mu = max(0.0, float(lam))
    if min_k <= 0:
        return 1.0
    if mu <= 1e-9:
        return 0.0
    cdf = 0.0
    term = math.exp(-mu)
    for k in range(min_k):
        if k > 0:
            term *= mu / float(k)
        cdf += term
    return float(min(max(1.0 - cdf, 0.0), 1.0))


def _poisson_cdf(lam: float, max_k: int) -> float:
    """Compute Poisson `P(X <= max_k)` for rate `lam >= 0`."""
    return 1.0 - _poisson_tail_prob(lam, max_k + 1)


def _reconcile_batters(
    batter_preds_df: pl.DataFrame,
    *,
    gamma: float,
    rbi_per_run_ratio: float,
) -> pl.DataFrame:
    seq_cols = (
        ["game_id", "event_seq", "team"]
        if "event_seq" in batter_preds_df.columns
        else ["game_id", "team"]
    )
    raw_runs_col = "_raw_proj_runs" if "_raw_proj_runs" in batter_preds_df.columns else "proj_runs"
    raw_rbi_col = "_raw_proj_rbi" if "_raw_proj_rbi" in batter_preds_df.columns else "proj_rbi"

    raw_team_runs_sum = pl.col(raw_runs_col).sum().over(seq_cols)
    safe_runs_denom = pl.when(raw_team_runs_sum > 1e-6).then(raw_team_runs_sum).otherwise(1.0)
    target_runs = (
        pl.col("stage1_team_expected_runs").fill_null(4.35).clip(lower_bound=0.50)
        if "stage1_team_expected_runs" in batter_preds_df.columns
        else pl.lit(4.35, dtype=pl.Float64)
    )
    runs_scale = (target_runs / safe_runs_denom).pow(gamma)

    raw_team_rbi_sum = pl.col(raw_rbi_col).sum().over(seq_cols)
    safe_rbi_denom = pl.when(raw_team_rbi_sum > 1e-6).then(raw_team_rbi_sum).otherwise(1.0)
    rbi_scale = ((target_runs * rbi_per_run_ratio) / safe_rbi_denom).pow(gamma)

    # Also gently scale total bases and hits by `runs_scale ** 0.45` so scoring environment
    # shifts propagate monotonically across offensive counting stats
    tb_scale = runs_scale.pow(0.45)
    raw_tb_col = "_raw_proj_tb" if "_raw_proj_tb" in batter_preds_df.columns else "proj_total_bases"

    reconciled_tb = (pl.col(raw_tb_col) * tb_scale).clip(lower_bound=0.0)
    reconciled_batters = batter_preds_df.with_columns(
        (pl.col(raw_runs_col) * runs_scale).clip(lower_bound=0.0).alias("proj_runs"),
        (pl.col(raw_rbi_col) * rbi_scale).clip(lower_bound=0.0).alias("proj_rbi"),
        reconciled_tb.alias("proj_total_bases"),
    )
    prob_2tb = [
        _poisson_tail_prob(float(tb) * 0.78, 2)
        for tb in reconciled_batters["proj_total_bases"].to_list()
    ]
    return reconciled_batters.with_columns(pl.Series("prob_2plus_tb", prob_2tb, dtype=pl.Float64))


def _reconcile_pitchers(pitcher_preds_df: pl.DataFrame, *, gamma: float) -> pl.DataFrame:
    raw_er_col = "_raw_proj_er" if "_raw_proj_er" in pitcher_preds_df.columns else "proj_er"
    opp_runs = (
        pl.col("stage1_opp_expected_runs").fill_null(4.35).clip(lower_bound=0.50)
        if "stage1_opp_expected_runs" in pitcher_preds_df.columns
        else pl.lit(4.35, dtype=pl.Float64)
    )
    sp_share = (pl.col("proj_outs_pitched").clip(6.0, 27.0) / 27.0) * 0.91
    target_sp_er = (opp_runs * sp_share).clip(lower_bound=0.25)
    safe_er = pl.when(pl.col(raw_er_col) > 1e-6).then(pl.col(raw_er_col)).otherwise(1.0)
    er_scale = (target_sp_er / safe_er).pow(gamma)
    rec_er = (pl.col(raw_er_col) * er_scale).clip(lower_bound=0.0)

    reconciled_pitchers = pitcher_preds_df.with_columns(rec_er.alias("proj_er"))
    qs_probs: list[float] = []
    for r in reconciled_pitchers.iter_rows(named=True):
        outs_p = float(r["proj_outs_pitched"])
        er_p = float(r["proj_er"])
        p_reach_18 = 1.0 / (1.0 + math.exp(-0.55 * (outs_p - 16.8)))
        p_er_le_3 = _poisson_cdf(er_p, 3)
        qs_probs.append(float(min(max(p_reach_18 * p_er_le_3, 0.01), 0.95)))
    return reconciled_pitchers.with_columns(
        pl.Series("prob_quality_start", qs_probs, dtype=pl.Float64)
    )


def reconcile_baseball_stage2_projections(
    batter_preds_df: pl.DataFrame,
    pitcher_preds_df: pl.DataFrame | None = None,
    *,
    gamma: float = 0.50,
    rbi_per_run_ratio: float = 0.94,
) -> tuple[pl.DataFrame, pl.DataFrame | None]:
    """Soft-scale batter `proj_runs`/`proj_rbi` and pitcher `proj_er` toward Stage 1 team runs.

    Formula:
        `mu_reconciled = mu_raw * (lambda_stage1 / sum(mu_raw)) ** gamma`
    """
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must be in [0.0, 1.0], got {gamma}.")

    reconciled_batters = batter_preds_df
    if not batter_preds_df.is_empty():
        reconciled_batters = _reconcile_batters(
            batter_preds_df, gamma=gamma, rbi_per_run_ratio=rbi_per_run_ratio
        )

    reconciled_pitchers = pitcher_preds_df
    if pitcher_preds_df is not None and not pitcher_preds_df.is_empty():
        reconciled_pitchers = _reconcile_pitchers(pitcher_preds_df, gamma=gamma)

    return reconciled_batters, reconciled_pitchers
