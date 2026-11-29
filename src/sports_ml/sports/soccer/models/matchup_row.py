"""Synthesized Stage 1 feature row for fixtures absent from the Gold matrix (`matchup_row.py`)."""

from __future__ import annotations

from datetime import date

import polars as pl

from sports_ml.core.features.ratings import compute_elo_1x2_probabilities


def synthesize_matchup_row_if_missing(
    stage1_df: pl.DataFrame,
    home_code: str,
    away_code: str,
    match_date: date,
) -> pl.DataFrame:
    """Return the exact Gold row for the fixture, else a row synthesized from latest team state."""
    date_col = "match_date" if "match_date" in stage1_df.columns else "game_date"
    exact = stage1_df.filter(
        (pl.col(date_col) == match_date)
        & (pl.col("home_team") == home_code)
        & (pl.col("away_team") == away_code)
    )
    if not exact.is_empty():
        return exact.tail(1)

    def _latest_val(t_code: str, col_base: str, default_val: float) -> float:
        t_rows = stage1_df.filter((pl.col("home_team") == t_code) | (pl.col("away_team") == t_code))
        if t_rows.is_empty():
            return default_val
        last_r = t_rows.row(-1, named=True)
        side = "home" if last_r["home_team"] == t_code else "away"
        if col_base == "elo":
            val = last_r.get(f"elo_{side}_post") or last_r.get(f"elo_{side}_pre")
            return float(val) if val is not None else default_val
        val = last_r.get(f"{col_base}_{side}")
        return float(val) if val is not None else default_val

    elo_h = _latest_val(home_code, "elo", 1500.0)
    elo_a = _latest_val(away_code, "elo", 1500.0)
    elo_diff = elo_h + 48.0 - elo_a
    p_h_elo, p_d_elo, p_a_elo = compute_elo_1x2_probabilities(elo_diff, draw_param=0.26)

    npxgd_h = _latest_val(home_code, "npxgd_per_90_w10", 0.0)
    npxgd_a = _latest_val(away_code, "npxgd_per_90_w10", 0.0)
    npxgf_pct_h = _latest_val(home_code, "npxgf_pct_w10", 0.50)
    npxgf_pct_a = _latest_val(away_code, "npxgf_pct_w10", 0.50)
    ppda_h = _latest_val(home_code, "ppda_w10", 11.5)
    ppda_a = _latest_val(away_code, "ppda_w10", 11.5)
    deep_h = _latest_val(home_code, "deep_completions_per_90_w10", 6.5)
    deep_a = _latest_val(away_code, "deep_completions_per_90_w10", 6.5)
    gsaa_h = _latest_val(home_code, "gsaa_per_90_shrunk", 0.0)
    gsaa_a = _latest_val(away_code, "gsaa_per_90_shrunk", 0.0)
    fwd_h = _latest_val(home_code, "fwd_weighted_npxg_per_90", 0.36)
    fwd_a = _latest_val(away_code, "fwd_weighted_npxg_per_90", 0.36)
    mid_h = _latest_val(home_code, "mid_weighted_xg_chain_per_90", 0.52)
    mid_a = _latest_val(away_code, "mid_weighted_xg_chain_per_90", 0.52)

    latest_row = stage1_df.tail(1)
    synth_id = int(f"{match_date.year}99999")
    return latest_row.with_columns(
        pl.lit(synth_id, dtype=pl.Int64).alias("match_id"),
        pl.lit(synth_id, dtype=pl.Int64).alias("event_id"),
        pl.lit(match_date, dtype=pl.Date).alias("match_date"),
        pl.lit(home_code, dtype=pl.Utf8).alias("home_team"),
        pl.lit(away_code, dtype=pl.Utf8).alias("away_team"),
        pl.lit(elo_h, dtype=pl.Float64).alias("elo_home_pre"),
        pl.lit(elo_a, dtype=pl.Float64).alias("elo_away_pre"),
        pl.lit(elo_diff, dtype=pl.Float64).alias("elo_diff_pre"),
        pl.lit(p_h_elo, dtype=pl.Float64).alias("elo_home_win_prob"),
        pl.lit(p_d_elo, dtype=pl.Float64).alias("elo_draw_prob"),
        pl.lit(p_a_elo, dtype=pl.Float64).alias("elo_away_win_prob"),
        pl.lit(npxgd_h, dtype=pl.Float64).alias("npxgd_per_90_w10_home"),
        pl.lit(npxgd_a, dtype=pl.Float64).alias("npxgd_per_90_w10_away"),
        pl.lit(npxgd_h - npxgd_a, dtype=pl.Float64).alias("npxgd_per_90_w10_diff"),
        pl.lit(npxgf_pct_h, dtype=pl.Float64).alias("npxgf_pct_w10_home"),
        pl.lit(npxgf_pct_a, dtype=pl.Float64).alias("npxgf_pct_w10_away"),
        pl.lit(npxgf_pct_h - npxgf_pct_a, dtype=pl.Float64).alias("npxgf_pct_w10_diff"),
        pl.lit(ppda_h, dtype=pl.Float64).alias("ppda_w10_home"),
        pl.lit(ppda_a, dtype=pl.Float64).alias("ppda_w10_away"),
        pl.lit(ppda_a - ppda_h, dtype=pl.Float64).alias("pressing_intensity_diff"),
        pl.lit(deep_h, dtype=pl.Float64).alias("deep_completions_per_90_w10_home"),
        pl.lit(deep_a, dtype=pl.Float64).alias("deep_completions_per_90_w10_away"),
        pl.lit(deep_h - deep_a, dtype=pl.Float64).alias("deep_completions_per_90_w10_diff"),
        pl.lit(gsaa_h, dtype=pl.Float64).alias("gsaa_per_90_shrunk_home"),
        pl.lit(gsaa_a, dtype=pl.Float64).alias("gsaa_per_90_shrunk_away"),
        pl.lit(gsaa_h - gsaa_a, dtype=pl.Float64).alias("gk_gsaa_per_90_diff"),
        pl.lit(fwd_h, dtype=pl.Float64).alias("fwd_weighted_npxg_per_90_home"),
        pl.lit(fwd_a, dtype=pl.Float64).alias("fwd_weighted_npxg_per_90_away"),
        pl.lit(fwd_h - fwd_a, dtype=pl.Float64).alias("fwd_npxg_per_90_diff"),
        pl.lit(mid_h, dtype=pl.Float64).alias("mid_weighted_xg_chain_per_90_home"),
        pl.lit(mid_a, dtype=pl.Float64).alias("mid_weighted_xg_chain_per_90_away"),
        pl.lit(mid_h - mid_a, dtype=pl.Float64).alias("mid_xg_chain_per_90_diff"),
    )
