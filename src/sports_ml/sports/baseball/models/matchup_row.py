"""Synthesized pre-game Stage 1 feature row for unscheduled matchups (`models/matchup_row.py`)."""

from __future__ import annotations

from datetime import date

import polars as pl

from sports_ml.core.features.ratings import (
    compute_elo_1x2_probabilities,
    compute_elo_win_probability,
)
from sports_ml.sports.baseball.constants import (
    BaseballLeague,
    get_ballpark_metadata,
    get_league_sabermetric_priors,
)


def synthesize_matchup_row_if_missing(
    stage1_df: pl.DataFrame,
    home_code: str,
    away_code: str,
    game_date: date,
    league: BaseballLeague,
    event_seq: int = 1,
) -> pl.DataFrame:
    """Return the exact scheduled Stage 1 row, else a row from each club's latest known form."""
    exact = stage1_df.filter(
        (pl.col("game_date") == game_date)
        & (pl.col("home_team") == home_code)
        & (pl.col("away_team") == away_code)
        & (pl.col("event_seq") == event_seq)
    )
    if not exact.is_empty():
        return exact.tail(1)

    def _latest_val(t_code: str, col_suffix: str, default_val: float) -> float:
        t_rows = stage1_df.filter((pl.col("home_team") == t_code) | (pl.col("away_team") == t_code))
        if t_rows.is_empty():
            return default_val
        last_r = t_rows.row(-1, named=True)
        side = "home" if last_r["home_team"] == t_code else "away"
        if col_suffix == "elo":
            val = last_r.get(f"elo_{side}_post") or last_r.get(f"elo_{side}_pre")
            return float(val) if val is not None else default_val
        val = last_r.get(f"{side}_{col_suffix}")
        return float(val) if val is not None else default_val

    lg_priors = get_league_sabermetric_priors(league)
    park = get_ballpark_metadata(home_code)
    v_rf = float(park.run_factor) if park else 1.0
    v_hr = float(0.5 * (park.hr_factor_lhb + park.hr_factor_rhb)) if park else 1.0
    is_dome = 1.0 if (park and park.is_dome_or_retractable) else 0.0

    elo_h = _latest_val(home_code, "elo", 1500.0)
    elo_a = _latest_val(away_code, "elo", 1500.0)
    hfa = 26.0 if league == "NPB" else 24.0
    elo_diff = elo_h + hfa - elo_a
    if league == "NPB":
        p_h_elo, p_d_elo, p_a_elo = compute_elo_1x2_probabilities(elo_diff, draw_param=0.032)
    else:
        p_h_elo = compute_elo_win_probability(elo_diff)
        p_d_elo = 0.0
        p_a_elo = 1.0 - p_h_elo

    h_sp_xfip = _latest_val(home_code, "sp_xfip_shrunk", lg_priors.lg_sp_xfip)
    a_sp_xfip = _latest_val(away_code, "sp_xfip_shrunk", lg_priors.lg_sp_xfip)
    h_woba = _latest_val(home_code, "lineup_platoon_woba", lg_priors.lg_woba)
    a_woba = _latest_val(away_code, "lineup_platoon_woba", lg_priors.lg_woba)
    h_bp_xfip = _latest_val(home_code, "bp_xfip_shrunk", lg_priors.lg_bp_xfip)
    a_bp_xfip = _latest_val(away_code, "bp_xfip_shrunk", lg_priors.lg_bp_xfip)

    latest_row = stage1_df.tail(1)
    synth_id = int(f"{game_date.year}9999{event_seq}")
    return latest_row.with_columns(
        pl.lit(synth_id, dtype=pl.Int64).alias("game_id"),
        pl.lit(synth_id, dtype=pl.Int64).alias("event_id"),
        pl.lit(event_seq, dtype=pl.Int32).alias("event_seq"),
        pl.lit(league, dtype=pl.Utf8).alias("league"),
        pl.lit(game_date, dtype=pl.Date).alias("game_date"),
        pl.lit(home_code, dtype=pl.Utf8).alias("home_team"),
        pl.lit(away_code, dtype=pl.Utf8).alias("away_team"),
        pl.lit(elo_h, dtype=pl.Float64).alias("elo_home_pre"),
        pl.lit(elo_a, dtype=pl.Float64).alias("elo_away_pre"),
        pl.lit(elo_diff, dtype=pl.Float64).alias("diff_elo_pre"),
        pl.lit(p_h_elo, dtype=pl.Float64).alias("elo_home_win_prob"),
        pl.lit(p_d_elo, dtype=pl.Float64).alias("elo_draw_prob"),
        pl.lit(p_a_elo, dtype=pl.Float64).alias("elo_away_win_prob"),
        pl.lit(h_sp_xfip, dtype=pl.Float64).alias("home_sp_xfip_shrunk"),
        pl.lit(a_sp_xfip, dtype=pl.Float64).alias("away_sp_xfip_shrunk"),
        pl.lit(a_sp_xfip - h_sp_xfip, dtype=pl.Float64).alias("diff_sp_xfip_edge"),
        pl.lit(h_bp_xfip, dtype=pl.Float64).alias("home_bp_xfip_shrunk"),
        pl.lit(a_bp_xfip, dtype=pl.Float64).alias("away_bp_xfip_shrunk"),
        pl.lit(a_bp_xfip - h_bp_xfip, dtype=pl.Float64).alias("diff_bp_xfip_edge"),
        pl.lit(h_woba, dtype=pl.Float64).alias("home_lineup_platoon_woba"),
        pl.lit(a_woba, dtype=pl.Float64).alias("away_lineup_platoon_woba"),
        pl.lit(h_woba - a_woba, dtype=pl.Float64).alias("diff_lineup_platoon_woba"),
        pl.lit(v_rf, dtype=pl.Float64).alias("venue_run_factor"),
        pl.lit(v_hr, dtype=pl.Float64).alias("venue_hr_factor_matchup"),
        pl.lit(is_dome, dtype=pl.Float64).alias("is_dome_flag"),
    )
