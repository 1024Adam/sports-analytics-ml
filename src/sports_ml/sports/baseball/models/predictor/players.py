"""Stage 2 player-projection staging for the baseball predictor (`predictor/players.py`)."""

from __future__ import annotations

from typing import Any

import polars as pl

from sports_ml.sports.baseball.ingestion.lineups import ResolvedBaseballTeamLineup
from sports_ml.sports.baseball.models.prediction_types import BaseballPlayerMatchupProjections
from sports_ml.sports.baseball.models.stage2.player import Stage2BaseballPlayerModel


def build_player_projections(
    stage2_model: Stage2BaseballPlayerModel | None,
    p_row: dict[str, Any],
    stage2_bat_df: pl.DataFrame,
    stage2_pit_df: pl.DataFrame,
    *,
    home_code: str,
    away_code: str,
    home_resolved: ResolvedBaseballTeamLineup,
    away_resolved: ResolvedBaseballTeamLineup,
    gid: int | None,
    event_seq: int,
) -> BaseballPlayerMatchupProjections:
    """Stage 2 projections for the active 1-9 batters and both starting pitchers."""
    if stage2_model is None or not stage2_model.is_fitted:
        raise ValueError(
            "Stage 2 player projections requested (--include-players), but the loaded "
            "model bundle was trained without --include-stage2."
        )

    exp_h_runs = float(p_row["expected_home_runs"])
    exp_a_runs = float(p_row["expected_away_runs"])
    p_h_win = float(p_row["home_win_prob"])
    p_a_win = float(p_row["away_win_prob"])

    home_bat_preds = team_batter_preds(
        stage2_model,
        stage2_bat_df,
        home_code,
        away_code,
        True,
        home_resolved.starting_batter_ids,
        exp_h_runs,
        p_h_win,
        gid=gid,
        event_seq=event_seq,
    )
    away_bat_preds = team_batter_preds(
        stage2_model,
        stage2_bat_df,
        away_code,
        home_code,
        False,
        away_resolved.starting_batter_ids,
        exp_a_runs,
        p_a_win,
        gid=gid,
        event_seq=event_seq,
    )

    sp_frames: list[pl.DataFrame] = []
    if not stage2_pit_df.is_empty():
        for t_code, opp_code, is_h, sp_id, opp_runs, win_p in (
            (
                away_code,
                home_code,
                False,
                away_resolved.starting_pitcher_id,
                exp_h_runs,
                p_a_win,
            ),
            (
                home_code,
                away_code,
                True,
                home_resolved.starting_pitcher_id,
                exp_a_runs,
                p_h_win,
            ),
        ):
            p_sub = stage2_pit_df.filter(pl.col("player_id") == sp_id).tail(1)
            if p_sub.is_empty():
                p_sub = stage2_pit_df.filter(pl.col("team") == t_code).tail(1)
            if not p_sub.is_empty():
                p_staged = p_sub.with_columns(
                    pl.lit(gid or 99999, dtype=pl.Int64).alias("game_id"),
                    pl.lit(event_seq, dtype=pl.Int32).alias("event_seq"),
                    pl.lit(t_code, dtype=pl.Utf8).alias("team"),
                    pl.lit(opp_code, dtype=pl.Utf8).alias("opponent"),
                    pl.lit(is_h, dtype=pl.Boolean).alias("is_home"),
                    pl.lit(1.0 if is_h else 0.0, dtype=pl.Float64).alias("is_home_flag"),
                    pl.lit(opp_runs, dtype=pl.Float64).alias("stage1_opp_expected_runs"),
                    pl.lit(win_p, dtype=pl.Float64).alias("stage1_team_win_prob"),
                )
                sp_frames.append(stage2_model.predict_pitchers(p_staged))

    sp_preds_df = pl.concat(sp_frames, how="vertical") if sp_frames else pl.DataFrame()
    return BaseballPlayerMatchupProjections(
        home_batters=home_bat_preds,
        away_batters=away_bat_preds,
        starting_pitchers=sp_preds_df,
    )


def team_batter_preds(
    stage2_model: Stage2BaseballPlayerModel,
    stage2_bat_df: pl.DataFrame,
    t_code: str,
    opp_code: str,
    is_home_flag: bool,
    resolved_lineup_ids: list[int],
    team_exp_runs: float,
    team_win_p: float,
    *,
    gid: int | None,
    event_seq: int,
) -> pl.DataFrame:
    """Stage 2 batter projections for a club's resolved 1-9 lineup (latest row per player)."""
    if stage2_bat_df.is_empty():
        return pl.DataFrame()
    t_hist = stage2_bat_df.filter(pl.col("team") == t_code)
    if t_hist.is_empty():
        return pl.DataFrame()
    latest_per_p = t_hist.unique(subset=["player_id"], keep="last", maintain_order=True)
    if resolved_lineup_ids:
        sub = latest_per_p.filter(pl.col("player_id").is_in(resolved_lineup_ids))
        if sub.height < 9:
            sub = latest_per_p.head(9)
    else:
        sub = latest_per_p.head(9)

    slots = list(range(1, sub.height + 1))
    staged = sub.with_columns(
        pl.lit(gid or 99999, dtype=pl.Int64).alias("game_id"),
        pl.lit(event_seq, dtype=pl.Int32).alias("event_seq"),
        pl.lit(t_code, dtype=pl.Utf8).alias("team"),
        pl.lit(opp_code, dtype=pl.Utf8).alias("opponent"),
        pl.lit(is_home_flag, dtype=pl.Boolean).alias("is_home"),
        pl.lit(1.0 if is_home_flag else 0.0, dtype=pl.Float64).alias("is_home_flag"),
        pl.lit(1.0, dtype=pl.Float64).alias("is_starter_flag"),
        pl.Series("batting_order_slot", slots, dtype=pl.Int8),
        pl.Series("batting_slot_num", [float(s) for s in slots], dtype=pl.Float64),
        pl.lit(team_exp_runs, dtype=pl.Float64).alias("stage1_team_expected_runs"),
        pl.lit(team_win_p, dtype=pl.Float64).alias("stage1_team_win_prob"),
    )
    return stage2_model.predict_batters(staged).sort("batting_order_slot")
