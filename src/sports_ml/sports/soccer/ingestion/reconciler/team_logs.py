"""Pure-frame steps for building Silver team match logs (`reconciler/team_logs.py`)."""

from __future__ import annotations

import polars as pl

from sports_ml.sports.soccer.constants import normalize_soccer_club


def build_final_team_rows(final_matches: pl.DataFrame) -> pl.DataFrame:
    """Synthesize one home and one away team row per completed match."""
    home_base = final_matches.select(
        pl.col("match_id").cast(pl.Int64),
        pl.col("match_date").cast(pl.Date),
        pl.col("start_time_utc").dt.cast_time_unit("us"),
        pl.col("season").cast(pl.Int32),
        pl.col("home_team").map_elements(normalize_soccer_club, return_dtype=pl.Utf8).alias("team"),
        pl.col("away_team")
        .map_elements(normalize_soccer_club, return_dtype=pl.Utf8)
        .alias("opponent"),
        pl.lit(True).alias("is_home"),
        pl.col("home_goals").cast(pl.Int16).alias("goals_for"),
        pl.col("away_goals").cast(pl.Int16).alias("goals_against"),
    )
    away_base = final_matches.select(
        pl.col("match_id").cast(pl.Int64),
        pl.col("match_date").cast(pl.Date),
        pl.col("start_time_utc").dt.cast_time_unit("us"),
        pl.col("season").cast(pl.Int32),
        pl.col("away_team").map_elements(normalize_soccer_club, return_dtype=pl.Utf8).alias("team"),
        pl.col("home_team")
        .map_elements(normalize_soccer_club, return_dtype=pl.Utf8)
        .alias("opponent"),
        pl.lit(False).alias("is_home"),
        pl.col("away_goals").cast(pl.Int16).alias("goals_for"),
        pl.col("home_goals").cast(pl.Int16).alias("goals_against"),
    )
    return pl.concat([home_base, away_base], how="vertical")


def join_football_data_boxscore(
    base: pl.DataFrame, football_data_box_df: pl.DataFrame | None
) -> pl.DataFrame:
    """Join Football-Data boxscore counts (if provided) and coalesce with synthetic fallbacks."""
    if football_data_box_df is not None and not football_data_box_df.is_empty():
        fd_norm = football_data_box_df.with_columns(
            pl.col("team").map_elements(normalize_soccer_club, return_dtype=pl.Utf8),
            pl.col("match_date").cast(pl.Date),
            pl.col("season").cast(pl.Int32),
        ).select(
            [
                "season",
                "match_date",
                "team",
                pl.col("shots_for").alias("_fd_shots_for"),
                pl.col("shots_against").alias("_fd_shots_against"),
                pl.col("sot_for").alias("_fd_sot_for"),
                pl.col("sot_against").alias("_fd_sot_against"),
                pl.col("corners_for").alias("_fd_corners_for"),
                pl.col("corners_against").alias("_fd_corners_against"),
                pl.col("fouls_for").alias("_fd_fouls_for"),
                pl.col("fouls_against").alias("_fd_fouls_against"),
                pl.col("yellow_cards").alias("_fd_yellow_cards"),
                pl.col("red_cards").alias("_fd_red_cards"),
            ]
        )
        base = base.join(fd_norm, on=["season", "match_date", "team"], how="left")
    else:
        base = base.with_columns(
            pl.lit(None, dtype=pl.Int16).alias("_fd_shots_for"),
            pl.lit(None, dtype=pl.Int16).alias("_fd_shots_against"),
            pl.lit(None, dtype=pl.Int16).alias("_fd_sot_for"),
            pl.lit(None, dtype=pl.Int16).alias("_fd_sot_against"),
            pl.lit(None, dtype=pl.Int16).alias("_fd_corners_for"),
            pl.lit(None, dtype=pl.Int16).alias("_fd_corners_against"),
            pl.lit(None, dtype=pl.Int16).alias("_fd_fouls_for"),
            pl.lit(None, dtype=pl.Int16).alias("_fd_fouls_against"),
            pl.lit(None, dtype=pl.Int16).alias("_fd_yellow_cards"),
            pl.lit(None, dtype=pl.Int16).alias("_fd_red_cards"),
        )

    return base.with_columns(
        pl.coalesce(
            [
                pl.col("_fd_shots_for"),
                (pl.col("goals_for") * 4 + 8).cast(pl.Int16),
            ]
        ).alias("shots_for"),
        pl.coalesce(
            [
                pl.col("_fd_shots_against"),
                (pl.col("goals_against") * 4 + 8).cast(pl.Int16),
            ]
        ).alias("shots_against"),
        pl.coalesce(
            [
                pl.col("_fd_sot_for"),
                (pl.col("goals_for") * 2 + 2).cast(pl.Int16),
            ]
        ).alias("sot_for"),
        pl.coalesce(
            [
                pl.col("_fd_sot_against"),
                (pl.col("goals_against") * 2 + 2).cast(pl.Int16),
            ]
        ).alias("sot_against"),
        pl.coalesce([pl.col("_fd_corners_for"), pl.lit(5, dtype=pl.Int16)]).alias("corners_for"),
        pl.coalesce([pl.col("_fd_corners_against"), pl.lit(5, dtype=pl.Int16)]).alias(
            "corners_against"
        ),
        pl.coalesce([pl.col("_fd_fouls_for"), pl.lit(11, dtype=pl.Int16)]).alias("fouls_for"),
        pl.coalesce([pl.col("_fd_fouls_against"), pl.lit(11, dtype=pl.Int16)]).alias(
            "fouls_against"
        ),
        pl.coalesce([pl.col("_fd_yellow_cards"), pl.lit(2, dtype=pl.Int16)]).alias("yellow_cards"),
        pl.coalesce([pl.col("_fd_red_cards"), pl.lit(0, dtype=pl.Int16)]).alias("red_cards"),
    )


def join_understat_team_metrics(
    base: pl.DataFrame, understat_teams_df: pl.DataFrame | None
) -> pl.DataFrame:
    """Join Understat shot-quality & pressing metrics (null placeholders when not provided)."""
    if understat_teams_df is not None and not understat_teams_df.is_empty():
        us_norm = understat_teams_df.with_columns(
            pl.col("team").map_elements(normalize_soccer_club, return_dtype=pl.Utf8),
            pl.col("match_date").cast(pl.Date),
            pl.col("season").cast(pl.Int32),
        ).select(
            [
                "season",
                "match_date",
                "team",
                pl.col("xgf").alias("_us_xgf"),
                pl.col("xga").alias("_us_xga"),
                pl.col("npxgf").alias("_us_npxgf"),
                pl.col("npxga").alias("_us_npxga"),
                pl.col("ppda").alias("_us_ppda"),
                pl.col("opp_ppda").alias("_us_opp_ppda"),
                pl.col("deep_completions").alias("_us_deep"),
                pl.col("opp_deep_completions").alias("_us_opp_deep"),
            ]
        )
        return base.join(us_norm, on=["season", "match_date", "team"], how="left")
    return base.with_columns(
        pl.lit(None, dtype=pl.Float64).alias("_us_xgf"),
        pl.lit(None, dtype=pl.Float64).alias("_us_xga"),
        pl.lit(None, dtype=pl.Float64).alias("_us_npxgf"),
        pl.lit(None, dtype=pl.Float64).alias("_us_npxga"),
        pl.lit(None, dtype=pl.Float64).alias("_us_ppda"),
        pl.lit(None, dtype=pl.Float64).alias("_us_opp_ppda"),
        pl.lit(None, dtype=pl.Int16).alias("_us_deep"),
        pl.lit(None, dtype=pl.Int16).alias("_us_opp_deep"),
    )


def enrich_team_rows_with_xg(base: pl.DataFrame) -> pl.DataFrame:
    """Coalesce Understat metrics with shot-based fallbacks when Understat lags post-match."""
    fallback_xgf = (
        pl.col("sot_for").cast(pl.Float64) * 0.24
        + (pl.col("shots_for") - pl.col("sot_for")).clip(lower_bound=0).cast(pl.Float64) * 0.05
    )
    fallback_xga = (
        pl.col("sot_against").cast(pl.Float64) * 0.24
        + (pl.col("shots_against") - pl.col("sot_against")).clip(lower_bound=0).cast(pl.Float64)
        * 0.05
    )

    return base.with_columns(
        pl.col("_us_xgf").is_not_null().alias("has_understat_xg"),
        pl.coalesce([pl.col("_us_xgf"), fallback_xgf]).alias("xgf"),
        pl.coalesce([pl.col("_us_xga"), fallback_xga]).alias("xga"),
        pl.coalesce([pl.col("_us_npxgf"), pl.col("_us_xgf"), fallback_xgf]).alias("npxgf"),
        pl.coalesce([pl.col("_us_npxga"), pl.col("_us_xga"), fallback_xga]).alias("npxga"),
        pl.coalesce([pl.col("_us_ppda"), pl.lit(11.5, dtype=pl.Float64)]).alias("ppda"),
        pl.coalesce([pl.col("_us_opp_ppda"), pl.lit(11.5, dtype=pl.Float64)]).alias("opp_ppda"),
        pl.coalesce([pl.col("_us_deep"), pl.lit(6, dtype=pl.Int16)]).alias("deep_completions"),
        pl.coalesce([pl.col("_us_opp_deep"), pl.lit(6, dtype=pl.Int16)]).alias(
            "opp_deep_completions"
        ),
    )
