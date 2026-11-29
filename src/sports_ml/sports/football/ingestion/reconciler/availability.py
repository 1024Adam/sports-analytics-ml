"""As-of availability snapshot builder (injury report, depth chart, inactives).

Split out of `ingestion/reconciler/reconciler.py`, which re-exports `build_availability_snapshots`.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Final

import polars as pl

from sports_ml.core.data.frames import cast_to_schema as _cast_to_schema
from sports_ml.sports.football.constants import (
    SILVER_FOOTBALL_AVAILABILITY_SCHEMA,
    normalize_football_team,
)
from sports_ml.sports.football.ingestion.lineups import (
    SOURCE_DEPTH_CHART,
    SOURCE_INACTIVES,
    SOURCE_INJURY_REPORT,
    TIER1_CUTOFF_MINUTES,
)
from sports_ml.sports.football.ingestion.reconciler.games import (
    _first_present,
    _gsis_or_none,
    _team_game_lookup,
)

# Conservative as-of stamps for snapshots that lack a publication timestamp: a later stamp
# can only hide information from a prediction, never leak it.
UNTIMED_INJURY_REPORT_LEAD: Final[timedelta] = timedelta(hours=24)
UNTIMED_DEPTH_CHART_LEAD: Final[timedelta] = timedelta(days=2)


def _availability_rows(
    source: str,
    frame: pl.DataFrame,
    lookup: pl.DataFrame,
    *,
    team_col: str,
) -> pl.DataFrame:
    games = lookup.select("game_id", "season", "week", "team", "start_time_utc").with_columns(
        pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int16)
    )
    base = frame.select(
        pl.col("season").cast(pl.Int32),
        pl.col("week").cast(pl.Int16),
        pl.col(team_col).map_elements(normalize_football_team, return_dtype=pl.Utf8).alias("team"),
        pl.col("gsis_id").map_elements(_gsis_or_none, return_dtype=pl.Int64).alias("player_id"),
        _first_present(frame, "position", "depth_position").alias("position"),
        *[
            pl.col(c)
            for c in (
                "report_status",
                "practice_status",
                "date_modified",
                "depth_team",
                "dt",
                "formation",
            )
            if c in frame.columns
        ],
    ).filter(pl.col("player_id").is_not_null())
    return base.join(games, on=["season", "week", "team"], how="inner").with_columns(
        pl.lit(source).alias("source")
    )


def _normalize_depth_chart(depth_df: pl.DataFrame, lookup: pl.DataFrame) -> pl.DataFrame:
    """Map the 2025+ nflverse depth-chart layout onto the legacy `(season, week, club_code, ...)`.

    The newer feed has timestamped snapshots (`dt`, `team`, `pos_abb`, `pos_rank`) but no
    `season`/`week`; each snapshot is assigned to the team's next scheduled game at or after `dt`.
    """
    if "season" in depth_df.columns or not {"dt", "team", "pos_abb"} <= set(depth_df.columns):
        return depth_df
    snaps = (
        depth_df.with_columns(
            pl.col("dt")
            .cast(pl.Utf8)
            .str.to_datetime(time_zone="UTC", time_unit="us", strict=False)
            .alias("_dt"),
            pl.col("team")
            .map_elements(normalize_football_team, return_dtype=pl.Utf8)
            .alias("_team"),
        )
        .filter(pl.col("_dt").is_not_null() & pl.col("gsis_id").is_not_null())
        .sort("_dt")
    )
    games = lookup.select(
        pl.col("team").alias("_team"),
        pl.col("season"),
        pl.col("week"),
        pl.col("start_time_utc").alias("_next_kickoff"),
    ).sort("_next_kickoff")
    joined = snaps.join_asof(
        games,
        left_on="_dt",
        right_on="_next_kickoff",
        by="_team",
        strategy="forward",
        check_sortedness=False,
    ).filter(pl.col("season").is_not_null())
    return joined.select(
        pl.col("season"),
        pl.col("week"),
        pl.col("_team").alias("club_code"),
        pl.col("gsis_id"),
        pl.col("pos_abb").alias("position"),
        pl.col("pos_abb").alias("depth_position"),
        pl.col("pos_rank").cast(pl.Utf8).alias("depth_team"),
        pl.col("_dt").alias("dt"),
    )


def _injury_report_part(injuries_df: pl.DataFrame, lookup: pl.DataFrame) -> pl.DataFrame:
    inj = _availability_rows(SOURCE_INJURY_REPORT, injuries_df, lookup, team_col="team")
    if "date_modified" not in inj.columns:
        inj = inj.with_columns(pl.lit(None, dtype=pl.Datetime("us", "UTC")).alias("date_modified"))
    return inj.with_columns(
        pl.coalesce(
            pl.col("date_modified").cast(pl.Datetime("us", "UTC")),
            pl.col("start_time_utc") - UNTIMED_INJURY_REPORT_LEAD,
        ).alias("as_of_time_utc"),
        pl.col("report_status").str.strip_chars().replace("", None).alias("report_status"),
        pl.col("practice_status").str.strip_chars().replace("", None).alias("practice_status"),
        pl.lit(None, dtype=pl.Int8).alias("depth_rank"),
        pl.lit(False).alias("is_inactive"),
    )


def _depth_chart_part(depth_charts_df: pl.DataFrame, lookup: pl.DataFrame) -> pl.DataFrame:
    # Offense, defense and special teams are all kept: Milestone 27 weights position-group
    # availability (OL, pass rush, secondary) from the full depth chart.
    depth = _normalize_depth_chart(depth_charts_df, lookup)
    dc = _availability_rows(SOURCE_DEPTH_CHART, depth, lookup, team_col="club_code")
    as_of = pl.col("start_time_utc") - UNTIMED_DEPTH_CHART_LEAD
    if "dt" in dc.columns:
        as_of = pl.coalesce(pl.col("dt").cast(pl.Datetime("us", "UTC"), strict=False), as_of)
    return dc.with_columns(
        as_of.alias("as_of_time_utc"),
        pl.col("depth_team").cast(pl.Int8, strict=False).alias("depth_rank"),
        pl.lit(None, dtype=pl.Utf8).alias("report_status"),
        pl.lit(None, dtype=pl.Utf8).alias("practice_status"),
        pl.lit(False).alias("is_inactive"),
    )


def _inactives_part(inactive: pl.DataFrame, lookup: pl.DataFrame) -> pl.DataFrame:
    ina = _availability_rows(SOURCE_INACTIVES, inactive, lookup, team_col="team")
    return ina.with_columns(
        (pl.col("start_time_utc") - timedelta(minutes=TIER1_CUTOFF_MINUTES)).alias(
            "as_of_time_utc"
        ),
        pl.lit(None, dtype=pl.Utf8).alias("report_status"),
        pl.lit(None, dtype=pl.Utf8).alias("practice_status"),
        pl.lit(None, dtype=pl.Int8).alias("depth_rank"),
        pl.lit(True).alias("is_inactive"),
    )


def build_availability_snapshots(
    games_df: pl.DataFrame,
    *,
    injuries_df: pl.DataFrame | None = None,
    depth_charts_df: pl.DataFrame | None = None,
    weekly_rosters_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Build as-of availability snapshots (injury report, depth chart, official inactives)."""
    if games_df.is_empty():
        return pl.DataFrame(schema=SILVER_FOOTBALL_AVAILABILITY_SCHEMA)
    lookup = _team_game_lookup(games_df)
    parts: list[pl.DataFrame] = []

    if injuries_df is not None and not injuries_df.is_empty():
        parts.append(_injury_report_part(injuries_df, lookup))

    if depth_charts_df is not None and not depth_charts_df.is_empty():
        parts.append(_depth_chart_part(depth_charts_df, lookup))

    if weekly_rosters_df is not None and not weekly_rosters_df.is_empty():
        inactive = weekly_rosters_df.filter(pl.col("status") == "INA")
        if not inactive.is_empty():
            parts.append(_inactives_part(inactive, lookup))

    if not parts:
        return pl.DataFrame(schema=SILVER_FOOTBALL_AVAILABILITY_SCHEMA)
    combined = pl.concat([_cast_to_schema(p, SILVER_FOOTBALL_AVAILABILITY_SCHEMA) for p in parts])
    return combined.unique(
        subset=["game_id", "team", "player_id", "source", "as_of_time_utc"], keep="last"
    ).sort("as_of_time_utc", "game_id", "team", "source", "player_id")
