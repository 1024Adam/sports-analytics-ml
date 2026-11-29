"""Play-by-play / stats driven Silver log builders (team, QB, player, snap).

Split out of `ingestion/reconciler/reconciler.py`, which re-exports every public builder here. All
builders are pure frame transforms; persistence lives in `FootballSilverReconciler`.
"""

from __future__ import annotations

import polars as pl

from sports_ml.core.data.frames import cast_to_schema as _cast_to_schema
from sports_ml.sports.football.constants import (
    SILVER_FOOTBALL_PLAYER_LOGS_SCHEMA,
    SILVER_FOOTBALL_QB_LOGS_SCHEMA,
    SILVER_FOOTBALL_SNAP_LOGS_SCHEMA,
    SILVER_FOOTBALL_TEAM_LOGS_SCHEMA,
    normalize_football_team,
)
from sports_ml.sports.football.ingestion.lineups import derive_starting_qbs_from_pbp
from sports_ml.sports.football.ingestion.pbp_aggregates import (
    aggregate_filtered_offense,
    aggregate_player_pbp_usage,
)
from sports_ml.sports.football.ingestion.reconciler.games import (
    _first_present,
    _gsis_or_none,
    _team_game_lookup,
    _with_canonical_game_id,
)


def build_team_game_logs(pbp_df: pl.DataFrame, games_df: pl.DataFrame) -> pl.DataFrame:
    """Aggregate play-by-play into one Silver row per team-game (raw totals, no filters)."""
    if pbp_df.is_empty() or games_df.is_empty():
        return pl.DataFrame(schema=SILVER_FOOTBALL_TEAM_LOGS_SCHEMA)
    pbp = _with_canonical_game_id(pbp_df).with_columns(
        pl.col("posteam").map_elements(normalize_football_team, return_dtype=pl.Utf8),
        pl.col("penalty_team").map_elements(normalize_football_team, return_dtype=pl.Utf8),
    )

    scrimmage = pbp.filter(
        pl.col("posteam").is_not_null() & pl.col("play_type").is_in(["pass", "run"])
    )
    offense = scrimmage.group_by("_gid", "posteam").agg(
        pl.len().alias("off_plays"),
        (pl.col("qb_dropback") == 1).sum().alias("off_dropbacks"),
        (pl.col("rush") == 1).sum().alias("off_rushes"),
        pl.col("epa").sum().alias("off_epa_total"),
        pl.col("epa").filter(pl.col("pass") == 1).sum().alias("off_pass_epa_total"),
        pl.col("epa").filter(pl.col("rush") == 1).sum().alias("off_rush_epa_total"),
        (pl.col("success") == 1).sum().alias("off_success_plays"),
        pl.col("yards_gained").sum().alias("off_yards"),
        ((pl.col("interception") == 1) | (pl.col("fumble_lost") == 1)).sum().alias("off_turnovers"),
        (pl.col("sack") == 1).sum().alias("off_sacks_taken"),
    )
    penalties = (
        pbp.filter((pl.col("penalty") == 1) & pl.col("penalty_team").is_not_null())
        .group_by("_gid", "penalty_team")
        .agg(pl.len().alias("penalties"), pl.col("penalty_yards").sum().alias("penalty_yards"))
        .rename({"penalty_team": "posteam"})
    )
    drive_seconds = (
        pbp.filter(
            pl.col("posteam").is_not_null()
            & pl.col("drive").is_not_null()
            & pl.col("drive_time_of_possession").is_not_null()
        )
        .group_by("_gid", "posteam", "drive")
        .agg(pl.col("drive_time_of_possession").first().alias("_top"))
        .with_columns(
            (
                pl.col("_top").str.split(":").list.get(0).cast(pl.Int32, strict=False) * 60
                + pl.col("_top").str.split(":").list.get(1).cast(pl.Int32, strict=False)
            ).alias("_secs")
        )
        .group_by("_gid", "posteam")
        .agg(pl.col("_secs").sum().alias("time_of_possession_s"))
    )
    filtered = aggregate_filtered_offense(pbp)
    stats = (
        offense.join(filtered, on=["_gid", "posteam"], how="left")
        .join(penalties, on=["_gid", "posteam"], how="left")
        .join(drive_seconds, on=["_gid", "posteam"], how="left")
        .rename({"_gid": "game_id", "posteam": "team"})
    )
    opp_cols = {
        "off_plays": "def_plays",
        "off_epa_total": "def_epa_total",
        "off_success_plays": "def_success_plays",
        "off_yards": "def_yards",
        "off_turnovers": "def_takeaways",
        "off_sacks_taken": "def_sacks",
    }

    lookup = _team_game_lookup(games_df)
    joined = lookup.join(stats, on=["game_id", "team"], how="inner")
    opp = stats.select(
        "game_id",
        pl.col("team").alias("opponent"),
        *[pl.col(src).alias(dst) for src, dst in opp_cols.items()],
    )
    out = joined.join(opp, on=["game_id", "opponent"], how="left").with_columns(
        pl.lit("NFL").alias("league"),
        pl.col("penalties").fill_null(0),
        pl.col("penalty_yards").fill_null(0),
    )
    return _cast_to_schema(out, SILVER_FOOTBALL_TEAM_LOGS_SCHEMA).sort(
        "start_time_utc", "event_seq", "game_id", "team"
    )


def build_qb_game_logs(pbp_df: pl.DataFrame, games_df: pl.DataFrame) -> pl.DataFrame:
    """Aggregate dropback-level play-by-play into one Silver row per `(game, team, QB)`."""
    if pbp_df.is_empty() or games_df.is_empty():
        return pl.DataFrame(schema=SILVER_FOOTBALL_QB_LOGS_SCHEMA)
    starters = derive_starting_qbs_from_pbp(pbp_df).select(
        pl.col("nflverse_game_id").alias("game_id"),
        pl.col("team").map_elements(normalize_football_team, return_dtype=pl.Utf8),
        pl.col("gsis_id").alias("starter_gsis"),
    )
    pbp = _with_canonical_game_id(pbp_df).with_columns(
        pl.col("posteam").map_elements(normalize_football_team, return_dtype=pl.Utf8)
    )
    dropbacks = pbp.filter(
        (pl.col("qb_dropback") == 1) & pl.col("posteam").is_not_null() & pl.col("id").is_not_null()
    )
    qb = dropbacks.group_by("_gid", "posteam", "id").agg(
        pl.len().alias("dropbacks"),
        (pl.col("pass_attempt") == 1).sum().alias("pass_attempts"),
        pl.col("epa").sum().alias("qb_epa_total"),
        pl.col("cpoe").sum().alias("cpoe_total"),
        pl.col("cpoe").count().alias("cpoe_plays"),
        (pl.col("sack") == 1).sum().alias("sacks"),
        pl.col("air_yards").sum().alias("air_yards_total"),
        (pl.col("qb_scramble") == 1).sum().alias("scrambles"),
    )
    qb_rushes = (
        pbp.filter(
            (pl.col("play_type") == "run")
            & (pl.col("qb_dropback").fill_null(0) != 1)
            & pl.col("posteam").is_not_null()
            & pl.col("id").is_not_null()
        )
        .group_by("_gid", "posteam", "id")
        .agg(
            pl.len().alias("rush_attempts"),
            pl.col("epa").sum().alias("rush_epa_total"),
        )
    )
    qb = qb.join(qb_rushes, on=["_gid", "posteam", "id"], how="left").with_columns(
        pl.col("rush_attempts").fill_null(0), pl.col("rush_epa_total").fill_null(0.0)
    )
    starter_ids = _with_canonical_game_id(starters).select(
        pl.col("_gid").alias("game_id"), "team", "starter_gsis"
    )
    qb = (
        qb.rename({"_gid": "game_id", "posteam": "team", "id": "gsis_id"})
        .join(starter_ids, on=["game_id", "team"], how="left")
        .with_columns(
            (pl.col("gsis_id") == pl.col("starter_gsis")).alias("is_starter"),
            pl.col("gsis_id").map_elements(_gsis_or_none, return_dtype=pl.Int64).alias("qb_id"),
        )
        .filter(pl.col("qb_id").is_not_null())
    )
    lookup = _team_game_lookup(games_df).select(
        "game_id",
        "event_seq",
        "game_date",
        "start_time_utc",
        "season",
        "season_type",
        "week",
        "team",
        "opponent",
    )
    out = qb.join(lookup, on=["game_id", "team"], how="inner")
    return _cast_to_schema(out, SILVER_FOOTBALL_QB_LOGS_SCHEMA).sort(
        "start_time_utc", "event_seq", "game_id", "team", "qb_id"
    )


def build_player_game_logs(
    player_stats_df: pl.DataFrame,
    games_df: pl.DataFrame,
    *,
    snap_counts_df: pl.DataFrame | None = None,
    players_df: pl.DataFrame | None = None,
    pbp_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Build Silver player-game rows from weekly stats (+ snap share and play-level usage)."""
    if player_stats_df.is_empty() or games_df.is_empty():
        return pl.DataFrame(schema=SILVER_FOOTBALL_PLAYER_LOGS_SCHEMA)
    stats = player_stats_df.select(
        pl.col("season").cast(pl.Int32),
        pl.col("week").cast(pl.Int16),
        _first_present(player_stats_df, "recent_team", "team")
        .map_elements(normalize_football_team, return_dtype=pl.Utf8)
        .alias("team"),
        _first_present(player_stats_df, "player_id")
        .map_elements(_gsis_or_none, return_dtype=pl.Int64)
        .alias("player_id"),
        _first_present(player_stats_df, "player_display_name", "player_name").alias("player_name"),
        _first_present(player_stats_df, "position").alias("position"),
        _first_present(player_stats_df, "attempts").alias("pass_attempts"),
        _first_present(player_stats_df, "completions").alias("completions"),
        _first_present(player_stats_df, "passing_air_yards").alias("pass_air_yards"),
        _first_present(player_stats_df, "receiving_air_yards").alias("rec_air_yards"),
        _first_present(player_stats_df, "passing_yards").alias("pass_yards"),
        _first_present(player_stats_df, "passing_tds").alias("pass_tds"),
        _first_present(player_stats_df, "passing_interceptions", "interceptions").alias(
            "interceptions"
        ),
        _first_present(player_stats_df, "carries").alias("carries"),
        _first_present(player_stats_df, "rushing_yards").alias("rush_yards"),
        _first_present(player_stats_df, "rushing_tds").alias("rush_tds"),
        _first_present(player_stats_df, "targets").alias("targets"),
        _first_present(player_stats_df, "receptions").alias("receptions"),
        _first_present(player_stats_df, "receiving_yards").alias("rec_yards"),
        _first_present(player_stats_df, "receiving_tds").alias("rec_tds"),
    ).filter(pl.col("player_id").is_not_null())

    lookup = (
        _team_game_lookup(games_df)
        .select(
            "game_id",
            "event_seq",
            "game_date",
            "start_time_utc",
            "season",
            "season_type",
            "week",
            "team",
            "opponent",
        )
        .with_columns(pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int16))
    )
    out = stats.join(lookup, on=["season", "week", "team"], how="inner")

    snaps = _snap_share_frame(snap_counts_df, players_df)
    if snaps is not None:
        out = out.join(snaps, on=["game_id", "player_id"], how="left")
    else:
        out = out.with_columns(
            pl.lit(None, dtype=pl.Int16).alias("snaps"),
            pl.lit(None, dtype=pl.Float64).alias("snap_share"),
        )
    usage = _player_pbp_usage_frame(pbp_df)
    if usage is not None:
        out = out.join(usage, on=["game_id", "player_id"], how="left")
        out = out.with_columns(pl.col("rz_targets", "rz_carries", "gl_carries").fill_null(0))
    out = out.with_columns(
        pl.when(pl.col("snap_share").is_not_null())
        .then(pl.col("snap_share") >= 0.5)
        .otherwise(None)
        .alias("is_starter")
    )
    return _cast_to_schema(out, SILVER_FOOTBALL_PLAYER_LOGS_SCHEMA).sort(
        "start_time_utc", "event_seq", "game_id", "team", "player_id"
    )


def _player_pbp_usage_frame(pbp_df: pl.DataFrame | None) -> pl.DataFrame | None:
    if pbp_df is None or pbp_df.is_empty():
        return None
    usage = aggregate_player_pbp_usage(_with_canonical_game_id(pbp_df))
    if usage.is_empty():
        return None
    return usage.select(
        pl.col("_gid").alias("game_id"),
        pl.col("gsis_id").map_elements(_gsis_or_none, return_dtype=pl.Int64).alias("player_id"),
        "rz_targets",
        "rz_carries",
        "gl_carries",
    ).filter(pl.col("player_id").is_not_null())


def _snap_share_frame(
    snap_counts_df: pl.DataFrame | None, players_df: pl.DataFrame | None
) -> pl.DataFrame | None:
    if snap_counts_df is None or snap_counts_df.is_empty():
        return None
    if players_df is None or "pfr_id" not in players_df.columns:
        return None
    crosswalk = (
        players_df.select(pl.col("pfr_id"), pl.col("gsis_id"))
        .drop_nulls()
        .unique(subset=["pfr_id"], keep="first", maintain_order=True)
    )
    snaps = _with_canonical_game_id(snap_counts_df).join(
        crosswalk, left_on="pfr_player_id", right_on="pfr_id", how="inner"
    )
    return (
        snaps.select(
            pl.col("_gid").alias("game_id"),
            pl.col("gsis_id").map_elements(_gsis_or_none, return_dtype=pl.Int64).alias("player_id"),
            pl.col("offense_snaps").cast(pl.Int16).alias("snaps"),
            pl.col("offense_pct").cast(pl.Float64).alias("snap_share"),
        )
        .filter(pl.col("player_id").is_not_null())
        .unique(subset=["game_id", "player_id"], keep="last", maintain_order=True)
    )


def build_snap_game_logs(
    snap_counts_df: pl.DataFrame | None,
    players_df: pl.DataFrame | None,
    games_df: pl.DataFrame,
) -> pl.DataFrame:
    """Build all-position offensive/defensive snap shares per `(game_id, player_id)`.

    Unlike `player_game_logs` (stat-sheet players only), this keeps linemen, linebackers and
    defensive backs so position-group availability can be weighted by prior snap share.
    """
    empty = pl.DataFrame(schema=SILVER_FOOTBALL_SNAP_LOGS_SCHEMA)
    if snap_counts_df is None or snap_counts_df.is_empty() or games_df.is_empty():
        return empty
    if players_df is None or "pfr_id" not in players_df.columns:
        return empty
    crosswalk = (
        players_df.select(pl.col("pfr_id"), pl.col("gsis_id"))
        .drop_nulls()
        .unique(subset=["pfr_id"], keep="first", maintain_order=True)
    )
    games = games_df.select("game_id", "event_seq", "start_time_utc", "season", "week")
    snaps = (
        _with_canonical_game_id(snap_counts_df)
        .join(crosswalk, left_on="pfr_player_id", right_on="pfr_id", how="inner")
        .select(
            pl.col("_gid").alias("game_id"),
            pl.col("team")
            .map_elements(normalize_football_team, return_dtype=pl.Utf8)
            .alias("team"),
            pl.col("gsis_id").map_elements(_gsis_or_none, return_dtype=pl.Int64).alias("player_id"),
            pl.col("position").cast(pl.Utf8).str.to_uppercase().alias("position"),
            pl.col("offense_snaps").cast(pl.Int16, strict=False).alias("offense_snaps"),
            pl.col("offense_pct").cast(pl.Float64, strict=False).alias("offense_pct"),
            pl.col("defense_snaps").cast(pl.Int16, strict=False).alias("defense_snaps"),
            pl.col("defense_pct").cast(pl.Float64, strict=False).alias("defense_pct"),
        )
        .filter(pl.col("player_id").is_not_null())
        .join(games, on="game_id", how="inner")
        .unique(subset=["game_id", "team", "player_id"], keep="last", maintain_order=True)
    )
    return snaps
