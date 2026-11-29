"""Reconciler joining FPL, Understat, and Football-Data into Silver Parquet.

Lives in `reconciler/reconciler.py`; produces `matches.parquet`, `team_match_logs.parquet`,
`outfield_match_logs.parquet`,
and `gk_match_logs.parquet` under `data/silver/soccer/` with graceful fallback
(`has_understat_xg = False`) when Understat lags post-match.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from sports_ml.core.data.frames import cast_to_schema as _cast_to_schema
from sports_ml.core.data.tables import locked_table_update, write_parquet_atomic
from sports_ml.sports.soccer.constants import (
    SILVER_CLUB_ALL_COMPETITIONS_SCHEDULE_SCHEMA,
    SILVER_GK_MATCH_LOGS_SCHEMA,
    SILVER_MATCHES_SCHEMA,
    SILVER_OUTFIELD_MATCH_LOGS_SCHEMA,
    SILVER_TEAM_MATCH_LOGS_SCHEMA,
    SILVER_TEAM_SHOT_MICRO_LOGS_SCHEMA,
    normalize_soccer_club,
)
from sports_ml.sports.soccer.ingestion.lineups import normalize_soccer_player_name
from sports_ml.sports.soccer.ingestion.non_league_fixtures import (
    build_epl_schedule_rows_from_matches,
    normalize_competition_type,
)
from sports_ml.sports.soccer.ingestion.reconciler.team_logs import (
    build_final_team_rows,
    enrich_team_rows_with_xg,
    join_football_data_boxscore,
    join_understat_team_metrics,
)


class SoccerSilverReconciler:
    """Reconciles FPL API, Understat, and Football-Data records into canonical Silver Parquet."""

    def __init__(self, silver_dir: Path) -> None:
        self.silver_dir = silver_dir
        self.silver_dir.mkdir(parents=True, exist_ok=True)

    @property
    def matches_path(self) -> Path:
        return self.silver_dir / "matches.parquet"

    @property
    def team_logs_path(self) -> Path:
        return self.silver_dir / "team_match_logs.parquet"

    @property
    def outfield_logs_path(self) -> Path:
        return self.silver_dir / "outfield_match_logs.parquet"

    @property
    def gk_logs_path(self) -> Path:
        return self.silver_dir / "gk_match_logs.parquet"

    @property
    def all_competitions_schedule_path(self) -> Path:
        return self.silver_dir / "club_all_competitions_schedule.parquet"

    @property
    def team_shot_micro_logs_path(self) -> Path:
        return self.silver_dir / "team_shot_micro_logs.parquet"

    @staticmethod
    def _upsert_frame(
        existing: pl.DataFrame | None,
        incoming: pl.DataFrame,
        *,
        unique_keys: list[str],
        sort_keys: list[str],
        schema: dict[str, pl.DataType],
    ) -> pl.DataFrame:
        incoming_typed = _cast_to_schema(incoming, schema)
        if existing is None or existing.is_empty():
            combined = incoming_typed
        elif incoming_typed.is_empty():
            combined = _cast_to_schema(existing, schema)
        else:
            combined = pl.concat(
                [_cast_to_schema(existing, schema), incoming_typed],
                how="vertical",
            )
        return combined.unique(subset=unique_keys, keep="last").sort(sort_keys)

    @locked_table_update("matches_path")
    def reconcile_matches(
        self,
        matches_df: pl.DataFrame,
        *,
        persist: bool = True,
    ) -> pl.DataFrame:
        """Normalize club tricodes, coalesce market odds, and upsert `matches.parquet`."""
        market_cols = [
            "market_home_decimal_odds",
            "market_draw_decimal_odds",
            "market_away_decimal_odds",
            "market_prob_home",
            "market_prob_draw",
            "market_prob_away",
            "market_overround",
        ]
        if matches_df.is_empty():
            normalized = pl.DataFrame(schema=SILVER_MATCHES_SCHEMA)
        else:
            normalized = _cast_to_schema(matches_df, SILVER_MATCHES_SCHEMA).with_columns(
                pl.col("home_team").map_elements(normalize_soccer_club, return_dtype=pl.Utf8),
                pl.col("away_team").map_elements(normalize_soccer_club, return_dtype=pl.Utf8),
            )

        existing = (
            _cast_to_schema(pl.read_parquet(self.matches_path), SILVER_MATCHES_SCHEMA)
            if self.matches_path.exists()
            else None
        )
        all_rows = (
            pl.concat([existing, normalized], how="vertical")
            if existing is not None and not existing.is_empty()
            else normalized
        )

        # Build a lookup of non-null market_* values by (season, match_date, home_team, away_team)
        # so FPL fixture upserts preserve Football-Data closing/opening market lines
        odds_source = all_rows.filter(pl.col("market_prob_home").is_not_null())
        merged = self._upsert_frame(
            existing,
            normalized,
            unique_keys=["match_id"],
            sort_keys=["match_date", "start_time_utc", "event_seq", "match_id"],
            schema=SILVER_MATCHES_SCHEMA,
        )
        if not odds_source.is_empty() and not merged.is_empty():
            odds_lookup = odds_source.select(
                [
                    "season",
                    "match_date",
                    "home_team",
                    "away_team",
                    *[pl.col(c).alias(f"_mkt_{c}") for c in market_cols],
                ]
            ).unique(subset=["season", "match_date", "home_team", "away_team"], keep="last")
            merged = (
                merged.join(
                    odds_lookup,
                    on=["season", "match_date", "home_team", "away_team"],
                    how="left",
                )
                .with_columns(
                    [pl.col(c).fill_null(pl.col(f"_mkt_{c}")).alias(c) for c in market_cols]
                )
                .drop([f"_mkt_{c}" for c in market_cols])
            )
            merged = _cast_to_schema(merged, SILVER_MATCHES_SCHEMA).sort(
                ["match_date", "start_time_utc", "event_seq", "match_id"]
            )

        if persist:
            write_parquet_atomic(merged, self.matches_path)
        return merged

    @locked_table_update("team_logs_path")
    def reconcile_team_match_logs(
        self,
        matches_df: pl.DataFrame,
        *,
        football_data_box_df: pl.DataFrame | None = None,
        understat_teams_df: pl.DataFrame | None = None,
        persist: bool = True,
    ) -> pl.DataFrame:
        """Build and upsert `team_match_logs.parquet` on `(match_id, team)`.

        Synthesizes 2 rows per completed `FINAL` match (Home & Away), enriches boxscore
        counts (`shots`, `sot`, `corners`, `fouls`, `cards`) from `football_data_box_df`,
        and joins `npxG`, `xG`, `PPDA`, and `deep_completions` from `understat_teams_df`.
        When Understat lags post-match, falls back gracefully with `has_understat_xg = False`.
        """
        final_matches = matches_df.filter(
            (pl.col("game_state") == "FINAL")
            & pl.col("home_goals").is_not_null()
            & pl.col("away_goals").is_not_null()
        )
        if final_matches.is_empty():
            existing = (
                pl.read_parquet(self.team_logs_path) if self.team_logs_path.exists() else None
            )
            return (
                _cast_to_schema(existing, SILVER_TEAM_MATCH_LOGS_SCHEMA)
                if existing is not None
                else pl.DataFrame(schema=SILVER_TEAM_MATCH_LOGS_SCHEMA)
            )

        base = build_final_team_rows(final_matches)
        base = join_football_data_boxscore(base, football_data_box_df)
        base = join_understat_team_metrics(base, understat_teams_df)
        enriched = enrich_team_rows_with_xg(base)

        existing = pl.read_parquet(self.team_logs_path) if self.team_logs_path.exists() else None
        merged = self._upsert_frame(
            existing,
            enriched,
            unique_keys=["match_id", "team"],
            sort_keys=["match_date", "start_time_utc", "match_id", "team"],
            schema=SILVER_TEAM_MATCH_LOGS_SCHEMA,
        )
        if persist:
            write_parquet_atomic(merged, self.team_logs_path)
        return merged

    @locked_table_update("outfield_logs_path")
    def reconcile_outfield_match_logs(
        self,
        fpl_outfield_df: pl.DataFrame,
        understat_players_df: pl.DataFrame | None = None,
        *,
        persist: bool = True,
    ) -> pl.DataFrame:
        """Join FPL outfield player logs with Understat shot/possession metrics and upsert."""
        if fpl_outfield_df.is_empty():
            existing = (
                pl.read_parquet(self.outfield_logs_path)
                if self.outfield_logs_path.exists()
                else None
            )
            return (
                _cast_to_schema(existing, SILVER_OUTFIELD_MATCH_LOGS_SCHEMA)
                if existing is not None
                else pl.DataFrame(schema=SILVER_OUTFIELD_MATCH_LOGS_SCHEMA)
            )

        working = fpl_outfield_df.with_columns(
            pl.col("team").map_elements(normalize_soccer_club, return_dtype=pl.Utf8),
            pl.col("opponent").map_elements(normalize_soccer_club, return_dtype=pl.Utf8),
            pl.col("player_name")
            .map_elements(normalize_soccer_player_name, return_dtype=pl.Utf8)
            .alias("_norm_name"),
        )

        if understat_players_df is not None and not understat_players_df.is_empty():
            us_norm = understat_players_df.with_columns(
                pl.col("team").map_elements(normalize_soccer_club, return_dtype=pl.Utf8),
                pl.col("match_date").cast(pl.Date),
                pl.col("season").cast(pl.Int32),
                pl.col("player_name")
                .map_elements(normalize_soccer_player_name, return_dtype=pl.Utf8)
                .alias("_norm_name"),
            ).select(
                [
                    "season",
                    "match_date",
                    "team",
                    "_norm_name",
                    pl.col("shots").alias("_us_shots"),
                    pl.col("sot").alias("_us_sot"),
                    pl.col("key_passes").alias("_us_key_passes"),
                    pl.col("xg").alias("_us_xg"),
                    pl.col("npxg").alias("_us_npxg"),
                    pl.col("xa").alias("_us_xa"),
                    pl.col("xg_chain").alias("_us_xg_chain"),
                    pl.col("xg_buildup").alias("_us_xg_buildup"),
                ]
            )
            working = working.join(
                us_norm,
                on=["season", "match_date", "team", "_norm_name"],
                how="left",
            ).with_columns(
                pl.coalesce([pl.col("_us_shots"), pl.col("shots")]).alias("shots"),
                pl.coalesce([pl.col("_us_sot"), pl.col("sot")]).alias("sot"),
                pl.coalesce([pl.col("_us_key_passes"), pl.col("key_passes")]).alias("key_passes"),
                pl.coalesce([pl.col("_us_xg"), pl.col("xg")]).alias("xg"),
                pl.coalesce([pl.col("_us_npxg"), pl.col("npxg")]).alias("npxg"),
                pl.coalesce([pl.col("_us_xa"), pl.col("xa")]).alias("xa"),
                pl.coalesce([pl.col("_us_xg_chain"), pl.col("xg_chain")]).alias("xg_chain"),
                pl.coalesce([pl.col("_us_xg_buildup"), pl.col("xg_buildup")]).alias("xg_buildup"),
            )

        existing = (
            pl.read_parquet(self.outfield_logs_path) if self.outfield_logs_path.exists() else None
        )
        merged = self._upsert_frame(
            existing,
            working,
            unique_keys=["match_id", "player_id"],
            sort_keys=["match_date", "start_time_utc", "match_id", "player_id"],
            schema=SILVER_OUTFIELD_MATCH_LOGS_SCHEMA,
        )
        if persist:
            write_parquet_atomic(merged, self.outfield_logs_path)
        return merged

    @locked_table_update("gk_logs_path")
    def reconcile_gk_match_logs(
        self,
        fpl_gk_df: pl.DataFrame,
        *,
        team_logs_df: pl.DataFrame | None = None,
        persist: bool = True,
    ) -> pl.DataFrame:
        """Enrich goalkeeper logs with opponent Understat `xGA` faced (`gsaa`) and upsert."""
        if fpl_gk_df.is_empty():
            existing = pl.read_parquet(self.gk_logs_path) if self.gk_logs_path.exists() else None
            return (
                _cast_to_schema(existing, SILVER_GK_MATCH_LOGS_SCHEMA)
                if existing is not None
                else pl.DataFrame(schema=SILVER_GK_MATCH_LOGS_SCHEMA)
            )

        working = fpl_gk_df.with_columns(
            pl.col("team").map_elements(normalize_soccer_club, return_dtype=pl.Utf8),
            pl.col("opponent").map_elements(normalize_soccer_club, return_dtype=pl.Utf8),
        )

        if team_logs_df is not None and not team_logs_df.is_empty():
            team_xga = team_logs_df.select(
                [
                    "match_id",
                    "team",
                    pl.col("xga").alias("_team_xga"),
                    pl.col("sot_against").alias("_team_sot_against"),
                ]
            )
            working = working.join(team_xga, on=["match_id", "team"], how="left").with_columns(
                pl.when(pl.col("_team_xga").is_not_null())
                .then(pl.col("_team_xga") * (pl.col("minutes") / 90.0).clip(0.0, 1.0))
                .otherwise(pl.col("xga_faced"))
                .alias("xga_faced"),
                pl.coalesce([pl.col("_team_sot_against"), pl.col("shots_on_target_against")]).alias(
                    "shots_on_target_against"
                ),
            )
            working = working.with_columns(
                (pl.col("xga_faced") - pl.col("goals_against").cast(pl.Float64)).alias("gsaa")
            )

        existing = pl.read_parquet(self.gk_logs_path) if self.gk_logs_path.exists() else None
        merged = self._upsert_frame(
            existing,
            working,
            unique_keys=["match_id", "player_id"],
            sort_keys=["match_date", "start_time_utc", "match_id", "player_id"],
            schema=SILVER_GK_MATCH_LOGS_SCHEMA,
        )
        if persist:
            write_parquet_atomic(merged, self.gk_logs_path)
        return merged

    @locked_table_update("all_competitions_schedule_path")
    def reconcile_all_competitions_schedule(
        self,
        non_league_df: pl.DataFrame,
        *,
        epl_matches_df: pl.DataFrame | None = None,
        persist: bool = True,
    ) -> pl.DataFrame:
        """Upsert EPL + UEFA/Cup fixtures into `club_all_competitions_schedule.parquet`."""
        frames: list[pl.DataFrame] = []
        if epl_matches_df is not None and not epl_matches_df.is_empty():
            frames.append(build_epl_schedule_rows_from_matches(epl_matches_df))
        if not non_league_df.is_empty():
            norm_nl = _cast_to_schema(
                non_league_df, SILVER_CLUB_ALL_COMPETITIONS_SCHEDULE_SCHEMA
            ).with_columns(
                pl.col("team").map_elements(normalize_soccer_club, return_dtype=pl.Utf8),
                pl.col("opponent").map_elements(normalize_soccer_club, return_dtype=pl.Utf8),
                pl.col("competition_type").map_elements(
                    normalize_competition_type, return_dtype=pl.Utf8
                ),
            )
            frames.append(norm_nl)

        incoming = (
            pl.concat(frames, how="vertical")
            if frames
            else pl.DataFrame(schema=SILVER_CLUB_ALL_COMPETITIONS_SCHEDULE_SCHEMA)
        )
        existing = (
            pl.read_parquet(self.all_competitions_schedule_path)
            if self.all_competitions_schedule_path.exists()
            else None
        )
        merged = self._upsert_frame(
            existing,
            incoming,
            unique_keys=["start_time_utc", "team", "competition_type"],
            sort_keys=["match_date", "start_time_utc", "team"],
            schema=SILVER_CLUB_ALL_COMPETITIONS_SCHEDULE_SCHEMA,
        )
        if persist:
            write_parquet_atomic(merged, self.all_competitions_schedule_path)
        return merged

    @locked_table_update("team_shot_micro_logs_path")
    def reconcile_team_shot_micro_logs(
        self,
        shot_micro_df: pl.DataFrame,
        *,
        persist: bool = True,
    ) -> pl.DataFrame:
        """Normalize club codes and upsert `team_shot_micro_logs.parquet` on `(match_id, team)`."""
        if shot_micro_df.is_empty():
            normalized = pl.DataFrame(schema=SILVER_TEAM_SHOT_MICRO_LOGS_SCHEMA)
        else:
            normalized = _cast_to_schema(
                shot_micro_df, SILVER_TEAM_SHOT_MICRO_LOGS_SCHEMA
            ).with_columns(
                pl.col("team").map_elements(normalize_soccer_club, return_dtype=pl.Utf8),
                pl.col("opponent").map_elements(normalize_soccer_club, return_dtype=pl.Utf8),
            )
        existing = (
            pl.read_parquet(self.team_shot_micro_logs_path)
            if self.team_shot_micro_logs_path.exists()
            else None
        )
        merged = self._upsert_frame(
            existing,
            normalized,
            unique_keys=["match_id", "team"],
            sort_keys=["match_date", "start_time_utc", "match_id", "team"],
            schema=SILVER_TEAM_SHOT_MICRO_LOGS_SCHEMA,
        )
        if persist:
            write_parquet_atomic(merged, self.team_shot_micro_logs_path)
        return merged
