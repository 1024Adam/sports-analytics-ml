"""Silver lakehouse reconciler for NFL data (`sports/football/ingestion/reconciler/reconciler.py`).

Normalizes franchise aliases and reconciles nflverse releases into canonical `zstd` Parquet
tables under `data/silver/football/`:

* `games.parquet`, `team_game_logs.parquet`, `player_game_logs.parquet`
* `qb_game_logs.parquet`, `team_week_availability.parquet`

**Leakage quarantine**: schedule-embedded odds (`spread_line`, `total_line`, moneylines) are
split into the evaluation-only `market_*` namespace and observed weather/roof/surface into
`obs_weather_*` at reconcile time, so no downstream feature builder can read them by accident.

The pure frame builders live in `games.py` (games + quarantine), `logs.py` (team / QB / player /
snap logs) and `availability.py` (as-of snapshots); the package re-exports every public name.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import polars as pl

from sports_ml.core.data.frames import cast_to_schema as _cast_to_schema
from sports_ml.core.data.locks import file_lock
from sports_ml.core.data.tables import write_parquet_atomic
from sports_ml.sports.football.constants import (
    SILVER_FOOTBALL_AVAILABILITY_SCHEMA,
    SILVER_FOOTBALL_GAMES_SCHEMA,
    SILVER_FOOTBALL_PLAYER_LOGS_SCHEMA,
    SILVER_FOOTBALL_PLAYER_MICRO_SCHEMA,
    SILVER_FOOTBALL_QB_LOGS_SCHEMA,
    SILVER_FOOTBALL_SNAP_LOGS_SCHEMA,
    SILVER_FOOTBALL_TEAM_LOGS_SCHEMA,
    SILVER_FOOTBALL_TEAM_MICRO_SCHEMA,
)
from sports_ml.sports.football.ingestion.pbp_micro import (
    build_player_pbp_micro_logs,
    build_team_pbp_micro_logs,
)
from sports_ml.sports.football.ingestion.reconciler.availability import (
    UNTIMED_DEPTH_CHART_LEAD,
    UNTIMED_INJURY_REPORT_LEAD,
    build_availability_snapshots,
)
from sports_ml.sports.football.ingestion.reconciler.games import (
    DEFAULT_KICKOFF_ET,
    QUARANTINED_SCHEDULE_COLUMNS,
    assert_games_quarantined,
    build_games_frame,
)
from sports_ml.sports.football.ingestion.reconciler.logs import (
    build_player_game_logs,
    build_qb_game_logs,
    build_snap_game_logs,
    build_team_game_logs,
)

__all__ = [
    "DEFAULT_KICKOFF_ET",
    "QUARANTINED_SCHEDULE_COLUMNS",
    "UNTIMED_DEPTH_CHART_LEAD",
    "UNTIMED_INJURY_REPORT_LEAD",
    "FootballSilverReconciler",
    "assert_games_quarantined",
    "build_availability_snapshots",
    "build_games_frame",
    "build_player_game_logs",
    "build_qb_game_logs",
    "build_snap_game_logs",
    "build_team_game_logs",
]


class FootballSilverReconciler:
    """Reconciles nflverse feeds into `zstd` Silver Parquet tables with idempotent upserts."""

    def __init__(self, silver_dir: Path) -> None:
        self.silver_dir = silver_dir
        self.silver_dir.mkdir(parents=True, exist_ok=True)

    @property
    def games_path(self) -> Path:
        return self.silver_dir / "games.parquet"

    @property
    def team_logs_path(self) -> Path:
        return self.silver_dir / "team_game_logs.parquet"

    @property
    def player_logs_path(self) -> Path:
        return self.silver_dir / "player_game_logs.parquet"

    @property
    def qb_logs_path(self) -> Path:
        return self.silver_dir / "qb_game_logs.parquet"

    @property
    def snap_logs_path(self) -> Path:
        return self.silver_dir / "snap_game_logs.parquet"

    @property
    def team_micro_path(self) -> Path:
        return self.silver_dir / "team_pbp_micro_logs.parquet"

    @property
    def player_micro_path(self) -> Path:
        return self.silver_dir / "player_pbp_micro_logs.parquet"

    @property
    def availability_path(self) -> Path:
        return self.silver_dir / "team_week_availability.parquet"

    @staticmethod
    def _upsert(
        path: Path,
        incoming: pl.DataFrame,
        *,
        schema: dict[str, pl.DataType],
        unique_keys: list[str],
        sort_keys: list[str],
        persist: bool,
    ) -> pl.DataFrame:
        incoming_typed = _cast_to_schema(incoming, schema)
        with file_lock(path) if persist else nullcontext():
            if path.exists():
                existing = _cast_to_schema(pl.read_parquet(path), schema)
                combined = pl.concat([existing, incoming_typed], how="vertical")
            else:
                combined = incoming_typed
            merged = combined.unique(subset=unique_keys, keep="last", maintain_order=True).sort(
                sort_keys
            )
            if persist:
                write_parquet_atomic(merged, path)
        return merged

    def read_games(self) -> pl.DataFrame:
        """Return the persisted Silver `games` table (empty frame if not yet built)."""
        if not self.games_path.exists():
            return pl.DataFrame(schema=SILVER_FOOTBALL_GAMES_SCHEMA)
        return _cast_to_schema(pl.read_parquet(self.games_path), SILVER_FOOTBALL_GAMES_SCHEMA)

    def reconcile_games(
        self,
        schedule_df: pl.DataFrame,
        *,
        starting_qbs: dict[tuple[int, str], int] | None = None,
        persist: bool = True,
    ) -> pl.DataFrame:
        """Normalize franchises, quarantine odds/weather, and upsert `games.parquet`."""
        incoming = build_games_frame(schedule_df, starting_qbs=starting_qbs)
        return self._upsert(
            self.games_path,
            incoming,
            schema=SILVER_FOOTBALL_GAMES_SCHEMA,
            unique_keys=["game_id"],
            sort_keys=["start_time_utc", "event_seq", "game_id"],
            persist=persist,
        )

    def reconcile_team_game_logs(
        self, pbp_df: pl.DataFrame, *, persist: bool = True
    ) -> pl.DataFrame:
        """Aggregate play-by-play into `team_game_logs.parquet`."""
        incoming = build_team_game_logs(pbp_df, self.read_games())
        return self._upsert(
            self.team_logs_path,
            incoming,
            schema=SILVER_FOOTBALL_TEAM_LOGS_SCHEMA,
            unique_keys=["game_id", "team"],
            sort_keys=["start_time_utc", "event_seq", "game_id", "team"],
            persist=persist,
        )

    def reconcile_qb_game_logs(self, pbp_df: pl.DataFrame, *, persist: bool = True) -> pl.DataFrame:
        """Aggregate dropbacks into `qb_game_logs.parquet`."""
        incoming = build_qb_game_logs(pbp_df, self.read_games())
        return self._upsert(
            self.qb_logs_path,
            incoming,
            schema=SILVER_FOOTBALL_QB_LOGS_SCHEMA,
            unique_keys=["game_id", "team", "qb_id"],
            sort_keys=["start_time_utc", "event_seq", "game_id", "team", "qb_id"],
            persist=persist,
        )

    def reconcile_player_game_logs(
        self,
        player_stats_df: pl.DataFrame,
        *,
        snap_counts_df: pl.DataFrame | None = None,
        players_df: pl.DataFrame | None = None,
        pbp_df: pl.DataFrame | None = None,
        persist: bool = True,
    ) -> pl.DataFrame:
        """Build `player_game_logs.parquet` from weekly stats (+ snap share, pbp usage)."""
        incoming = build_player_game_logs(
            player_stats_df,
            self.read_games(),
            snap_counts_df=snap_counts_df,
            players_df=players_df,
            pbp_df=pbp_df,
        )
        return self._upsert(
            self.player_logs_path,
            incoming,
            schema=SILVER_FOOTBALL_PLAYER_LOGS_SCHEMA,
            unique_keys=["game_id", "player_id"],
            sort_keys=["start_time_utc", "event_seq", "game_id", "team", "player_id"],
            persist=persist,
        )

    def reconcile_team_pbp_micro_logs(
        self,
        pbp_df: pl.DataFrame,
        *,
        ngs_passing: pl.DataFrame | None = None,
        ngs_rushing: pl.DataFrame | None = None,
        ngs_receiving: pl.DataFrame | None = None,
        persist: bool = True,
    ) -> pl.DataFrame:
        """Build `team_pbp_micro_logs.parquet` (pace, PROE, CPOE, pressure proxy, NGS totals)."""
        incoming = build_team_pbp_micro_logs(
            pbp_df,
            self.read_games(),
            ngs_passing=ngs_passing,
            ngs_rushing=ngs_rushing,
            ngs_receiving=ngs_receiving,
        )
        return self._upsert(
            self.team_micro_path,
            incoming,
            schema=SILVER_FOOTBALL_TEAM_MICRO_SCHEMA,
            unique_keys=["game_id", "team"],
            sort_keys=["start_time_utc", "event_seq", "game_id", "team"],
            persist=persist,
        )

    def reconcile_player_pbp_micro_logs(
        self,
        pbp_df: pl.DataFrame,
        *,
        ngs_rushing: pl.DataFrame | None = None,
        ngs_receiving: pl.DataFrame | None = None,
        persist: bool = True,
    ) -> pl.DataFrame:
        """Build `player_pbp_micro_logs.parquet` (receiving/rushing micro usage, NGS totals)."""
        incoming = build_player_pbp_micro_logs(
            pbp_df, self.read_games(), ngs_rushing=ngs_rushing, ngs_receiving=ngs_receiving
        )
        return self._upsert(
            self.player_micro_path,
            incoming,
            schema=SILVER_FOOTBALL_PLAYER_MICRO_SCHEMA,
            unique_keys=["game_id", "team", "player_id"],
            sort_keys=["start_time_utc", "event_seq", "game_id", "team", "player_id"],
            persist=persist,
        )

    def reconcile_snap_game_logs(
        self,
        snap_counts_df: pl.DataFrame | None,
        *,
        players_df: pl.DataFrame | None = None,
        persist: bool = True,
    ) -> pl.DataFrame:
        """Build `snap_game_logs.parquet` (all-position snap shares) from nflverse snap counts."""
        incoming = build_snap_game_logs(snap_counts_df, players_df, self.read_games())
        return self._upsert(
            self.snap_logs_path,
            incoming,
            schema=SILVER_FOOTBALL_SNAP_LOGS_SCHEMA,
            unique_keys=["game_id", "team", "player_id"],
            sort_keys=["start_time_utc", "game_id", "team", "player_id"],
            persist=persist,
        )

    def reconcile_availability(
        self,
        *,
        injuries_df: pl.DataFrame | None = None,
        depth_charts_df: pl.DataFrame | None = None,
        weekly_rosters_df: pl.DataFrame | None = None,
        persist: bool = True,
    ) -> pl.DataFrame:
        """Build `team_week_availability.parquet` as-of snapshots."""
        incoming = build_availability_snapshots(
            self.read_games(),
            injuries_df=injuries_df,
            depth_charts_df=depth_charts_df,
            weekly_rosters_df=weekly_rosters_df,
        )
        return self._upsert(
            self.availability_path,
            incoming,
            schema=SILVER_FOOTBALL_AVAILABILITY_SCHEMA,
            unique_keys=["game_id", "team", "player_id", "source", "as_of_time_utc"],
            sort_keys=["as_of_time_utc", "game_id", "team", "source", "player_id"],
            persist=persist,
        )
