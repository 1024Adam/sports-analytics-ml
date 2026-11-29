"""Season/date-window sync orchestrator for nflverse -> Silver (`football/ingestion/ingestor.py`).

Supports `--from-year`, `--current-season`, and date-window syncs. Re-running a window upserts
by canonical keys (idempotent), so late stat corrections simply overwrite earlier rows. Sources
that lag or predate their availability window degrade to `has_*` flags instead of failing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from sports_ml.sports.football.constants import (
    canonical_game_id_from_nflverse,
    normalize_football_team,
)
from sports_ml.sports.football.ingestion.lineups import derive_starting_qbs_from_pbp
from sports_ml.sports.football.ingestion.nflverse_client import (
    NflverseClient,
    derive_active_nfl_season,
)
from sports_ml.sports.football.ingestion.reconciler import FootballSilverReconciler


class FootballIngestionReport(BaseModel):
    """Summary of one `NflverseIngestor.ingest` run."""

    model_config = ConfigDict(frozen=True)

    seasons: tuple[int, ...]
    games_rows: int = 0
    team_log_rows: int = 0
    qb_log_rows: int = 0
    player_log_rows: int = 0
    snap_log_rows: int = 0
    micro_log_rows: int = 0
    availability_rows: int = 0
    has_snap_counts: dict[int, bool] = Field(default_factory=dict)
    has_ngs: dict[int, bool] = Field(default_factory=dict)
    has_injury_report: dict[int, bool] = Field(default_factory=dict)
    missing_assets: tuple[str, ...] = ()
    missing_assets_by_season: dict[int, tuple[str, ...]] = Field(default_factory=dict)


def _present(frame: pl.DataFrame | None) -> bool:
    return frame is not None and not frame.is_empty()


@dataclass
class _IngestRun:
    """Mutable tallies accumulated while ingesting the requested seasons."""

    missing: set[str]
    counts: dict[str, int] = field(
        default_factory=lambda: {
            "games": 0,
            "team": 0,
            "qb": 0,
            "player": 0,
            "snap": 0,
            "micro": 0,
            "avail": 0,
        }
    )
    has_snaps: dict[int, bool] = field(default_factory=dict)
    has_ngs: dict[int, bool] = field(default_factory=dict)
    has_inj: dict[int, bool] = field(default_factory=dict)
    missing_by_season: dict[int, set[str]] = field(default_factory=dict)

    def report(self, seasons: list[int]) -> FootballIngestionReport:
        counts = self.counts
        return FootballIngestionReport(
            seasons=tuple(seasons),
            games_rows=counts["games"],
            team_log_rows=counts["team"],
            qb_log_rows=counts["qb"],
            player_log_rows=counts["player"],
            snap_log_rows=counts["snap"],
            micro_log_rows=counts["micro"],
            availability_rows=counts["avail"],
            has_snap_counts=self.has_snaps,
            has_ngs=self.has_ngs,
            has_injury_report=self.has_inj,
            missing_assets=tuple(sorted(self.missing)),
            missing_assets_by_season={
                s: tuple(sorted(m)) for s, m in self.missing_by_season.items() if m
            },
        )


class NflverseIngestor:
    """Orchestrates `NflverseClient` downloads into `FootballSilverReconciler` upserts."""

    def __init__(
        self,
        client: NflverseClient,
        reconciler: FootballSilverReconciler,
        *,
        active_season: int | None = None,
        active_ttl_seconds: float | None = None,
    ) -> None:
        self.client = client
        self.reconciler = reconciler
        self.active_ttl_seconds = active_ttl_seconds
        self.active_season = active_season or derive_active_nfl_season()

    def resolve_seasons(
        self,
        *,
        from_year: int | None = None,
        to_year: int | None = None,
        current_season: bool = False,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> list[int]:
        """Resolve the sorted set of seasons implied by the sync options."""
        seasons: set[int] = set()
        if from_year is not None:
            last = to_year if to_year is not None else self.active_season
            seasons.update(range(from_year, last + 1))
        if current_season:
            seasons.add(self.active_season)
        if start_date is not None or end_date is not None:
            lo = derive_active_nfl_season(start_date or end_date)
            hi = derive_active_nfl_season(end_date or start_date)
            seasons.update(range(lo, hi + 1))
        if not seasons:
            raise ValueError(
                "Specify from_year, current_season, or a start_date/end_date window to ingest."
            )
        return sorted(seasons)

    def _filtered_schedule(
        self,
        seasons: list[int],
        *,
        current_season: bool,
        start_date: date | None,
        end_date: date | None,
    ) -> pl.DataFrame:
        schedule_ttl = (
            self.active_ttl_seconds
            if self.active_ttl_seconds is not None and current_season
            else (21600.0 if current_season else None)
        )
        schedule = self.client.fetch_schedule(ttl_seconds=schedule_ttl)
        schedule = schedule.filter(pl.col("season").is_in(seasons))
        if start_date is not None or end_date is not None:
            schedule = schedule.filter(
                (
                    pl.col("gameday").cast(pl.Utf8).str.slice(0, 10)
                    >= (start_date or date.min).isoformat()
                )
                & (
                    pl.col("gameday").cast(pl.Utf8).str.slice(0, 10)
                    <= (end_date or date.max).isoformat()
                )
            )
        return schedule

    def _ingest_pbp_tables(
        self,
        season: int,
        season_sched: pl.DataFrame,
        run: _IngestRun,
        *,
        windowed: bool,
        active: bool,
        season_ttl: float | None,
    ) -> tuple[pl.DataFrame | None, pl.DataFrame | None]:
        """Games plus every play-by-play derived table; returns `(pbp, ngs_passing)`."""
        season_missing = run.missing_by_season[season]
        pbp = self.client.try_fetch_asset(
            "pbp", season, is_active_season=active, ttl_seconds=season_ttl
        )
        if pbp is not None and windowed:
            ids = set(season_sched["game_id"].to_list())
            pbp = pbp.filter(pl.col("game_id").is_in(list(ids)))
        ngs = self.client.fetch_nextgen_stats("passing", season)
        ngs_rush = self.client.fetch_nextgen_stats("rushing", season)
        ngs_rec = self.client.fetch_nextgen_stats("receiving", season)
        starting_qbs = self._starting_qbs(pbp) if _present(pbp) else None

        run.counts["games"] = self.reconciler.reconcile_games(
            season_sched, starting_qbs=starting_qbs
        ).height
        if _present(pbp) and pbp is not None:
            run.counts["team"] = self.reconciler.reconcile_team_game_logs(pbp).height
            run.counts["micro"] = self.reconciler.reconcile_team_pbp_micro_logs(
                pbp, ngs_passing=ngs, ngs_rushing=ngs_rush, ngs_receiving=ngs_rec
            ).height
            self.reconciler.reconcile_player_pbp_micro_logs(
                pbp, ngs_rushing=ngs_rush, ngs_receiving=ngs_rec
            )
            run.counts["qb"] = self.reconciler.reconcile_qb_game_logs(pbp).height
        else:
            run.missing.add("pbp")
            season_missing.add("pbp")
        return pbp, ngs

    def _ingest_player_tables(
        self,
        season: int,
        pbp: pl.DataFrame | None,
        ngs: pl.DataFrame | None,
        players: pl.DataFrame | None,
        run: _IngestRun,
        *,
        active: bool,
        season_ttl: float | None,
    ) -> None:
        """Player stats, snap counts, and the injury/depth/roster availability snapshots."""
        season_missing = run.missing_by_season[season]
        stats = self.client.try_fetch_asset(
            "player_stats", season, is_active_season=active, ttl_seconds=season_ttl
        )
        snaps = self.client.try_fetch_asset(
            "snap_counts", season, is_active_season=active, ttl_seconds=season_ttl
        )
        injuries = self.client.try_fetch_asset(
            "injuries", season, is_active_season=active, ttl_seconds=season_ttl
        )
        depth = self.client.try_fetch_asset(
            "depth_charts", season, is_active_season=active, ttl_seconds=season_ttl
        )
        weekly = self.client.try_fetch_asset(
            "rosters_weekly", season, is_active_season=active, ttl_seconds=season_ttl
        )

        run.has_snaps[season] = _present(snaps)
        run.has_inj[season] = _present(injuries)
        run.has_ngs[season] = _present(ngs)

        if _present(stats) and stats is not None:
            run.counts["player"] = self.reconciler.reconcile_player_game_logs(
                stats, snap_counts_df=snaps, players_df=players, pbp_df=pbp
            ).height
        else:
            run.missing.add("player_stats")
            season_missing.add("player_stats")
        if _present(snaps):
            run.counts["snap"] = self.reconciler.reconcile_snap_game_logs(
                snaps, players_df=players
            ).height
        run.counts["avail"] = self.reconciler.reconcile_availability(
            injuries_df=injuries, depth_charts_df=depth, weekly_rosters_df=weekly
        ).height

    def ingest(
        self,
        *,
        from_year: int | None = None,
        to_year: int | None = None,
        current_season: bool = False,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> FootballIngestionReport:
        """Sync the requested seasons/window and upsert all Silver tables."""
        seasons = self.resolve_seasons(
            from_year=from_year,
            to_year=to_year,
            current_season=current_season,
            start_date=start_date,
            end_date=end_date,
        )
        windowed = start_date is not None or end_date is not None
        schedule = self._filtered_schedule(
            seasons, current_season=current_season, start_date=start_date, end_date=end_date
        )

        players = self.client.try_fetch_asset("players")
        run = _IngestRun(missing=set() if players is not None else {"players"})

        for season in seasons:
            active = season == self.active_season
            season_ttl = self.active_ttl_seconds if active else None
            run.missing_by_season.setdefault(season, set())
            season_sched = schedule.filter(pl.col("season") == season)
            if season_sched.is_empty():
                continue
            pbp, ngs = self._ingest_pbp_tables(
                season, season_sched, run, windowed=windowed, active=active, season_ttl=season_ttl
            )
            self._ingest_player_tables(
                season, pbp, ngs, players, run, active=active, season_ttl=season_ttl
            )

        return run.report(seasons)

    @staticmethod
    def _starting_qbs(pbp: pl.DataFrame | None) -> dict[tuple[int, str], int] | None:
        if pbp is None:
            return None
        starters = derive_starting_qbs_from_pbp(pbp)
        out: dict[tuple[int, str], int] = {}
        for row in starters.iter_rows(named=True):
            gsis = str(row["gsis_id"])
            digits = gsis.split("-")[-1]
            if digits.isdigit():
                key = (
                    canonical_game_id_from_nflverse(str(row["nflverse_game_id"])),
                    normalize_football_team(str(row["team"])),
                )
                out[key] = int(digits)
        return out
