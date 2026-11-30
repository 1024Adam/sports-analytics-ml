"""NHL ingestion and Silver reconciliation steps used by `service.run_hockey_ingestion`."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl

from sports_ml.core.data.cache import list_cached_files, read_cached_json
from sports_ml.core.data.concurrency import prefetch
from sports_ml.orchestration.refresh import IngestionReport
from sports_ml.sports.hockey.constants import NHL_TEAMS_32, SILVER_TEAM_GAME_LOGS_SCHEMA
from sports_ml.sports.hockey.ingestion.nhl_api import (
    NHLWebAPIClient,
    parse_boxscore_payload,
    parse_schedule_payload,
)
from sports_ml.sports.hockey.ingestion.pbp_shots import NHLPbpShotsIngestor
from sports_ml.sports.hockey.ingestion.reconciler import HockeySilverReconciler


def _fetch_missing_boxscores(
    nhl_client: NHLWebAPIClient,
    games_df: pl.DataFrame,
    existing_boxscore_ids: set[int],
    *,
    max_games_per_run: int | None = None,
    failures: dict[int, Exception] | None = None,
    workers: int = 1,
) -> tuple[list[pl.DataFrame], list[pl.DataFrame], list[pl.DataFrame]]:
    """Fetch and parse boxscores for completed FINAL games not yet cached.

    When `failures` is provided, per-game fetch/parse errors are recorded there and the remaining
    games are still processed; otherwise the first error propagates. With `workers > 1` the
    boxscores are downloaded concurrently first, then parsed and recorded in game order, so the
    selection, results and failures match the sequential run.
    """
    final_ids = [
        int(gid)
        for gid in games_df.filter(pl.col("game_state") == "FINAL")["game_id"].to_list()
        if int(gid) not in existing_boxscore_ids
    ]
    if max_games_per_run is not None:
        final_ids = final_ids[-max_games_per_run:]

    team_frames: list[pl.DataFrame] = []
    skater_frames: list[pl.DataFrame] = []
    goalie_frames: list[pl.DataFrame] = []

    fetch = prefetch(
        nhl_client.fetch_game_boxscore,
        final_ids,
        workers=workers,
        stop_on_error=failures is None,
    )
    for gid in final_ids:
        try:
            box = fetch(gid)
            t_df, s_df, g_df = parse_boxscore_payload(box)
        except Exception as exc:
            if failures is None:
                raise
            failures[gid] = exc
            continue
        team_frames.append(t_df)
        if not s_df.is_empty():
            skater_frames.append(s_df)
        if not g_df.is_empty():
            goalie_frames.append(g_df)
        existing_boxscore_ids.add(gid)

    return team_frames, skater_frames, goalie_frames


@dataclass
class _IngestState:
    """Frames and bookkeeping accumulated while ingesting NHL schedules and boxscores."""

    nhl_client: NHLWebAPIClient
    max_boxscores: int | None
    refresh: IngestionReport | None
    schedule_frames: list[pl.DataFrame] = field(default_factory=list)
    team_frames: list[pl.DataFrame] = field(default_factory=list)
    skater_frames: list[pl.DataFrame] = field(default_factory=list)
    goalie_frames: list[pl.DataFrame] = field(default_factory=list)
    seen_boxscore_ids: set[int] = field(default_factory=set)
    season_start_years: set[int] = field(default_factory=set)
    active_season_games: pl.DataFrame | None = None
    boxscore_failures: dict[int, Exception] = field(default_factory=dict)
    boxscores_fetched: int = 0
    workers: int = 1

    def add_boxscores(
        self,
        frames: tuple[list[pl.DataFrame], list[pl.DataFrame], list[pl.DataFrame]],
    ) -> None:
        team_f, skater_f, goalie_f = frames
        self.team_frames.extend(team_f)
        self.skater_frames.extend(skater_f)
        self.goalie_frames.extend(goalie_f)

    def ingest_games(self, games_df: pl.DataFrame) -> None:
        """Record a schedule slice, its seasons, and any of its missing boxscores."""
        self.schedule_frames.append(games_df)
        for s_val in games_df["season"].unique().to_list():
            self.season_start_years.add(int(str(s_val)[:4]))
        self.add_boxscores(
            _fetch_missing_boxscores(
                self.nhl_client,
                games_df,
                self.seen_boxscore_ids,
                max_games_per_run=self.max_boxscores,
                workers=self.workers,
            )
        )


@dataclass(frozen=True)
class _LivePlan:
    """Which live NHL endpoints to query for this run."""

    start_date: str | None
    end_date: str | None
    target_seasons: list[int]
    active_season: int
    effective_current_season: bool
    team: str | None


def _load_cached_nhl(state: _IngestState, raw_nhl_dir: Path) -> None:
    """Parse any pre-cached JSON schedules/boxscores in `data/raw/nhl_api/`."""
    schedules_dir = raw_nhl_dir / "schedules"
    boxscores_dir = raw_nhl_dir / "boxscores"
    if schedules_dir.exists():
        for sched_file in list_cached_files(schedules_dir, "*.json"):
            payload = read_cached_json(sched_file)
            if isinstance(payload, dict):
                parsed = parse_schedule_payload(payload)
                if not parsed.is_empty():
                    state.schedule_frames.append(parsed)

    if boxscores_dir.exists():
        for box_file in list_cached_files(boxscores_dir, "*.json"):
            payload = read_cached_json(box_file)
            if isinstance(payload, dict):
                t_df, s_df, g_df = parse_boxscore_payload(payload)
                state.seen_boxscore_ids.add(int(payload["id"]))
                state.team_frames.append(t_df)
                if not s_df.is_empty():
                    state.skater_frames.append(s_df)
                if not g_df.is_empty():
                    state.goalie_frames.append(g_df)


def _fetch_season_schedule(
    state: _IngestState, season_int: int, active_season: int
) -> pl.DataFrame | None:
    """Fetch the full season schedule across all 32 NHL clubs (None when nothing parsed)."""
    refresh = state.refresh
    is_act_s = season_int >= active_season
    club_ttl = 0.0 if refresh is not None and is_act_s else 900.0
    season_sched_parts: list[pl.DataFrame] = []
    failed_clubs: dict[str, Exception] = {}
    fetch_club = prefetch(
        lambda team: state.nhl_client.fetch_club_schedule_season(
            team, season_int, is_active_season=is_act_s, ttl_seconds=club_ttl
        ),
        list(NHL_TEAMS_32),
        workers=state.workers,
    )
    for team_code in NHL_TEAMS_32:
        try:
            club_payload = fetch_club(team_code)
            c_df = parse_schedule_payload(club_payload)
            if not c_df.is_empty():
                season_sched_parts.append(c_df)
        except Exception as exc:
            if refresh is None:
                continue
            failed_clubs[team_code] = exc

    if refresh is not None and failed_clubs:
        first_club, first_exc = next(iter(failed_clubs.items()))
        refresh.fail(
            f"NHL club schedule fetch failed for {len(failed_clubs)} club(s) "
            f"({', '.join(sorted(failed_clubs))}); first was {first_club}",
            first_exc,
        )

    if not season_sched_parts:
        return None
    return (
        pl.concat(season_sched_parts, how="vertical")
        .unique(subset=["game_id"], keep="last")
        .sort(["game_date", "start_time_utc", "game_id"])
    )


def _ingest_date_range(state: _IngestState, start_date: str, end_date: str) -> None:
    s_dt = date.fromisoformat(start_date)
    e_dt = date.fromisoformat(end_date)
    range_games = state.nhl_client.fetch_date_range_games(s_dt, e_dt)
    if not range_games.is_empty():
        state.ingest_games(range_games)


def _ingest_target_seasons(state: _IngestState, plan: _LivePlan) -> None:
    for season_int in plan.target_seasons:
        state.season_start_years.add(int(str(season_int)[:4]))

        # Full 82-game season schedules (cached permanently for past seasons) so Elo and
        # standings reflect the whole season.
        full_season_games = _fetch_season_schedule(state, season_int, plan.active_season)
        if full_season_games is None:
            continue
        state.schedule_frames.append(full_season_games)
        if season_int == plan.active_season:
            state.active_season_games = full_season_games
        known_before = len(state.seen_boxscore_ids)
        state.add_boxscores(
            _fetch_missing_boxscores(
                state.nhl_client,
                full_season_games,
                state.seen_boxscore_ids,
                max_games_per_run=state.max_boxscores,
                failures=state.boxscore_failures if state.refresh is not None else None,
                workers=state.workers,
            )
        )
        state.boxscores_fetched += len(state.seen_boxscore_ids) - known_before


def _ingest_current_window(state: _IngestState) -> None:
    """Pull today's schedule plus the trailing 14 days of results."""
    now_payload = state.nhl_client.fetch_schedule_now()
    now_games = parse_schedule_payload(now_payload)
    today = datetime.now(tz=UTC).date()
    s_dt = today - timedelta(days=14)
    range_games = state.nhl_client.fetch_date_range_games(s_dt, today)
    combined_curr = (
        pl.concat([now_games, range_games], how="vertical")
        if not now_games.is_empty() and not range_games.is_empty()
        else (range_games if not range_games.is_empty() else now_games)
    )
    if not combined_curr.is_empty():
        state.ingest_games(combined_curr)


@dataclass
class _MoneyPuckData:
    """MoneyPuck frames loaded so far, with the season start years already covered."""

    teams: list[pl.DataFrame] = field(default_factory=list)
    skaters: list[pl.DataFrame] = field(default_factory=list)
    goalies: list[pl.DataFrame] = field(default_factory=list)
    teams_years: set[int] = field(default_factory=set)
    skaters_years: set[int] = field(default_factory=set)
    goalies_years: set[int] = field(default_factory=set)


def _concat_or_none(frames: list[pl.DataFrame]) -> pl.DataFrame | None:
    return pl.concat(frames, how="vertical") if frames else None


def _reconcile_games(
    reconciler: HockeySilverReconciler,
    schedule_frames: list[pl.DataFrame],
    nhl_odds_df: pl.DataFrame,
) -> pl.DataFrame | None:
    if schedule_frames:
        return reconciler.reconcile_games(
            pl.concat(schedule_frames, how="vertical"),
            odds_df=nhl_odds_df,
        )
    if reconciler.games_path.exists():
        existing_games = pl.read_parquet(reconciler.games_path)
        return (
            reconciler.reconcile_games(existing_games, odds_df=nhl_odds_df)
            if not nhl_odds_df.is_empty()
            else existing_games
        )
    return None


def _reconcile_game_logs(
    reconciler: HockeySilverReconciler,
    state: _IngestState,
    moneypuck: _MoneyPuckData,
    reconciled_games_df: pl.DataFrame | None,
) -> None:
    if state.team_frames or reconciled_games_df is not None:
        incoming_teams = (
            pl.concat(state.team_frames, how="vertical")
            if state.team_frames
            else pl.DataFrame(schema=SILVER_TEAM_GAME_LOGS_SCHEMA)
        )
        reconciler.reconcile_team_game_logs(
            incoming_teams,
            moneypuck_teams_df=_concat_or_none(moneypuck.teams),
            games_df=reconciled_games_df,
        )
    if state.skater_frames:
        reconciler.reconcile_skater_game_logs(
            pl.concat(state.skater_frames, how="vertical"),
            moneypuck_skaters_df=_concat_or_none(moneypuck.skaters),
        )
    if state.goalie_frames:
        reconciler.reconcile_goalie_game_logs(
            pl.concat(state.goalie_frames, how="vertical"),
            moneypuck_goalies_df=_concat_or_none(moneypuck.goalies),
        )


def _reconcile_pbp_micro_logs(
    reconciler: HockeySilverReconciler, raw_mp_dir: Path, raw_nhl_dir: Path
) -> None:
    pbp_ingestor = NHLPbpShotsIngestor(moneypuck_dir=raw_mp_dir, nhl_api_dir=raw_nhl_dir)
    t_micro_df, s_micro_df = pbp_ingestor.load_cached_micro_logs()
    if not t_micro_df.is_empty():
        reconciler.reconcile_team_pbp_micro_logs(t_micro_df)
    if not s_micro_df.is_empty():
        reconciler.reconcile_skater_pbp_micro_logs(s_micro_df)


def _verify_hockey_catch_up(
    seen_boxscore_ids: set[int],
    failed_boxscore_ids: set[int],
    active_games: pl.DataFrame | None,
    boxscores_fetched: int,
    report: IngestionReport,
) -> None:
    """Check every completed game in the fresh active-season schedule has a boxscore.

    Silver team logs are not used as proof: they can be derived from schedule results alone.
    """
    if active_games is None or active_games.is_empty():
        if report.complete:
            report.note("No active-season NHL schedule rows were returned (off-season).")
        return
    completed = active_games.filter(pl.col("game_state") == "FINAL")
    expected = {int(g) for g in completed["game_id"].to_list()}
    missing = sorted(expected - seen_boxscore_ids - failed_boxscore_ids)
    if missing:
        report.fail(
            f"{len(missing)} completed active-season NHL game(s) have no boxscore "
            f"(ids: {', '.join(str(i) for i in missing[:5])}"
            f"{', ...' if len(missing) > 5 else ''})"
        )
    latest = completed["game_date"].max() if not completed.is_empty() else None
    report.note(
        f"NHL active season: {completed.height} of {active_games.height} scheduled games "
        f"completed (latest {latest!s}); {boxscores_fetched} new boxscore(s) fetched."
    )
