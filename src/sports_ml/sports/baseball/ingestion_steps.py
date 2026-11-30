"""Baseball ingestion steps (MLB + NPB + Statcast -> Silver) behind `run_baseball_ingestion`."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
from rich.console import Console

from sports_ml.core.data.cache import (
    cache_stem,
    list_cached_files,
    read_cached_json,
)
from sports_ml.core.data.concurrency import ExecutionBudget, provider_slot
from sports_ml.core.features.seasons import parse_start_year_token
from sports_ml.orchestration.refresh import IngestionReport
from sports_ml.sports.baseball.ingestion import (
    BaseballSilverReconciler,
    MLBStatsAPIClient,
    NPBClient,
    build_npb_team_logs_from_games,
    parse_mlb_boxscore_payload,
    parse_mlb_schedule_payload,
    parse_mlb_schedule_team_logs,
    parse_npb_boxscore_payload,
    parse_npb_schedule_payload,
    parse_statcast_batter_metrics_csv,
    parse_statcast_pitcher_metrics_csv,
    parse_statcast_team_metrics_csv,
)

_BoxMeta = tuple[int, date, datetime, int]
_BoxParser = Callable[..., tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]]


@dataclass
class _IngestFrames:
    """Parsed per-source frames accumulated across leagues before Silver reconciliation."""

    games: list[pl.DataFrame] = field(default_factory=list)
    teams: list[pl.DataFrame] = field(default_factory=list)
    pitchers: list[pl.DataFrame] = field(default_factory=list)
    batters: list[pl.DataFrame] = field(default_factory=list)
    sc_teams: list[pl.DataFrame] = field(default_factory=list)
    sc_pitchers: list[pl.DataFrame] = field(default_factory=list)
    sc_batters: list[pl.DataFrame] = field(default_factory=list)


@dataclass(frozen=True)
class _IngestContext:
    """Resolved ingestion options shared by the per-league steps."""

    raw_mlb_dir: Path
    raw_sc_dir: Path
    raw_npb_dir: Path
    active_year: int
    target_years: set[int]
    offline: bool
    refresh: IngestionReport | None
    console: Console
    budget: ExecutionBudget | None = None


def _resolve_target_years(
    *, seasons: str | None, from_year: int | str | None, current_season: bool, active_year: int
) -> set[int]:
    target_years: set[int] = set()
    if from_year is not None:
        s_yr = parse_start_year_token(str(from_year))
        for y in range(s_yr, active_year + 1):
            target_years.add(y)
    if seasons:
        for tok in seasons.split(","):
            t = tok.strip()
            if t:
                target_years.add(parse_start_year_token(t[:4]))
    if current_season or not target_years:
        target_years.add(active_year)
    return target_years


def _concat_games(frames: list[pl.DataFrame]) -> pl.DataFrame:
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="vertical").unique(subset=["game_id", "event_seq"], keep="last")


def _game_meta_by_id(games: pl.DataFrame) -> dict[int, _BoxMeta]:
    meta: dict[int, _BoxMeta] = {}
    if not games.is_empty():
        for r in games.iter_rows(named=True):
            meta[int(r["game_id"])] = (
                int(r.get("event_seq") or 1),
                r["game_date"],
                r["start_time_utc"],
                int(r["season"]),
            )
    return meta


def _load_boxscores(
    box_dir: Path,
    meta_by_id: dict[int, _BoxMeta],
    default_meta: _BoxMeta,
    parser: _BoxParser,
    frames: _IngestFrames,
) -> None:
    """Parse every cached boxscore into team/pitcher/batter frames."""
    if not box_dir.exists():
        return
    for bf in list_cached_files(box_dir, "*.json"):
        stem = cache_stem(bf)
        if not stem.isdigit():
            continue
        gid = int(stem)
        payload = read_cached_json(bf)
        if isinstance(payload, dict):
            seq, gdate, gutc, s_yr = meta_by_id.get(gid, default_meta)
            t_df, p_df, b_df = parser(
                payload,
                game_id=gid,
                event_seq=seq,
                game_date=gdate,
                start_time_utc=gutc,
                season=s_yr,
            )
            if not t_df.is_empty():
                frames.teams.append(t_df)
            if not p_df.is_empty():
                frames.pitchers.append(p_df)
            if not b_df.is_empty():
                frames.batters.append(b_df)


def _refresh_mlb_schedules(
    ctx: _IngestContext,
    mlb_client: MLBStatsAPIClient,
    *,
    start_date: str | None,
    end_date: str | None,
) -> None:
    refresh = ctx.refresh
    if start_date and end_date:
        s_dt = date.fromisoformat(start_date)
        e_dt = date.fromisoformat(end_date)
        with contextlib.suppress(Exception):
            mlb_client.fetch_schedule(s_dt, e_dt)
    for yr in sorted(ctx.target_years):
        is_act_yr = yr >= ctx.active_year
        try:
            mlb_payload = mlb_client.fetch_season_schedule(
                yr,
                is_active_season=is_act_yr,
                ttl_seconds=0.0 if refresh is not None and is_act_yr else 3600.0,
            )
            if refresh is not None and not mlb_payload.get("dates"):
                refresh.note(f"MLB {yr}: the schedule feed returned no games.")
        except Exception as exc:
            if refresh is not None:
                refresh.fail(f"MLB {yr} schedule refresh failed", exc)


def _load_mlb_schedules(sched_dir: Path, frames: _IngestFrames) -> None:
    if not sched_dir.exists():
        return
    for sf in list_cached_files(sched_dir, "*.json"):
        payload = read_cached_json(sf)
        if isinstance(payload, dict):
            g_df = parse_mlb_schedule_payload(payload)
            if not g_df.is_empty():
                frames.games.append(g_df)
            sched_t_df = parse_mlb_schedule_team_logs(payload)
            if not sched_t_df.is_empty():
                frames.teams.append(sched_t_df)


def _load_statcast(raw_sc_dir: Path, frames: _IngestFrames) -> None:
    if not raw_sc_dir.exists():
        return
    for sc_f in list_cached_files(raw_sc_dir, "statcast_teams_*.csv"):
        frames.sc_teams.append(parse_statcast_team_metrics_csv(sc_f))
    for sc_f in list_cached_files(raw_sc_dir, "statcast_pitchers_*.csv"):
        frames.sc_pitchers.append(parse_statcast_pitcher_metrics_csv(sc_f))
    for sc_f in list_cached_files(raw_sc_dir, "statcast_batters_*.csv"):
        frames.sc_batters.append(parse_statcast_batter_metrics_csv(sc_f))


def _ingest_mlb(
    ctx: _IngestContext,
    mlb_client: MLBStatsAPIClient,
    frames: _IngestFrames,
    *,
    start_date: str | None,
    end_date: str | None,
) -> None:
    """Process pre-cached and live MLB schedules, boxscores, and Statcast CSVs."""
    mlb_sched_dir = ctx.raw_mlb_dir / "schedules"
    mlb_box_dir = ctx.raw_mlb_dir / "boxscores"

    if not ctx.offline:
        _refresh_mlb_schedules(ctx, mlb_client, start_date=start_date, end_date=end_date)
    _load_mlb_schedules(mlb_sched_dir, frames)

    # NPB has not been parsed yet, so `frames.games` holds MLB schedules only.
    all_mlb_games = _concat_games(frames.games)
    mlb_meta_by_id = _game_meta_by_id(all_mlb_games)

    if ctx.refresh is not None and not ctx.offline:
        _download_mlb_boxscores(
            mlb_client,
            all_mlb_games,
            mlb_box_dir,
            seasons=ctx.target_years,
            report=ctx.refresh,
            console=ctx.console,
            budget=ctx.budget,
        )

    active_yr = ctx.active_year
    _load_boxscores(
        mlb_box_dir,
        mlb_meta_by_id,
        (1, date(active_yr, 5, 1), datetime(active_yr, 5, 1, 20, 0, tzinfo=UTC), active_yr),
        parse_mlb_boxscore_payload,
        frames,
    )
    _load_statcast(ctx.raw_sc_dir, frames)


def _refresh_npb_schedules(ctx: _IngestContext, npb_client: NPBClient) -> None:
    refresh = ctx.refresh
    for yr in sorted(ctx.target_years):
        is_act_yr = yr >= ctx.active_year
        try:
            npb_client.fetch_season_schedule(
                yr,
                is_active_season=is_act_yr,
                ttl_seconds=0.0 if refresh is not None and is_act_yr else 3600.0,
            )
            if refresh is not None and npb_client.scrape_errors:
                refresh.fail(
                    f"NPB {yr} calendar is incomplete: "
                    f"{len(npb_client.scrape_errors)} page(s) failed "
                    f"({'; '.join(npb_client.scrape_errors[:3])})"
                )
        except Exception as exc:
            if refresh is not None:
                refresh.fail(f"NPB {yr} schedule refresh failed", exc)


def _load_npb_schedules(
    sched_dir: Path, frames: _IngestFrames, npb_game_frames: list[pl.DataFrame]
) -> None:
    if not sched_dir.exists():
        return
    for sf in list_cached_files(sched_dir, "*.json"):
        payload = read_cached_json(sf)
        if isinstance(payload, (dict, list)):
            g_df = parse_npb_schedule_payload(payload)
            if not g_df.is_empty():
                npb_game_frames.append(g_df)
                frames.games.append(g_df)
                npb_sched_t = build_npb_team_logs_from_games(g_df)
                if not npb_sched_t.is_empty():
                    frames.teams.append(npb_sched_t)


def _ingest_npb(ctx: _IngestContext, npb_client: NPBClient, frames: _IngestFrames) -> None:
    """Process pre-cached and live NPB schedules and boxscores."""
    npb_sched_dir = ctx.raw_npb_dir / "schedules"
    npb_box_dir = ctx.raw_npb_dir / "boxscores"
    npb_game_frames: list[pl.DataFrame] = []

    if not ctx.offline:
        _refresh_npb_schedules(ctx, npb_client)
    _load_npb_schedules(npb_sched_dir, frames, npb_game_frames)

    npb_meta_by_id = _game_meta_by_id(_concat_games(npb_game_frames))
    active_yr = ctx.active_year
    _load_boxscores(
        npb_box_dir,
        npb_meta_by_id,
        (1, date(active_yr, 6, 1), datetime(active_yr, 6, 1, 9, 0, tzinfo=UTC), active_yr),
        parse_npb_boxscore_payload,
        frames,
    )


def _reconcile_silver(reconciler: BaseballSilverReconciler, frames: _IngestFrames) -> None:
    sc_teams_all = pl.concat(frames.sc_teams, how="vertical") if frames.sc_teams else None
    sc_pitchers_all = pl.concat(frames.sc_pitchers, how="vertical") if frames.sc_pitchers else None
    sc_batters_all = pl.concat(frames.sc_batters, how="vertical") if frames.sc_batters else None

    if frames.games:
        reconciler.reconcile_games(pl.concat(frames.games, how="vertical"))
    if frames.teams:
        reconciler.reconcile_team_logs(
            pl.concat(frames.teams, how="vertical"), statcast_team_df=sc_teams_all
        )
    if frames.pitchers:
        reconciler.reconcile_pitcher_logs(
            pl.concat(frames.pitchers, how="vertical"), statcast_pitcher_df=sc_pitchers_all
        )
    if frames.batters:
        reconciler.reconcile_batter_logs(
            pl.concat(frames.batters, how="vertical"), statcast_batter_df=sc_batters_all
        )


def _report_baseball_coverage(
    reconciler: BaseballSilverReconciler,
    *,
    leagues: list[str],
    active_season: int,
    boxscore_dirs: dict[str, Path],
    report: IngestionReport,
) -> None:
    """Summarize each league separately; a newer date in one league never vouches for another."""
    if not reconciler.games_path.exists():
        report.note("No baseball games are stored yet.")
        return
    games = pl.read_parquet(reconciler.games_path).filter(pl.col("season") == active_season)
    for league in leagues:
        league_games = games.filter(pl.col("league") == league)
        completed = league_games.filter(pl.col("game_state") == "FINAL")
        latest = completed["game_date"].max() if not completed.is_empty() else None
        report.note(
            f"{league} {active_season}: {completed.height} of {league_games.height} scheduled "
            f"games completed (latest {latest!s})."
        )
        box_dir = boxscore_dirs[league]
        cached = (
            {cache_stem(p) for p in list_cached_files(box_dir, "*.json")}
            if box_dir.exists()
            else set()
        )
        without_box = [gid for gid in completed["game_id"].to_list() if str(int(gid)) not in cached]
        if without_box:
            source_note = (
                "the NPB source used here provides no boxscore feed"
                if league == "NPB"
                else "the boxscore download did not complete for them"
            )
            report.warn(
                f"{len(without_box)} completed {league} {active_season} game(s) have no cached "
                f"boxscore ({source_note}), so player-level logs are unavailable for them."
            )


def _download_mlb_boxscores(
    client: MLBStatsAPIClient,
    games: pl.DataFrame,
    box_dir: Path,
    *,
    seasons: set[int],
    report: IngestionReport,
    max_workers: int = 8,
    console: Console | None = None,
    budget: ExecutionBudget | None = None,
) -> None:
    """Download every missing completed-game MLB boxscore for `seasons` (cached permanently).

    Boxscores feed Stage 2 player logs only, so failures warn rather than fail the sport. Under an
    opt-in `budget` the pool is capped at the per-provider request limit and each download holds a
    provider slot; without one the standalone `max_workers` behavior is unchanged.
    """
    if budget is not None:
        max_workers = min(max_workers, budget.limits.provider_requests)
    if games.is_empty():
        return
    out = console if console is not None else Console()
    have = (
        {cache_stem(p) for p in list_cached_files(box_dir, "*.json")} if box_dir.exists() else set()
    )
    missing = sorted(
        {
            int(r["game_id"])
            for r in games.filter(
                (pl.col("game_state") == "FINAL") & pl.col("season").is_in(sorted(seasons))
            ).iter_rows(named=True)
            if str(int(r["game_id"])) not in have
        }
    )
    if not missing:
        return
    out.print(f"[dim]Downloading {len(missing)} MLB boxscore(s) (cached permanently)...[/dim]")

    def fetch(game_id: int) -> Exception | None:
        try:
            with provider_slot(budget, "mlb"):
                client.fetch_boxscore(game_id, is_final=True)
        except Exception as exc:
            return exc
        return None

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        outcomes = list(pool.map(fetch, missing))
    errors = [e for e in outcomes if e is not None]
    if errors:
        report.warn(
            f"{len(errors)} of {len(missing)} MLB boxscore download(s) failed; "
            "player logs for those games are missing until the next refresh",
            errors[0],
        )
    else:
        report.note(f"Downloaded {len(missing)} new MLB boxscore(s).")
