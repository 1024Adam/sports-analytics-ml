"""EPL ingestion state and live-feed fetching used by `service.run_soccer_ingestion`.

Network and cache work runs in `_run_feed_task` / `prefetch` and may overlap across providers
under an opt-in execution budget; results are applied to `_IngestState` in the sequential order so
the ingested frames, reports and failure handling do not depend on the worker count.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from sports_ml.core.data.concurrency import prefetch
from sports_ml.orchestration.refresh import IngestionReport
from sports_ml.sports.soccer.ingestion import (
    FootballDataClient,
    FPLAPIClient,
    UnderstatClient,
    parse_bootstrap_squad_df,
    parse_bootstrap_teams_map,
    parse_fixtures_payload,
)


@dataclass
class _IngestState:
    """Frames and FPL lookups accumulated while ingesting from caches and the network."""

    match_frames: list[pl.DataFrame] = field(default_factory=list)
    fd_box_frames: list[pl.DataFrame] = field(default_factory=list)
    us_team_frames: list[pl.DataFrame] = field(default_factory=list)
    us_player_frames: list[pl.DataFrame] = field(default_factory=list)
    outfield_frames: list[pl.DataFrame] = field(default_factory=list)
    gk_frames: list[pl.DataFrame] = field(default_factory=list)
    teams_map: dict[int, str] = field(default_factory=dict)
    squad_df: pl.DataFrame = field(default_factory=pl.DataFrame)
    fd_final_count: int | None = None
    fpl_final_count: int | None = None


@dataclass(frozen=True)
class _Feeds:
    """Upstream clients and their raw cache directories."""

    fpl: FPLAPIClient
    understat: UnderstatClient
    football_data: FootballDataClient
    raw_fpl_dir: Path
    raw_us_dir: Path
    raw_fd_dir: Path


def _is_not_published(exc: BaseException) -> bool:
    """True when an HTTP source answered 404, i.e. the asset is not published (yet)."""
    return isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 404


def _fetch_live_feeds(
    state: _IngestState,
    feeds: _Feeds,
    *,
    target_seasons: set[int],
    active_season: int,
    refresh: IngestionReport | None,
    max_player_summaries_per_team: int,
    workers: int = 1,
) -> None:
    seasons = sorted(target_seasons)
    tasks: list[tuple[Any, ...]] = [
        (kind, s_int) for s_int in seasons for kind in ("football-data", "understat")
    ]
    tasks.append(("fpl",))
    # The three providers are independent, so their first requests may overlap (each provider
    # stays within its own cap); outcomes are consumed below in the sequential order.
    fetch = prefetch(
        lambda task: _run_feed_task(feeds, active_season, refresh, task),
        tasks,
        workers=workers * 3 if workers > 1 else 1,
    )
    _fetch_season_feeds(state, seasons, active_season, refresh, fetch)
    fpl_ready = _fetch_fpl_bootstrap_and_fixtures(state, active_season, refresh, fetch)
    if fpl_ready and not state.squad_df.is_empty():
        _fetch_player_summaries(state, feeds, max_player_summaries_per_team, refresh, workers)


def _season_freshness(
    s_int: int, active_season: int, refresh: IngestionReport | None
) -> tuple[bool, float]:
    """`(is_active_season, ttl_seconds)` for a season feed (refresh force-revalidates active)."""
    is_act = s_int >= active_season
    return is_act, 0.0 if refresh is not None and is_act else 21600.0


def _run_feed_task(
    feeds: _Feeds,
    active_season: int,
    refresh: IngestionReport | None,
    task: tuple[Any, ...],
) -> Any:
    """Network/cache work for one feed task; never touches the ingestion state."""
    kind = task[0]
    if kind == "fpl":
        bootstrap = feeds.fpl.fetch_bootstrap_static(
            ttl_seconds=0.0 if refresh is not None else 3600.0
        )
        try:
            fixtures: list[dict[str, Any]] | None = feeds.fpl.fetch_fixtures(
                ttl_seconds=0.0 if refresh is not None else 1800.0
            )
            fixtures_error: Exception | None = None
        except Exception as exc:
            fixtures, fixtures_error = None, exc
        return bootstrap, fixtures, fixtures_error
    is_act, ttl = _season_freshness(task[1], active_season, refresh)
    if kind == "football-data":
        return feeds.football_data.fetch_season_csv(
            task[1], is_active_season=is_act, ttl_seconds=ttl
        )
    return feeds.understat.fetch_season_team_matches(task[1], ttl_seconds=ttl)


def _fetch_season_feeds(
    state: _IngestState,
    seasons: list[int],
    active_season: int,
    refresh: IngestionReport | None,
    fetch: Callable[[tuple[Any, ...]], Any],
) -> None:
    for s_int in seasons:
        is_act = s_int >= active_season
        try:
            m_df, b_df = fetch(("football-data", s_int))
            if not m_df.is_empty():
                state.match_frames.append(m_df)
                if is_act:
                    state.fd_final_count = m_df.filter(pl.col("game_state") == "FINAL").height
            if not b_df.is_empty():
                state.fd_box_frames.append(b_df)
        except Exception as exc:
            if refresh is not None and _is_not_published(exc):
                refresh.warn(f"Football-Data {s_int} season CSV is not published yet", exc)
            elif refresh is not None:
                refresh.fail(f"Football-Data {s_int} season CSV refresh failed", exc)
        try:
            us_df = fetch(("understat", s_int))
            if not us_df.is_empty():
                state.us_team_frames.append(us_df)
        except Exception as exc:
            if refresh is not None:
                refresh.warn(
                    f"Understat {s_int} team xG refresh failed; xG features may be stale", exc
                )


def _fetch_fpl_bootstrap_and_fixtures(
    state: _IngestState,
    active_season: int,
    refresh: IngestionReport | None,
    fetch: Callable[[tuple[Any, ...]], Any],
) -> bool:
    """Apply the FPL bootstrap and fixtures; returns whether both succeeded."""
    try:
        bootstrap, fixtures_raw, fixtures_error = fetch(("fpl",))
        state.teams_map = parse_bootstrap_teams_map(bootstrap)
        state.squad_df = parse_bootstrap_squad_df(bootstrap)
        if fixtures_error is not None:
            raise fixtures_error
        fx_df = parse_fixtures_payload(fixtures_raw, state.teams_map, season=active_season)
        if not fx_df.is_empty():
            state.match_frames.append(fx_df)
            state.fpl_final_count = fx_df.filter(pl.col("game_state") == "FINAL").height
        return True
    except Exception as exc:
        if refresh is not None:
            refresh.fail("FPL bootstrap/fixtures refresh failed", exc)
        return False


def _fetch_player_summaries(
    state: _IngestState,
    feeds: _Feeds,
    max_player_summaries_per_team: int,
    refresh: IngestionReport | None,
    workers: int = 1,
) -> None:
    """Refresh FPL player summaries, only after a successful bootstrap selected the players."""
    top_players = (
        state.squad_df.filter(pl.col("season_minutes") > 0)
        .sort(["team", "season_minutes"], descending=[False, True])
        .group_by("team", maintain_order=True)
        .head(max_player_summaries_per_team)
    )
    player_ids = [int(p_row["player_id"]) for p_row in top_players.iter_rows(named=True)]
    fetch_summary = prefetch(feeds.fpl.fetch_element_summary, player_ids, workers=workers)
    summary_failures: list[Exception] = []
    for pid in player_ids:
        try:
            fetch_summary(pid)
        except Exception as exc:
            summary_failures.append(exc)
    if refresh is not None and summary_failures:
        refresh.warn(
            f"{len(summary_failures)} FPL player summaries failed to refresh; "
            "Stage 2 player logs may be stale for those players",
            summary_failures[0],
        )
