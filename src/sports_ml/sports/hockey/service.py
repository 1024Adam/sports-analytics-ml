"""Hockey orchestration: ingestion, features, training, backtest, prediction and scoring.

Moved out of the CLI module so the CLI only parses options and dispatches through the hockey
plugin. Everything here renders with an injected Rich `Console`.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import polars as pl
from rich.console import Console

from sports_ml.config import RANDOM_SEED, Settings
from sports_ml.core.cache import (
    cache_stem,
    list_cached_files,
    read_cached_bytes,
    read_cached_json,
    resolve_cache_read_path,
)
from sports_ml.core.evaluation import BenchmarkComparisonReport, evaluate_probabilities
from sports_ml.core.health import DataSourceHealthResult
from sports_ml.core.registry import ModelRegistry
from sports_ml.core.seasons import expand_target_seasons
from sports_ml.orchestration.refresh import (
    IngestionReport,
    InsufficientTrainingDataError,
    TrainingSummary,
    bundle_summary,
)
from sports_ml.sports.hockey.constants import NHL_TEAMS_32, SILVER_TEAM_GAME_LOGS_SCHEMA
from sports_ml.sports.hockey.features.player import build_stage2_player_features
from sports_ml.sports.hockey.ingestion.health import check_hockey_data_sources
from sports_ml.sports.hockey.ingestion.moneypuck import MoneyPuckClient, parse_moneypuck_teams_csv
from sports_ml.sports.hockey.ingestion.nhl_api import (
    NHLWebAPIClient,
    derive_active_nhl_season,
    parse_boxscore_payload,
    parse_schedule_payload,
)
from sports_ml.sports.hockey.ingestion.odds import NHLOddsIngestor
from sports_ml.sports.hockey.ingestion.pbp_shots import NHLPbpShotsIngestor
from sports_ml.sports.hockey.ingestion.reconciler import HockeySilverReconciler
from sports_ml.sports.hockey.models.predictor import (
    HockeyMatchupPredictor,
    build_and_persist_gold_features,
    score_prediction_ledger,
)
from sports_ml.sports.hockey.models.stage1_game import (
    Stage1GameOutcomeModel,
    run_stage1_walk_forward_backtest,
)
from sports_ml.sports.hockey.models.stage2_player import Stage2PlayerProjectionModel
from sports_ml.sports.hockey.reporting import (
    render_hockey_backtest,
    render_hockey_predictions,
    render_hockey_score,
    render_hockey_stage2_mae,
)
from sports_ml.sports.plugin import IngestRequest, PredictRequest

# --------------------------------------------------------------------------------------
# Ingestion
# --------------------------------------------------------------------------------------


def _fetch_missing_boxscores(
    nhl_client: NHLWebAPIClient,
    games_df: pl.DataFrame,
    existing_boxscore_ids: set[int],
    *,
    max_games_per_run: int | None = None,
    failures: dict[int, Exception] | None = None,
) -> tuple[list[pl.DataFrame], list[pl.DataFrame], list[pl.DataFrame]]:
    """Fetch and parse boxscores for completed FINAL games not yet cached.

    When `failures` is provided, per-game fetch/parse errors are recorded there and the remaining
    games are still processed; otherwise the first error propagates.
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

    for gid in final_ids:
        try:
            box = nhl_client.fetch_game_boxscore(gid)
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
    for team_code in NHL_TEAMS_32:
        try:
            club_payload = state.nhl_client.fetch_club_schedule_season(
                team_code,
                season_int,
                is_active_season=is_act_s,
                ttl_seconds=club_ttl,
            )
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


def _ingest_team_schedule(state: _IngestState, team: str) -> None:
    active_s = derive_active_nhl_season()
    with contextlib.suppress(Exception):
        club_payload = state.nhl_client.fetch_club_schedule_season(
            team, active_s, is_active_season=True
        )
        club_games = parse_schedule_payload(club_payload)
        if not club_games.is_empty():
            state.ingest_games(club_games)


def _sync_live_nhl(state: _IngestState, plan: _LivePlan) -> None:
    """Query live NHL endpoints for the requested dates, seasons, current window and team."""
    if plan.start_date and plan.end_date:
        _ingest_date_range(state, plan.start_date, plan.end_date)
    if plan.target_seasons:
        _ingest_target_seasons(state, plan)
    if plan.effective_current_season and state.refresh is None:
        _ingest_current_window(state)
    if plan.team:
        _ingest_team_schedule(state, plan.team)


def _report_boxscore_failures(state: _IngestState) -> None:
    refresh = state.refresh
    if refresh is None or not state.boxscore_failures:
        return
    missing_ids = sorted(state.boxscore_failures)
    refresh.fail(
        f"{len(missing_ids)} completed NHL game(s) could not be fetched "
        f"(ids: {', '.join(str(i) for i in missing_ids[:5])}"
        f"{', ...' if len(missing_ids) > 5 else ''})",
        state.boxscore_failures[missing_ids[0]],
    )


@dataclass
class _MoneyPuckData:
    """MoneyPuck frames loaded so far, with the season start years already covered."""

    teams: list[pl.DataFrame] = field(default_factory=list)
    skaters: list[pl.DataFrame] = field(default_factory=list)
    goalies: list[pl.DataFrame] = field(default_factory=list)
    teams_years: set[int] = field(default_factory=set)
    skaters_years: set[int] = field(default_factory=set)
    goalies_years: set[int] = field(default_factory=set)


def _download_moneypuck(
    mp_client: MoneyPuckClient,
    data: _MoneyPuckData,
    season_start_years: set[int],
    refresh: IngestionReport | None,
) -> None:
    """Download (or load from fresh cache) MoneyPuck CSVs for each season start year."""

    def _moneypuck_unavailable(kind: str, yr: int, exc: Exception) -> None:
        if refresh is not None:
            refresh.warn(
                f"MoneyPuck {kind} refresh for {yr} failed; advanced stats may be stale or missing",
                exc,
            )

    active_yr = int(str(derive_active_nhl_season())[:4])
    for yr in sorted(season_start_years):
        is_act = yr == active_yr
        try:
            data.teams.append(mp_client.load_team_game_stats(yr, is_active_season=is_act))
            data.teams_years.add(yr)
        except Exception as exc:
            _moneypuck_unavailable("team", yr, exc)
        try:
            data.skaters.append(mp_client.load_skater_game_stats(yr, is_active_season=is_act))
            data.skaters_years.add(yr)
        except Exception as exc:
            _moneypuck_unavailable("skater", yr, exc)
        try:
            data.goalies.append(mp_client.load_goalie_game_stats(yr, is_active_season=is_act))
            data.goalies_years.add(yr)
        except Exception as exc:
            _moneypuck_unavailable("goalie", yr, exc)


def _load_cached_teams_all(
    mp_client: MoneyPuckClient, data: _MoneyPuckData, raw_mp_dir: Path
) -> None:
    teams_all_path = resolve_cache_read_path(raw_mp_dir / "teams_all.csv.gz")
    if teams_all_path is None:
        return
    raw_teams_all = pl.read_csv(teams_all_path)
    if "season" in raw_teams_all.columns:
        avail_yrs = [
            int(y) for y in raw_teams_all["season"].drop_nulls().cast(pl.Int32).unique().to_list()
        ]
        for season_yr in sorted(avail_yrs):
            if season_yr not in data.teams_years:
                data.teams.append(mp_client.load_team_game_stats(season_yr, is_active_season=False))
                data.teams_years.add(season_yr)
    elif not data.teams_years:
        data.teams.append(parse_moneypuck_teams_csv(raw_teams_all))


def _load_cached_season_csvs(
    raw_mp_dir: Path,
    pattern: str,
    loader: Callable[..., pl.DataFrame],
    loaded_years: set[int],
    out: list[pl.DataFrame],
) -> None:
    """Load cached `<kind>_<YYYY>.csv` files for seasons not already loaded."""
    for csv_path in list_cached_files(raw_mp_dir, pattern):
        stem = cache_stem(csv_path)
        if stem == "teams_all":
            continue
        token = stem.split("_", maxsplit=1)[1]
        if not token.isdigit():
            continue
        season_yr = int(token)
        if season_yr not in loaded_years:
            out.append(loader(season_yr, csv_bytes=read_cached_bytes(csv_path)))
            loaded_years.add(season_yr)


def _load_moneypuck(
    mp_client: MoneyPuckClient,
    raw_mp_dir: Path,
    *,
    season_start_years: set[int],
    offline: bool,
    refresh: IngestionReport | None,
) -> _MoneyPuckData:
    """Load cached MoneyPuck CSVs (and download live when online and seasons are known)."""
    data = _MoneyPuckData()
    if not offline and season_start_years:
        _download_moneypuck(mp_client, data, season_start_years, refresh)

    if raw_mp_dir.exists():
        _load_cached_teams_all(mp_client, data, raw_mp_dir)
        _load_cached_season_csvs(
            raw_mp_dir,
            "teams_*.csv",
            mp_client.load_team_game_stats,
            data.teams_years,
            data.teams,
        )
        _load_cached_season_csvs(
            raw_mp_dir,
            "skaters_*.csv",
            mp_client.load_skater_game_stats,
            data.skaters_years,
            data.skaters,
        )
        _load_cached_season_csvs(
            raw_mp_dir,
            "goalies_*.csv",
            mp_client.load_goalie_game_stats,
            data.goalies_years,
            data.goalies,
        )
    return data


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


def run_hockey_ingestion(
    settings: Settings,
    *,
    seasons: str | None = None,
    from_year: int | str | None = None,
    current_season: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
    offline: bool = False,
    max_boxscores: int | None = 120,
    team: str | None = None,
    refresh: IngestionReport | None = None,
    console: Console | None = None,
) -> pl.DataFrame:
    """Execute hybrid NHL Web API + MoneyPuck ingestion and reconcile into Silver tables.

    With `refresh`, the active season is caught up in full: every club schedule is re-fetched,
    every completed game without a cached boxscore is fetched (no tail limit), and failures are
    recorded on `refresh` instead of being suppressed. Ingestion prints nothing; `console` exists
    for signature parity with the other sports.
    """
    settings.paths.ensure_dirs(sport="hockey")
    raw_nhl_dir = settings.paths.raw_dir / "nhl_api"
    raw_mp_dir = settings.paths.raw_dir / "moneypuck"
    silver_dir = settings.paths.silver_dir / "hockey"

    reconciler = HockeySilverReconciler(silver_dir=silver_dir)
    nhl_client = NHLWebAPIClient(cache_dir=raw_nhl_dir)
    mp_client = (
        MoneyPuckClient(cache_dir=raw_mp_dir, ttl_seconds=0.0)
        if refresh is not None
        else MoneyPuckClient(cache_dir=raw_mp_dir)
    )

    active_s = derive_active_nhl_season()
    target_seasons = expand_target_seasons(
        active_season=active_s,
        seasons=seasons,
        from_year=from_year,
    )
    if refresh is not None:
        target_seasons = sorted({*target_seasons, active_s})
        max_boxscores = None
    effective_current_season = (
        current_season or (from_year is not None) or (active_s in target_seasons)
    )

    state = _IngestState(nhl_client=nhl_client, max_boxscores=max_boxscores, refresh=refresh)
    _load_cached_nhl(state, raw_nhl_dir)

    # Online runs query live endpoints when a date range, seasons, current season or team is set.
    if not offline and (
        start_date or end_date or effective_current_season or target_seasons or team
    ):
        plan = _LivePlan(
            start_date=start_date,
            end_date=end_date,
            target_seasons=target_seasons,
            active_season=active_s,
            effective_current_season=effective_current_season,
            team=team,
        )
        _sync_live_nhl(state, plan)
    _report_boxscore_failures(state)

    moneypuck = _load_moneypuck(
        mp_client,
        raw_mp_dir,
        season_start_years=state.season_start_years,
        offline=offline,
        refresh=refresh,
    )

    odds_ingestor = NHLOddsIngestor(cache_dir=settings.paths.raw_dir / "odds")
    nhl_odds_df = odds_ingestor.load_all_odds(offline=offline)

    reconciled_games_df = _reconcile_games(reconciler, state.schedule_frames, nhl_odds_df)
    _reconcile_game_logs(reconciler, state, moneypuck, reconciled_games_df)
    _reconcile_pbp_micro_logs(reconciler, raw_mp_dir, raw_nhl_dir)

    if refresh is not None:
        _verify_hockey_catch_up(
            state.seen_boxscore_ids,
            set(state.boxscore_failures),
            state.active_season_games,
            state.boxscores_fetched,
            refresh,
        )

    if reconciler.games_path.exists():
        return pl.read_parquet(reconciler.games_path)
    return pl.DataFrame()


def ingest_hockey(settings: Settings, request: IngestRequest, console: Console) -> None:
    """Run `sports-ml ingest` for hockey and print the completion line."""
    active_season = derive_active_nhl_season()
    resolved_seasons = expand_target_seasons(
        active_season=active_season,
        seasons=request.seasons,
        from_year=request.from_year,
    )
    games_df = run_hockey_ingestion(
        settings,
        seasons=request.seasons,
        from_year=request.from_year,
        current_season=request.current_season,
        start_date=request.start_date,
        end_date=request.end_date,
        offline=request.offline,
    )
    seasons_note = (
        f", seasons={','.join(str(s) for s in resolved_seasons)}" if resolved_seasons else ""
    )
    console.print(
        f"[bold green]Ingestion complete[/bold green] for sport='hockey' "
        f"(active_season={active_season}{seasons_note}, silver_games={games_df.height})."
    )


def sync_hockey_current_season(settings: Settings, console: Console, *, debug: bool) -> None:
    """Best-effort live sync used before `predict starred`."""
    run_hockey_ingestion(settings, current_season=True, offline=False, team=None)


# --------------------------------------------------------------------------------------
# Features, backtest, training
# --------------------------------------------------------------------------------------


def build_hockey_features(settings: Settings, console: Console) -> None:
    """Rebuild Gold feature tables from Silver and print the row-count line."""
    s1_df, s2_df, _, _ = build_and_persist_gold_features(settings)
    console.print(
        f"[bold green]Gold features built[/bold green] for sport='hockey': "
        f"Stage 1 rows={s1_df.height}, Stage 2 rows={s2_df.height}."
    )


def _stage2_points_mae(s2_df: pl.DataFrame) -> float:
    s2_model = Stage2PlayerProjectionModel(random_seed=RANDOM_SEED)
    s2_model.fit(s2_df)
    s2_preds = s2_model.predict(s2_df)
    err_arr = (s2_preds["proj_points"] - s2_preds["points"].cast(pl.Float64)).abs().to_numpy()
    return float(err_arr.mean()) if err_arr.size > 0 else 0.0


def backtest_hockey(settings: Settings, *, stage: str, n_splits: int, console: Console) -> None:
    """Run the walk-forward backtest and render the report."""
    s1_df, s2_df, _, _ = build_and_persist_gold_features(settings)
    completed_s1 = s1_df.filter(pl.col("home_win").is_not_null())

    n_unique_ts = completed_s1["start_time_utc"].n_unique()
    eff_splits = min(n_splits, max(1, n_unique_ts // 3))
    # Reserve >= 30% of the timeline (or >= 1 group/fold) for out-of-sample validation so
    # folds aren't starved down to a single timestamp when the dataset is large.
    val_reserve_groups = max(eff_splits, int(n_unique_ts * 0.3))
    eff_min_train = max(2, n_unique_ts - val_reserve_groups)

    bt = run_stage1_walk_forward_backtest(
        completed_s1,
        n_splits=eff_splits,
        min_train_groups=eff_min_train,
    )
    render_hockey_backtest(console, bt.benchmark_report, stage=stage)

    if stage in {"2", "all"} and not s2_df.is_empty():
        render_hockey_stage2_mae(console, _stage2_points_mae(s2_df))


class _Stage2Fit(NamedTuple):
    model: Stage2PlayerProjectionModel | None
    train_df: pl.DataFrame | None
    feature_columns: list[str] | None


def _fit_stage2(
    settings: Settings,
    *,
    s2_df: pl.DataFrame,
    team_feat_df: pl.DataFrame,
    goalie_feat_df: pl.DataFrame,
    s1_preds: pl.DataFrame,
    include_stage2: bool,
    require_stage2: bool,
) -> _Stage2Fit:
    if include_stage2 and not s2_df.is_empty():
        skater_path = settings.paths.silver_dir / "hockey" / "skater_game_logs.parquet"
        if not skater_path.exists():
            raise InsufficientTrainingDataError(
                f"Hockey skater logs not found at '{skater_path}'; Stage 2 cannot be trained."
            )
        silver_skaters = pl.read_parquet(skater_path)
        s2_train_df = build_stage2_player_features(
            silver_skaters,
            team_feat_df,
            goalie_feat_df,
            stage1_predictions=s1_preds,
        )
        s2_model = Stage2PlayerProjectionModel(random_seed=RANDOM_SEED)
        s2_model.fit(s2_train_df)
        return _Stage2Fit(s2_model, s2_train_df, s2_model.feature_columns)
    if include_stage2 and require_stage2:
        raise InsufficientTrainingDataError(
            "No hockey skater rows are available to train the required Stage 2 model."
        )
    return _Stage2Fit(None, None, None)


def train_hockey(
    settings: Settings,
    *,
    version: str,
    include_stage2: bool,
    console: Console,
    require_stage2: bool = False,
    auto_ingest: bool = True,
) -> TrainingSummary:
    """Rebuild Gold features from all Silver history and publish a hockey model bundle.

    Raises `InsufficientTrainingDataError` when completed history (or, with `require_stage2`,
    player rows) is too thin; nothing is published in that case. `auto_ingest` controls whether
    missing Silver tables trigger the legacy fallback ingestion used by `sports-ml train`.
    """
    silver_dir = settings.paths.silver_dir / "hockey"
    if auto_ingest and (
        not (silver_dir / "games.parquet").exists()
        or not (silver_dir / "team_game_logs.parquet").exists()
    ):
        console.print(
            "[yellow]Silver tables incomplete — running incremental ingestion first...[/yellow]"
        )
        run_hockey_ingestion(settings, seasons="20242025", current_season=True, max_boxscores=40)

    try:
        s1_df, s2_df, team_feat_df, goalie_feat_df = build_and_persist_gold_features(settings)
    except FileNotFoundError as exc:
        raise InsufficientTrainingDataError(str(exc)) from exc
    completed_s1 = s1_df.filter(pl.col("home_win").is_not_null())
    if completed_s1.is_empty():
        raise InsufficientTrainingDataError(
            "No completed FINAL games found in Silver/Gold tables to train on."
        )

    s1_model = Stage1GameOutcomeModel(random_seed=RANDOM_SEED)
    s1_model.fit(completed_s1)
    s1_preds = s1_model.predict(completed_s1)

    metrics = evaluate_probabilities(
        s1_preds["home_win_prob"].to_numpy(),
        completed_s1["home_win"].cast(pl.Int64).to_numpy(),
    )

    stage2 = _fit_stage2(
        settings,
        s2_df=s2_df,
        team_feat_df=team_feat_df,
        goalie_feat_df=goalie_feat_df,
        s1_preds=s1_preds,
        include_stage2=include_stage2,
        require_stage2=require_stage2,
    )

    registry = ModelRegistry(artifacts_dir=settings.paths.artifacts_dir)
    bundle_dir = registry.save_bundle(
        sport="hockey",
        model_version=version,
        stage1_model=s1_model,
        stage1_train_df=completed_s1,
        stage1_feature_columns=s1_model.feature_columns,
        validation_metrics={
            "log_loss": metrics.log_loss,
            "brier_score": metrics.brier_score,
            "ece": metrics.ece,
            "accuracy": metrics.accuracy,
        },
        stage2_model=stage2.model,
        stage2_train_df=stage2.train_df,
        stage2_feature_columns=stage2.feature_columns,
        update_latest=True,
        require_stage2=include_stage2 and require_stage2,
    )
    return bundle_summary(
        bundle_dir,
        version,
        stage2_rows=stage2.train_df.height if stage2.train_df is not None else 0,
        stage2_trained=stage2.model is not None,
        message=(
            f"[bold green]Trained & saved model bundle[/bold green] at '{bundle_dir}' "
            f"(include_stage2={include_stage2}, log_loss={metrics.log_loss:.4f})."
        ),
    )


# --------------------------------------------------------------------------------------
# Prediction, scoring, source checks
# --------------------------------------------------------------------------------------


def predict_hockey(settings: Settings, request: PredictRequest, console: Console) -> None:
    """Sync (unless offline), predict the requested slate, and render the tables."""
    target_date = (
        request.game_date if request.game_date is not None else datetime.now(tz=UTC).date()
    )
    artifact_dir = settings.paths.artifacts_dir / "hockey" / "latest"

    if not request.offline:
        run_hockey_ingestion(settings, current_season=True, offline=False, team=request.team)

    predictor = HockeyMatchupPredictor.from_artifacts(artifact_dir, settings=settings)
    if request.team:
        predictions = predictor.predict_team_next_games(
            request.team,
            n_games=request.n_games if request.n_games is not None else 1,
            from_date=request.game_date,
            include_players=request.include_players,
            offline=request.offline,
            persist_ledger=True,
        )
    else:
        predictions = predictor.predict_date(
            target_date,
            include_players=request.include_players,
            matchup_filter=request.matchup,
            offline=request.offline,
            persist_ledger=True,
        )
    render_hockey_predictions(
        console, predictions, verbose=request.verbose, show_warnings=request.show_warnings
    )


def score_hockey(settings: Settings, console: Console) -> None:
    """Score the live prediction ledger against completed Silver games and render it."""
    report: BenchmarkComparisonReport = score_prediction_ledger(settings)
    render_hockey_score(console, report)


def check_hockey_sources(settings: Settings, team: str) -> list[DataSourceHealthResult]:
    """Probe the upstream NHL/MoneyPuck feeds (`team` seeds the roster and MoneyPuck probes)."""
    return list(check_hockey_data_sources(settings.paths.raw_dir, team_code=team))
