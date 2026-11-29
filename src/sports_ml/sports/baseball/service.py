"""Baseball (MLB + NPB) orchestration: ingestion, features, training, backtest, predict, score."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal, cast

import numpy as np
import polars as pl
from rich.console import Console

from sports_ml.config import RANDOM_SEED, Settings
from sports_ml.core.cache import (
    cache_stem,
    list_cached_files,
    read_cached_json,
)
from sports_ml.core.errors import UserInputError
from sports_ml.core.evaluation import (
    evaluate_multiclass_probabilities,
    evaluate_probabilities,
)
from sports_ml.core.health import DataSourceHealthResult
from sports_ml.core.registry import ModelRegistry
from sports_ml.core.seasons import parse_start_year_token
from sports_ml.orchestration.refresh import (
    IngestionReport,
    InsufficientTrainingDataError,
    TrainingSummary,
    bundle_summary,
)
from sports_ml.sports.baseball.ingestion import (
    BaseballSilverReconciler,
    MLBStatsAPIClient,
    NPBClient,
    StatcastClient,
    build_npb_team_logs_from_games,
    check_baseball_data_sources,
    derive_active_baseball_season,
    parse_mlb_boxscore_payload,
    parse_mlb_schedule_payload,
    parse_mlb_schedule_team_logs,
    parse_npb_boxscore_payload,
    parse_npb_schedule_payload,
    parse_statcast_batter_metrics_csv,
    parse_statcast_pitcher_metrics_csv,
    parse_statcast_team_metrics_csv,
)
from sports_ml.sports.baseball.models import (
    BaseballMatchupPrediction,
    BaseballMatchupPredictor,
    Stage1BaseballGameModel,
    Stage2BaseballPlayerModel,
    build_and_persist_baseball_gold_features,
    run_baseball_stage1_walk_forward_backtest,
    score_baseball_prediction_ledger,
)
from sports_ml.sports.baseball.reporting import (
    render_baseball_predictions,
    render_mlb_backtest,
    render_mlb_score,
    render_npb_backtest,
    render_npb_score,
)
from sports_ml.sports.plugin import IngestRequest, PredictRequest

_BoxMeta = tuple[int, date, datetime, int]
_BoxParser = Callable[..., tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]]


def normalize_baseball_league(league: str) -> str:
    """Canonicalize `--league` to 'mlb', 'npb', or 'all'."""
    lg = league.strip().lower()
    if lg not in {"mlb", "npb", "all"}:
        raise UserInputError(
            f"Unsupported baseball league '{league}'. Expected 'mlb', 'npb', or 'all'."
        )
    return lg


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


def run_baseball_ingestion(
    settings: Settings,
    *,
    league: str = "all",
    seasons: str | None = None,
    from_year: int | str | None = None,
    current_season: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
    offline: bool = False,
    refresh: IngestionReport | None = None,
    console: Console | None = None,
) -> pl.DataFrame:
    """Execute hybrid MLB StatsAPI + Statcast + NPB ingestion and reconcile into Silver tables.

    With `refresh`, each requested league's active-season schedule is force-revalidated through
    its own source and failures are recorded per league on `refresh`.
    """
    out = console if console is not None else Console()
    settings.paths.ensure_dirs(sport="baseball")
    raw_mlb_dir = settings.paths.raw_dir / "baseball" / "mlb_api"
    raw_sc_dir = settings.paths.raw_dir / "baseball" / "statcast"
    raw_npb_dir = settings.paths.raw_dir / "baseball" / "npb"
    silver_dir = settings.paths.silver_dir / "baseball"

    reconciler = BaseballSilverReconciler(silver_dir=silver_dir)
    mlb_client = MLBStatsAPIClient(cache_dir=raw_mlb_dir)
    # Statcast CSVs are read from the raw cache; the client is only constructed for parity.
    StatcastClient(cache_dir=raw_sc_dir)
    npb_client = NPBClient(cache_dir=raw_npb_dir)

    lg_mode = normalize_baseball_league(league)
    active_yr = derive_active_baseball_season()
    ctx = _IngestContext(
        raw_mlb_dir=raw_mlb_dir,
        raw_sc_dir=raw_sc_dir,
        raw_npb_dir=raw_npb_dir,
        active_year=active_yr,
        target_years=_resolve_target_years(
            seasons=seasons,
            from_year=from_year,
            current_season=current_season,
            active_year=active_yr,
        ),
        offline=offline,
        refresh=refresh,
        console=out,
    )
    frames = _IngestFrames()

    if lg_mode in {"mlb", "all"}:
        _ingest_mlb(ctx, mlb_client, frames, start_date=start_date, end_date=end_date)
    if lg_mode in {"npb", "all"}:
        _ingest_npb(ctx, npb_client, frames)

    _reconcile_silver(reconciler, frames)

    if refresh is not None:
        _report_baseball_coverage(
            reconciler,
            leagues=[lg for lg in ("MLB", "NPB") if lg_mode in {lg.lower(), "all"}],
            active_season=active_yr,
            boxscore_dirs={"MLB": raw_mlb_dir / "boxscores", "NPB": raw_npb_dir / "boxscores"},
            report=refresh,
        )

    if reconciler.games_path.exists():
        return pl.read_parquet(reconciler.games_path)
    return pl.DataFrame()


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
) -> None:
    """Download every missing completed-game MLB boxscore for `seasons` (cached permanently).

    Boxscores feed Stage 2 player logs only, so failures warn rather than fail the sport.
    """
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


def ingest_baseball(settings: Settings, request: IngestRequest, console: Console) -> None:
    """Run `sports-ml ingest --sport baseball` and print the completion line."""
    lg_mode = normalize_baseball_league(request.league)
    active_yr = derive_active_baseball_season()
    b_games_df = run_baseball_ingestion(
        settings,
        league=lg_mode,
        seasons=request.seasons,
        from_year=request.from_year,
        current_season=request.current_season,
        start_date=request.start_date,
        end_date=request.end_date,
        offline=request.offline,
        console=console,
    )
    console.print(
        f"[bold green]Ingestion complete[/bold green] for sport='baseball' "
        f"(league='{lg_mode}', active_season={active_yr}, "
        f"silver_games={b_games_df.height})."
    )


def sync_baseball_current_season(settings: Settings, console: Console, *, debug: bool) -> None:
    """Live sync of both leagues' active season before `predict starred`."""
    run_baseball_ingestion(
        settings, league="all", current_season=True, offline=False, console=console
    )


def build_baseball_features(settings: Settings, *, league: str, console: Console) -> None:
    """Rebuild Gold feature tables and print the row-count line."""
    lg_mode = normalize_baseball_league(league)
    s1_df, s2_df, _ = build_and_persist_baseball_gold_features(settings, league=lg_mode)
    console.print(
        f"[bold green]Gold features built[/bold green] for sport='baseball': "
        f"Stage 1 rows={s1_df.height}, Stage 2 rows={s2_df.height}."
    )


def check_baseball_sources(settings: Settings, *, league: str) -> list[DataSourceHealthResult]:
    """Probe the MLB StatsAPI, Statcast, and NPB feeds."""
    lg_mode = normalize_baseball_league(league)
    return list(
        check_baseball_data_sources(
            settings.paths.raw_dir, league=cast(Literal["mlb", "npb", "all"], lg_mode)
        )
    )


def backtest_baseball(
    settings: Settings, *, league: str, stage: str, n_splits: int, console: Console
) -> None:
    """Run the walk-forward backtest and render MLB, NPB, and optional Stage 2 results."""
    lg_mode = normalize_baseball_league(league)
    s1_df, s2_bat_df, s2_pit_df = build_and_persist_baseball_gold_features(settings, league=lg_mode)
    completed_s1 = s1_df.filter(pl.col("outcome_1x2").is_not_null())
    n_unique_ts = completed_s1["start_time_utc"].n_unique()
    eff_splits = min(n_splits, max(1, n_unique_ts // 3))
    val_reserve_groups = max(eff_splits, int(n_unique_ts * 0.3))
    eff_min_train = max(2, n_unique_ts - val_reserve_groups)

    bt_b = run_baseball_stage1_walk_forward_backtest(
        completed_s1,
        n_splits=eff_splits,
        min_train_groups=eff_min_train,
    )
    if bt_b.mlb_benchmark_report is not None:
        render_mlb_backtest(console, bt_b.mlb_benchmark_report, stage)
    if bt_b.npb_benchmark_report is not None:
        render_npb_backtest(console, bt_b.npb_benchmark_report, stage)

    if stage in {"2", "all"} and not s2_bat_df.is_empty():
        _render_stage2_batter_mae(console, s2_bat_df, s2_pit_df)


def _render_stage2_batter_mae(
    console: Console, s2_bat_df: pl.DataFrame, s2_pit_df: pl.DataFrame
) -> None:
    s2_b_model = Stage2BaseballPlayerModel(random_seed=RANDOM_SEED)
    s2_b_model.fit(s2_bat_df, s2_pit_df if not s2_pit_df.is_empty() else None)
    s2_b_preds = s2_b_model.predict_batters(s2_bat_df)
    err_tb = (
        (s2_b_preds["proj_total_bases"] - s2_b_preds["total_bases"].cast(pl.Float64))
        .abs()
        .to_numpy()
    )
    mae_tb = float(err_tb.mean()) if err_tb.size > 0 else 0.0
    console.print(f"[bold cyan]Stage 2 Batter Total Bases MAE[/bold cyan]: {mae_tb:.4f}")


def _stage1_validation_metrics(s1_preds: pl.DataFrame) -> dict[str, float]:
    """In-sample Stage 1 metrics: MLB 2-way headline metrics, NPB RPS, NPB fallback."""
    val_metrics: dict[str, float] = {}
    mlb_preds = s1_preds.filter(pl.col("league") == "MLB")
    if not mlb_preds.is_empty():
        m_eval = evaluate_probabilities(
            mlb_preds["home_win_prob"].to_numpy(),
            mlb_preds["home_win"].cast(pl.Int64).to_numpy(),
        )
        val_metrics["log_loss"] = m_eval.log_loss
        val_metrics["brier_score"] = m_eval.brier_score
        val_metrics["ece"] = m_eval.ece
        val_metrics["accuracy"] = m_eval.accuracy

    npb_preds = s1_preds.filter(pl.col("league") == "NPB")
    if not npb_preds.is_empty():
        n_mat = np.column_stack(
            [
                npb_preds["home_win_prob"].to_numpy(),
                npb_preds["draw_prob"].to_numpy(),
                npb_preds["away_win_prob"].to_numpy(),
            ]
        )
        n_eval = evaluate_multiclass_probabilities(
            n_mat,
            npb_preds["outcome_1x2"].cast(pl.Int64).to_numpy(),
        )
        val_metrics["npb_rps"] = n_eval.rps
        if "log_loss" not in val_metrics:
            val_metrics["log_loss"] = n_eval.log_loss
            val_metrics["brier_score"] = n_eval.brier_score
    return val_metrics


def _ingest_missing_silver(settings: Settings, lg_mode: str, console: Console) -> None:
    silver_dir = settings.paths.silver_dir / "baseball"
    if (
        not (silver_dir / "games.parquet").exists()
        or not (silver_dir / "team_game_logs.parquet").exists()
    ):
        console.print(
            "[yellow]Baseball Silver tables incomplete — running ingestion first...[/yellow]"
        )
        run_baseball_ingestion(settings, league=lg_mode, current_season=True, console=console)


def _fit_stage2(
    s2_bat_df: pl.DataFrame,
    s2_pit_df: pl.DataFrame,
    *,
    include_stage2: bool,
    require_stage2: bool,
) -> Stage2BaseballPlayerModel | None:
    if include_stage2 and not s2_bat_df.is_empty():
        model = Stage2BaseballPlayerModel(random_seed=RANDOM_SEED)
        model.fit(s2_bat_df, s2_pit_df if not s2_pit_df.is_empty() else None)
        return model
    if include_stage2 and require_stage2:
        raise InsufficientTrainingDataError(
            "No baseball batter player rows are available to train the required Stage 2 model."
        )
    return None


def train_baseball(
    settings: Settings,
    *,
    version: str,
    include_stage2: bool,
    league: str,
    console: Console,
    require_stage2: bool = False,
    auto_ingest: bool = True,
) -> TrainingSummary:
    """Rebuild Gold features from all Silver history and publish a baseball model bundle.

    Raises `InsufficientTrainingDataError` when history (or required player rows) is too thin.
    """
    lg_mode = normalize_baseball_league(league)
    if auto_ingest:
        _ingest_missing_silver(settings, lg_mode, console)

    try:
        s1_df, s2_bat_df, s2_pit_df = build_and_persist_baseball_gold_features(
            settings, league="all"
        )
    except FileNotFoundError as exc:
        raise InsufficientTrainingDataError(str(exc)) from exc
    completed_s1 = s1_df.filter(pl.col("outcome_1x2").is_not_null())
    if completed_s1.is_empty():
        raise InsufficientTrainingDataError(
            "No completed FINAL baseball games found in Silver/Gold tables to train on."
        )

    s1_b_model = Stage1BaseballGameModel(random_seed=RANDOM_SEED)
    s1_b_model.fit(completed_s1)
    val_metrics = _stage1_validation_metrics(s1_b_model.predict(completed_s1))

    s2_b_model = _fit_stage2(
        s2_bat_df, s2_pit_df, include_stage2=include_stage2, require_stage2=require_stage2
    )
    s2_b_train_df = s2_bat_df if s2_b_model is not None else None

    registry = ModelRegistry(artifacts_dir=settings.paths.artifacts_dir)
    bundle_dir = registry.save_bundle(
        sport="baseball",
        model_version=version,
        stage1_model=s1_b_model,
        stage1_train_df=completed_s1,
        stage1_feature_columns=s1_b_model.feature_columns,
        validation_metrics=val_metrics,
        stage2_model=s2_b_model,
        stage2_train_df=s2_b_train_df,
        stage2_feature_columns=s2_b_model.feature_columns if s2_b_model is not None else None,
        update_latest=True,
        require_stage2=include_stage2 and require_stage2,
    )
    return bundle_summary(
        bundle_dir,
        version,
        stage2_rows=s2_b_train_df.height if s2_b_train_df is not None else 0,
        stage2_trained=s2_b_model is not None,
        message=(
            f"[bold green]Trained & saved baseball model bundle[/bold green] at "
            f"'{bundle_dir}' (include_stage2={include_stage2}, "
            f"log_loss={val_metrics.get('log_loss', 0.0):.4f})."
        ),
    )


def predict_baseball(settings: Settings, request: PredictRequest, console: Console) -> None:
    """Sync (unless offline), predict, and render MLB/NPB matchups."""
    lg_mode = normalize_baseball_league(request.league)
    target_date = (
        request.game_date if request.game_date is not None else datetime.now(tz=UTC).date()
    )
    artifact_dir = settings.paths.artifacts_dir / "baseball" / "latest"
    if not request.offline:
        run_baseball_ingestion(
            settings, league=lg_mode, current_season=True, offline=False, console=console
        )
    b_predictor = BaseballMatchupPredictor.from_artifacts(artifact_dir, settings=settings)
    b_predictions: list[BaseballMatchupPrediction]
    if request.team:
        b_predictions = b_predictor.predict_team_next_games(
            request.team,
            n_games=request.n_games if request.n_games is not None else 1,
            from_date=request.game_date,
            include_players=request.include_players,
            offline=request.offline,
            persist_ledger=True,
        )
    else:
        b_predictions = b_predictor.predict_date(
            target_date,
            league=lg_mode,
            include_players=request.include_players,
            matchup_filter=request.matchup,
            event_seq=request.game_seq,
            offline=request.offline,
            persist_ledger=True,
        )
    render_baseball_predictions(
        console, b_predictions, verbose=request.verbose, show_warnings=request.show_warnings
    )


def score_baseball(settings: Settings, console: Console) -> None:
    """Score the live baseball prediction ledger and render the MLB and NPB tables."""
    mlb_rep, npb_rep = score_baseball_prediction_ledger(settings)
    if mlb_rep is not None:
        render_mlb_score(console, mlb_rep)
    if npb_rep is not None:
        render_npb_score(console, npb_rep)
