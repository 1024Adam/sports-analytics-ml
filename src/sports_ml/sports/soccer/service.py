"""EPL soccer orchestration: ingestion, features, training, backtest, prediction, scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np
import polars as pl
from rich.console import Console

from sports_ml.config import RANDOM_SEED, Settings
from sports_ml.core.data.cache import (
    cache_stem,
    list_cached_files,
    read_cached_bytes,
    read_cached_json,
)
from sports_ml.core.data.health import DataSourceHealthResult
from sports_ml.core.features.seasons import expand_target_seasons
from sports_ml.core.modeling.evaluation import evaluate_multiclass_probabilities
from sports_ml.core.modeling.registry import ModelRegistry
from sports_ml.orchestration.refresh import (
    IngestionReport,
    InsufficientTrainingDataError,
    TrainingSummary,
    bundle_summary,
)
from sports_ml.sports.plugin import IngestRequest, PredictRequest
from sports_ml.sports.soccer.features.player import build_soccer_stage2_player_features
from sports_ml.sports.soccer.ingestion import (
    FootballDataClient,
    FPLAPIClient,
    NonLeagueFixturesIngestor,
    SoccerShotEventsIngestor,
    SoccerSilverReconciler,
    UnderstatClient,
    check_soccer_data_sources,
    derive_active_epl_season,
    parse_bootstrap_squad_df,
    parse_bootstrap_teams_map,
    parse_element_summary_payload,
    parse_fixtures_payload,
    parse_football_data_csv,
    parse_understat_player_matches_payload,
    parse_understat_team_matches_payload,
)
from sports_ml.sports.soccer.models import (
    SoccerMatchupPrediction,
    SoccerMatchupPredictor,
    Stage1SoccerMatchModel,
    Stage2SoccerPlayerModel,
    build_and_persist_soccer_gold_features,
    run_soccer_stage1_walk_forward_backtest,
    score_soccer_prediction_ledger,
)
from sports_ml.sports.soccer.reporting import (
    render_soccer_backtest,
    render_soccer_predictions,
    render_soccer_score,
)

SLUG = "soccer"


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


def run_soccer_ingestion(
    settings: Settings,
    *,
    seasons: str | None = None,
    from_year: int | str | None = None,
    current_season: bool = False,
    offline: bool = False,
    max_player_summaries_per_team: int = 25,
    refresh: IngestionReport | None = None,
    console: Console | None = None,
) -> pl.DataFrame:
    """Execute hybrid FPL + Understat + Football-Data ingestion and reconcile into Silver tables.

    With `refresh`, the active-season feeds are force-revalidated and failures are recorded on
    `refresh` (Football-Data and FPL are required; Understat and player summaries are optional).
    Date windows are not supported by these season-level feeds. Ingestion prints nothing;
    `console` only mirrors the other sports' signatures.
    """
    _ = console
    settings.paths.ensure_dirs(sport=SLUG)
    raw_fpl_dir = settings.paths.raw_dir / "fpl_api"
    raw_us_dir = settings.paths.raw_dir / "understat"
    raw_fd_dir = settings.paths.raw_dir / "football_data"
    silver_dir = settings.paths.silver_dir / SLUG

    reconciler = SoccerSilverReconciler(silver_dir=silver_dir)
    feeds = _Feeds(
        fpl=FPLAPIClient(cache_dir=raw_fpl_dir),
        understat=UnderstatClient(cache_dir=raw_us_dir),
        football_data=FootballDataClient(cache_dir=raw_fd_dir),
        raw_fpl_dir=raw_fpl_dir,
        raw_us_dir=raw_us_dir,
        raw_fd_dir=raw_fd_dir,
    )

    active_season = derive_active_epl_season()
    target_seasons = set(
        expand_target_seasons(
            active_season=active_season,
            seasons=seasons,
            from_year=from_year,
        )
    )
    if current_season or from_year is not None or not target_seasons:
        target_seasons.add(active_season)

    state = _IngestState()
    _load_cached_season_feeds(state, feeds)
    _load_cached_fpl(state, feeds, active_season)
    if not offline:
        _fetch_live_feeds(
            state,
            feeds,
            target_seasons=target_seasons,
            active_season=active_season,
            refresh=refresh,
            max_player_summaries_per_team=max_player_summaries_per_team,
        )
    _load_cached_element_summaries(state, feeds, active_season)

    reconciled_matches = _reconcile_matches_and_logs(reconciler, state)
    _reconcile_auxiliary_tables(settings, reconciler, reconciled_matches, raw_us_dir)

    if refresh is not None:
        _report_soccer_coverage(
            reconciler, active_season, state.fd_final_count, state.fpl_final_count, refresh
        )
    if reconciler.matches_path.exists():
        return pl.read_parquet(reconciler.matches_path)
    return pl.DataFrame()


def _season_from_start_year(start_yr: int) -> int:
    return int(f"{start_yr}{start_yr + 1}")


def _load_cached_season_feeds(state: _IngestState, feeds: _Feeds) -> None:
    """Parse pre-cached Football-Data CSVs and Understat JSONs."""
    if feeds.raw_fd_dir.exists():
        for csv_path in list_cached_files(feeds.raw_fd_dir, "E0_*.csv"):
            code = cache_stem(csv_path).split("_")[1]
            s_int = _season_from_start_year(2000 + int(code[:2]))
            csv_text = read_cached_bytes(csv_path).decode("utf-8", errors="replace")
            m_df, b_df = parse_football_data_csv(csv_text, season=s_int)
            if not m_df.is_empty():
                state.match_frames.append(m_df)
            if not b_df.is_empty():
                state.fd_box_frames.append(b_df)

    if feeds.raw_us_dir.exists():
        for us_path in list_cached_files(feeds.raw_us_dir, "epl_teams_*.json"):
            s_int = _season_from_start_year(int(cache_stem(us_path).split("_")[-1]))
            payload = read_cached_json(us_path)
            if payload is not None:
                us_df = parse_understat_team_matches_payload(payload, season=s_int)
                if not us_df.is_empty():
                    state.us_team_frames.append(us_df)
        for usp_path in list_cached_files(feeds.raw_us_dir, "epl_players_*.json"):
            s_int = _season_from_start_year(int(cache_stem(usp_path).split("_")[-1]))
            payload = read_cached_json(usp_path)
            if isinstance(payload, list):
                usp_df = parse_understat_player_matches_payload(payload, season=s_int)
                if not usp_df.is_empty():
                    state.us_player_frames.append(usp_df)


def _load_cached_fpl(state: _IngestState, feeds: _Feeds, active_season: int) -> None:
    """Parse the pre-cached FPL bootstrap and fixtures."""
    bootstrap_cached = read_cached_json(feeds.raw_fpl_dir / "bootstrap_static.json.gz")
    if isinstance(bootstrap_cached, dict):
        state.teams_map = parse_bootstrap_teams_map(bootstrap_cached)
        state.squad_df = parse_bootstrap_squad_df(bootstrap_cached)

    fixtures_cached = read_cached_json(feeds.raw_fpl_dir / "fixtures.json.gz")
    if isinstance(fixtures_cached, list) and state.teams_map:
        fx_df = parse_fixtures_payload(fixtures_cached, state.teams_map, season=active_season)
        if not fx_df.is_empty():
            state.match_frames.append(fx_df)


def _fetch_live_feeds(
    state: _IngestState,
    feeds: _Feeds,
    *,
    target_seasons: set[int],
    active_season: int,
    refresh: IngestionReport | None,
    max_player_summaries_per_team: int,
) -> None:
    _fetch_season_feeds(state, feeds, target_seasons, active_season, refresh)
    fpl_ready = _fetch_fpl_bootstrap_and_fixtures(state, feeds, active_season, refresh)
    if fpl_ready and not state.squad_df.is_empty():
        _fetch_player_summaries(state, feeds, max_player_summaries_per_team, refresh)


def _fetch_season_feeds(
    state: _IngestState,
    feeds: _Feeds,
    target_seasons: set[int],
    active_season: int,
    refresh: IngestionReport | None,
) -> None:
    for s_int in sorted(target_seasons):
        is_act = s_int >= active_season
        force_fresh = refresh is not None and is_act
        try:
            m_df, b_df = feeds.football_data.fetch_season_csv(
                s_int, is_active_season=is_act, ttl_seconds=0.0 if force_fresh else 21600.0
            )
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
            us_df = feeds.understat.fetch_season_team_matches(
                s_int, ttl_seconds=0.0 if force_fresh else 21600.0
            )
            if not us_df.is_empty():
                state.us_team_frames.append(us_df)
        except Exception as exc:
            if refresh is not None:
                refresh.warn(
                    f"Understat {s_int} team xG refresh failed; xG features may be stale", exc
                )


def _fetch_fpl_bootstrap_and_fixtures(
    state: _IngestState,
    feeds: _Feeds,
    active_season: int,
    refresh: IngestionReport | None,
) -> bool:
    """Fetch FPL bootstrap and fixtures; returns whether both succeeded."""
    try:
        bootstrap = feeds.fpl.fetch_bootstrap_static(
            ttl_seconds=0.0 if refresh is not None else 3600.0
        )
        state.teams_map = parse_bootstrap_teams_map(bootstrap)
        state.squad_df = parse_bootstrap_squad_df(bootstrap)
        fixtures_raw = feeds.fpl.fetch_fixtures(ttl_seconds=0.0 if refresh is not None else 1800.0)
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
) -> None:
    top_players = (
        state.squad_df.filter(pl.col("season_minutes") > 0)
        .sort(["team", "season_minutes"], descending=[False, True])
        .group_by("team", maintain_order=True)
        .head(max_player_summaries_per_team)
    )
    summary_failures: list[Exception] = []
    for p_row in top_players.iter_rows(named=True):
        pid = int(p_row["player_id"])
        try:
            feeds.fpl.fetch_element_summary(pid)
        except Exception as exc:
            summary_failures.append(exc)
    if refresh is not None and summary_failures:
        refresh.warn(
            f"{len(summary_failures)} FPL player summaries failed to refresh; "
            "Stage 2 player logs may be stale for those players",
            summary_failures[0],
        )


def _load_cached_element_summaries(state: _IngestState, feeds: _Feeds, active_season: int) -> None:
    summaries_dir = feeds.raw_fpl_dir / "element_summaries"
    if not (summaries_dir.exists() and not state.squad_df.is_empty() and state.teams_map):
        return
    p_lookup = {
        int(r["player_id"]): (str(r["player_name"]), str(r["team"]), str(r["position_group"]))
        for r in state.squad_df.iter_rows(named=True)
    }
    for sum_file in list_cached_files(summaries_dir, "*.json"):
        stem_str = cache_stem(sum_file)
        if not stem_str.isdigit():
            continue
        pid = int(stem_str)
        if pid not in p_lookup:
            continue
        p_name, t_code, pos_grp = p_lookup[pid]
        sum_payload = read_cached_json(sum_file)
        if not isinstance(sum_payload, dict):
            continue
        out_df, g_df = parse_element_summary_payload(
            pid, p_name, t_code, pos_grp, sum_payload, state.teams_map, season=active_season
        )
        if not out_df.is_empty():
            state.outfield_frames.append(out_df)
        if not g_df.is_empty():
            state.gk_frames.append(g_df)


def _reconcile_matches_and_logs(
    reconciler: SoccerSilverReconciler, state: _IngestState
) -> pl.DataFrame | None:
    reconciled_matches: pl.DataFrame | None = None
    if state.match_frames:
        reconciled_matches = reconciler.reconcile_matches(
            pl.concat(state.match_frames, how="vertical")
        )
    elif reconciler.matches_path.exists():
        reconciled_matches = pl.read_parquet(reconciler.matches_path)

    fd_box_all = pl.concat(state.fd_box_frames, how="vertical") if state.fd_box_frames else None
    us_team_all = pl.concat(state.us_team_frames, how="vertical") if state.us_team_frames else None
    us_player_all = (
        pl.concat(state.us_player_frames, how="vertical") if state.us_player_frames else None
    )

    team_logs_df: pl.DataFrame | None = None
    if reconciled_matches is not None and not reconciled_matches.is_empty():
        team_logs_df = reconciler.reconcile_team_match_logs(
            reconciled_matches,
            football_data_box_df=fd_box_all,
            understat_teams_df=us_team_all,
        )

    if state.outfield_frames:
        reconciler.reconcile_outfield_match_logs(
            pl.concat(state.outfield_frames, how="vertical"),
            understat_players_df=us_player_all,
        )
    if state.gk_frames:
        reconciler.reconcile_gk_match_logs(
            pl.concat(state.gk_frames, how="vertical"),
            team_logs_df=team_logs_df,
        )
    return reconciled_matches


def _reconcile_auxiliary_tables(
    settings: Settings,
    reconciler: SoccerSilverReconciler,
    reconciled_matches: pl.DataFrame | None,
    raw_us_dir: Path,
) -> None:
    nl_ingestor = NonLeagueFixturesIngestor(
        cache_dir=settings.paths.raw_dir / "non_league_fixtures"
    )
    nl_df = nl_ingestor.load_cached_non_league_fixtures()
    reconciler.reconcile_all_competitions_schedule(
        nl_df,
        epl_matches_df=reconciled_matches,
    )

    shot_ingestor = SoccerShotEventsIngestor(understat_dir=raw_us_dir)
    t_shot_micro_df, _ = shot_ingestor.load_cached_shot_micro_logs()
    if not t_shot_micro_df.is_empty():
        reconciler.reconcile_team_shot_micro_logs(t_shot_micro_df)


def _is_not_published(exc: BaseException) -> bool:
    """True when an HTTP source answered 404, i.e. the asset is not published (yet)."""
    return isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 404


def _report_soccer_coverage(
    reconciler: SoccerSilverReconciler,
    active_season: int,
    fd_final: int | None,
    fpl_final: int | None,
    report: IngestionReport,
) -> None:
    if fd_final is not None and fpl_final is not None and fd_final < fpl_final:
        report.warn(
            f"Football-Data lists {fd_final} completed matches but FPL lists {fpl_final}; "
            "box-score statistics for the newest matches may arrive later."
        )
    if not reconciler.matches_path.exists():
        report.note("No EPL matches are stored yet.")
        return
    season_matches = pl.read_parquet(reconciler.matches_path).filter(
        pl.col("season") == active_season
    )
    completed = season_matches.filter(pl.col("game_state") == "FINAL")
    latest = completed["match_date"].max() if not completed.is_empty() else None
    report.note(
        f"EPL active season {active_season}: {completed.height} of {season_matches.height} "
        f"fixtures completed (latest {latest!s})."
    )


def ingest_soccer(settings: Settings, request: IngestRequest, console: Console) -> None:
    """Run `sports-ml ingest --sport soccer` and print the completion line."""
    active_season = derive_active_epl_season()
    resolved_seasons = expand_target_seasons(
        active_season=active_season,
        seasons=request.seasons,
        from_year=request.from_year,
    )
    matches_df = run_soccer_ingestion(
        settings,
        seasons=request.seasons,
        from_year=request.from_year,
        current_season=request.current_season,
        offline=request.offline,
        console=console,
    )
    seasons_note = (
        f", seasons={','.join(str(s) for s in resolved_seasons)}" if resolved_seasons else ""
    )
    console.print(
        f"[bold green]Ingestion complete[/bold green] for sport='{SLUG}' "
        f"(active_season={active_season}{seasons_note}, "
        f"silver_matches={matches_df.height})."
    )


def sync_soccer_current_season(settings: Settings, console: Console, *, debug: bool) -> None:
    """Best-effort live sync of the active EPL season used before `predict --watched`."""
    _ = debug
    run_soccer_ingestion(settings, current_season=True, offline=False, console=console)


def build_soccer_features(settings: Settings, console: Console) -> None:
    """Rebuild EPL Gold feature tables and print the row-count line."""
    s1_df, s2_df, _, _ = build_and_persist_soccer_gold_features(settings)
    console.print(
        f"[bold green]Gold features built[/bold green] for sport='{SLUG}': "
        f"Stage 1 rows={s1_df.height}, Stage 2 rows={s2_df.height}."
    )


def backtest_soccer(settings: Settings, *, stage: str, n_splits: int, console: Console) -> None:
    """Run the EPL walk-forward Stage 1 backtest (and Stage 2 MAE) and render the report."""
    s1_df, s2_df, _, _ = build_and_persist_soccer_gold_features(settings)
    completed_s1 = s1_df.filter(pl.col("outcome_1x2").is_not_null())
    n_unique_ts = completed_s1["start_time_utc"].n_unique()
    eff_splits = min(n_splits, max(1, n_unique_ts // 3))
    val_reserve_groups = max(eff_splits, int(n_unique_ts * 0.3))
    eff_min_train = max(2, n_unique_ts - val_reserve_groups)

    bt_soccer = run_soccer_stage1_walk_forward_backtest(
        completed_s1,
        n_splits=eff_splits,
        min_train_groups=eff_min_train,
    )
    render_soccer_backtest(console, bt_soccer.benchmark_report, stage=stage)

    if stage in {"2", "all"} and not s2_df.is_empty():
        s2_soccer_model = Stage2SoccerPlayerModel(random_seed=RANDOM_SEED)
        s2_soccer_model.fit(s2_df)
        s2_preds = s2_soccer_model.predict(s2_df)
        actual_gi = (s2_preds["goals"] + s2_preds["assists"]).cast(pl.Float64)
        err_arr = (s2_preds["proj_goal_involvements"] - actual_gi).abs().to_numpy()
        mae_gi = float(err_arr.mean()) if err_arr.size > 0 else 0.0
        console.print(
            f"[bold cyan]Stage 2 Outfield Goal Involvements (G+A) MAE[/bold cyan]: {mae_gi:.4f}"
        )


def train_soccer(
    settings: Settings,
    *,
    version: str,
    include_stage2: bool,
    console: Console,
    require_stage2: bool = False,
    auto_ingest: bool = True,
) -> TrainingSummary:
    """Rebuild EPL Gold features from all Silver history and publish a model bundle.

    Raises `InsufficientTrainingDataError` when completed history (or, with `require_stage2`,
    player rows) is too thin; nothing is published in that case. `auto_ingest` controls whether
    missing Silver tables trigger the legacy fallback ingestion used by `sports-ml train`.
    """
    silver_dir = settings.paths.silver_dir / SLUG
    if auto_ingest and (
        not (silver_dir / "matches.parquet").exists()
        or not (silver_dir / "team_match_logs.parquet").exists()
    ):
        console.print(
            "[yellow]Soccer Silver tables incomplete — running ingestion first...[/yellow]"
        )
        run_soccer_ingestion(settings, seasons="20242025", current_season=True, console=console)

    try:
        s1_df, s2_df, team_feat_df, gk_feat_df = build_and_persist_soccer_gold_features(settings)
    except FileNotFoundError as exc:
        raise InsufficientTrainingDataError(str(exc)) from exc
    completed_s1 = s1_df.filter(pl.col("outcome_1x2").is_not_null())
    if completed_s1.is_empty():
        raise InsufficientTrainingDataError(
            "No completed FINAL matches found in Silver/Gold tables to train on."
        )

    s1_soccer_model = Stage1SoccerMatchModel(random_seed=RANDOM_SEED)
    s1_soccer_model.fit(completed_s1)
    s1_preds = s1_soccer_model.predict(completed_s1)

    probs_mat = np.column_stack(
        [
            s1_preds["home_win_prob"].to_numpy(),
            s1_preds["draw_prob"].to_numpy(),
            s1_preds["away_win_prob"].to_numpy(),
        ]
    )
    m_metrics = evaluate_multiclass_probabilities(
        probs_mat,
        completed_s1["outcome_1x2"].cast(pl.Int64).to_numpy(),
    )

    s2_soccer_model: Stage2SoccerPlayerModel | None = None
    s2_soccer_train_df: pl.DataFrame | None = None
    s2_soccer_cols: list[str] | None = None

    if include_stage2 and not s2_df.is_empty():
        s2_soccer_train_df, s2_soccer_model = _fit_stage2(
            silver_dir, team_feat_df, gk_feat_df, s1_preds
        )
        s2_soccer_cols = s2_soccer_model.feature_columns
    elif include_stage2 and require_stage2:
        raise InsufficientTrainingDataError(
            "No soccer player rows are available to train the required Stage 2 model."
        )

    registry = ModelRegistry(artifacts_dir=settings.paths.artifacts_dir)
    bundle_dir = registry.save_bundle(
        sport=SLUG,
        model_version=version,
        stage1_model=s1_soccer_model,
        stage1_train_df=completed_s1,
        stage1_feature_columns=s1_soccer_model.feature_columns,
        validation_metrics={
            "rps": m_metrics.rps,
            "log_loss": m_metrics.log_loss,
            "brier_score": m_metrics.brier_score,
            "ece": m_metrics.ece,
            "accuracy": m_metrics.accuracy,
        },
        stage2_model=s2_soccer_model,
        stage2_train_df=s2_soccer_train_df,
        stage2_feature_columns=s2_soccer_cols,
        update_latest=True,
        require_stage2=include_stage2 and require_stage2,
    )
    return bundle_summary(
        bundle_dir,
        version,
        stage2_rows=s2_soccer_train_df.height if s2_soccer_train_df is not None else 0,
        stage2_trained=s2_soccer_model is not None,
        message=(
            f"[bold green]Trained & saved soccer model bundle[/bold green] at "
            f"'{bundle_dir}' (include_stage2={include_stage2}, rps={m_metrics.rps:.4f}, "
            f"log_loss={m_metrics.log_loss:.4f})."
        ),
    )


def _fit_stage2(
    silver_dir: Path,
    team_feat_df: pl.DataFrame,
    gk_feat_df: pl.DataFrame,
    s1_preds: pl.DataFrame,
) -> tuple[pl.DataFrame, Stage2SoccerPlayerModel]:
    outfield_path = silver_dir / "outfield_match_logs.parquet"
    if not outfield_path.exists():
        raise InsufficientTrainingDataError(
            f"Soccer player logs not found at '{outfield_path}'; Stage 2 cannot be trained."
        )
    silver_outfield = pl.read_parquet(outfield_path)
    train_df = build_soccer_stage2_player_features(
        silver_outfield,
        team_feat_df,
        gk_feat_df,
        stage1_predictions=s1_preds,
    )
    model = Stage2SoccerPlayerModel(random_seed=RANDOM_SEED)
    model.fit(train_df)
    return train_df, model


def predict_soccer(settings: Settings, request: PredictRequest, console: Console) -> None:
    """Sync the active season (unless offline), predict EPL matches, and render them."""
    target_date = (
        request.game_date if request.game_date is not None else datetime.now(tz=UTC).date()
    )
    artifact_dir = settings.paths.artifacts_dir / SLUG / "latest"

    if not request.offline:
        run_soccer_ingestion(settings, current_season=True, offline=False, console=console)
    s_predictor = SoccerMatchupPredictor.from_artifacts(artifact_dir, settings=settings)
    s_predictions: list[SoccerMatchupPrediction]
    if request.team:
        s_predictions = s_predictor.predict_team_next_games(
            request.team,
            n_games=request.n_games if request.n_games is not None else 1,
            from_date=request.game_date,
            include_players=request.include_players,
            offline=request.offline,
            persist_ledger=True,
        )
    else:
        s_predictions = s_predictor.predict_date(
            target_date,
            include_players=request.include_players,
            matchup_filter=request.matchup,
            offline=request.offline,
            persist_ledger=True,
        )
    render_soccer_predictions(
        console, s_predictions, verbose=request.verbose, show_warnings=request.show_warnings
    )


def score_soccer(settings: Settings, console: Console) -> None:
    """Score the live EPL prediction ledger and render the report."""
    render_soccer_score(console, score_soccer_prediction_ledger(settings))


def check_soccer_sources(settings: Settings) -> list[DataSourceHealthResult]:
    """Probe the EPL upstream feeds for connectivity and schema contracts."""
    return list(check_soccer_data_sources(settings.paths.raw_dir))
