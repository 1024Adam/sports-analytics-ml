"""Hockey orchestration: ingestion, features, training, backtest, prediction and scoring.

Moved out of the CLI module so the CLI only parses options and dispatches through the hockey
plugin. Everything here renders with an injected Rich `Console`.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

import polars as pl
from rich.console import Console

from sports_ml.config import RANDOM_SEED, Settings
from sports_ml.core.data.cache import (
    cache_stem,
    list_cached_files,
    read_cached_bytes,
    resolve_cache_read_path,
)
from sports_ml.core.data.concurrency import ExecutionBudget, make_budget
from sports_ml.core.data.health import DataSourceHealthResult
from sports_ml.core.data.locks import file_lock
from sports_ml.core.features.seasons import expand_target_seasons
from sports_ml.core.modeling.evaluation import evaluate_probabilities
from sports_ml.core.modeling.predictor import matchup_concurrency
from sports_ml.core.modeling.registry import ModelRegistry
from sports_ml.orchestration.refresh import (
    IngestionReport,
    InsufficientTrainingDataError,
    TrainingSummary,
    bundle_summary,
)
from sports_ml.sports.hockey.features.player import build_stage2_player_features
from sports_ml.sports.hockey.ingestion.health import check_hockey_data_sources
from sports_ml.sports.hockey.ingestion.moneypuck import MoneyPuckClient, parse_moneypuck_teams_csv
from sports_ml.sports.hockey.ingestion.nhl_api import (
    NHLWebAPIClient,
    derive_active_nhl_season,
    parse_schedule_payload,
)
from sports_ml.sports.hockey.ingestion.odds import NHLOddsIngestor
from sports_ml.sports.hockey.ingestion.reconciler import HockeySilverReconciler
from sports_ml.sports.hockey.ingestion_steps import (
    _ingest_current_window,
    _ingest_date_range,
    _ingest_target_seasons,
    _IngestState,
    _LivePlan,
    _load_cached_nhl,
    _MoneyPuckData,
    _reconcile_game_logs,
    _reconcile_games,
    _reconcile_pbp_micro_logs,
    _verify_hockey_catch_up,
)
from sports_ml.sports.hockey.models.predictor import (
    HockeyMatchupPredictor,
    build_and_persist_gold_features,
    load_hockey_scored_games,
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
    budget: ExecutionBudget | None = None,
) -> pl.DataFrame:
    """Execute hybrid NHL Web API + MoneyPuck ingestion and reconcile into Silver tables.

    With `refresh`, the active season is caught up in full: every club schedule is re-fetched,
    every completed game without a cached boxscore is fetched (no tail limit), and failures are
    recorded on `refresh` instead of being suppressed. Ingestion prints nothing; `console` exists
    for signature parity with the other sports.

    A `budget` (opt-in, see `core.data.concurrency`) lets club schedules and boxscores download
    concurrently, bounded per provider; `None` keeps the sequential path.
    """
    settings.paths.ensure_dirs(sport="hockey")
    raw_nhl_dir = settings.paths.raw_dir / "nhl_api"
    raw_mp_dir = settings.paths.raw_dir / "moneypuck"
    silver_dir = settings.paths.silver_dir / "hockey"

    reconciler = HockeySilverReconciler(silver_dir=silver_dir)
    nhl_client = NHLWebAPIClient(cache_dir=raw_nhl_dir, budget=budget)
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

    state = _IngestState(
        nhl_client=nhl_client,
        max_boxscores=max_boxscores,
        refresh=refresh,
        workers=budget.limits.provider_requests if budget is not None else 1,
    )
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

    odds_ingestor = NHLOddsIngestor(cache_dir=settings.paths.raw_dir / "odds", budget=budget)
    nhl_odds_df = odds_ingestor.load_all_odds(offline=offline)

    with file_lock(silver_dir / ".hockey-snapshot"):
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
        budget=make_budget(request.concurrency),
    )
    seasons_note = (
        f", seasons={','.join(str(s) for s in resolved_seasons)}" if resolved_seasons else ""
    )
    console.print(
        f"[bold green]Ingestion complete[/bold green] for sport='hockey' "
        f"(active_season={active_season}{seasons_note}, silver_games={games_df.height})."
    )


def sync_hockey_current_season(settings: Settings, console: Console, *, debug: bool) -> None:
    """Best-effort live sync used before `predict --watched`."""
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
    with matchup_concurrency(predictor, request.concurrency):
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


def score_hockey(
    settings: Settings,
    console: Console,
    *,
    team: str | None = None,
    last_games: int | None = None,
) -> None:
    """Score the live prediction ledger against completed Silver games and render it."""
    if team is not None:
        rows = load_hockey_scored_games(settings, team=team, last_games=last_games)
        if rows.is_empty():
            console.print(f"[yellow]No eligible scored games found for {team} (HOCKEY).[/yellow]")
            return
        report = score_prediction_ledger(settings, team=team, last_games=last_games)
        assert report is not None
        render_hockey_score(console, report, team=team, rows=rows)
    else:
        report = score_prediction_ledger(settings)
        render_hockey_score(console, report)


def check_hockey_sources(settings: Settings, team: str) -> list[DataSourceHealthResult]:
    """Probe the upstream NHL/MoneyPuck feeds (`team` seeds the roster and MoneyPuck probes)."""
    return list(check_hockey_data_sources(settings.paths.raw_dir, team_code=team))
