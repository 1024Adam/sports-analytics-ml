"""Football (NFL) orchestration: ingest, features, train, backtest, predict, score, health."""

from __future__ import annotations

from typing import Any

import polars as pl
from rich.console import Console

from sports_ml.config import Settings
from sports_ml.core.data.concurrency import ExecutionBudget, make_budget
from sports_ml.core.data.health import DataSourceHealthResult
from sports_ml.core.errors import UserInputError
from sports_ml.core.features.seasons import parse_iso_date
from sports_ml.orchestration.refresh import (
    IngestionReport,
    InsufficientTrainingDataError,
    TrainingSummary,
    bundle_summary,
)
from sports_ml.sports.football.features import (
    build_and_persist_football_gold_features,
    build_and_persist_football_stage2_features,
)
from sports_ml.sports.football.ingestion import (
    FootballIngestionReport,
    FootballOddsIngestor,
    FootballSilverReconciler,
    NflverseClient,
    NflverseIngestor,
    check_football_data_sources,
)
from sports_ml.sports.football.reporting import (
    render_football_backtest,
    render_football_predictions,
    render_football_score,
)
from sports_ml.sports.plugin import IngestRequest, PredictRequest


def normalize_football_league(league: str) -> str:
    """Accept 'nfl' or 'all' (case-insensitive) and return the canonical 'nfl'."""
    lg = league.strip().lower()
    if lg not in {"nfl", "all"}:
        raise UserInputError(f"Unsupported football league '{league}'. Only 'nfl' is implemented.")
    return "nfl"


def run_football_ingestion(
    settings: Settings,
    *,
    from_year: int | None,
    current_season: bool,
    start_date: str | None,
    end_date: str | None,
    offline: bool = False,
    verbose: bool = True,
    refresh: IngestionReport | None = None,
    console: Console | None = None,
    budget: ExecutionBudget | None = None,
) -> FootballIngestionReport:
    """Sync nflverse assets into Silver.

    With `refresh`, active-season assets are force-revalidated, required assets that are missing
    or served from a stale cache fail the report, and optional feeds (odds, weather, snap counts,
    injuries, Next Gen Stats) only add warnings.
    """
    console = console or Console()
    settings.paths.ensure_dirs(sport="football")
    client = NflverseClient(settings.paths.raw_dir / "football" / "nflverse", offline=offline)
    reconciler = FootballSilverReconciler(settings.paths.silver_dir / "football")
    ingestor = NflverseIngestor(
        client, reconciler, active_ttl_seconds=0.0 if refresh is not None else None
    )
    if verbose:
        console.print("[dim]Syncing nflverse data (cached assets are reused)...[/dim]")
    report = ingestor.ingest(
        from_year=from_year,
        current_season=current_season,
        start_date=parse_iso_date(start_date, "--start-date"),
        end_date=parse_iso_date(end_date, "--end-date"),
    )
    if refresh is not None:
        _assess_football_refresh(report, client.stale_assets, reconciler, ingestor, refresh)
    _sync_football_odds(settings, offline=offline, refresh=refresh)
    if not offline:
        try:
            _sync_football_forecasts(
                settings,
                reconciler.read_games(),
                verbose=verbose,
                refresh=refresh,
                console=console,
                budget=budget,
            )
        except Exception as exc:
            if refresh is None:
                raise
            refresh.warn("Football forecast weather sync failed (optional feed)", exc)
    return report


def _sync_football_odds(
    settings: Settings, *, offline: bool, refresh: IngestionReport | None
) -> None:
    odds_ingestor = FootballOddsIngestor(settings.paths.raw_dir / "odds")
    silver_dir = settings.paths.silver_dir / "football"
    if refresh is None:
        odds_ingestor.persist_to_silver(silver_dir, offline=offline)
        return
    try:
        odds_ingestor.persist_to_silver(silver_dir, offline=offline)
    except Exception as exc:
        refresh.warn("Football odds refresh failed; market features may be stale", exc)


def _assess_football_refresh(
    report: FootballIngestionReport,
    stale_assets: list[str],
    reconciler: FootballSilverReconciler,
    ingestor: NflverseIngestor,
    refresh: IngestionReport,
) -> None:
    season = ingestor.active_season
    games = reconciler.read_games().filter(pl.col("season") == season)
    completed = games.filter(pl.col("game_state") == "FINAL")
    latest = completed["game_date"].max() if not completed.is_empty() else None
    refresh.note(
        f"NFL {season}: {completed.height} of {games.height} scheduled games completed "
        f"(latest {latest!s}); missing assets: {list(report.missing_assets)}."
    )
    if "players" in report.missing_assets:
        refresh.fail("Required nflverse asset 'players' is not available")

    missing_active = set(report.missing_assets_by_season.get(season, ()))
    for asset in sorted(missing_active & {"pbp", "player_stats"}):
        message = f"Required nflverse asset '{asset}' for {season} is not available"
        if completed.height:
            refresh.fail(f"{message} although {completed.height} game(s) are complete")
        else:
            refresh.note(f"{message} yet (no completed games).")

    required_stale = {"schedules", f"pbp_{season}", f"player_stats_{season}"}
    for asset in sorted(set(stale_assets)):
        message = f"nflverse '{asset}' refresh failed; using stale cached data"
        if asset in required_stale:
            refresh.fail(message)
        else:
            refresh.warn(message)

    if completed.height:
        _warn_optional_football_feeds(report, reconciler, completed, season, refresh)


def _warn_optional_football_feeds(
    report: FootballIngestionReport,
    reconciler: FootballSilverReconciler,
    completed: pl.DataFrame,
    season: int,
    refresh: IngestionReport,
) -> None:
    for label, flags in (
        ("snap counts", report.has_snap_counts),
        ("injury reports", report.has_injury_report),
        ("Next Gen Stats", report.has_ngs),
    ):
        if not flags.get(season, True):
            refresh.warn(f"nflverse {label} for {season} are unavailable (optional feed).")
    if reconciler.team_logs_path.exists():
        logged = set(pl.read_parquet(reconciler.team_logs_path)["game_id"].to_list())
        lagging = [g for g in completed["game_id"].to_list() if g not in logged]
        if lagging:
            refresh.warn(
                f"{len(lagging)} completed NFL game(s) have no play-by-play team logs yet; "
                "nflverse may still be publishing them."
            )


def _sync_football_forecasts(
    settings: Settings,
    games: pl.DataFrame,
    *,
    verbose: bool = True,
    refresh: IngestionReport | None = None,
    console: Console | None = None,
    budget: ExecutionBudget | None = None,
) -> None:
    """Cache Open-Meteo forecasts for outdoor venues; weather is optional, so failures only warn."""
    from sports_ml.sports.football.ingestion.weather import (
        OpenMeteoForecastClient,
        sync_football_forecasts,
    )

    console = console or Console()
    client = OpenMeteoForecastClient(settings.paths.raw_dir / "football" / "weather")
    if verbose:
        console.print(
            "[dim]Syncing forecast weather (the first run downloads ~150 venue-seasons; "
            "later runs reuse the cache)...[/dim]"
        )
    sync = sync_football_forecasts(games, client, budget=budget)
    if verbose:
        console.print(
            f"Forecast weather: {sync.windows_requested} venue windows "
            f"({sync.windows_from_cache} cached, {sync.windows_failed} failed)."
        )
    for failure in sync.failures[:3]:
        console.print(f"[yellow]Forecast sync warning: {failure}[/yellow]")
    if refresh is not None and sync.windows_failed:
        refresh.warn(f"{sync.windows_failed} forecast weather window(s) failed (optional feed).")


def ingest_football(settings: Settings, request: IngestRequest, console: Console) -> None:
    """`sports-ml ingest --sport football`: sync nflverse and print the completion line."""
    if request.seasons is not None:
        raise UserInputError(
            "Football ingestion supports --from-year, --current-season, "
            "--start-date/--end-date, and --offline (not --seasons)."
        )
    report = run_football_ingestion(
        settings,
        from_year=request.from_year,
        current_season=request.current_season,
        start_date=request.start_date,
        end_date=request.end_date,
        offline=request.offline,
        console=console,
        budget=make_budget(request.concurrency),
    )
    console.print(
        f"[bold green]Ingestion complete[/bold green] for sport='football' "
        f"(league='nfl', seasons={','.join(str(s) for s in report.seasons)}, "
        f"silver_games={report.games_rows}, team_logs={report.team_log_rows}, "
        f"player_logs={report.player_log_rows}, availability={report.availability_rows}, "
        f"missing_assets={list(report.missing_assets)})."
    )


def sync_football_current_season(settings: Settings, console: Console, *, debug: bool) -> None:
    """Best-effort active-season sync used before `predict --watched`."""
    run_football_ingestion(
        settings,
        from_year=None,
        current_season=True,
        start_date=None,
        end_date=None,
        verbose=debug,
        console=console,
    )


def build_football_features(settings: Settings, console: Console) -> None:
    """Rebuild Stage 1 and Stage 2 Gold features and print the row counts."""
    try:
        stage1 = build_and_persist_football_gold_features(settings)
        stage2 = build_and_persist_football_stage2_features(settings, stage1_df=stage1)
    except FileNotFoundError as exc:
        raise UserInputError(str(exc)) from exc
    console.print(
        f"[bold green]Gold features built[/bold green] for sport='football': "
        f"Stage 1 rows={stage1.height}, Stage 2 rows={stage2.height}."
    )


def check_football_sources(settings: Settings) -> list[DataSourceHealthResult]:
    """Probe nflverse feed connectivity and schema contracts."""
    return list(check_football_data_sources(settings.paths.raw_dir))


def train_football(
    settings: Settings,
    *,
    version: str,
    include_stage2: bool,
    console: Console,
    require_stage2: bool = False,
) -> TrainingSummary:
    """Rebuild Gold features and publish a football model bundle."""
    from sports_ml.sports.football.models import train_football_stage1_bundle

    try:
        gold = build_and_persist_football_gold_features(settings)
        stage2 = (
            build_and_persist_football_stage2_features(settings, stage1_df=gold)
            if include_stage2
            else None
        )
        result = train_football_stage1_bundle(
            gold,
            settings.paths.artifacts_dir,
            model_version=version,
            stage2_df=stage2,
            require_stage2=include_stage2 and require_stage2,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise InsufficientTrainingDataError(str(exc)) from exc
    lines: list[str] = []
    if include_stage2 and result.stage2_model is None:
        lines.append("[yellow]No completed player rows found — Stage 2 was not trained.[/yellow]")
    metrics = ", ".join(f"{k}={v:.4f}" for k, v in result.validation_metrics.items())
    lines.append(
        f"[bold green]Training complete[/bold green] for sport='football' "
        f"(version={version}): Stage 1 games={result.n_training_games}, "
        f"Stage 2 rows={result.n_stage2_rows}.\nValidation: {metrics}\n"
        f"Artifacts: {result.bundle_dir}"
    )
    return bundle_summary(
        result.bundle_dir,
        version,
        stage2_rows=result.n_stage2_rows,
        stage2_trained=result.stage2_model is not None,
        message="\n".join(lines),
    )


def backtest_football(settings: Settings, *, stage: str, n_splits: int, console: Console) -> None:
    """Run the walk-forward Stage 1 backtest and/or Stage 2 holdout and render the report."""
    from sports_ml.sports.football.models import (
        evaluate_football_market,
        evaluate_football_stage2_holdout,
        run_football_stage1_walk_forward_backtest,
    )

    if stage not in {"1", "2", "all"}:
        raise UserInputError("--stage must be '1', '2', or 'all'.")
    try:
        gold = build_and_persist_football_gold_features(settings)
        completed = gold.filter(pl.col("home_score").is_not_null())
        holdout = max(1, n_splits)
        n_seasons = completed["season"].n_unique()
        result = None
        if stage in {"1", "all"}:
            result = run_football_stage1_walk_forward_backtest(
                completed,
                min_train_seasons=max(1, n_seasons - holdout),
                n_bootstrap=200,
            )
        stage2_metrics = None
        if stage in {"2", "all"}:
            stage2_df = build_and_persist_football_stage2_features(settings, stage1_df=gold)
            if stage2_df.is_empty():
                raise ValueError("No Stage 2 player rows available; re-run football ingestion.")
            stage2_metrics = evaluate_football_stage2_holdout(
                completed, stage2_df, n_holdout_seasons=min(holdout, max(1, n_seasons - 1))
            )
    except (FileNotFoundError, ValueError) as exc:
        raise UserInputError(str(exc)) from exc
    market = None
    if result is not None:
        games_path = settings.paths.silver_dir / "football" / "games.parquet"
        market = evaluate_football_market(result.oof_predictions, pl.read_parquet(games_path))
    render_football_backtest(console, result, stage2_metrics, market)


def predict_football(settings: Settings, request: PredictRequest, console: Console) -> None:
    """Sync (unless offline), predict the requested slate/team/matchup, and render."""
    from sports_ml.sports.football.models import FootballMatchupPredictor

    if request.team and request.matchup:
        raise UserInputError("Specify either --team or --matchup, not both.")
    if request.n_games is not None and not request.team:
        raise UserInputError("--games requires --team to be specified.")
    normalize_football_league(request.league)
    if not request.offline:
        run_football_ingestion(
            settings,
            from_year=None,
            current_season=True,
            start_date=None,
            end_date=None,
            verbose=request.debug,
            console=console,
        )
    artifact_dir = settings.paths.artifacts_dir / "football" / "latest"
    if request.debug:
        console.print("[dim]Rebuilding features and predicting (about 15-30 s)...[/dim]")
    try:
        predictor = FootballMatchupPredictor.from_artifacts(artifact_dir, settings=settings)
        predictions = _football_predictions(predictor, request)
    except (FileNotFoundError, ValueError) as exc:
        raise UserInputError(str(exc)) from exc
    render_football_predictions(
        console, predictions, verbose=request.verbose, show_warnings=request.show_warnings
    )


def _football_predictions(predictor: Any, request: PredictRequest) -> list[Any]:
    include_players = request.include_players
    if request.team:
        return list(
            predictor.predict_team_next_games(
                request.team,
                n_games=request.n_games if request.n_games is not None else 1,
                from_date=request.game_date,
                include_players=include_players,
            )
        )
    if request.game_date is not None and request.season is None and request.week is None:
        return list(
            predictor.predict_date(
                request.game_date, include_players=include_players, matchup_filter=request.matchup
            )
        )
    target = predictor.upcoming_week()
    season = request.season if request.season is not None else (target[0] if target else None)
    week = request.week if request.week is not None else (target[1] if target else None)
    if season is None or week is None:
        raise ValueError("No upcoming games found; pass --season and --week.")
    return list(
        predictor.predict_week(
            season, week, include_players=include_players, matchup_filter=request.matchup
        )
    )


def score_football(
    settings: Settings,
    console: Console,
    *,
    team: str | None = None,
    last_games: int | None = None,
) -> None:
    """Score the football prediction ledger and render the report."""
    from sports_ml.sports.football.models import (
        load_football_scored_games,
        score_football_prediction_ledger,
    )

    try:
        if team is not None:
            rows = load_football_scored_games(settings, team=team, last_games=last_games)
            if rows.is_empty():
                console.print(
                    f"[yellow]No eligible scored games found for {team} (FOOTBALL).[/yellow]"
                )
                return
            score = score_football_prediction_ledger(settings, team=team, last_games=last_games)
        else:
            score = score_football_prediction_ledger(settings)
    except (FileNotFoundError, ValueError) as exc:
        raise UserInputError(str(exc)) from exc
    if team is not None:
        rows = load_football_scored_games(settings, team=team, last_games=last_games)
        from sports_ml.core.reporting import render_scored_games_table

        render_scored_games_table(
            console,
            rows,
            sport="football",
            team=team,
            date_col="game_date",
            home_col="home_team",
            away_col="away_team",
            home_prob_col="home_win_prob",
            away_prob_col="away_win_prob",
            actual_col="home_win",
            actual_labels={0: "Away", 1: "Home"},
        )
    render_football_score(console, score)
