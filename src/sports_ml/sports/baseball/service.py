"""Baseball (MLB + NPB) orchestration: ingestion, features, training, backtest, predict, score."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal, cast

import numpy as np
import polars as pl
from rich.console import Console

from sports_ml.config import RANDOM_SEED, Settings
from sports_ml.core.data.concurrency import ExecutionBudget, make_budget
from sports_ml.core.data.health import DataSourceHealthResult
from sports_ml.core.errors import UserInputError
from sports_ml.core.modeling.evaluation import (
    evaluate_multiclass_probabilities,
    evaluate_probabilities,
)
from sports_ml.core.modeling.predictor import matchup_concurrency
from sports_ml.core.modeling.registry import ModelRegistry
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
    check_baseball_data_sources,
    derive_active_baseball_season,
)
from sports_ml.sports.baseball.ingestion_steps import (
    _download_mlb_boxscores,
    _ingest_mlb,
    _ingest_npb,
    _IngestContext,
    _IngestFrames,
    _reconcile_silver,
    _report_baseball_coverage,
    _resolve_target_years,
)
from sports_ml.sports.baseball.models import (
    BaseballMatchupPrediction,
    BaseballMatchupPredictor,
    Stage1BaseballGameModel,
    Stage2BaseballPlayerModel,
    build_and_persist_baseball_gold_features,
    load_baseball_scored_games,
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

__all__ = [
    "_download_mlb_boxscores",
    "backtest_baseball",
    "build_baseball_features",
    "check_baseball_sources",
    "ingest_baseball",
    "normalize_baseball_league",
    "predict_baseball",
    "run_baseball_ingestion",
    "score_baseball",
    "sync_baseball_current_season",
    "train_baseball",
]


def normalize_baseball_league(league: str) -> str:
    """Canonicalize `--league` to 'mlb', 'npb', or 'all'."""
    lg = league.strip().lower()
    if lg not in {"mlb", "npb", "all"}:
        raise UserInputError(
            f"Unsupported baseball league '{league}'. Expected 'mlb', 'npb', or 'all'."
        )
    return lg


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
    budget: ExecutionBudget | None = None,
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
        budget=budget,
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
        budget=make_budget(request.concurrency),
    )
    console.print(
        f"[bold green]Ingestion complete[/bold green] for sport='baseball' "
        f"(league='{lg_mode}', active_season={active_yr}, "
        f"silver_games={b_games_df.height})."
    )


def sync_baseball_current_season(settings: Settings, console: Console, *, debug: bool) -> None:
    """Live sync of both leagues' active season before `predict --watched`."""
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
    with matchup_concurrency(b_predictor, request.concurrency):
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


def score_baseball(
    settings: Settings,
    console: Console,
    *,
    team: str | None = None,
    last_games: int | None = None,
) -> None:
    """Score the live baseball prediction ledger and render the MLB and NPB tables."""
    mlb_rep, npb_rep = score_baseball_prediction_ledger(settings, team=team, last_games=last_games)
    if team is not None and mlb_rep is None and npb_rep is None:
        console.print(f"[yellow]No eligible scored games found for {team} (BASEBALL).[/yellow]")
        return
    rows = (
        load_baseball_scored_games(settings, team=team, last_games=last_games)
        if team is not None
        else None
    )
    if rows is not None and not rows.is_empty():
        from sports_ml.core.reporting import render_scored_games_table

        if "league" in rows.columns:
            mlb_rows = rows.filter(pl.col("league") == "MLB")
            npb_rows = rows.filter(pl.col("league") == "NPB")
        else:
            mlb_rows = rows
            npb_rows = pl.DataFrame()
        if not mlb_rows.is_empty():
            assert team is not None
            render_scored_games_table(
                console,
                mlb_rows,
                sport="baseball",
                team=team,
                date_col="game_date",
                home_col="home_team",
                away_col="away_team",
                home_prob_col="home_win_prob",
                away_prob_col="away_win_prob",
                actual_col="home_win",
                actual_labels={0: "Away", 1: "Home"},
                event_seq_col="event_seq",
            )
        if not npb_rows.is_empty():
            assert team is not None
            render_scored_games_table(
                console,
                npb_rows,
                sport="baseball",
                team=team,
                date_col="game_date",
                home_col="home_team",
                away_col="away_team",
                home_prob_col="home_win_prob",
                away_prob_col="away_win_prob",
                draw_prob_col="draw_prob",
                actual_col="outcome_1x2",
                actual_labels={0: "Home", 1: "Draw", 2: "Away"},
                event_seq_col="event_seq",
            )
    if mlb_rep is not None:
        render_mlb_score(console, mlb_rep)
    if npb_rep is not None:
        render_npb_score(console, npb_rep)
