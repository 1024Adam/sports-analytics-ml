"""Rich renderers for the hockey CLI (`predict`, `backtest`, `score-predictions`)."""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl
from rich.console import Console
from rich.table import Table

from sports_ml.core.formatting import format_game_start, format_outcome_probabilities
from sports_ml.core.modeling.evaluation import BenchmarkComparisonReport
from sports_ml.core.reporting import render_market_disagreement_table
from sports_ml.sports.hockey.models.predictor import MatchupPrediction, PlayerMatchupProjections


def _game_table(predictions: Sequence[MatchupPrediction], *, verbose: bool) -> Table:
    game_table = Table(title="Stage 1 — Calibrated Game Win Probabilities")
    game_table.add_column("Date / Time (local)", style="white", no_wrap=True)
    game_table.add_column("Matchup", style="cyan", no_wrap=True)
    game_table.add_column("Prediction", justify="center")
    game_table.add_column("P(Away)", justify="right")
    game_table.add_column("P(Home)", justify="right")
    if verbose:
        game_table.add_column("Expected Goals (A-H)", justify="right")
        game_table.add_column("Goalies (A-H)")

    for pred in predictions:
        away_probability, home_probability = format_outcome_probabilities(
            (pred.away_win_prob, pred.home_win_prob)
        )
        predicted_team = (
            pred.away_team if pred.away_win_prob >= pred.home_win_prob else pred.home_team
        )
        row = [
            " ".join(format_game_start(pred.start_time_utc, pred.game_date)),
            f"{pred.away_team} @ {pred.home_team}",
            predicted_team,
            away_probability,
            home_probability,
        ]
        if verbose:
            row.extend(
                [
                    f"{pred.expected_away_goals:.2f} - {pred.expected_home_goals:.2f}",
                    f"{pred.away_goalie_status} / {pred.home_goalie_status}",
                ]
            )
        game_table.add_row(*row)
    return game_table


def _skater_table(team_code: str, pos_label: str, pos_df: pl.DataFrame) -> Table:
    pos_table = Table(title=f"{team_code} — {pos_label} ({pos_df.height})")
    pos_table.add_column("Player", no_wrap=True)
    pos_table.add_column("Pos", style="cyan")
    pos_table.add_column("E[TOI]", justify="right")
    pos_table.add_column("E[G]", justify="right")
    pos_table.add_column("E[A]", justify="right")
    pos_table.add_column("E[PTS]", justify="right", style="bold green")
    pos_table.add_column("E[SOG]", justify="right")
    pos_table.add_column("P(1+ G)", justify="right")
    pos_table.add_column("P(1+ PT)", justify="right")

    for s_row in pos_df.iter_rows(named=True):
        pos_table.add_row(
            str(s_row["player_name"]),
            str(s_row["position_group"]),
            f"{float(s_row['proj_toi_min']):.1f}",
            f"{float(s_row['proj_goals']):.2f}",
            f"{float(s_row['proj_assists']):.2f}",
            f"{float(s_row['proj_points']):.2f}",
            f"{float(s_row['proj_sog']):.2f}",
            f"{float(s_row.get('prob_1plus_goal', 0.0)):.1%}",
            f"{float(s_row['prob_1plus_point']):.1%}",
        )
    return pos_table


def _goalie_table(team_code: str, proj: PlayerMatchupProjections, goalie_status: str) -> Table:
    team_goalies = (
        proj.goalies.filter(pl.col("team") == team_code)
        if not proj.goalies.is_empty() and "team" in proj.goalies.columns
        else pl.DataFrame()
    )
    goalie_table = Table(title=f"{team_code} — Goalies ({team_goalies.height})")
    goalie_table.add_column("Goalie", no_wrap=True)
    goalie_table.add_column("Pos", style="cyan")
    goalie_table.add_column("Status")
    goalie_table.add_column("E[SA]", justify="right")
    goalie_table.add_column("E[GA]", justify="right")
    goalie_table.add_column("E[SV]", justify="right")
    goalie_table.add_column("E[SV%]", justify="right", style="bold green")

    for g_row in team_goalies.iter_rows(named=True):
        g_name = str(g_row.get("player_name") or f"Goalie {g_row.get('player_id', '')}")
        goalie_table.add_row(
            g_name,
            "G",
            goalie_status,
            f"{float(g_row['proj_shots_against']):.1f}",
            f"{float(g_row['proj_goals_against']):.2f}",
            f"{float(g_row['proj_saves']):.1f}",
            f"{float(g_row['proj_save_pct']):.3f}",
        )
    return goalie_table


def _render_player_projections(console: Console, pred: MatchupPrediction) -> None:
    proj = pred.player_projections
    if proj is None:
        return
    console.print(
        f"\n[bold cyan]Stage 2 — Player Projections "
        f"({pred.away_team} @ {pred.home_team})[/bold cyan]"
    )
    team_sections = [
        (pred.away_team, proj.away_skaters, pred.away_goalie_status),
        (pred.home_team, proj.home_skaters, pred.home_goalie_status),
    ]
    for team_code, skaters_df, goalie_status in team_sections:
        for pos_code, pos_label in (("F", "Forwards"), ("D", "Defencemen")):
            pos_df = (
                skaters_df.filter(pl.col("position_group") == pos_code).sort(
                    "proj_points", descending=True
                )
                if not skaters_df.is_empty() and "position_group" in skaters_df.columns
                else pl.DataFrame()
            )
            console.print(_skater_table(team_code, pos_label, pos_df))
        console.print(_goalie_table(team_code, proj, goalie_status))


def render_hockey_predictions(
    console: Console,
    predictions: Sequence[MatchupPrediction],
    *,
    verbose: bool = False,
    show_warnings: bool = False,
    show_table: bool = True,
) -> None:
    """Render Stage 1 and optional Stage 2 predictions as Rich terminal tables."""
    if show_table:
        console.print(_game_table(predictions, verbose=verbose))

    for pred in predictions:
        if show_warnings:
            for warning in pred.warnings:
                console.print(
                    f"[yellow]Warning ({pred.away_team}@{pred.home_team}):[/yellow] {warning}"
                )
        _render_player_projections(console, pred)


def render_hockey_backtest(
    console: Console, report: BenchmarkComparisonReport, *, stage: str
) -> None:
    """Render the Stage 1 walk-forward benchmark table and market disagreement breakdown."""
    table = Table(title=f"Walk-Forward Backtest (HOCKEY — Stage {stage})")
    table.add_column("Benchmark / Model", style="cyan")
    table.add_column("Log Loss", justify="right")
    table.add_column("Brier Score", justify="right")
    table.add_column("ECE", justify="right")
    table.add_column("Accuracy", justify="right")

    table.add_row(
        "Stage 1 Calibrated Model",
        f"{report.model.log_loss:.4f}",
        f"{report.model.brier_score:.4f}",
        f"{report.model.ece:.4f}",
        f"{report.model.accuracy:.3f}",
    )
    if report.market_closing_baseline is not None:
        table.add_row(
            "De-Vigged Market Closing Line",
            f"{report.market_closing_baseline.log_loss:.4f}",
            f"{report.market_closing_baseline.brier_score:.4f}",
            f"{report.market_closing_baseline.ece:.4f}",
            f"{report.market_closing_baseline.accuracy:.3f}",
        )
    if report.elo_baseline is not None:
        table.add_row(
            "Elo Baseline",
            f"{report.elo_baseline.log_loss:.4f}",
            f"{report.elo_baseline.brier_score:.4f}",
            f"{report.elo_baseline.ece:.4f}",
            f"{report.elo_baseline.accuracy:.3f}",
        )
    table.add_row(
        "Home Win-Rate Baseline",
        f"{report.home_win_rate_baseline.log_loss:.4f}",
        f"{report.home_win_rate_baseline.brier_score:.4f}",
        f"{report.home_win_rate_baseline.ece:.4f}",
        f"{report.home_win_rate_baseline.accuracy:.3f}",
    )
    table.add_row(
        "Coin-Flip Baseline (0.50)",
        f"{report.coin_flip_baseline.log_loss:.4f}",
        f"{report.coin_flip_baseline.brier_score:.4f}",
        f"{report.coin_flip_baseline.ece:.4f}",
        f"{report.coin_flip_baseline.accuracy:.3f}",
    )
    console.print(table)
    render_market_disagreement_table(console, report.market_edge_report, "hockey")


def render_hockey_stage2_mae(console: Console, mae_points: float) -> None:
    """Render the Stage 2 skater points backtest error line."""
    console.print(f"[bold cyan]Stage 2 Skater Points MAE[/bold cyan]: {mae_points:.4f}")


def _score_row(
    name: str, model: str, market: str | None, home_win_rate: str, coin_flip: str
) -> tuple[str, ...]:
    if market is not None:
        return (name, model, market, home_win_rate, coin_flip)
    return (name, model, home_win_rate, coin_flip)


def render_hockey_score(
    console: Console,
    report: BenchmarkComparisonReport,
    *,
    team: str | None = None,
    rows: pl.DataFrame | None = None,
) -> None:
    """Render the live prediction ledger accuracy table and market disagreement breakdown."""
    if team is not None and rows is not None:
        from sports_ml.core.reporting import render_scored_games_table

        render_scored_games_table(
            console,
            rows,
            sport="hockey",
            team=team,
            date_col="game_date",
            home_col="home_team",
            away_col="away_team",
            home_prob_col="home_win_prob",
            away_prob_col="away_win_prob",
            actual_col="home_win",
            actual_labels={0: "Away", 1: "Home"},
        )
    table = Table(title="Live Prediction Ledger Accuracy (HOCKEY)")
    table.add_column("Metric", style="cyan")
    table.add_column("Live Predictions", justify="right", style="bold green")
    if report.market_closing_baseline is not None:
        table.add_column("De-Vigged Market Closing Line", justify="right")
    table.add_column("Home Win-Rate Baseline", justify="right")
    table.add_column("Coin-Flip Baseline", justify="right")

    market = report.market_closing_baseline
    table.add_row(
        *_score_row(
            "Log Loss",
            f"{report.model.log_loss:.4f}",
            f"{market.log_loss:.4f}" if market is not None else None,
            f"{report.home_win_rate_baseline.log_loss:.4f}",
            f"{report.coin_flip_baseline.log_loss:.4f}",
        )
    )
    table.add_row(
        *_score_row(
            "Brier Score",
            f"{report.model.brier_score:.4f}",
            f"{market.brier_score:.4f}" if market is not None else None,
            f"{report.home_win_rate_baseline.brier_score:.4f}",
            f"{report.coin_flip_baseline.brier_score:.4f}",
        )
    )
    table.add_row(
        *_score_row(
            "ECE",
            f"{report.model.ece:.4f}",
            f"{market.ece:.4f}" if market is not None else None,
            f"{report.home_win_rate_baseline.ece:.4f}",
            f"{report.coin_flip_baseline.ece:.4f}",
        )
    )
    table.add_row(
        *_score_row(
            "Accuracy",
            f"{report.model.accuracy:.3f}",
            f"{market.accuracy:.3f}" if market is not None else None,
            f"{report.home_win_rate_baseline.accuracy:.3f}",
            f"{report.coin_flip_baseline.accuracy:.3f}",
        )
    )
    console.print(table)
    render_market_disagreement_table(console, report.market_edge_report, "hockey")
