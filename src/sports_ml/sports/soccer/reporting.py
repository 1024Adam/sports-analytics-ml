"""Rich renderers for the EPL soccer CLI (`predict`, `backtest`, `score-predictions`)."""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl
from rich.console import Console
from rich.table import Table

from sports_ml.core.formatting import format_game_start, format_outcome_probabilities
from sports_ml.core.modeling.evaluation import (
    MulticlassBenchmarkReport,
    MulticlassEvaluationMetrics,
)
from sports_ml.core.reporting import render_market_disagreement_table
from sports_ml.sports.soccer.models import SoccerMatchupPrediction
from sports_ml.sports.soccer.models.predictor import SoccerPlayerMatchupProjections


def render_soccer_predictions(
    console: Console,
    predictions: Sequence[SoccerMatchupPrediction],
    *,
    verbose: bool = False,
    show_warnings: bool = False,
    show_table: bool = True,
) -> None:
    """Render EPL Stage 1 `1X2` and optional Stage 2 projections as Rich terminal tables."""
    match_table = _build_match_table(predictions, verbose=verbose)
    if show_table:
        console.print(match_table)

    for pred in predictions:
        if show_warnings:
            for warning in pred.warnings:
                console.print(
                    f"[yellow]Warning ({pred.away_team}@{pred.home_team}):[/yellow] {warning}"
                )

        if pred.player_projections is not None:
            _render_player_projections(console, pred, pred.player_projections)


def _build_match_table(predictions: Sequence[SoccerMatchupPrediction], *, verbose: bool) -> Table:
    match_table = Table(title="Stage 1 — Calibrated EPL 3-Way (1X2) Match Probabilities")
    match_table.add_column("Date (local)", style="white", no_wrap=True)
    match_table.add_column("Time (local)", no_wrap=True)
    match_table.add_column("Matchup", style="cyan", no_wrap=True)
    match_table.add_column("Prediction", justify="center")
    match_table.add_column("P(Away)", justify="right")
    match_table.add_column("P(Draw)", justify="right")
    match_table.add_column("P(Home)", justify="right")
    if verbose:
        match_table.add_column("Expected Goals (A-H)", justify="right")
        match_table.add_column("Lineups (A-H)")

    for pred in predictions:
        away_probability, draw_probability, home_probability = format_outcome_probabilities(
            (pred.away_win_prob, pred.draw_prob, pred.home_win_prob)
        )
        predicted_outcome = max(
            (
                (pred.away_win_prob, pred.away_team),
                (pred.draw_prob, "Draw"),
                (pred.home_win_prob, pred.home_team),
            ),
            key=lambda outcome: outcome[0],
        )[1]
        row = [
            *format_game_start(pred.start_time_utc, pred.match_date),
            f"{pred.away_team} @ {pred.home_team}",
            predicted_outcome,
            away_probability,
            draw_probability,
            home_probability,
        ]
        if verbose:
            row.extend(
                [
                    f"{pred.expected_away_goals:.2f} - {pred.expected_home_goals:.2f}",
                    f"{pred.away_lineup_status} / {pred.home_lineup_status}",
                ]
            )
        match_table.add_row(*row)
    return match_table


def _render_player_projections(
    console: Console, pred: SoccerMatchupPrediction, proj: SoccerPlayerMatchupProjections
) -> None:
    console.print(
        f"\n[bold cyan]Stage 2 — EPL Player Projections "
        f"({pred.away_team} @ {pred.home_team})[/bold cyan]"
    )
    team_sections = [
        (pred.away_team, proj.away_outfield, pred.away_lineup_status),
        (pred.home_team, proj.home_outfield, pred.home_lineup_status),
    ]
    for team_code, outfield_df, lineup_status in team_sections:
        for pos_code, pos_label in (
            ("FWD", "Forwards"),
            ("MID", "Midfielders"),
            ("DEF", "Defenders"),
        ):
            console.print(_build_position_table(team_code, outfield_df, pos_code, pos_label))
        console.print(_build_goalkeeper_table(team_code, proj.goalkeepers, lineup_status))


def _build_position_table(
    team_code: str, outfield_df: pl.DataFrame, pos_code: str, pos_label: str
) -> Table:
    pos_df = (
        outfield_df.filter(pl.col("position_group") == pos_code).sort(
            "proj_goal_involvements", descending=True
        )
        if not outfield_df.is_empty() and "position_group" in outfield_df.columns
        else pl.DataFrame()
    )
    pos_table = Table(title=f"{team_code} — {pos_label} ({pos_df.height})")
    pos_table.add_column("Player", no_wrap=True)
    pos_table.add_column("Pos", style="cyan")
    pos_table.add_column("E[Min]", justify="right")
    pos_table.add_column("E[G]", justify="right")
    pos_table.add_column("E[A]", justify="right")
    pos_table.add_column("E[G+A]", justify="right", style="bold green")
    pos_table.add_column("E[Sh]", justify="right")
    pos_table.add_column("E[SOT]", justify="right")
    pos_table.add_column("P(1+ G)", justify="right")
    pos_table.add_column("P(1+ GI)", justify="right")

    for s_row in pos_df.iter_rows(named=True):
        pos_table.add_row(
            str(s_row["player_name"]),
            str(s_row["position_group"]),
            f"{float(s_row['proj_minutes']):.1f}",
            f"{float(s_row['proj_goals']):.2f}",
            f"{float(s_row['proj_assists']):.2f}",
            f"{float(s_row['proj_goal_involvements']):.2f}",
            f"{float(s_row['proj_shots']):.2f}",
            f"{float(s_row['proj_sot']):.2f}",
            f"{float(s_row.get('prob_1plus_goal', 0.0)):.1%}",
            f"{float(s_row.get('prob_1plus_gi', 0.0)):.1%}",
        )
    return pos_table


def _build_goalkeeper_table(team_code: str, goalkeepers: pl.DataFrame, lineup_status: str) -> Table:
    team_gks = (
        goalkeepers.filter(pl.col("team") == team_code)
        if not goalkeepers.is_empty() and "team" in goalkeepers.columns
        else pl.DataFrame()
    )
    gk_table = Table(title=f"{team_code} — Goalkeepers ({team_gks.height})")
    gk_table.add_column("Goalkeeper", no_wrap=True)
    gk_table.add_column("Pos", style="cyan")
    gk_table.add_column("Lineup Status")
    gk_table.add_column("E[SOT Faced]", justify="right")
    gk_table.add_column("E[GA]", justify="right")
    gk_table.add_column("E[Saves]", justify="right")
    gk_table.add_column("E[SV%]", justify="right")
    gk_table.add_column("P(Clean Sheet)", justify="right", style="bold green")

    for g_row in team_gks.iter_rows(named=True):
        g_name = str(g_row.get("player_name") or f"GK {g_row.get('player_id', '')}")
        gk_table.add_row(
            g_name,
            "GKP",
            lineup_status,
            f"{float(g_row['proj_sot_against']):.1f}",
            f"{float(g_row['proj_goals_against']):.2f}",
            f"{float(g_row['proj_saves']):.1f}",
            f"{float(g_row['proj_save_pct']):.3f}",
            f"{float(g_row['prob_clean_sheet']):.1%}",
        )
    return gk_table


def _metrics_row(name: str, m: MulticlassEvaluationMetrics) -> tuple[str, ...]:
    return (
        name,
        f"{m.rps:.4f}",
        f"{m.log_loss:.4f}",
        f"{m.brier_score:.4f}",
        f"{m.ece:.4f}",
        f"{m.accuracy:.3f}",
    )


def render_soccer_backtest(
    console: Console, report: MulticlassBenchmarkReport, *, stage: str
) -> None:
    """Render the EPL walk-forward Stage 1 benchmark table and market-disagreement breakdown."""
    table = Table(title=f"Walk-Forward Backtest (SOCCER 1X2 — Stage {stage})")
    table.add_column("Benchmark / Model", style="cyan")
    table.add_column("RPS", justify="right", style="bold green")
    table.add_column("Log Loss", justify="right")
    table.add_column("Brier Score", justify="right")
    table.add_column("ECE", justify="right")
    table.add_column("Accuracy", justify="right")

    table.add_row(*_metrics_row("Stage 1 Calibrated 1X2 Model", report.model))
    if report.market_closing_baseline is not None:
        table.add_row(
            *_metrics_row("De-Vigged Market Closing Line", report.market_closing_baseline)
        )
    if report.elo_baseline is not None:
        table.add_row(*_metrics_row("3-Way Elo Baseline", report.elo_baseline))
    table.add_row(*_metrics_row("Empirical EPL Prior (45/24/31)", report.empirical_prior_baseline))
    table.add_row(*_metrics_row("Uniform 1/3 Baseline", report.uniform_baseline))
    console.print(table)
    render_market_disagreement_table(console, report.market_edge_report, "soccer")


def _score_row(
    name: str, m_val: str, mkt_val: str | None, prior_val: str, unif_val: str
) -> tuple[str, ...]:
    if mkt_val is not None:
        return (name, m_val, mkt_val, prior_val, unif_val)
    return (name, m_val, prior_val, unif_val)


def render_soccer_score(console: Console, report: MulticlassBenchmarkReport) -> None:
    """Render the live prediction-ledger accuracy table and market-disagreement breakdown."""
    table = Table(title="Live Prediction Ledger Accuracy (SOCCER 1X2)")
    table.add_column("Metric", style="cyan")
    table.add_column("Live Predictions", justify="right", style="bold green")
    if report.market_closing_baseline is not None:
        table.add_column("De-Vigged Market Closing Line", justify="right")
    table.add_column("Empirical EPL Prior", justify="right")
    table.add_column("Uniform 1/3 Baseline", justify="right")

    mkt = report.market_closing_baseline
    prior = report.empirical_prior_baseline
    unif = report.uniform_baseline
    table.add_row(
        *_score_row(
            "Ranked Probability Score (RPS)",
            f"{report.model.rps:.4f}",
            f"{mkt.rps:.4f}" if mkt is not None else None,
            f"{prior.rps:.4f}",
            f"{unif.rps:.4f}",
        )
    )
    table.add_row(
        *_score_row(
            "3-Class Log Loss",
            f"{report.model.log_loss:.4f}",
            f"{mkt.log_loss:.4f}" if mkt is not None else None,
            f"{prior.log_loss:.4f}",
            f"{unif.log_loss:.4f}",
        )
    )
    table.add_row(
        *_score_row(
            "Multi-Class Brier Score",
            f"{report.model.brier_score:.4f}",
            f"{mkt.brier_score:.4f}" if mkt is not None else None,
            f"{prior.brier_score:.4f}",
            f"{unif.brier_score:.4f}",
        )
    )
    table.add_row(
        *_score_row(
            "ECE",
            f"{report.model.ece:.4f}",
            f"{mkt.ece:.4f}" if mkt is not None else None,
            f"{prior.ece:.4f}",
            f"{unif.ece:.4f}",
        )
    )
    table.add_row(
        *_score_row(
            "Accuracy",
            f"{report.model.accuracy:.3f}",
            f"{mkt.accuracy:.3f}" if mkt is not None else None,
            f"{prior.accuracy:.3f}",
            f"{unif.accuracy:.3f}",
        )
    )
    console.print(table)
    render_market_disagreement_table(console, report.market_edge_report, "soccer")
