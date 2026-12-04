"""Rich renderers for the baseball CLI (`predict`, `backtest`, `score-predictions`)."""

from __future__ import annotations

from rich.console import Console
from rich.table import Table

from sports_ml.core.formatting import format_game_start, format_outcome_probabilities
from sports_ml.core.modeling.evaluation import BenchmarkComparisonReport, MulticlassBenchmarkReport
from sports_ml.core.reporting import render_market_disagreement_table
from sports_ml.sports.baseball.models import BaseballMatchupPrediction


def render_baseball_predictions(
    console: Console,
    predictions: list[BaseballMatchupPrediction],
    *,
    verbose: bool = False,
    show_warnings: bool = False,
    show_table: bool = True,
) -> None:
    """Render MLB (2-Way) & NPB (3-Way + DNB) Stage 1 & Stage 2 projections as Rich tables."""
    game_table = Table(
        title="Stage 1 — Calibrated Baseball Game Probabilities (MLB 2-Way & NPB 3-Way 12-Inning)"
    )
    game_table.add_column("Date (local)", style="white", no_wrap=True)
    game_table.add_column("Time (local)", no_wrap=True)
    game_table.add_column("Matchup", style="cyan", no_wrap=True)
    game_table.add_column("Prediction", justify="center")
    game_table.add_column("P(Away)", justify="right")
    has_draws = any(pred.league == "NPB" for pred in predictions)
    if has_draws:
        game_table.add_column("P(Draw)", justify="right")
    game_table.add_column("P(Home)", justify="right")
    if verbose:
        game_table.add_column("P(Home DNB)", justify="right")
        game_table.add_column("Expected Runs (A-H)", justify="right")
        game_table.add_column("Starters (A-H)")
        game_table.add_column("Lineups (A-H)")

    for pred in predictions:
        game_table.add_row(*_game_row(pred, has_draws=has_draws, verbose=verbose))
    if show_table:
        console.print(game_table)

    for pred in predictions:
        if show_warnings:
            for warning in pred.warnings:
                console.print(
                    f"[yellow]Warning ({pred.away_team}@{pred.home_team}):[/yellow] {warning}"
                )
        _render_player_projections(console, pred)


def _game_row(pred: BaseballMatchupPrediction, *, has_draws: bool, verbose: bool) -> list[str]:
    away_probability, draw_probability, home_probability = format_outcome_probabilities(
        (pred.away_win_prob, pred.draw_prob, pred.home_win_prob)
    )
    seq_tag = f" (G{pred.event_seq})" if pred.event_seq > 1 else ""
    predicted_outcome = max(
        (
            (pred.away_win_prob, pred.away_team),
            (pred.draw_prob, "Draw"),
            (pred.home_win_prob, pred.home_team),
        ),
        key=lambda outcome: outcome[0],
    )[1]
    row = [
        *format_game_start(pred.start_time_utc, pred.game_date),
        f"{pred.away_team} @ {pred.home_team}{seq_tag}",
        predicted_outcome,
        away_probability,
    ]
    if has_draws:
        row.append(draw_probability if pred.league == "NPB" else "—")
    row.append(home_probability)
    if verbose:
        row.extend(
            [
                f"{pred.home_dnb_prob:.1%}",
                f"{pred.expected_away_runs:.2f} - {pred.expected_home_runs:.2f}",
                f"{pred.away_starter_status} / {pred.home_starter_status}",
                f"{pred.away_lineup_status} / {pred.home_lineup_status}",
            ]
        )
    return row


def _render_player_projections(console: Console, pred: BaseballMatchupPrediction) -> None:
    if pred.player_projections is None:
        return
    proj = pred.player_projections
    console.print(
        f"\n[bold cyan]Stage 2 — Baseball Player Projections "
        f"({pred.away_team} @ {pred.home_team}, {pred.league})[/bold cyan]"
    )
    if not proj.starting_pitchers.is_empty():
        sp_table = Table(title="Starting Pitchers (SP)")
        sp_table.add_column("Pitcher", no_wrap=True)
        sp_table.add_column("Team", style="cyan")
        sp_table.add_column("Hand")
        sp_table.add_column("E[IP]", justify="right")
        sp_table.add_column("E[K]", justify="right", style="bold green")
        sp_table.add_column("E[BB]", justify="right")
        sp_table.add_column("E[ER]", justify="right")
        sp_table.add_column("P(6+ K)", justify="right")
        sp_table.add_column("P(QS)", justify="right")

        for p_row in proj.starting_pitchers.iter_rows(named=True):
            sp_table.add_row(
                str(p_row.get("player_name") or f"SP {p_row['player_id']}"),
                str(p_row["team"]),
                str(p_row.get("pitch_hand") or "R"),
                f"{float(p_row['proj_ip']):.2f}",
                f"{float(p_row['proj_k']):.2f}",
                f"{float(p_row['proj_bb']):.2f}",
                f"{float(p_row['proj_er']):.2f}",
                f"{float(p_row['prob_6plus_k']):.1%}",
                f"{float(p_row['prob_quality_start']):.1%}",
            )
        console.print(sp_table)

    for t_code, bat_df, l_status in (
        (pred.away_team, proj.away_batters, pred.away_lineup_status),
        (pred.home_team, proj.home_batters, pred.home_lineup_status),
    ):
        if bat_df.is_empty():
            continue
        b_table = Table(title=f"{t_code} — 1-9 Batting Order ({l_status})")
        b_table.add_column("Slot", justify="right", style="cyan")
        b_table.add_column("Batter", no_wrap=True)
        b_table.add_column("Bat")
        b_table.add_column("E[PA]", justify="right")
        b_table.add_column("E[H]", justify="right")
        b_table.add_column("E[TB]", justify="right", style="bold green")
        b_table.add_column("E[HR]", justify="right")
        b_table.add_column("E[R]", justify="right")
        b_table.add_column("E[RBI]", justify="right")
        b_table.add_column("P(1+ H)", justify="right")
        b_table.add_column("P(1+ HR)", justify="right")

        for b_row in bat_df.iter_rows(named=True):
            b_table.add_row(
                str(b_row.get("batting_order_slot") or "-"),
                str(b_row.get("player_name") or f"Batter {b_row['player_id']}"),
                str(b_row.get("bat_side") or "R"),
                f"{float(b_row['proj_pa']):.2f}",
                f"{float(b_row['proj_hits']):.2f}",
                f"{float(b_row['proj_total_bases']):.2f}",
                f"{float(b_row['proj_hr']):.3f}",
                f"{float(b_row['proj_runs']):.2f}",
                f"{float(b_row['proj_rbi']):.2f}",
                f"{float(b_row['prob_1plus_hit']):.1%}",
                f"{float(b_row['prob_1plus_hr']):.1%}",
            )
        console.print(b_table)


def render_mlb_backtest(console: Console, report: BenchmarkComparisonReport, stage: str) -> None:
    """Render the MLB 2-way walk-forward benchmark table and market-disagreement breakdown."""
    table = Table(title=f"Walk-Forward Backtest (BASEBALL MLB 2-Way — Stage {stage})")
    table.add_column("Benchmark / Model", style="cyan")
    table.add_column("Log Loss", justify="right")
    table.add_column("Brier Score", justify="right", style="bold green")
    table.add_column("ECE", justify="right")
    table.add_column("Accuracy", justify="right")
    table.add_row(
        "Stage 1 Calibrated MLB Model",
        f"{report.model.log_loss:.4f}",
        f"{report.model.brier_score:.4f}",
        f"{report.model.ece:.4f}",
        f"{report.model.accuracy:.3f}",
    )
    if report.elo_baseline is not None:
        table.add_row(
            "Starter-Adjusted Elo Baseline",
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
    console.print(table)
    render_market_disagreement_table(console, report.market_edge_report, "baseball-mlb")


def render_npb_backtest(console: Console, report: MulticlassBenchmarkReport, stage: str) -> None:
    """Render the NPB 3-way 12-inning walk-forward benchmark table."""
    table = Table(title=f"Walk-Forward Backtest (BASEBALL NPB 3-Way 12-Inning — Stage {stage})")
    table.add_column("Benchmark / Model", style="cyan")
    table.add_column("RPS", justify="right", style="bold green")
    table.add_column("3-Way Log Loss", justify="right")
    table.add_column("Brier Score", justify="right")
    table.add_column("ECE", justify="right")
    table.add_column("Accuracy", justify="right")
    table.add_row(
        "Stage 1 Calibrated NPB 1X2 Model",
        f"{report.model.rps:.4f}",
        f"{report.model.log_loss:.4f}",
        f"{report.model.brier_score:.4f}",
        f"{report.model.ece:.4f}",
        f"{report.model.accuracy:.3f}",
    )
    if report.elo_baseline is not None:
        table.add_row(
            "NPB 3-Way Elo Baseline",
            f"{report.elo_baseline.rps:.4f}",
            f"{report.elo_baseline.log_loss:.4f}",
            f"{report.elo_baseline.brier_score:.4f}",
            f"{report.elo_baseline.ece:.4f}",
            f"{report.elo_baseline.accuracy:.3f}",
        )
    table.add_row(
        "Empirical NPB 1X2 Prior",
        f"{report.empirical_prior_baseline.rps:.4f}",
        f"{report.empirical_prior_baseline.log_loss:.4f}",
        f"{report.empirical_prior_baseline.brier_score:.4f}",
        f"{report.empirical_prior_baseline.ece:.4f}",
        f"{report.empirical_prior_baseline.accuracy:.3f}",
    )
    console.print(table)


def render_mlb_score(console: Console, report: BenchmarkComparisonReport) -> None:
    """Render the MLB live-ledger accuracy table."""
    table = Table(title="Live Prediction Ledger Accuracy (BASEBALL — MLB 2-Way)")
    table.add_column("Metric", style="cyan")
    table.add_column("Live Predictions", justify="right", style="bold green")
    table.add_column("Home Win-Rate Baseline", justify="right")
    table.add_column("Coin-Flip Baseline", justify="right")
    table.add_row(
        "Log Loss",
        f"{report.model.log_loss:.4f}",
        f"{report.home_win_rate_baseline.log_loss:.4f}",
        f"{report.coin_flip_baseline.log_loss:.4f}",
    )
    table.add_row(
        "Brier Score",
        f"{report.model.brier_score:.4f}",
        f"{report.home_win_rate_baseline.brier_score:.4f}",
        f"{report.coin_flip_baseline.brier_score:.4f}",
    )
    table.add_row(
        "Accuracy",
        f"{report.model.accuracy:.3f}",
        f"{report.home_win_rate_baseline.accuracy:.3f}",
        f"{report.coin_flip_baseline.accuracy:.3f}",
    )
    console.print(table)


def render_npb_score(console: Console, report: MulticlassBenchmarkReport) -> None:
    """Render the NPB 3-way live-ledger accuracy table."""
    table = Table(title="Live Prediction Ledger Accuracy (BASEBALL — NPB 3-Way 1X2)")
    table.add_column("Metric", style="cyan")
    table.add_column("Live Predictions", justify="right", style="bold green")
    table.add_column("Empirical NPB Prior", justify="right")
    table.add_column("Uniform 1/3 Baseline", justify="right")
    table.add_row(
        "Ranked Probability Score (RPS)",
        f"{report.model.rps:.4f}",
        f"{report.empirical_prior_baseline.rps:.4f}",
        f"{report.uniform_baseline.rps:.4f}",
    )
    table.add_row(
        "3-Class Log Loss",
        f"{report.model.log_loss:.4f}",
        f"{report.empirical_prior_baseline.log_loss:.4f}",
        f"{report.uniform_baseline.log_loss:.4f}",
    )
    table.add_row(
        "Multi-Class Brier Score",
        f"{report.model.brier_score:.4f}",
        f"{report.empirical_prior_baseline.brier_score:.4f}",
        f"{report.uniform_baseline.brier_score:.4f}",
    )
    console.print(table)
