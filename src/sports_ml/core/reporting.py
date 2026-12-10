"""Sport-agnostic Rich rendering shared by sport plugins (`core/reporting.py`)."""

from __future__ import annotations

from datetime import date, datetime

import polars as pl
from rich.console import Console
from rich.table import Table

from sports_ml.core.formatting import format_game_start
from sports_ml.core.market.market import MarketEdgeReport


def render_scored_games_table(
    console: Console,
    rows: pl.DataFrame,
    *,
    sport: str,
    team: str,
    date_col: str,
    home_col: str,
    away_col: str,
    home_prob_col: str,
    away_prob_col: str,
    actual_col: str,
    actual_labels: dict[int, str],
    draw_prob_col: str | None = None,
    event_seq_col: str | None = None,
) -> None:
    """Render eligible recent games in chronological order before aggregate metrics."""
    if rows.is_empty():
        console.print(f"[yellow]No eligible scored games found for {team} ({sport}).[/yellow]")
        return

    table = Table(title=f"Recent Scored Games — {team} ({rows.height})")
    table.add_column("Date / Time (local)", style="white", no_wrap=True)
    table.add_column("Matchup", style="cyan")
    table.add_column("Prediction", justify="center")
    table.add_column("P(Away)", justify="right")
    table.add_column("P(Home)", justify="right")
    table.add_column("Actual", justify="center")

    for row in rows.iter_rows(named=True):
        matchup = f"{row[away_col]} @ {row[home_col]}"
        if event_seq_col is not None:
            event_seq = row.get(event_seq_col)
            if event_seq is not None and int(event_seq) > 1:
                matchup = f"{matchup} (G{int(event_seq)})"
        raw_date = row[date_col]
        fallback_date = (
            raw_date.date()
            if isinstance(raw_date, datetime)
            else raw_date
            if isinstance(raw_date, date)
            else date.fromisoformat(str(raw_date))
        )
        kickoff = row.get("start_time_utc")
        date_text, time_text = format_game_start(
            kickoff if isinstance(kickoff, datetime) else None,
            fallback_date,
        )
        outcomes = [
            (float(row[away_prob_col]), str(row[away_col])),
            (float(row[home_prob_col]), str(row[home_col])),
        ]
        if draw_prob_col is not None:
            outcomes.append((float(row[draw_prob_col]), "DRAW"))
        predicted = max(outcomes, key=lambda outcome: outcome[0])[1]
        actual = actual_labels.get(int(row[actual_col]), str(row[actual_col]))
        if actual == "Home":
            actual = str(row[home_col])
        elif actual == "Away":
            actual = str(row[away_col])
        elif actual.casefold() == "draw":
            actual = "DRAW"
        values = [
            f"{date_text} {time_text}",
            matchup,
            predicted,
            f"{float(row[away_prob_col]):.1%}",
        ]
        values.extend(
            [
                f"{float(row[home_prob_col]):.1%}",
                actual,
            ]
        )
        table.add_row(*values)
    console.print(table)


def render_market_disagreement_table(
    console: Console, edge_report: MarketEdgeReport | None, sport: str
) -> None:
    """Render Fundamental vs. Market Disagreement (`>5% Edge`) performance breakdown."""
    if edge_report is None or edge_report.n_games_with_odds == 0:
        return

    edge_table = Table(
        title=(
            f"Fundamental vs. Market Disagreement Breakdown ({sport.upper()} — "
            f"n={edge_report.n_games_with_odds} games with closing odds, "
            f"vig={edge_report.mean_overround:+.2%})"
        )
    )
    edge_table.add_column("Disagreement Slice", style="cyan")
    edge_table.add_column("Games", justify="right")
    edge_table.add_column("Bets Placed", justify="right")
    edge_table.add_column("Model Brier", justify="right", style="bold green")
    edge_table.add_column("Market Brier", justify="right")
    edge_table.add_column("Model Acc", justify="right")
    edge_table.add_column("Market Acc", justify="right")
    edge_table.add_column("Flat-Stake ROI", justify="right")
    edge_table.add_column("Frac-Kelly ROI", justify="right")

    for sl in edge_report.disagreement_slices:
        label = f">{int(round(sl.threshold * 100))}% Edge (|P_mod - P_mkt| >= {sl.threshold:.2f})"
        edge_table.add_row(
            label,
            str(sl.sample_count),
            str(sl.bet_count),
            f"{sl.model_brier_score:.4f}",
            f"{sl.market_brier_score:.4f}",
            f"{sl.model_accuracy:.3f}",
            f"{sl.market_accuracy:.3f}",
            f"{sl.flat_stake_roi:+.2%}",
            f"{sl.fractional_kelly_roi:+.2%}",
        )
    console.print(edge_table)
