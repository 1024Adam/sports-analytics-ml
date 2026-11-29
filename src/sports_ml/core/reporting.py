"""Sport-agnostic Rich rendering shared by sport plugins (`core/reporting.py`)."""

from __future__ import annotations

from rich.console import Console
from rich.table import Table

from sports_ml.core.market.market import MarketEdgeReport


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
