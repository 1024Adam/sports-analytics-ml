"""`sports-ml backtest`."""

from __future__ import annotations

from typing import Annotated

import typer

from sports_ml.cli import context
from sports_ml.config import get_settings
from sports_ml.sports.registry import get_plugin


def backtest_command(
    sport: Annotated[
        str,
        typer.Option(
            "--sport",
            "-s",
            help="Sport plugin slug ('hockey', 'soccer', 'baseball', or 'football').",
        ),
    ] = "hockey",
    league: Annotated[
        str,
        typer.Option("--league", help="Baseball league filter ('mlb', 'npb', or 'all')."),
    ] = "all",
    stage: Annotated[
        str,
        typer.Option("--stage", help="Pipeline stage to evaluate ('1', '2', or 'all')."),
    ] = "1",
    n_splits: Annotated[
        int,
        typer.Option("--splits", help="Number of walk-forward folds."),
    ] = 2,
) -> None:
    """Run walk-forward time-series backtesting across historical seasons."""
    with context.usage_errors():
        plugin = get_plugin(sport)
        plugin.backtest(
            get_settings(),
            league=plugin.normalize_league(league),
            stage=stage.strip().lower(),
            n_splits=n_splits,
            console=context.console,
        )
