"""`sports-ml features build`."""

from __future__ import annotations

from typing import Annotated

import typer

from sports_ml.cli import context
from sports_ml.config import get_settings
from sports_ml.sports.registry import get_plugin


def features_build_command(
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
        typer.Option(
            "--league", help="League filter (baseball: 'mlb'|'npb'|'all'; football: 'nfl')."
        ),
    ] = "all",
) -> None:
    """Recompute leak-free pre-game Gold feature tables from local Silver Parquet data."""
    with context.usage_errors():
        plugin = get_plugin(sport)
        plugin.build_features(
            get_settings(), league=plugin.normalize_league(league), console=context.console
        )
