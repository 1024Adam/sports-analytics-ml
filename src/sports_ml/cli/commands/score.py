"""`sports-ml score-predictions`."""

from __future__ import annotations

from typing import Annotated

import typer

from sports_ml.cli import context
from sports_ml.config import get_settings
from sports_ml.sports.registry import get_plugin


def score_predictions_command(
    sport: Annotated[
        str,
        typer.Option(
            "--sport",
            "-s",
            help="Sport plugin slug ('hockey', 'soccer', 'baseball', or 'football').",
        ),
    ] = "hockey",
) -> None:
    """Score the live append-only prediction ledger against completed Silver games."""
    with context.usage_errors():
        get_plugin(sport).score(get_settings(), context.console)
