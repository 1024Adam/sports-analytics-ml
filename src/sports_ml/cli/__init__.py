"""Command-line interface (`sports-ml`) built with Typer and Rich.

`cli/app.py` assembles the Typer app, `cli/commands/` holds one thin module per command, and every
sport-specific operation dispatches through the plugin registry (`sports_ml.sports.registry`).
"""

from sports_ml.cli.app import app

__all__ = ["app"]
