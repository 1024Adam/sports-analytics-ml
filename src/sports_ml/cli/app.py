"""Typer application assembly: command registration only (`cli/app.py`)."""

from __future__ import annotations

import typer

from sports_ml import config
from sports_ml.cli import context
from sports_ml.cli.commands.backtest import backtest_command
from sports_ml.cli.commands.cache import compact_cache_command
from sports_ml.cli.commands.check_sources import check_sources_command
from sports_ml.cli.commands.features import features_build_command
from sports_ml.cli.commands.ingest import ingest_command
from sports_ml.cli.commands.player_report import player_report_command
from sports_ml.cli.commands.predict import predict_command
from sports_ml.cli.commands.refresh import refresh_command
from sports_ml.cli.commands.score import score_predictions_command
from sports_ml.cli.commands.train import train_command
from sports_ml.cli.commands.watchlist import watchlist_app

app = typer.Typer(
    name="sports-ml",
    help="Leak-free multi-sport analytics and two-stage machine learning CLI.",
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)
features_app = typer.Typer(
    name="features",
    help="Build and inspect pre-game Gold feature matrices.",
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)


@app.callback()
def initialize_workspace() -> None:
    """Load optional workspace environment settings before dispatching a command."""
    with context.usage_errors():
        config.load_workspace_env()


app.add_typer(features_app, name="features")
app.add_typer(watchlist_app, name="watchlist")

app.command("ingest")(ingest_command)
features_app.command("build")(features_build_command)
app.command("backtest")(backtest_command)
app.command("train")(train_command)
app.command("refresh")(refresh_command)
app.command("predict")(predict_command)
app.command("player-report")(player_report_command)
app.command("score-predictions")(score_predictions_command)
app.command("check-sources")(check_sources_command)
app.command("compact-cache")(compact_cache_command)
