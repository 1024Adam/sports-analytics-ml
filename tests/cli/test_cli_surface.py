"""CLI surface snapshot and error paths (`tests/cli/test_cli_surface.py`).

The snapshot is structural (command tree, option flags, positional arguments) rather than the Rich
help text, so it only changes when the CLI contract changes, not with terminal width or library
versions.
"""

from __future__ import annotations

from typing import Any

import pytest
import typer
from typer.testing import CliRunner

from sports_ml.cli import app

runner = CliRunner()

EXPECTED_SURFACE: dict[str, tuple[list[str], list[str]]] = {
    "backtest": (["--league", "--splits", "--sport", "--stage"], []),
    "check-sources": (["--league", "--sport", "--team"], []),
    "compact-cache": (["--data-dir", "--dry-run"], []),
    "features build": (["--league", "--sport"], []),
    "ingest": (
        [
            "--current-season",
            "--end-date",
            "--from-year",
            "--league",
            "--max-concurrent-requests",
            "--offline",
            "--seasons",
            "--since",
            "--sport",
            "--start-date",
        ],
        [],
    ),
    "predict": (
        [
            "--date",
            "--debug",
            "--email",
            "--email-on-empty",
            "--force-email",
            "--game-seq",
            "--games",
            "--include-players",
            "--league",
            "--matchup",
            "--max-concurrent-matchups",
            "--max-concurrent-sports",
            "--no-email-on-empty",
            "--no-include-players",
            "--offline",
            "--season",
            "--show-warnings",
            "--sport",
            "--team",
            "--timezone",
            "--today",
            "--verbose",
            "--watched",
            "--watchlist",
            "--week",
            "-d",
            "-n",
            "-t",
        ],
        ["target"],
    ),
    "refresh": (
        [
            "--league",
            "--max-concurrent-requests",
            "--max-concurrent-sports",
            "--sport",
            "--version",
        ],
        [],
    ),
    "score-predictions": (["--sport"], []),
    "train": (
        ["--include-stage2", "--league", "--no-include-stage2", "--sport", "--version"],
        [],
    ),
    "watchlist add": (["--label", "--league", "--sport", "--team", "-t"], []),
    "watchlist list": ([], []),
    "watchlist remove": (["--league", "--sport", "--team", "-t"], []),
}


def _surface(command: Any, prefix: str = "") -> dict[str, tuple[list[str], list[str]]]:
    subcommands = getattr(command, "commands", None)
    if subcommands:
        found: dict[str, tuple[list[str], list[str]]] = {}
        for name, sub in subcommands.items():
            found.update(_surface(sub, f"{prefix}{name} "))
        return found
    flags = sorted(
        flag
        for param in command.params
        for flag in (*param.opts, *param.secondary_opts)
        if flag.startswith("-")
    )
    arguments = [p.name for p in command.params if p.param_type_name == "argument"]
    return {prefix.strip(): (flags, arguments)}


def test_cli_command_tree_and_options_match_the_snapshot() -> None:
    assert _surface(typer.main.get_command(app)) == EXPECTED_SURFACE


@pytest.mark.parametrize("command", [c.split() for c in sorted(EXPECTED_SURFACE)])
def test_every_command_has_working_help(command: list[str]) -> None:
    result = runner.invoke(app, [*command, "--help"])
    assert result.exit_code == 0, result.output
    assert "Usage:" in result.output


def test_root_help_lists_every_command_group() -> None:
    output = runner.invoke(app, ["--help"]).output
    for name in ("ingest", "backtest", "train", "refresh", "predict", "watchlist", "features"):
        assert name in output
    assert "starred" not in output


@pytest.mark.parametrize(
    "args",
    [
        ["ingest", "--sport", "cricket"],
        ["train", "--sport", "cricket"],
        ["backtest", "--sport", "cricket"],
        ["score-predictions", "--sport", "cricket"],
        ["check-sources", "--sport", "cricket"],
        ["features", "build", "--sport", "cricket"],
        ["predict", "--sport", "cricket"],
        ["refresh", "--sport", "cricket"],
    ],
)
def test_unsupported_sport_is_a_usage_error_everywhere(args: list[str]) -> None:
    result = runner.invoke(app, args)
    assert result.exit_code == 2, result.output
    assert "Unsupported sport 'cricket'" in result.output or "cricket" in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["ingest", "--sport", "baseball", "--league", "kbo"],
        ["train", "--sport", "baseball", "--league", "kbo"],
        ["backtest", "--sport", "baseball", "--league", "kbo"],
        ["features", "build", "--sport", "baseball", "--league", "kbo"],
        ["check-sources", "--sport", "baseball", "--league", "kbo"],
        ["predict", "--sport", "baseball", "--league", "kbo"],
        ["refresh", "--sport", "baseball", "--league", "kbo"],
        ["features", "build", "--sport", "football", "--league", "cfb"],
        ["check-sources", "--sport", "football", "--league", "cfb"],
        ["refresh", "--sport", "football", "--league", "cfb"],
    ],
)
def test_unsupported_league_is_a_usage_error(args: list[str]) -> None:
    result = runner.invoke(app, args)
    assert result.exit_code == 2, result.output
    assert "league" in result.output.lower()


def test_removed_starred_surface_is_gone() -> None:
    assert runner.invoke(app, ["starred", "list"]).exit_code == 2
    result = runner.invoke(app, ["predict", "--starred"])
    assert result.exit_code == 2 and "No such option" in result.output


def test_invalid_date_option_is_a_usage_error() -> None:
    result = runner.invoke(app, ["predict", "--sport", "hockey", "--date", "10/04/2025"])
    assert result.exit_code == 2
    assert "YYYY-MM-DD" in result.output
