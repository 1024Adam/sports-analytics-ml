"""Reusable Typer option/argument aliases for the `predict` command.

Each alias carries the exact flag names, help text and constraints that `sports-ml predict
--help` renders; defaults stay at the call site (`= None`, `= False`, ...). Other commands only
reuse an alias when their own `--help` output is unaffected.
"""

from __future__ import annotations

from typing import Annotated

import typer

from sports_ml.core.data.concurrency import MAX_MATCHUP_WORKERS, MAX_SPORT_WORKERS

TargetArgument = Annotated[
    str | None,
    typer.Argument(help="Optional: 'watchlist' (alias of --watchlist)."),
]
SportOption = Annotated[
    str | None,
    typer.Option(
        "--sport",
        "-s",
        help="Sport slug: 'hockey' (default), 'soccer', 'baseball', or 'football'.",
    ),
]
LeagueOption = Annotated[
    str,
    typer.Option("--league", help="Baseball league filter ('mlb', 'npb', or 'all')."),
]
DateOption = Annotated[
    str | None,
    typer.Option("--date", "-d", help="Target prediction date (YYYY-MM-DD)."),
]
MatchupOption = Annotated[
    str | None,
    typer.Option(
        "--matchup",
        "-m",
        help="Optional matchup filter (e.g., TOR@BOS, MCI@ARS, SDP@LAD, YOM@HAN).",
    ),
]
GameSeqOption = Annotated[
    int | None,
    typer.Option("--game-seq", help="Doubleheader game sequence (1 or 2)."),
]
TeamOption = Annotated[
    str | None,
    typer.Option(
        "--team",
        "-t",
        help="Predict the next scheduled game(s) for a specific team (e.g., COL, LAD, HAN).",
    ),
]
GamesOption = Annotated[
    int | None,
    typer.Option(
        "--games",
        "-n",
        "-g",
        min=1,
        help="Number of upcoming games to predict for --team (defaults to 1).",
    ),
]
IncludePlayersOption = Annotated[
    bool,
    typer.Option(
        "--include-players/--no-include-players",
        help="Run Stage 2 player stat projections.",
    ),
]
VerboseOption = Annotated[
    bool,
    typer.Option("--verbose", help="Show additional sport-specific prediction columns."),
]
ShowWarningsOption = Annotated[
    bool,
    typer.Option("--show-warnings", help="Print prediction and sync warnings."),
]
MatchupWorkersOption = Annotated[
    int | None,
    typer.Option(
        "--max-concurrent-matchups",
        help=(
            f"Predict up to this many matchups at once (1-{MAX_MATCHUP_WORKERS}; default "
            f"{MAX_MATCHUP_WORKERS}, capped at the CPU count). 1 forces sequential; results "
            "and ledger rows are identical either way. Football always runs sequentially."
        ),
    ),
]
SportWorkersOption = Annotated[
    int | None,
    typer.Option(
        "--max-concurrent-sports",
        help=(
            f"With --watchlist: sync and predict up to this many sports at once "
            f"(1-{MAX_SPORT_WORKERS}; default {MAX_SPORT_WORKERS}, "
            "capped at the CPU count). "
            "1 forces sequential; results and ledger rows are identical either way."
        ),
    ),
]
OfflineOption = Annotated[
    bool,
    typer.Option("--offline", help="Skip live network sync and use cached Silver tables."),
]
SeasonOption = Annotated[
    int | None,
    typer.Option("--season", help="Football season year (defaults to the upcoming slate)."),
]
WeekOption = Annotated[
    int | None,
    typer.Option("--week", min=1, help="Football week (defaults to the upcoming slate)."),
]
WatchedOption = Annotated[
    bool,
    typer.Option(
        "--watchlist",
        "--watched",
        "-w",
        help="Predict the next game(s) of every team on your watchlist across sports "
        "(see `sports-ml watchlist`). Exclusive with --sport/--team/--matchup/--date.",
    ),
]
TodayOption = Annotated[
    bool,
    typer.Option(
        "--today",
        help="With --watchlist: show ALL of today's (local calendar day) watchlist games, "
        "including started/finished ones (status plus the latest verified saved pregame "
        "prediction; never a new prediction for a started game). Incompatible with --games.",
    ),
]
EmailOption = Annotated[
    bool,
    typer.Option(
        "--email",
        help="Email the watchlist games --today report over SMTP.",
    ),
]
EmailOnEmptyOption = Annotated[
    bool | None,
    typer.Option(
        "--email-on-empty/--no-email-on-empty",
        help="Send a no-games email on an empty --today slate (default: disabled).",
    ),
]
ForceEmailOption = Annotated[
    bool,
    typer.Option(
        "--force-email",
        help="Send even if the same dated slate was already sent.",
    ),
]
TimezoneOption = Annotated[
    str | None,
    typer.Option(
        "--timezone",
        help="IANA timezone for --today (for example America/New_York).",
    ),
]
DebugOption = Annotated[
    bool,
    typer.Option(
        "--debug",
        "-D",
        help="Show progress and timing output (sync, feature rebuild, per-team steps).",
    ),
]
