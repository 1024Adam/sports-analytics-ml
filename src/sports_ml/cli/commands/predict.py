"""`sports-ml predict` (including the cross-sport `--watchlist` mode)."""

from __future__ import annotations

import typer

from sports_ml.cli import context
from sports_ml.cli.commands.watchlist import run_watchlist_predict
from sports_ml.cli.options import (
    DateOption,
    DebugOption,
    EmailOnEmptyOption,
    EmailOption,
    ForceEmailOption,
    GameSeqOption,
    GamesOption,
    IncludePlayersOption,
    LeagueOption,
    MatchupOption,
    MatchupWorkersOption,
    OfflineOption,
    SeasonOption,
    ShowWarningsOption,
    SportOption,
    SportWorkersOption,
    TargetArgument,
    TeamOption,
    TimezoneOption,
    TodayOption,
    VerboseOption,
    WatchedOption,
    WeekOption,
)
from sports_ml.config import get_settings
from sports_ml.core.data.concurrency import (
    ConcurrencyLimits,
    default_matchup_workers,
    default_sport_workers,
)
from sports_ml.core.errors import UserInputError
from sports_ml.core.features.seasons import parse_iso_date
from sports_ml.core.watchlist.email import (
    EmailSettings,
    email_settings_from_env,
    validate_timezone,
)
from sports_ml.sports.plugin import PredictRequest
from sports_ml.sports.registry import get_plugin


def _validate_watched_options(
    *,
    today: bool,
    n_games: int | None,
    conflicts: list[str],
) -> None:
    if today and n_games is not None:
        raise typer.BadParameter(
            "--games cannot be combined with --today: --today lists every watchlist game "
            "today (including both games of a doubleheader) and never truncates."
        )
    if conflicts:
        raise typer.BadParameter(
            f"--watchlist cannot be combined with {', '.join(conflicts)}; "
            "it predicts every watchlist team's next game across all sports."
        )


def _watched_conflicts(
    *,
    sport: str | None,
    team: str | None,
    matchup: str | None,
    game_date: str | None,
) -> list[str]:
    return [
        flag
        for flag, value in (
            ("--sport", sport),
            ("--team", team),
            ("--matchup", matchup),
            ("--date", game_date),
        )
        if value is not None
    ]


def _predict_watched(
    *,
    conflicts: list[str],
    today: bool,
    n_games: int | None,
    include_players: bool,
    offline: bool,
    verbose: bool,
    show_warnings: bool,
    debug: bool,
    concurrency: ConcurrencyLimits,
    email: bool,
    email_on_empty: bool,
    force_email: bool,
    timezone: str | None,
    email_settings: EmailSettings | None = None,
) -> None:
    _validate_watched_options(today=today, n_games=n_games, conflicts=conflicts)
    run_watchlist_predict(
        n_games=n_games if n_games is not None else 1,
        include_players=include_players,
        offline=offline,
        verbose=verbose,
        show_warnings=show_warnings,
        debug=debug,
        today=today,
        concurrency=concurrency,
        email=email,
        email_on_empty=email_on_empty,
        force_email=force_email,
        timezone=timezone,
        email_settings=email_settings,
    )


def _predict_with_plugin(
    *,
    sport: str | None,
    league: str,
    game_date: str | None,
    matchup: str | None,
    game_seq: int | None,
    team: str | None,
    n_games: int | None,
    include_players: bool,
    verbose: bool,
    show_warnings: bool,
    offline: bool,
    season: int | None,
    week: int | None,
    debug: bool,
    concurrency: ConcurrencyLimits,
) -> None:
    with context.usage_errors(UserInputError):
        plugin = get_plugin(sport or "hockey")
        request = PredictRequest(
            league=plugin.normalize_league(league),
            game_date=parse_iso_date(game_date, "--date"),
            matchup=matchup,
            game_seq=game_seq,
            team=team,
            n_games=n_games,
            include_players=include_players,
            verbose=verbose,
            show_warnings=show_warnings,
            offline=offline,
            season=season,
            week=week,
            debug=debug,
            concurrency=concurrency,
        )
        plugin.predict(get_settings(), request, context.console)


def predict_command(
    target: TargetArgument = None,
    sport: SportOption = None,
    league: LeagueOption = "all",
    game_date: DateOption = None,
    matchup: MatchupOption = None,
    game_seq: GameSeqOption = None,
    team: TeamOption = None,
    n_games: GamesOption = None,
    include_players: IncludePlayersOption = False,
    verbose: VerboseOption = False,
    show_warnings: ShowWarningsOption = False,
    offline: OfflineOption = False,
    season: SeasonOption = None,
    week: WeekOption = None,
    watched: WatchedOption = False,
    today: TodayOption = False,
    debug: DebugOption = False,
    max_concurrent_matchups: MatchupWorkersOption = None,
    max_concurrent_sports: SportWorkersOption = None,
    email: EmailOption = False,
    email_on_empty: EmailOnEmptyOption = None,
    force_email: ForceEmailOption = False,
    timezone: TimezoneOption = None,
) -> None:
    """Generate Stage 1 game win probabilities and optional Stage 2 player projections."""
    with context.usage_errors(ValueError):  # validated before any sync or model work
        concurrency = ConcurrencyLimits(
            matchup_workers=(
                max_concurrent_matchups
                if max_concurrent_matchups is not None
                else default_matchup_workers()
            ),
            sport_workers=(
                (
                    max_concurrent_sports
                    if max_concurrent_sports is not None
                    else default_sport_workers()
                )
                if (watched or target is not None)
                else 1
            ),
        )
    if max_concurrent_sports is not None and not (watched or target is not None):
        raise typer.BadParameter("--max-concurrent-sports only applies to --watchlist.")
    if target is not None and target.strip().lower() not in ("watchlist", "watched"):
        raise typer.BadParameter(f"Unknown predict target '{target}'. Did you mean 'watchlist'?")
    if today and not (watched or target is not None):
        raise typer.BadParameter("--today is only valid with --watchlist (or `predict watchlist`).")
    if email and not today:
        raise typer.BadParameter("--email requires --watchlist --today.")
    if (force_email or email_on_empty is not None) and not email:
        raise typer.BadParameter("--force-email and --email-on-empty options require --email.")

    email_settings = None
    if email:
        with context.usage_errors(UserInputError):
            email_settings = email_settings_from_env()
            validate_timezone(timezone)
    if watched or target is not None:
        _predict_watched(
            conflicts=_watched_conflicts(
                sport=sport, team=team, matchup=matchup, game_date=game_date
            ),
            today=today,
            n_games=n_games,
            include_players=include_players,
            offline=offline,
            verbose=verbose,
            show_warnings=show_warnings,
            debug=debug,
            concurrency=concurrency,
            email=email,
            email_on_empty=bool(email_on_empty),
            force_email=force_email,
            timezone=timezone if timezone is not None else None,
            email_settings=email_settings,
        )
        return

    if team and matchup:
        raise typer.BadParameter("Specify either --team or --matchup, not both.")
    if n_games is not None and not team:
        raise typer.BadParameter("--games requires --team to be specified.")
    _predict_with_plugin(
        sport=sport,
        league=league,
        game_date=game_date,
        matchup=matchup,
        game_seq=game_seq,
        team=team,
        n_games=n_games,
        include_players=include_players,
        verbose=verbose,
        show_warnings=show_warnings,
        offline=offline,
        season=season,
        week=week,
        debug=debug,
        concurrency=concurrency,
    )
