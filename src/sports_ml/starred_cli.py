"""CLI glue for starred teams: per-sport adapters over the existing predictors, and rendering.

Each adapter calls the exact plugin entry point behind `predict --sport X --team Y --games N`
(`predict_team_next_games` with the same arguments and ledger append), so starred predictions are
identical to the single-team command.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any

import polars as pl
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from sports_ml.cli_formatting import format_outcome_probabilities
from sports_ml.config import Settings
from sports_ml.core.starred import (
    ArtifactsMissingError,
    GameSlot,
    LedgerSpec,
    ScheduledEvent,
    StarredRunResult,
    StarredSportAdapter,
    StarredTeam,
    StarredTeamsConfig,
    run_starred_predictions,
)
from sports_ml.core.starred_today import (
    EventStatus,
    StarredGame,
    StarredTodayResult,
    run_starred_today,
)
from sports_ml.sports.baseball.models.predictor import BaseballMatchupPredictor
from sports_ml.sports.football.models.predictor import FootballMatchupPredictor
from sports_ml.sports.hockey.models.predictor import HockeyMatchupPredictor
from sports_ml.sports.soccer.models.predictor import SoccerMatchupPredictor

SyncHooks = Mapping[str, Callable[[], None]]
Renderers = Mapping[str, Callable[[list[Any]], None]]

EMPTY_HINT = (
    "No starred teams yet. Add one with `sports-ml starred add --sport hockey --team COL` "
    "(sports: hockey, soccer, baseball, football)."
)


def _artifact_dir(settings: Settings, sport: str) -> Path:
    path = settings.paths.artifacts_dir / sport / "latest"
    if not (path / "metadata.json").exists():
        raise ArtifactsMissingError(
            f"No trained {sport} bundle at '{path}'. Run `sports-ml train --sport {sport}` first."
        )
    return path


class _SilverLocator:
    """Finds a prediction's kickoff and state in a Silver games/matches table (read lazily)."""

    def __init__(
        self,
        path: Path,
        *,
        id_attr: str,
        id_col: str,
        date_attr: str,
        date_col: str,
        event_seq: bool = False,
    ) -> None:
        self.path = path
        self.id_attr, self.id_col = id_attr, id_col
        self.date_attr, self.date_col = date_attr, date_col
        self.event_seq = event_seq
        self._by_id: dict[Any, tuple[datetime, bool]] | None = None
        self._by_key: dict[tuple[Any, ...], tuple[datetime, bool]] = {}

    def _load(self) -> None:
        self._by_id = {}
        if not self.path.exists():
            return
        df = pl.read_parquet(self.path)
        cols = [
            self.id_col,
            self.date_col,
            "home_team",
            "away_team",
            "start_time_utc",
            "game_state",
        ]
        if self.event_seq and "event_seq" in df.columns:
            cols.append("event_seq")
        for r in df.select([c for c in cols if c in df.columns]).iter_rows(named=True):
            slot = (r["start_time_utc"], str(r["game_state"]).upper() == "FINAL")
            self._by_id[r[self.id_col]] = slot
            key: tuple[Any, ...] = (r[self.date_col], r["home_team"], r["away_team"])
            if self.event_seq:
                key += (r.get("event_seq") or 1,)
            self._by_key[key] = slot

    def __call__(self, pred: Any) -> GameSlot:
        if self._by_id is None:
            self._load()
        assert self._by_id is not None
        found = None
        pid = getattr(pred, self.id_attr, None)
        if pid is not None:
            found = self._by_id.get(pid)
        game_date: date = getattr(pred, self.date_attr)
        if found is None:
            key: tuple[Any, ...] = (game_date, pred.home_team, pred.away_team)
            if self.event_seq:
                key += (getattr(pred, "event_seq", 1) or 1,)
            found = self._by_key.get(key)
        if found is None:
            return GameSlot(datetime.combine(game_date, time(), tzinfo=UTC), False)
        return GameSlot(found[0], found[1])


def utc_now() -> datetime:
    """Wall clock for `--today`; tests replace this to freeze time."""
    return datetime.now(tz=UTC)


def _opt_int(value: Any) -> int | None:
    return int(value) if value is not None else None


def _read_schedule(
    path: Path,
    *,
    sport: str,
    league: str | None,
    id_col: str,
    date_col: str,
) -> list[ScheduledEvent]:
    """Read a Silver schedule table into `ScheduledEvent`s (raises if the table is missing)."""
    if not path.exists():
        raise FileNotFoundError(f"Silver schedule table not found at '{path}'.")
    df = pl.read_parquet(path)
    events: list[ScheduledEvent] = []
    for r in df.iter_rows(named=True):
        events.append(
            ScheduledEvent(
                sport=sport,
                league=str(r.get("league") or league or ""),
                home_team=str(r["home_team"]),
                away_team=str(r["away_team"]),
                game_date=r.get(date_col),
                kickoff_utc=r.get("start_time_utc"),
                state=str(r.get("game_state") or ""),
                event_id=_opt_int(r.get(id_col)),
                event_seq=int(r.get("event_seq") or 1),
            )
        )
    return events


def _read_ledger(path: Path) -> list[dict[str, Any]]:
    return list(pl.read_parquet(path).iter_rows(named=True)) if path.exists() else []


def build_starred_adapters(
    settings: Settings,
    *,
    include_players: bool,
    offline: bool,
    sync: SyncHooks,
) -> dict[str, StarredSportAdapter]:
    """Adapters for every supported sport. `sync[sport]` runs the live refresh (skipped offline)."""

    def hook(sport: str) -> Callable[[], None]:
        def run() -> None:
            if not offline:
                sync[sport]()

        return run

    silver = settings.paths.silver_dir

    def hockey_load() -> HockeyMatchupPredictor:
        return HockeyMatchupPredictor.from_artifacts(
            _artifact_dir(settings, "hockey"), settings=settings
        )

    def hockey_predict(p: HockeyMatchupPredictor, e: StarredTeam, n: int) -> list[Any]:
        return list(
            p.predict_team_next_games(
                e.team,
                n_games=n,
                from_date=None,
                include_players=include_players,
                offline=offline,
                persist_ledger=True,
            )
        )

    def soccer_load() -> SoccerMatchupPredictor:
        return SoccerMatchupPredictor.from_artifacts(
            _artifact_dir(settings, "soccer"), settings=settings
        )

    def soccer_predict(p: SoccerMatchupPredictor, e: StarredTeam, n: int) -> list[Any]:
        return list(
            p.predict_team_next_games(
                e.team,
                n_games=n,
                from_date=None,
                include_players=include_players,
                offline=offline,
                persist_ledger=True,
            )
        )

    def baseball_load() -> BaseballMatchupPredictor:
        return BaseballMatchupPredictor.from_artifacts(
            _artifact_dir(settings, "baseball"), settings=settings
        )

    def baseball_predict(p: BaseballMatchupPredictor, e: StarredTeam, n: int) -> list[Any]:
        return list(
            p.predict_team_next_games(
                e.team,
                n_games=n,
                from_date=None,
                include_players=include_players,
                offline=offline,
                persist_ledger=True,
            )
        )

    def football_load() -> FootballMatchupPredictor:
        return FootballMatchupPredictor.from_artifacts(
            _artifact_dir(settings, "football"), settings=settings
        )

    def football_predict(p: FootballMatchupPredictor, e: StarredTeam, n: int) -> list[Any]:
        return list(
            p.predict_team_next_games(
                e.team,
                n_games=n,
                from_date=None,
                include_players=include_players,
                persist_ledger=True,
            )
        )

    def football_locate(pred: Any) -> GameSlot:
        return GameSlot(pred.start_time_utc, str(pred.game_state).upper() == "FINAL")

    def predict_hockey_event(p: HockeyMatchupPredictor, ev: ScheduledEvent) -> Any:
        assert ev.game_date is not None
        return p.predict_matchup(
            ev.home_team,
            ev.away_team,
            ev.game_date,
            include_players=include_players,
            offline=offline,
            persist_ledger=False,
        )

    def predict_soccer_event(p: SoccerMatchupPredictor, ev: ScheduledEvent) -> Any:
        assert ev.game_date is not None
        return p.predict_matchup(
            ev.home_team,
            ev.away_team,
            ev.game_date,
            include_players=include_players,
            offline=offline,
            persist_ledger=False,
        )

    def predict_baseball_event(p: BaseballMatchupPredictor, ev: ScheduledEvent) -> Any:
        assert ev.game_date is not None
        return p.predict_matchup(
            ev.home_team,
            ev.away_team,
            ev.game_date,
            league=ev.league,
            event_seq=ev.event_seq,
            include_players=include_players,
            offline=offline,
            persist_ledger=False,
        )

    def predict_football_event(p: FootballMatchupPredictor, ev: ScheduledEvent) -> Any:
        if ev.event_id is None:
            raise ValueError("football event has no game ID")
        found = p.predict_games(
            [ev.event_id], include_players=include_players, persist_ledger=False
        )
        if not found:
            raise ValueError(f"No features available for football game {ev.event_id}.")
        return found[0]

    def persist_one(p: Any, pred: Any) -> None:
        p._append_to_prediction_ledger(pred)

    def persist_football(p: FootballMatchupPredictor, pred: Any) -> None:
        p._append_to_prediction_ledger([pred])

    def football_saved_players(ev: ScheduledEvent, row: dict[str, Any]) -> pl.DataFrame | None:
        """Stored player rows written in the same ledger append as `row` (same timestamp)."""
        from sports_ml.sports.football.models.predictor import PLAYER_LEDGER_NAME

        path = settings.paths.predictions_dir / PLAYER_LEDGER_NAME
        if not path.exists() or ev.event_id is None:
            return None
        df = pl.read_parquet(path)
        if "predicted_at_utc" not in df.columns:
            return None
        rows = df.filter(
            (pl.col("game_id") == ev.event_id)
            & (pl.col("predicted_at_utc") == row["predicted_at_utc"])
        )
        return rows if not rows.is_empty() else None

    predictions_dir = settings.paths.predictions_dir

    def check(sport: str) -> Callable[[], None]:
        def run() -> None:
            _artifact_dir(settings, sport)

        return run

    return {
        "hockey": StarredSportAdapter(
            "hockey",
            hook("hockey"),
            hockey_load,
            hockey_predict,
            _SilverLocator(
                silver / "hockey" / "games.parquet",
                id_attr="game_id",
                id_col="game_id",
                date_attr="game_date",
                date_col="game_date",
            ),
            check("hockey"),
            list_events=lambda: _read_schedule(
                silver / "hockey" / "games.parquet",
                sport="hockey",
                league="NHL",
                id_col="game_id",
                date_col="game_date",
            ),
            predict_event=predict_hockey_event,
            persist=persist_one,
            load_ledger=lambda: _read_ledger(predictions_dir / "hockey_predictions.parquet"),
            ledger_spec=LedgerSpec(id_key="game_id", date_key="game_date"),
        ),
        "soccer": StarredSportAdapter(
            "soccer",
            hook("soccer"),
            soccer_load,
            soccer_predict,
            _SilverLocator(
                silver / "soccer" / "matches.parquet",
                id_attr="match_id",
                id_col="match_id",
                date_attr="match_date",
                date_col="match_date",
            ),
            check("soccer"),
            list_events=lambda: _read_schedule(
                silver / "soccer" / "matches.parquet",
                sport="soccer",
                league="EPL",
                id_col="match_id",
                date_col="match_date",
            ),
            predict_event=predict_soccer_event,
            persist=persist_one,
            load_ledger=lambda: _read_ledger(predictions_dir / "soccer_predictions.parquet"),
            ledger_spec=LedgerSpec(id_key="match_id", date_key="match_date"),
        ),
        "baseball": StarredSportAdapter(
            "baseball",
            hook("baseball"),
            baseball_load,
            baseball_predict,
            _SilverLocator(
                silver / "baseball" / "games.parquet",
                id_attr="game_id",
                id_col="game_id",
                date_attr="game_date",
                date_col="game_date",
                event_seq=True,
            ),
            check("baseball"),
            list_events=lambda: _read_schedule(
                silver / "baseball" / "games.parquet",
                sport="baseball",
                league=None,
                id_col="game_id",
                date_col="game_date",
            ),
            predict_event=predict_baseball_event,
            persist=persist_one,
            load_ledger=lambda: _read_ledger(predictions_dir / "baseball_predictions.parquet"),
            ledger_spec=LedgerSpec(
                id_key="game_id", date_key="game_date", seq_key="event_seq", league_key="league"
            ),
        ),
        "football": StarredSportAdapter(
            "football",
            hook("football"),
            football_load,
            football_predict,
            football_locate,
            check("football"),
            list_events=lambda: _read_schedule(
                silver / "football" / "games.parquet",
                sport="football",
                league="NFL",
                id_col="game_id",
                date_col="game_date",
            ),
            predict_event=predict_football_event,
            persist=persist_football,
            load_ledger=lambda: _read_ledger(predictions_dir / "football_predictions.parquet"),
            ledger_spec=LedgerSpec(id_key="game_id", date_key="game_date"),
            saved_players=football_saved_players,
        ),
    }


def render_starred_overview(
    console: Console, result: StarredRunResult, *, show_warnings: bool = False
) -> None:
    """One chronological table of upcoming starred games (kickoff shown in local time)."""
    if show_warnings:
        for warning in result.warnings:
            console.print(f"[yellow]Warning: {warning}[/yellow]")
    if result.predictions:
        table = Table(title="Starred Teams — Upcoming Games (chronological, local time)")
        for col in ("Kickoff", "Sport / League", "Team", "Matchup"):
            table.add_column(col, no_wrap=True)
        for p in result.predictions:
            local = p.kickoff_utc.astimezone()
            label = p.entry.label or p.entry.team
            table.add_row(
                local.strftime("%Y-%m-%d %H:%M %Z"),
                f"{p.entry.sport} / {p.entry.league}",
                label,
                f"{p.prediction.away_team} @ {p.prediction.home_team}",
            )
        console.print(table)
    for skip in result.skips:
        detail = f" — {skip.detail}" if skip.detail else ""
        console.print(
            f"[red]SKIPPED[/red] {skip.entry.sport}/{skip.entry.league} {skip.entry.team}: "
            f"[bold]{skip.reason.value}[/bold]{detail}"
        )


def run_starred_command(
    console: Console,
    settings: Settings,
    config: StarredTeamsConfig,
    *,
    n_games: int,
    include_players: bool,
    offline: bool,
    sync: SyncHooks,
    renderers: Renderers,
    show_warnings: bool = False,
    debug: bool = False,
) -> int:
    """Run `predict --starred`; returns the process exit code (non-zero only if all failed).

    Per-step progress lines are streamed only when `debug` is set.
    """
    if not config.teams:
        console.print(EMPTY_HINT)
        return 0
    adapters = build_starred_adapters(
        settings, include_players=include_players, offline=offline, sync=sync
    )
    result = run_starred_predictions(
        config.teams,
        adapters,
        n_games=n_games,
        on_event=(lambda message: console.print(f"[dim]{message}[/dim]")) if debug else None,
    )
    render_starred_overview(console, result, show_warnings=show_warnings)
    for sport, group in result.by_sport().items():
        console.print(f"\n[bold]{sport.upper()}[/bold]")
        renderers[sport]([p.prediction for p in group])
    return 0 if result.succeeded else 1


def _outcome_cell(game: StarredGame) -> str:
    """Compact `AWAY p · [DRAW p ·] HOME p` text from a generated prediction or a ledger row."""
    source: Any = game.prediction if game.prediction is not None else None
    if source is not None:
        home_p, away_p = source.home_win_prob, source.away_win_prob
        draw_p = getattr(source, "draw_prob", 0.0) or 0.0
    elif game.saved is not None and game.saved.row is not None:
        row = game.saved.row
        home_p, away_p = row.get("home_win_prob"), row.get("away_win_prob")
        draw_p = row.get("draw_prob") or 0.0
        if home_p is None or away_p is None:
            return "-"
    else:
        return "-"
    probs = [away_p, *([draw_p] if draw_p else []), home_p]
    cells = format_outcome_probabilities(probs)
    names = [game.event.away_team, *(["DRAW"] if draw_p else []), game.event.home_team]
    return " · ".join(f"{n} {c}" for n, c in zip(names, cells, strict=True))


def _source_cell(game: StarredGame) -> str:
    if game.prediction is not None:
        return "generated now"
    if game.saved is not None and game.saved.row is not None:
        stamp = game.saved.row.get("predicted_at_utc")
        when = stamp.astimezone().strftime("%Y-%m-%d %H:%M %Z") if stamp is not None else "?"
        return f"[cyan]saved {when} (historical)[/cyan]"
    return "[yellow]no verified pregame prediction[/yellow]"


def render_today_overview(
    console: Console,
    result: StarredTodayResult,
    *,
    include_players: bool,
    show_warnings: bool = False,
) -> None:
    """Chronological local-time table of every starred game today, plus issues and caveats."""
    for warning in result.warnings:
        console.print(f"[yellow]Warning: {escape(warning)}[/yellow]")
    day = result.day.strftime("%a %Y-%m-%d")
    if not result.games:
        console.print(f"No starred-team games scheduled today ({day}, local time).")
    else:
        table = Table(title=f"Starred Teams — Today ({day}, local time)")
        for col in (
            "Kickoff",
            "Sport / League",
            "Team",
            "Matchup",
            "Status",
            "Prediction",
            "Source",
        ):
            table.add_column(col, no_wrap=True)
        for g in result.games:
            kickoff = g.kickoff_utc
            table.add_row(
                kickoff.astimezone().strftime("%H:%M %Z") if kickoff else "?",
                f"{g.event.sport} / {g.event.league.lower()}",
                g.labels,
                f"{g.event.away_team} @ {g.event.home_team}",
                g.status.value,
                _outcome_cell(g),
                _source_cell(g),
            )
        console.print(table)
        for g in result.games:
            matchup = f"{g.event.away_team} @ {g.event.home_team}"
            if g.note:
                console.print(f"  {matchup}: {escape(g.note)}")
            if g.prediction is None and g.saved is not None and g.saved.row is None:
                console.print(f"  {matchup}: no verified pregame prediction — {g.saved.reason}.")
            if include_players and g.prediction is None and g.status is not EventStatus.UPCOMING:
                players = g.saved_players
                if players is not None and not players.is_empty():
                    _render_saved_players(console, g, players)
                else:
                    console.print(
                        f"  {matchup}: player projections are unavailable for a game that is "
                        "not upcoming (ledgers do not store verifiable per-player projections)."
                    )
    for issue in result.issues:
        detail = f" — {escape(issue.detail)}" if issue.detail else ""
        console.print(
            f"[red]SKIPPED[/red] {issue.sport}/{issue.league.lower()} {issue.subject}: "
            f"[bold]{issue.reason.value}[/bold]{detail}"
        )
    _ = show_warnings


def _render_saved_players(console: Console, game: StarredGame, players: pl.DataFrame) -> None:
    table = Table(
        title=f"Saved player projections — {game.event.away_team} @ {game.event.home_team} "
        "(historical)"
    )
    for col in players.columns:
        table.add_column(col, no_wrap=True)
    for row in players.iter_rows():
        table.add_row(
            *("" if v is None else f"{v:.2f}" if isinstance(v, float) else str(v) for v in row)
        )
    console.print(table)


def run_starred_today_command(
    console: Console,
    settings: Settings,
    config: StarredTeamsConfig,
    *,
    include_players: bool,
    offline: bool,
    sync: SyncHooks,
    renderers: Renderers,
    show_warnings: bool = False,
    debug: bool = False,
) -> int:
    """Run `predict --starred --today`; returns the process exit code."""
    if not config.teams:
        console.print(EMPTY_HINT)
        return 0
    adapters = build_starred_adapters(
        settings, include_players=include_players, offline=offline, sync=sync
    )
    result = run_starred_today(
        config.teams,
        adapters,
        clock=lambda: utc_now(),
        on_event=(lambda message: console.print(f"[dim]{message}[/dim]")) if debug else None,
    )
    if offline:
        result.warnings.append("offline mode: schedules come from cached data and may be stale.")
    render_today_overview(console, result, include_players=include_players)
    for sport, games in result.generated_by_sport().items():
        console.print(f"\n[bold]{sport.upper()}[/bold]")
        renderers[sport]([g.prediction for g in games])
    return result.exit_code


__all__ = [
    "EMPTY_HINT",
    "build_starred_adapters",
    "render_starred_overview",
    "render_today_overview",
    "run_starred_command",
    "run_starred_today_command",
    "utc_now",
]
