"""Sport-agnostic building blocks for watchlist adapters (`core/watchlist/watchlist_silver.py`).

Each sport's `watchlist.py` assembles a `WatchlistSportAdapter` from these helpers plus its
predictor
entry points; nothing here knows about a particular sport.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any

import polars as pl

from sports_ml.config import Settings
from sports_ml.core.watchlist.watchlist import (
    ArtifactsMissingError,
    GameSlot,
    LedgerSpec,
    ScheduledEvent,
    WatchedTeam,
    WatchlistSportAdapter,
)


def artifact_dir(settings: Settings, sport: str) -> Path:
    """Directory of the sport's `latest` model bundle; raises if no bundle was trained."""
    path = settings.paths.artifacts_dir / sport / "latest"
    if not (path / "metadata.json").exists():
        raise ArtifactsMissingError(
            f"No trained {sport} bundle at '{path}'. Run `sports-ml train --sport {sport}` first."
        )
    return path


class SilverLocator:
    """Finds a prediction's kickoff and state in a Silver games/matches table (read lazily)."""

    def __init__(self, path: Path, *, id_col: str, date_col: str, event_seq: bool = False) -> None:
        self.path = path
        self.id_col = id_col
        self.date_col = date_col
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
        pid = getattr(pred, self.id_col, None)
        if pid is not None:
            found = self._by_id.get(pid)
        game_date: date = getattr(pred, self.date_col)
        if found is None:
            key: tuple[Any, ...] = (game_date, pred.home_team, pred.away_team)
            if self.event_seq:
                key += (getattr(pred, "event_seq", 1) or 1,)
            found = self._by_key.get(key)
        if found is None:
            return GameSlot(datetime.combine(game_date, time(), tzinfo=UTC), False)
        return GameSlot(found[0], found[1])


def _opt_int(value: Any) -> int | None:
    return int(value) if value is not None else None


def events_from_frame(
    df: pl.DataFrame,
    *,
    sport: str,
    league: str | None,
    id_col: str,
    date_col: str,
) -> list[ScheduledEvent]:
    """Silver-shaped games/matches rows as `ScheduledEvent`s."""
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


def read_schedule(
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
    return events_from_frame(
        pl.read_parquet(path), sport=sport, league=league, id_col=id_col, date_col=date_col
    )


def read_ledger(path: Path) -> list[dict[str, Any]]:
    """Rows of a prediction ledger parquet (empty when no ledger exists yet)."""
    return list(pl.read_parquet(path).iter_rows(named=True)) if path.exists() else []


def predict_next_games(
    predictor: Any,
    entry: WatchedTeam,
    n_games: int,
    *,
    include_players: bool,
    **predictor_kwargs: Any,
) -> list[Any]:
    """Exact entry point behind `predict --team X --games N` (ledger append included)."""
    return list(
        predictor.predict_team_next_games(
            entry.team,
            n_games=n_games,
            from_date=None,
            include_players=include_players,
            persist_ledger=True,
            **predictor_kwargs,
        )
    )


def predict_matchup_event(
    predictor: Any,
    event: ScheduledEvent,
    *,
    include_players: bool,
    **predictor_kwargs: Any,
) -> Any:
    """Predict one scheduled event without writing the ledger (`persist` does that later)."""
    assert event.game_date is not None
    return predictor.predict_matchup(
        event.home_team,
        event.away_team,
        event.game_date,
        include_players=include_players,
        persist_ledger=False,
        **predictor_kwargs,
    )


def team_has_upcoming(
    path: Path,
    team: str,
    n_games: int,
    *,
    fut_only: bool = False,
    sort_cols: Sequence[str] = ("game_date", "start_time_utc", "game_id"),
) -> bool:
    """Whether a team's next-games selection could contain an unfinished game.

    Mirrors the predictors' selection: any game that is not FINAL qualifies (baseball, with
    `fut_only`, requires a `FUT` game, else falls back to the last `n_games`, which may include a
    game in progress). When it is False the selection is only finished games, which the watchlist
    would discard after predicting them.
    """
    if not path.exists():
        return True  # let the normal path report the missing table
    cols = ["home_team", "away_team", "game_state", *(sort_cols if fut_only else ())]
    df = pl.read_parquet(path, columns=list(dict.fromkeys(cols)))
    games = df.filter((pl.col("home_team") == team) | (pl.col("away_team") == team))
    if games.is_empty():
        return True  # an unknown team is reported by the predictor as before
    pending = pl.col("game_state").str.to_uppercase() != "FINAL"
    if not fut_only:
        return not games.filter(pending).is_empty()
    if not games.filter(pl.col("game_state") == "FUT").is_empty():
        return True
    tail = games.sort(list(sort_cols)).tail(max(1, n_games))
    return not tail.filter(pending).is_empty()


def build_silver_adapter(
    settings: Settings,
    *,
    sport: str,
    league: str | None,
    table: str,
    id_col: str,
    date_col: str,
    ledger_spec: LedgerSpec,
    sync: Callable[[], None],
    load_predictor: Callable[[Path], Any],
    predict: Callable[[Any, WatchedTeam, int], list[Any]],
    predict_event: Callable[[Any, ScheduledEvent], Any],
    persist: Callable[[Any, Any], None],
    event_seq: bool = False,
    locate: Callable[[Any], GameSlot] | None = None,
    saved_players: Callable[[ScheduledEvent, dict[str, Any]], Any] | None = None,
    parallel_safe: bool = True,
    fut_only: bool = False,
    sort_cols: Sequence[str] = ("game_date", "start_time_utc", "game_id"),
    discover_slate: (
        Callable[[Sequence[WatchedTeam], datetime, datetime], Sequence[ScheduledEvent] | None]
        | None
    ) = None,
) -> WatchlistSportAdapter:
    """Assemble a `WatchlistSportAdapter` over `silver/<sport>/<table>` + `<sport>_predictions`."""
    table_path = settings.paths.silver_dir / sport / table
    ledger_path = settings.paths.predictions_dir / f"{sport}_predictions.parquet"

    def preflight() -> None:
        artifact_dir(settings, sport)

    return WatchlistSportAdapter(
        sport,
        sync,
        lambda: load_predictor(artifact_dir(settings, sport)),
        predict,
        locate or SilverLocator(table_path, id_col=id_col, date_col=date_col, event_seq=event_seq),
        preflight,
        list_events=lambda: read_schedule(
            table_path, sport=sport, league=league, id_col=id_col, date_col=date_col
        ),
        predict_event=predict_event,
        persist=persist,
        load_ledger=lambda: read_ledger(ledger_path),
        ledger_spec=ledger_spec,
        saved_players=saved_players,
        parallel_safe=parallel_safe,
        has_upcoming=lambda entry, n: team_has_upcoming(
            table_path, entry.team, n, fut_only=fut_only, sort_cols=sort_cols
        ),
        discover_slate=discover_slate,
    )
