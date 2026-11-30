"""Saved pregame ledger rows for `--today` (`core/watchlist/watchlist_saved.py`).

Picks the latest *verifiable* pregame ledger row for a game that has started or finished, so it can
be shown instead of a fresh (and therefore invalid) prediction.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sports_ml.core.watchlist.watchlist import LedgerSpec, ScheduledEvent


def as_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


@dataclass(frozen=True)
class SavedPick:
    """Outcome of looking for the latest verifiable pregame ledger row."""

    row: dict[str, Any] | None
    reason: str = ""

    @property
    def verified(self) -> bool:
        return self.row is not None


def _is_real_id(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def select_pregame_row(
    rows: Iterable[Mapping[str, Any]],
    event: ScheduledEvent,
    spec: LedgerSpec,
    *,
    identity_is_unique: bool = True,
) -> SavedPick:
    """Latest ledger row for `event` recorded strictly before its kickoff, or why none verifies.

    Rows match on a real event ID (plus event sequence/league when the ledger records them).
    Placeholder IDs (`-1`/null) are never treated as IDs: such rows only match through an
    unambiguous league/date/teams/sequence key, and only when the schedule has exactly one
    event with that key.
    """
    if event.kickoff_utc is None:
        return SavedPick(None, "kickoff time is unknown, so a row cannot be shown as pregame")
    kickoff = as_utc(event.kickoff_utc)

    def same_scope(row: Mapping[str, Any]) -> bool:
        if spec.seq_key is not None and int(row.get(spec.seq_key) or 1) != event.event_seq:
            return False
        if spec.league_key is not None:
            league = str(row.get(spec.league_key) or "").lower()
            if league and league != event.league.lower():
                return False
        return True

    by_id: list[Mapping[str, Any]] = []
    by_key: list[Mapping[str, Any]] = []
    for row in rows:
        row_id = row.get(spec.id_key)
        if _is_real_id(row_id):
            if event.has_real_id and row_id == event.event_id and same_scope(row):
                by_id.append(row)
        elif (
            row.get(spec.date_key) == event.game_date
            and row.get(spec.home_key) == event.home_team
            and row.get(spec.away_key) == event.away_team
            and same_scope(row)
        ):
            by_key.append(row)

    candidates = by_id
    if not candidates and by_key:
        if not identity_is_unique:
            return SavedPick(None, "saved rows have no event ID and the match is ambiguous")
        candidates = by_key
    if not candidates:
        return SavedPick(None, "no saved prediction found for this game")

    pregame = []
    for row in candidates:
        stamp = row.get(spec.time_key)
        if isinstance(stamp, datetime) and as_utc(stamp) < kickoff:
            pregame.append((as_utc(stamp), row))
    if not pregame:
        return SavedPick(
            None, "saved predictions exist only from after kickoff or without a timestamp"
        )
    return SavedPick(dict(max(pregame, key=lambda item: item[0])[1]))


__all__ = ["SavedPick", "as_utc", "select_pregame_row"]
