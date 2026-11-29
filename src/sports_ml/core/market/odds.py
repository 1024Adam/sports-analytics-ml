"""Sport-agnostic The-Odds-API payload traversal helpers (`core/market/odds.py`).

Sports supply their own team normalization, price coercion, and market-key mapping; this
module only owns the shared event/bookmaker/market traversal and commence-time parsing.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, date, datetime
from typing import Any


def parse_commence_date(event: Mapping[str, Any]) -> date | None:
    """Return the UTC calendar date of `event["commence_time"]`, or `None` if absent/invalid."""
    raw = str(event.get("commence_time") or "")
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone(UTC).date()
    except ValueError:
        return None


def iter_event_markets(
    event: Mapping[str, Any],
) -> Iterator[tuple[str | None, Sequence[Mapping[str, Any]]]]:
    """Yield `(market_key, outcomes)` for every market of every bookmaker of `event`."""
    for book in event.get("bookmakers") or []:
        for market in book.get("markets") or []:
            yield market.get("key"), market.get("outcomes") or []
