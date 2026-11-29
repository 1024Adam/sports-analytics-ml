"""NFL player id helpers (`sports/football/ids.py`)."""

from __future__ import annotations

import re

_GSIS_ID_PATTERN = re.compile(r"^\d{2}-(\d{7})$")


def gsis_id_to_int(gsis_id: str | int) -> int:
    """Convert an nflverse GSIS player id (`'00-0033873'`) to its `Int64` participant id."""
    if isinstance(gsis_id, int):
        if gsis_id < 0:
            raise ValueError(f"Player id cannot be negative, got {gsis_id}.")
        return gsis_id
    cleaned = gsis_id.strip()
    match = _GSIS_ID_PATTERN.match(cleaned)
    if match is not None:
        return int(match.group(1))
    if cleaned.isdigit():
        return int(cleaned)
    raise ValueError(f"Invalid GSIS player id: {gsis_id!r}.")
