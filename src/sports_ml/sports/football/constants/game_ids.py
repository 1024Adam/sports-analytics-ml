"""Canonical `Int64` football game ids and nflverse id parsing."""

from __future__ import annotations

import re
from typing import Final

from sports_ml.sports.football.constants.teams import NFL_TEAMS_32, normalize_football_team

_TEAM_INDEX: Final[dict[str, int]] = {t: i + 1 for i, t in enumerate(sorted(NFL_TEAMS_32))}
_GAME_ID_PATTERN = re.compile(r"^(\d{4})_(\d{1,2})_([A-Z]{2,3})_([A-Z]{2,3})$")


def make_football_game_id(season: int, week: int, away_team: str, home_team: str) -> int:
    """Return the deterministic canonical `Int64` game id `SSSSWWAAHH` (season, week, away, home).

    Team codes are franchise-normalized first, so the id is stable across relocations and can
    be rebuilt from any nflverse table (schedule, play-by-play, snap counts) without a lookup.
    """
    away = _TEAM_INDEX.get(normalize_football_team(away_team))
    home = _TEAM_INDEX.get(normalize_football_team(home_team))
    if away is None or home is None:
        raise ValueError(f"Unknown team in game key: away={away_team!r}, home={home_team!r}.")
    if not (0 <= week <= 99):
        raise ValueError(f"Week must be in [0, 99], got {week}.")
    return int(season) * 1_000_000 + int(week) * 10_000 + away * 100 + home


def parse_nflverse_game_id(nflverse_game_id: str) -> tuple[int, int, str, str]:
    """Parse `'2023_01_BUF_NYJ'` into `(season, week, away_team, home_team)` (normalized)."""
    match = _GAME_ID_PATTERN.match(nflverse_game_id.strip().upper())
    if match is None:
        raise ValueError(f"Invalid nflverse game id: {nflverse_game_id!r}.")
    season, week, away, home = match.groups()
    return int(season), int(week), normalize_football_team(away), normalize_football_team(home)


def canonical_game_id_from_nflverse(nflverse_game_id: str) -> int:
    """Map an nflverse string game id to the canonical `Int64` game id."""
    season, week, away, home = parse_nflverse_game_id(nflverse_game_id)
    return make_football_game_id(season, week, away, home)
