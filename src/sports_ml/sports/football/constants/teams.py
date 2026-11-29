"""NFL 32-team registry, franchise eras, and team-code normalization.

Registries are partitioned by `league` (`"NFL"` implemented; `"NCAAF"` reserved) so a college
plugin can be added later without restructuring. Team codes follow nflverse tricodes (`LA`
Rams, `LAC` Chargers, `LV` Raiders, `WAS`, `JAX`, `ARI`, `BAL`, `CLE`, `HOU`).
"""

from __future__ import annotations

from typing import Final

from sports_ml.sports.football.constants.metadata import (
    Conference,
    DivisionName,
    FootballLeague,
    FootballTeamMetadata,
    FranchiseEra,
)

# ---------------------------------------------------------------------------
# 32-Team Registry (AFC/NFC x East/North/South/West)
# ---------------------------------------------------------------------------

_TEAM_ROWS: Final[tuple[tuple[str, str, Conference, DivisionName, str], ...]] = (
    ("BUF", "Buffalo Bills", "AFC", "East", "BUF_HIGHMARK"),
    ("MIA", "Miami Dolphins", "AFC", "East", "MIA_HARD_ROCK"),
    ("NE", "New England Patriots", "AFC", "East", "NE_GILLETTE"),
    ("NYJ", "New York Jets", "AFC", "East", "NYC_METLIFE"),
    ("BAL", "Baltimore Ravens", "AFC", "North", "BAL_M_AND_T"),
    ("CIN", "Cincinnati Bengals", "AFC", "North", "CIN_PAYCOR"),
    ("CLE", "Cleveland Browns", "AFC", "North", "CLE_HUNTINGTON"),
    ("PIT", "Pittsburgh Steelers", "AFC", "North", "PIT_ACRISURE"),
    ("HOU", "Houston Texans", "AFC", "South", "HOU_NRG"),
    ("IND", "Indianapolis Colts", "AFC", "South", "IND_LUCAS_OIL"),
    ("JAX", "Jacksonville Jaguars", "AFC", "South", "JAX_EVERBANK"),
    ("TEN", "Tennessee Titans", "AFC", "South", "TEN_NISSAN"),
    ("DEN", "Denver Broncos", "AFC", "West", "DEN_MILE_HIGH"),
    ("KC", "Kansas City Chiefs", "AFC", "West", "KC_ARROWHEAD"),
    ("LV", "Las Vegas Raiders", "AFC", "West", "LV_ALLEGIANT"),
    ("LAC", "Los Angeles Chargers", "AFC", "West", "LA_SOFI"),
    ("DAL", "Dallas Cowboys", "NFC", "East", "DAL_ATT"),
    ("NYG", "New York Giants", "NFC", "East", "NYC_METLIFE"),
    ("PHI", "Philadelphia Eagles", "NFC", "East", "PHI_LINCOLN"),
    ("WAS", "Washington Commanders", "NFC", "East", "WAS_NORTHWEST"),
    ("CHI", "Chicago Bears", "NFC", "North", "CHI_SOLDIER"),
    ("DET", "Detroit Lions", "NFC", "North", "DET_FORD"),
    ("GB", "Green Bay Packers", "NFC", "North", "GB_LAMBEAU"),
    ("MIN", "Minnesota Vikings", "NFC", "North", "MIN_US_BANK"),
    ("ATL", "Atlanta Falcons", "NFC", "South", "ATL_MERCEDES_BENZ"),
    ("CAR", "Carolina Panthers", "NFC", "South", "CAR_BOA"),
    ("NO", "New Orleans Saints", "NFC", "South", "NO_SUPERDOME"),
    ("TB", "Tampa Bay Buccaneers", "NFC", "South", "TB_RAYMOND_JAMES"),
    ("ARI", "Arizona Cardinals", "NFC", "West", "ARI_STATE_FARM"),
    ("LA", "Los Angeles Rams", "NFC", "West", "LA_SOFI"),
    ("SF", "San Francisco 49ers", "NFC", "West", "SF_LEVIS"),
    ("SEA", "Seattle Seahawks", "NFC", "West", "SEA_LUMEN"),
)

NFL_TEAMS_32: Final[dict[str, FootballTeamMetadata]] = {
    code: FootballTeamMetadata(
        team=code,
        team_name=name,
        conference=conf,
        division=div,
        primary_venue_id=venue,
    )
    for code, name, conf, div, venue in _TEAM_ROWS
}
ALL_FOOTBALL_TEAMS: Final[dict[str, FootballTeamMetadata]] = dict(NFL_TEAMS_32)

NFL_DIVISIONS: Final[dict[str, tuple[str, ...]]] = {
    label: tuple(sorted(t.team for t in NFL_TEAMS_32.values() if t.division_label == label))
    for label in sorted({t.division_label for t in NFL_TEAMS_32.values()})
}

# Historical team codes within the nflverse window (1999+) mapped to their continuous franchise.
FRANCHISE_ERAS: Final[tuple[FranchiseEra, ...]] = (
    FranchiseEra(code="OAK", franchise="LV", first_season=1999, last_season=2019),
    FranchiseEra(code="LV", franchise="LV", first_season=2020),
    FranchiseEra(code="SD", franchise="LAC", first_season=1999, last_season=2016),
    FranchiseEra(code="LAC", franchise="LAC", first_season=2017),
    FranchiseEra(code="STL", franchise="LA", first_season=1999, last_season=2015),
    FranchiseEra(code="LA", franchise="LA", first_season=2016),
)

_CODE_ALIASES: Final[dict[str, str]] = {
    "OAK": "LV",
    "LVR": "LV",
    "SD": "LAC",
    "SDG": "LAC",
    "STL": "LA",
    "SL": "LA",
    "LAR": "LA",
    "WSH": "WAS",
    "WFT": "WAS",
    "JAC": "JAX",
    "ARZ": "ARI",
    "BLT": "BAL",
    "CLV": "CLE",
    "HST": "HOU",
    "GNB": "GB",
    "KAN": "KC",
    "NWE": "NE",
    "NOR": "NO",
    "SFO": "SF",
    "TAM": "TB",
}

_HISTORICAL_NAME_ALIASES: Final[dict[str, str]] = {
    "OAKLAND RAIDERS": "LV",
    "LOS ANGELES RAIDERS": "LV",
    "SAN DIEGO CHARGERS": "LAC",
    "ST. LOUIS RAMS": "LA",
    "ST LOUIS RAMS": "LA",
    "WASHINGTON REDSKINS": "WAS",
    "WASHINGTON FOOTBALL TEAM": "WAS",
    "WASHINGTON": "WAS",
}

FOOTBALL_TEAM_ALIASES: Final[dict[str, str]] = {
    **{t.team_name.upper(): t.team for t in NFL_TEAMS_32.values()},
    **_HISTORICAL_NAME_ALIASES,
    **_CODE_ALIASES,
}


def normalize_football_team(team: str) -> str:
    """Normalize any nflverse/PFR/historical code or team name to its canonical tricode.

    Relocated franchises resolve to their current code (`OAK` -> `LV`, `SD` -> `LAC`,
    `STL`/`LAR` -> `LA`), so rating history follows the franchise.
    """
    cleaned = " ".join(team.strip().split()).upper()
    if cleaned in NFL_TEAMS_32:
        return cleaned
    return FOOTBALL_TEAM_ALIASES.get(cleaned, cleaned)


def get_football_team_metadata(team: str) -> FootballTeamMetadata | None:
    """Return canonical team metadata or None for an unknown team."""
    return ALL_FOOTBALL_TEAMS.get(normalize_football_team(team))


def franchise_codes(team: str) -> tuple[str, ...]:
    """Return every historical code (oldest first) belonging to a team's franchise."""
    franchise = normalize_football_team(team)
    codes = [era.code for era in FRANCHISE_ERAS if era.franchise == franchise]
    return tuple(codes) if codes else (franchise,)


def resolve_team_league(team: str) -> FootballLeague | None:
    """Return the league (`NFL`) for a team code/name, or None if unknown."""
    meta = get_football_team_metadata(team)
    return meta.league if meta is not None else None
