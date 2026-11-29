"""Football metadata types and basic league/venue vocabularies (data-only).

Part of the `football.constants` package; every name here is re-exported from the package.
"""

from __future__ import annotations

from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

FootballLeague = Literal["NFL", "NCAAF"]
Conference = Literal["AFC", "NFC"]
DivisionName = Literal["East", "North", "South", "West"]
RoofType = Literal["dome", "closed_retractable", "open_retractable", "outdoors"]
SurfaceType = Literal["grass", "turf"]

IMPLEMENTED_FOOTBALL_LEAGUES: Final[tuple[str, ...]] = ("NFL",)
RESERVED_FOOTBALL_LEAGUES: Final[tuple[str, ...]] = ("NCAAF",)
MODEL_SEASON_TYPES: Final[tuple[str, ...]] = ("REG", "WC", "DIV", "CON", "SB")
PLAYOFF_SEASON_TYPES: Final[frozenset[str]] = frozenset({"WC", "DIV", "CON", "SB"})
ROOF_TYPES: Final[tuple[str, ...]] = (
    "dome",
    "closed_retractable",
    "open_retractable",
    "outdoors",
)
SURFACE_TYPES: Final[tuple[str, ...]] = ("grass", "turf")
COVERED_ROOF_TYPES: Final[frozenset[str]] = frozenset({"dome", "closed_retractable"})
HOME_COUNTRY: Final[str] = "US"


class FootballTeamMetadata(BaseModel):
    """Canonical NFL franchise metadata."""

    model_config = ConfigDict(frozen=True)

    team: str
    team_name: str
    league: FootballLeague = "NFL"
    conference: Conference
    division: DivisionName
    primary_venue_id: str

    @property
    def division_label(self) -> str:
        """Return the division label (e.g., `AFC East`)."""
        return f"{self.conference} {self.division}"


class FootballStadiumMetadata(BaseModel):
    """Geographic, roof, surface, and altitude metadata for a football venue.

    `roof` is the venue's default configuration; observed game-day roof state is handled
    by the weather/availability features in Milestone 27.
    """

    model_config = ConfigDict(frozen=True)

    venue_id: str
    venue_name: str
    primary_teams: tuple[str, ...] = ()
    latitude: float
    longitude: float
    timezone: str
    country: str = "US"
    roof: RoofType = "outdoors"
    surface: SurfaceType = "grass"
    altitude_m: float = 0.0
    is_neutral_site: bool = False
    is_international: bool = False
    is_historical: bool = False
    super_bowl_seasons: tuple[int, ...] = ()

    @property
    def is_covered(self) -> bool:
        """Return True for fixed domes and retractable roofs that default to closed."""
        return self.roof in COVERED_ROOF_TYPES


class FranchiseEra(BaseModel):
    """Maps a historical team code to its continuous franchise (rating-history key)."""

    model_config = ConfigDict(frozen=True)

    code: str
    franchise: str
    first_season: int
    last_season: int | None = None


class FootballLeaguePriors(BaseModel):
    """League-average scoring/EPA seed priors for a season."""

    model_config = ConfigDict(frozen=True)

    points_per_team_game: float
    epa_per_play: float = 0.0
