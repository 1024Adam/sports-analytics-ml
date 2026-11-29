"""Golden digests for `baseball.constants` (recorded before it became a package)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from sports_ml.sports.baseball.constants import (
    ALL_BASEBALL_CLUBS,
    BASEBALL_BALLPARKS,
    BASEBALL_CLUB_ALIASES,
    BATTING_ORDER_SLOT_PA_WEIGHTS,
    DEFAULT_OPPOSITE_HAND_WOBA_BOOST,
    DEFAULT_SAME_HAND_WOBA_PENALTY,
    LEAGUE_SABERMETRIC_PRIORS,
    MLB_CLUBS_30,
    MLB_ELO_CONFIG,
    MLB_SABERMETRIC_PRIORS,
    NPB_CLUBS_12,
    NPB_ELO_CONFIG,
    NPB_SABERMETRIC_PRIORS,
    SHRINKAGE_K_BATTER_PA,
    SHRINKAGE_K_PLATOON_LHB_PA,
    SHRINKAGE_K_PLATOON_RHB_PA,
    SHRINKAGE_K_SP_BF,
    SHRINKAGE_K_TEAM_GAMES,
    SILVER_BASEBALL_BATTER_LOGS_SCHEMA,
    SILVER_BASEBALL_GAMES_SCHEMA,
    SILVER_BASEBALL_PITCHER_LOGS_SCHEMA,
    SILVER_BASEBALL_TEAM_LOGS_SCHEMA,
    BallparkMetadata,
    BaseballClubMetadata,
    BaseballLeague,
    BaseballSubLeague,
    LeagueSabermetricPriors,
    RoofType,
    get_ballpark_metadata,
    get_baseball_club_metadata,
    get_league_sabermetric_priors,
    normalize_baseball_team,
    resolve_team_league,
)
from tests.golden.digest import digest

EXPECTED: dict[str, str] = {
    "ballparks": "845d6684ef992cb4",
    "clubs": "10c71220431c5b53",
    "aliases": "195d3ec838e3970d",
    "priors": "6187bb49a751ebe8",
    "scalars": "6a7db2905bbf58f7",
    "elo": "41c7e66aa6b95cfb",
    "schemas": "ccbde055d939b4c4",
    "lookups": "af9ec85f002e8779",
    "metadata_classes": "106a1ba8a71a5a01",
}


def _plain(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return {"__type__": type(value).__name__, **value.model_dump()}
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return value


def _check(name: str, value: Any) -> None:
    assert digest(value) == EXPECTED[name], name


def test_registries_golden() -> None:
    # Key order matters for the registries, so keep it in the digest (lists of items).
    _check("ballparks", list(_plain(BASEBALL_BALLPARKS).items()))
    _check(
        "clubs",
        [
            list(_plain(MLB_CLUBS_30).items()),
            list(_plain(NPB_CLUBS_12).items()),
            list(_plain(ALL_BASEBALL_CLUBS).items()),
        ],
    )
    _check("aliases", list(BASEBALL_CLUB_ALIASES.items()))


def test_priors_scalars_and_elo_golden() -> None:
    _check(
        "priors",
        [
            _plain(MLB_SABERMETRIC_PRIORS),
            _plain(NPB_SABERMETRIC_PRIORS),
            list(_plain(LEAGUE_SABERMETRIC_PRIORS).items()),
        ],
    )
    _check(
        "scalars",
        [
            SHRINKAGE_K_TEAM_GAMES,
            SHRINKAGE_K_SP_BF,
            SHRINKAGE_K_BATTER_PA,
            SHRINKAGE_K_PLATOON_LHB_PA,
            SHRINKAGE_K_PLATOON_RHB_PA,
            DEFAULT_OPPOSITE_HAND_WOBA_BOOST,
            DEFAULT_SAME_HAND_WOBA_PENALTY,
            list(BATTING_ORDER_SLOT_PA_WEIGHTS.items()),
        ],
    )
    _check("elo", [_plain(MLB_ELO_CONFIG), _plain(NPB_ELO_CONFIG)])


def test_schemas_golden() -> None:
    _check(
        "schemas",
        [
            [(k, repr(v)) for k, v in schema.items()]
            for schema in (
                SILVER_BASEBALL_GAMES_SCHEMA,
                SILVER_BASEBALL_TEAM_LOGS_SCHEMA,
                SILVER_BASEBALL_PITCHER_LOGS_SCHEMA,
                SILVER_BASEBALL_BATTER_LOGS_SCHEMA,
            )
        ],
    )


def test_lookups_golden() -> None:
    names = [*BASEBALL_CLUB_ALIASES, *ALL_BASEBALL_CLUBS, "  new   york yankees ", "", "zzz"]
    venues = [*BASEBALL_BALLPARKS, *ALL_BASEBALL_CLUBS, " mlb_lad ", "nowhere"]
    _check(
        "lookups",
        [
            [normalize_baseball_team(n) for n in names],
            [_plain(get_baseball_club_metadata(n)) for n in names],
            [resolve_team_league(n) for n in names],
            [_plain(get_ballpark_metadata(v)) for v in venues],
            [_plain(get_league_sabermetric_priors(lg)) for lg in ("MLB", " npb ")],
        ],
    )
    try:
        get_league_sabermetric_priors("KBO")
    except ValueError as exc:
        assert "Unsupported baseball league" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_metadata_classes_golden() -> None:
    park = BallparkMetadata(
        venue_id="X", venue_name="X", league="MLB", latitude=1.0, longitude=2.0, timezone="UTC"
    )
    club = BaseballClubMetadata(
        team="X", team_name="X", league="NPB", sub_league="CL", primary_venue_id="X"
    )
    _check(
        "metadata_classes",
        [
            _plain(park),
            park.is_dome_or_retractable,
            _plain(club),
            [BaseballLeague.__args__, BaseballSubLeague.__args__, RoofType.__args__],  # type: ignore[attr-defined]
            sorted(LeagueSabermetricPriors.model_fields),
        ],
    )
