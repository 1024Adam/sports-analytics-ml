"""Games-table builder and shared schedule helpers for the Silver reconciler.

Split out of `ingestion/reconciler/reconciler.py` (the package re-exports every public name
here). Holds the leakage quarantine (`market_*` odds and `obs_weather_*` observations are split
from the raw schedule at reconcile time) and the small frame helpers shared by the log builders.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any, Final
from zoneinfo import ZoneInfo

import polars as pl

from sports_ml.core.market.market import american_to_decimal, devig_probabilities
from sports_ml.sports.football.constants import (
    FOOTBALL_STADIUMS,
    MODEL_SEASON_TYPES,
    NFL_TEAMS_32,
    NFLVERSE_STADIUM_ID_TO_VENUE,
    SILVER_FOOTBALL_GAMES_SCHEMA,
    canonical_game_id_from_nflverse,
    is_neutral_game,
    make_football_game_id,
    normalize_football_team,
)
from sports_ml.sports.football.ids import gsis_id_to_int

_EASTERN = ZoneInfo("America/New_York")
DEFAULT_KICKOFF_ET: Final[str] = "13:00"

QUARANTINED_SCHEDULE_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "spread_line",
        "total_line",
        "home_moneyline",
        "away_moneyline",
        "temp",
        "wind",
        "roof",
        "surface",
    }
)


def assert_games_quarantined(games_df: pl.DataFrame) -> None:
    """Raise if raw odds/weather schedule columns leaked into a Silver `games` frame."""
    leaked = sorted(QUARANTINED_SCHEDULE_COLUMNS.intersection(games_df.columns))
    if leaked:
        raise ValueError(f"Quarantined schedule columns present in Silver games: {leaked}.")


def _gsis_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return gsis_id_to_int(value)
    except (ValueError, TypeError):
        return None


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(float(value))
    except (ValueError, TypeError):
        return None


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return number if number == number else None


def _clean_str(value: Any) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned or None


def _kickoff_utc(gameday: str, gametime: str | None) -> datetime:
    day = date.fromisoformat(str(gameday)[:10])
    hh, mm = (gametime or DEFAULT_KICKOFF_ET).strip().split(":")[:2]
    local = datetime(day.year, day.month, day.day, int(hh), int(mm), tzinfo=_EASTERN)
    return local.astimezone(UTC)


def _resolve_venue_id(
    stadium_id: str | None, home_team: str, is_neutral_location: bool
) -> str | None:
    if stadium_id is not None and stadium_id in NFLVERSE_STADIUM_ID_TO_VENUE:
        return NFLVERSE_STADIUM_ID_TO_VENUE[stadium_id]
    if is_neutral_location:
        return None
    # Legacy venues outside the registry fall back to the host club's current home venue
    # as a same-metro proxy for timezone/coordinates.
    return NFL_TEAMS_32[home_team].primary_venue_id if home_team in NFL_TEAMS_32 else None


def _market_fields(row: dict[str, Any]) -> dict[str, float | None]:
    home_ml = _optional_float(row.get("home_moneyline"))
    away_ml = _optional_float(row.get("away_moneyline"))
    out: dict[str, float | None] = {
        "market_home_decimal_odds": None,
        "market_away_decimal_odds": None,
        "market_prob_home": None,
        "market_prob_away": None,
    }
    if home_ml is not None and away_ml is not None and abs(home_ml) >= 100 and abs(away_ml) >= 100:
        dec_home = float(american_to_decimal(home_ml))
        dec_away = float(american_to_decimal(away_ml))
        probs = devig_probabilities([dec_home, dec_away], method="power")
        out.update(
            market_home_decimal_odds=dec_home,
            market_away_decimal_odds=dec_away,
            market_prob_home=float(probs[0]),
            market_prob_away=float(probs[1]),
        )
    spread = _optional_float(row.get("spread_line"))
    # nflverse `spread_line` is positive when the home team is favored; betting convention
    # (home line) is negative for a home favorite.
    out["market_spread_home"] = -spread if spread is not None else None
    out["market_total_points"] = _optional_float(row.get("total_line"))
    return out


def _game_row(
    raw: dict[str, Any],
    season_type: str,
    starting_qbs: dict[tuple[int, str], int] | None,
) -> dict[str, Any]:
    season = int(raw["season"])
    week = int(raw["week"])
    home = normalize_football_team(str(raw["home_team"]))
    away = normalize_football_team(str(raw["away_team"]))
    game_id = make_football_game_id(season, week, away, home)
    start_utc = _kickoff_utc(str(raw["gameday"]), _clean_str(raw.get("gametime")))

    neutral_location = str(raw.get("location") or "").strip().lower() == "neutral"
    venue_id = _resolve_venue_id(_clean_str(raw.get("stadium_id")), home, neutral_location)
    venue = FOOTBALL_STADIUMS.get(venue_id) if venue_id is not None else None

    home_score = _optional_int(raw.get("home_score"))
    away_score = _optional_int(raw.get("away_score"))
    completed = home_score is not None and away_score is not None
    home_win: int | None = None
    is_tie: int | None = None
    if home_score is not None and away_score is not None:
        is_tie = int(home_score == away_score)
        home_win = None if is_tie else int(home_score > away_score)
    overtime_raw = _optional_int(raw.get("overtime"))

    home_qb = (starting_qbs or {}).get((game_id, home)) or _gsis_or_none(raw.get("home_qb_id"))
    away_qb = (starting_qbs or {}).get((game_id, away)) or _gsis_or_none(raw.get("away_qb_id"))

    return {
        "sport": "football",
        "league": "NFL",
        "season": season,
        "season_type": season_type,
        "week": week,
        "game_id": game_id,
        "event_seq": 1,
        "game_date": date.fromisoformat(str(raw["gameday"])[:10]),
        "start_time_utc": start_utc,
        "home_team": home,
        "away_team": away,
        "venue_id": venue_id,
        "venue_timezone": venue.timezone if venue is not None else None,
        "is_neutral_site": neutral_location or is_neutral_game(season_type, venue_id),
        "is_international": bool(venue.is_international) if venue is not None else False,
        "game_state": "FINAL" if completed else "FUT",
        "home_qb_id": home_qb,
        "away_qb_id": away_qb,
        "overtime": bool(overtime_raw) if completed and overtime_raw is not None else None,
        "home_score": home_score,
        "away_score": away_score,
        "home_win": home_win,
        "is_tie": is_tie,
        "obs_weather_temp": _optional_float(raw.get("temp")),
        "obs_weather_wind": _optional_float(raw.get("wind")),
        "obs_weather_roof": _clean_str(raw.get("roof")),
        "obs_weather_surface": _clean_str(raw.get("surface")),
        "nflverse_game_id": _clean_str(raw.get("game_id")),
        **_market_fields(raw),
    }


def build_games_frame(
    schedule_df: pl.DataFrame,
    *,
    starting_qbs: dict[tuple[int, str], int] | None = None,
) -> pl.DataFrame:
    """Build canonical Silver `games` rows from an nflverse schedule (`games.csv`) frame.

    `starting_qbs` maps `(game_id, team) -> gsis int` (first-dropback QBs from play-by-play) and
    takes precedence over the schedule's `home_qb_id` / `away_qb_id`.
    """
    rows: list[dict[str, Any]] = []
    for raw in schedule_df.iter_rows(named=True):
        season_type = str(raw.get("game_type") or "").upper()
        if season_type not in MODEL_SEASON_TYPES:
            continue
        rows.append(_game_row(raw, season_type, starting_qbs))
    if not rows:
        return pl.DataFrame(schema=SILVER_FOOTBALL_GAMES_SCHEMA)
    frame = pl.DataFrame(rows, schema=SILVER_FOOTBALL_GAMES_SCHEMA)
    assert_games_quarantined(frame)
    return frame.sort("start_time_utc", "event_seq", "game_id")


def _team_game_lookup(games_df: pl.DataFrame) -> pl.DataFrame:
    """Long-form `(game_id, team, opponent, is_home, ...)` view of a games frame."""
    base = ["game_id", "event_seq", "game_date", "start_time_utc", "season", "season_type", "week"]
    home = games_df.select(
        *base,
        pl.col("home_team").alias("team"),
        pl.col("away_team").alias("opponent"),
        pl.lit(True).alias("is_home"),
        "venue_id",
        "overtime",
        pl.col("home_score").alias("points_for"),
        pl.col("away_score").alias("points_against"),
    )
    away = games_df.select(
        *base,
        pl.col("away_team").alias("team"),
        pl.col("home_team").alias("opponent"),
        pl.lit(False).alias("is_home"),
        "venue_id",
        "overtime",
        pl.col("away_score").alias("points_for"),
        pl.col("home_score").alias("points_against"),
    )
    return pl.concat([home, away], how="vertical")


def _with_canonical_game_id(df: pl.DataFrame, source_col: str = "game_id") -> pl.DataFrame:
    ids = df[source_col].unique().drop_nulls().to_list()
    mapping = {gid: canonical_game_id_from_nflverse(gid) for gid in ids}
    return df.with_columns(
        pl.col(source_col)
        .replace_strict(mapping, default=None, return_dtype=pl.Int64)
        .alias("_gid")
    ).filter(pl.col("_gid").is_not_null())


def _first_present(df: pl.DataFrame, *candidates: str) -> pl.Expr:
    for name in candidates:
        if name in df.columns:
            return pl.col(name)
    return pl.lit(None)
