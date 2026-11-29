"""MLB StatsAPI schedule parsers (`baseball/ingestion/mlb_schedule.py`).

Turns `/api/v1/schedule` payloads into Silver games and linescore-derived team logs.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Final

import polars as pl

from sports_ml.core.data.frames import cast_to_schema as _cast_to_schema
from sports_ml.core.data.frames import parse_utc_timestamp
from sports_ml.sports.baseball.constants import (
    BASEBALL_BALLPARKS,
    MLB_SABERMETRIC_PRIORS,
    SILVER_BASEBALL_GAMES_SCHEMA,
    SILVER_BASEBALL_TEAM_LOGS_SCHEMA,
    get_ballpark_metadata,
    get_baseball_club_metadata,
    normalize_baseball_team,
)
from sports_ml.sports.baseball.ingestion.game_outcome import score_outcome

_REGULAR_GAME_TYPES: Final[frozenset[str]] = frozenset({"R", "F", "D", "L", "W"})
_FINAL_STATES: Final[frozenset[str]] = frozenset({"FINAL", "F", "O", "COMPLETED"})


def _resolve_mlb_venue(venue_name: str, home_team: str) -> tuple[str, str, str, bool, bool]:
    """Resolve `(venue_id, venue_name, timezone, is_dome, is_neutral)` for an MLB game."""
    v_upper = venue_name.strip().upper()
    if "TOKYO DOME" in v_upper:
        park = BASEBALL_BALLPARKS["MLB_TOKYO_DOME"]
    elif "LONDON STADIUM" in v_upper:
        park = BASEBALL_BALLPARKS["MLB_LONDON_STADIUM"]
    elif "GOCHEOK" in v_upper:
        park = BASEBALL_BALLPARKS["MLB_GOCHEOK_SKY_DOME"]
    else:
        park = get_ballpark_metadata(home_team) or BASEBALL_BALLPARKS["MLB_LAD"]

    resolved_name = venue_name.strip() if venue_name.strip() else park.venue_name
    return (
        park.venue_id,
        resolved_name,
        park.timezone,
        park.is_dome_or_retractable,
        park.is_neutral_or_regional,
    )


def _resolve_mlb_sub_league(home_team: str, away_team: str) -> str:
    h_meta = get_baseball_club_metadata(home_team)
    a_meta = get_baseball_club_metadata(away_team)
    if h_meta is not None and a_meta is not None:
        if h_meta.sub_league == a_meta.sub_league:
            return h_meta.sub_league
        return "INTERLEAGUE_MLB"
    return "AL"


def _extract_team_code(team_node: Mapping[str, Any]) -> str:
    for key in ("abbreviation", "triCode", "teamCode", "fileCode", "name"):
        val = team_node.get(key)
        if val:
            norm = normalize_baseball_team(str(val))
            if get_baseball_club_metadata(norm) is not None:
                return norm
    name_val = str(team_node.get("name") or "")
    return normalize_baseball_team(name_val)


def _iter_mlb_games(payload: Mapping[str, Any]) -> Iterator[tuple[str, Mapping[str, Any], Any]]:
    """Yield `(date_str, game, raw_game_pk)` for regular-season-style games with a game id."""
    for date_entry in payload.get("dates") or []:
        if not isinstance(date_entry, Mapping):
            continue
        date_str = str(date_entry.get("date") or "")
        for g in date_entry.get("games") or []:
            if not isinstance(g, Mapping):
                continue
            game_type = str(g.get("gameType") or "R").upper()
            if game_type not in _REGULAR_GAME_TYPES:
                continue
            raw_pk = g.get("gamePk") or g.get("game_id")
            if raw_pk is None:
                continue
            yield date_str, g, raw_pk


def _mlb_abstract_state(g: Mapping[str, Any]) -> str:
    status_node = g.get("status") or {}
    return (
        str(
            status_node.get("abstractGameState")
            or status_node.get("codedGameState")
            or g.get("game_state")
            or "Preview"
        )
        .strip()
        .upper()
    )


def _mlb_side_nodes(g: Mapping[str, Any]) -> tuple[Any, Any]:
    teams_node = g.get("teams") or {}
    home_node = (teams_node.get("home") or {}) if isinstance(teams_node, Mapping) else {}
    away_node = (teams_node.get("away") or {}) if isinstance(teams_node, Mapping) else {}
    return home_node, away_node


def _mlb_game_identity(
    g: Mapping[str, Any], date_str: str, season: int | None
) -> tuple[int, date, int, datetime]:
    """Return `(event_seq, game_date, season, start_time_utc)` for a schedule game."""
    raw_seq = int(g.get("gameNumber") or g.get("event_seq") or 1)
    event_seq = 2 if raw_seq >= 2 else 1
    g_date_str = str(g.get("officialDate") or date_str or "2025-04-01")
    game_date = date.fromisoformat(g_date_str[:10])
    season_val = int(season or g.get("season") or game_date.year)
    start_utc = parse_utc_timestamp(g.get("gameDate"), game_date, fallback_hour_utc=23)
    return event_seq, game_date, season_val, start_utc


def _mlb_probable_pitcher(side_node: Any) -> tuple[int | None, str | None]:
    """Return `(probable_pitcher_id, throwing_hand)` for one side of a schedule game."""
    sp_node = side_node.get("probablePitcher") or {}
    sp_id = (
        int(sp_node["id"])
        if isinstance(sp_node, Mapping) and sp_node.get("id") is not None
        else None
    )
    hand_node = sp_node.get("pitchHand") if isinstance(sp_node, Mapping) else None
    sp_hand = (
        str(hand_node.get("code") or "R").upper()
        if isinstance(hand_node, Mapping)
        else str(sp_node.get("pitchHand") or "R").upper()
        if sp_id is not None
        else None
    )
    return sp_id, sp_hand


def _mlb_schedule_row(
    g: Mapping[str, Any], date_str: str, raw_pk: Any, season: int | None
) -> dict[str, Any]:
    game_id = int(raw_pk)
    event_seq, game_date, season_val, start_utc = _mlb_game_identity(g, date_str, season)

    home_node, away_node = _mlb_side_nodes(g)
    home_team = _extract_team_code(home_node.get("team") or home_node)
    away_team = _extract_team_code(away_node.get("team") or away_node)

    venue_node = g.get("venue") or {}
    raw_venue_name = str(venue_node.get("name") or "") if isinstance(venue_node, Mapping) else ""
    venue_id, venue_name, venue_tz, is_dome, is_neutral = _resolve_mlb_venue(
        raw_venue_name, home_team
    )
    if bool(g.get("isNeutralSite", False)):
        is_neutral = True

    is_final = _mlb_abstract_state(g) in _FINAL_STATES
    game_state = "FINAL" if is_final else "FUT"

    home_sp_id, home_sp_hand = _mlb_probable_pitcher(home_node)
    away_sp_id, away_sp_hand = _mlb_probable_pitcher(away_node)

    sched_innings = int(g.get("scheduledInnings") or 9)
    linescore = g.get("linescore") or {}
    current_inning = (
        int(linescore.get("currentInning") or sched_innings)
        if isinstance(linescore, Mapping) and is_final
        else None
    )

    h_score_raw = home_node.get("score")
    a_score_raw = away_node.get("score")
    home_runs: int | None = None
    away_runs: int | None = None
    outcome_1x2: int | None = None
    home_win: int | None = None
    is_tie: int | None = None
    if is_final and h_score_raw is not None and a_score_raw is not None:
        home_runs = int(h_score_raw)
        away_runs = int(a_score_raw)
        outcome_1x2, home_win, is_tie = score_outcome(home_runs, away_runs)

    return {
        "sport": "baseball",
        "league": "MLB",
        "sub_league": _resolve_mlb_sub_league(home_team, away_team),
        "season": season_val,
        "game_id": game_id,
        "event_seq": event_seq,
        "game_date": game_date,
        "start_time_utc": start_utc,
        "home_team": home_team,
        "away_team": away_team,
        "venue_id": venue_id,
        "venue_name": venue_name,
        "venue_timezone": venue_tz,
        "is_dome_or_retractable": is_dome,
        "is_neutral_or_regional_venue": is_neutral,
        "uses_dh": True,
        "scheduled_innings": sched_innings,
        "innings_played": current_inning,
        "game_state": game_state,
        "home_sp_id": home_sp_id,
        "away_sp_id": away_sp_id,
        "home_sp_hand": home_sp_hand,
        "away_sp_hand": away_sp_hand,
        "home_runs": home_runs,
        "away_runs": away_runs,
        "outcome_1x2": outcome_1x2,
        "home_win": home_win,
        "is_tie": is_tie,
        "market_home_decimal_odds": None,
        "market_draw_decimal_odds": None,
        "market_away_decimal_odds": None,
        "market_prob_home": None,
        "market_prob_draw": None,
        "market_prob_away": None,
    }


def parse_mlb_schedule_payload(
    payload: Mapping[str, Any],
    *,
    season: int | None = None,
) -> pl.DataFrame:
    """Parse MLB StatsAPI `/api/v1/schedule` JSON into `SILVER_BASEBALL_GAMES_SCHEMA`."""
    rows = [
        _mlb_schedule_row(g, date_str, raw_pk, season)
        for date_str, g, raw_pk in _iter_mlb_games(payload)
    ]
    if not rows:
        return pl.DataFrame(schema=SILVER_BASEBALL_GAMES_SCHEMA)
    return _cast_to_schema(
        pl.DataFrame(rows, schema=SILVER_BASEBALL_GAMES_SCHEMA),
        SILVER_BASEBALL_GAMES_SCHEMA,
    )


@dataclass(frozen=True)
class _TeamLogGame:
    game_id: int
    event_seq: int
    game_date: date
    start_time_utc: datetime
    season: int
    outs_pitched: int


def _mlb_team_log_side_row(
    game: _TeamLogGame,
    *,
    is_home: bool,
    team_code: str,
    opp_code: str,
    rf: int,
    ra: int,
    hf: int,
    ha: int,
    lob: int,
    err: int,
) -> dict[str, Any]:
    priors = MLB_SABERMETRIC_PRIORS
    outs_pitched = game.outs_pitched
    hr_f = min(hf, max(0, rf // 3))
    hr_a = min(ha, max(0, ra // 3))
    doubles_f = min(max(0, hf - hr_f), max(0, hf // 4))
    bb_f = max(1, (rf + lob) // 3)
    bb_a = max(1, (ra + 6) // 3)
    pa_f = max(27, outs_pitched + hf + bb_f)
    woba_f = float(
        min(
            max(priors.lg_woba + 0.014 * (rf - priors.lg_runs_per_team_game), 0.180),
            0.520,
        )
    )
    woba_a = float(
        min(
            max(priors.lg_woba + 0.014 * (ra - priors.lg_runs_per_team_game), 0.180),
            0.520,
        )
    )
    return {
        "game_id": game.game_id,
        "event_seq": game.event_seq,
        "game_date": game.game_date,
        "start_time_utc": game.start_time_utc,
        "season": game.season,
        "league": "MLB",
        "team": team_code,
        "opponent": opp_code,
        "is_home": is_home,
        "runs_for": rf,
        "runs_against": ra,
        "hits_for": hf,
        "hits_against": ha,
        "doubles_for": doubles_f,
        "triples_for": 0,
        "hr_for": hr_f,
        "hr_against": hr_a,
        "bb_for": bb_f,
        "bb_against": bb_a,
        "k_for": 8,
        "k_against": 8,
        "hbp_for": 0,
        "sf_for": 0,
        "pa_for": pa_f,
        "outs_pitched": outs_pitched,
        "lob_for": lob,
        "errors_committed": err,
        "bullpen_outs_pitched": 9,
        "bullpen_pitches": 42,
        "bullpen_er": max(0, ra // 3),
        "team_woba": woba_f,
        "opp_woba": woba_a,
        "team_xwoba": None,
        "opp_xwoba": None,
        "has_statcast_metrics": False,
    }


def _mlb_team_log_rows(
    g: Mapping[str, Any], date_str: str, raw_pk: Any, season: int | None
) -> list[dict[str, Any]]:
    """Build the home/away team-log rows for one game (empty if not final or unscored)."""
    if _mlb_abstract_state(g) not in _FINAL_STATES:
        return []

    home_node, away_node = _mlb_side_nodes(g)
    h_score_raw = home_node.get("score")
    a_score_raw = away_node.get("score")
    if h_score_raw is None or a_score_raw is None:
        return []

    game_id = int(raw_pk)
    event_seq, game_date, season_val, start_utc = _mlb_game_identity(g, date_str, season)

    home_team = _extract_team_code(home_node.get("team") or home_node)
    away_team = _extract_team_code(away_node.get("team") or away_node)
    h_runs = int(h_score_raw)
    a_runs = int(a_score_raw)

    linescore = g.get("linescore") or {}
    ls_teams = (linescore.get("teams") or {}) if isinstance(linescore, Mapping) else {}
    ls_home = (ls_teams.get("home") or {}) if isinstance(ls_teams, Mapping) else {}
    ls_away = (ls_teams.get("away") or {}) if isinstance(ls_teams, Mapping) else {}
    innings = int((linescore.get("currentInning") if isinstance(linescore, Mapping) else None) or 9)
    outs_pitched = max(15, innings * 3)

    raw_h_hits = ls_home.get("hits")
    raw_a_hits = ls_away.get("hits")
    h_hits = int(raw_h_hits) if raw_h_hits is not None else max(h_runs, 5 + h_runs)
    a_hits = int(raw_a_hits) if raw_a_hits is not None else max(a_runs, 5 + a_runs)
    h_err = int(ls_home.get("errors") or 0)
    a_err = int(ls_away.get("errors") or 0)
    h_lob = int(ls_home.get("leftOnBase") or 6)
    a_lob = int(ls_away.get("leftOnBase") or 6)

    game = _TeamLogGame(game_id, event_seq, game_date, start_utc, season_val, outs_pitched)
    return [
        _mlb_team_log_side_row(
            game,
            is_home=is_home,
            team_code=team_code,
            opp_code=opp_code,
            rf=rf,
            ra=ra,
            hf=hf,
            ha=ha,
            lob=lob,
            err=err,
        )
        for is_home, team_code, opp_code, rf, ra, hf, ha, lob, err in (
            (True, home_team, away_team, h_runs, a_runs, h_hits, a_hits, h_lob, h_err),
            (False, away_team, home_team, a_runs, h_runs, a_hits, h_hits, a_lob, a_err),
        )
    ]


def parse_mlb_schedule_team_logs(
    payload: Mapping[str, Any],
    *,
    season: int | None = None,
) -> pl.DataFrame:
    """Extract `SILVER_BASEBALL_TEAM_LOGS_SCHEMA` rows from a linescore-hydrated MLB schedule."""
    rows: list[dict[str, Any]] = []
    for date_str, g, raw_pk in _iter_mlb_games(payload):
        rows.extend(_mlb_team_log_rows(g, date_str, raw_pk, season))

    if not rows:
        return pl.DataFrame(schema=SILVER_BASEBALL_TEAM_LOGS_SCHEMA)
    return _cast_to_schema(
        pl.DataFrame(rows, schema=SILVER_BASEBALL_TEAM_LOGS_SCHEMA),
        SILVER_BASEBALL_TEAM_LOGS_SCHEMA,
    )
