"""MLB StatsAPI boxscore parser (`baseball/ingestion/mlb_boxscore.py`).

Turns `/api/v1/game/{gamePk}/boxscore` payloads into Silver team, pitcher, and batter logs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import polars as pl

from sports_ml.core.data.frames import cast_to_schema as _cast_to_schema
from sports_ml.sports.baseball.adapter import (
    outs_to_true_innings,
    parse_baseball_ip_to_outs,
)
from sports_ml.sports.baseball.constants import (
    MLB_SABERMETRIC_PRIORS,
    SILVER_BASEBALL_BATTER_LOGS_SCHEMA,
    SILVER_BASEBALL_PITCHER_LOGS_SCHEMA,
    SILVER_BASEBALL_TEAM_LOGS_SCHEMA,
)
from sports_ml.sports.baseball.ingestion.mlb_schedule import _extract_team_code


def _compute_woba_numerator(
    *,
    singles: int,
    doubles: int,
    triples: int,
    hr: int,
    bb: int,
    ibb: int,
    hbp: int,
) -> float:
    priors = MLB_SABERMETRIC_PRIORS
    ubb = max(0, bb - ibb)
    return float(
        priors.w_ubb * ubb
        + priors.w_hbp * hbp
        + priors.w_1b * singles
        + priors.w_2b * doubles
        + priors.w_3b * triples
        + priors.w_hr * hr
    )


def _map_position_group(pos_abbrev: str) -> str:
    p = pos_abbrev.strip().upper()
    if p == "C":
        return "C"
    if p in {"1B", "2B", "3B", "SS", "IF", "INF"}:
        return "INF"
    if p in {"LF", "CF", "RF", "OF"}:
        return "OF"
    return "DH"


def _parse_batting_order_slot(raw_order: Any) -> tuple[int, bool]:
    """Parse MLB `battingOrder` (`'100'`, `'400'`, `'401'`) into `(slot, is_starter)`."""
    if raw_order is None:
        return (0, False)
    s = str(raw_order).strip()
    if not s.isdigit():
        return (0, False)
    val = int(s)
    if 1 <= val <= 9:
        return (val, True)
    slot = val // 100
    sub_idx = val % 100
    if 1 <= slot <= 9 and sub_idx == 0:
        return (slot, True)
    return (0, False)


@dataclass(frozen=True)
class _BoxGame:
    game_id: int
    event_seq: int
    game_date: date
    start_time_utc: datetime
    season: int


@dataclass(frozen=True)
class _BoxSide:
    is_home: bool
    team_code: str
    opp_code: str


def _mlb_player_node(players_dict: Any, pid: int) -> Any:
    return (
        players_dict.get(f"ID{pid}") or players_dict.get(str(pid)) or {}
        if isinstance(players_dict, Mapping)
        else {}
    )


def _mlb_pitcher_row(
    game: _BoxGame, side: _BoxSide, pid: int, is_starter: bool, players_dict: Any
) -> dict[str, Any]:
    p_node = _mlb_player_node(players_dict, pid)
    person = p_node.get("person") or {}
    p_name = str(person.get("fullName") or p_node.get("fullName") or f"Player {pid}")
    hand_node = p_node.get("pitchHand") or person.get("pitchHand") or {}
    p_hand = (
        str(hand_node.get("code") or "R").upper()
        if isinstance(hand_node, Mapping)
        else str(hand_node or "R").upper()
    )
    stats_node = (p_node.get("stats") or {}).get("pitching") or {}
    ip_raw = stats_node.get("inningsPitched") or "0.0"
    outs = (
        int(stats_node["outs"])
        if stats_node.get("outs") is not None
        else parse_baseball_ip_to_outs(ip_raw)
    )
    true_ip = outs_to_true_innings(outs)
    bf = int(stats_node.get("battersFaced") or max(outs, 0))
    pitches = int(stats_node.get("numberOfPitches") or stats_node.get("pitchesThrown") or 0)
    strikes = int(stats_node.get("strikes") or 0)
    h_allowed = int(stats_node.get("hits") or 0)
    r_allowed = int(stats_node.get("runs") or 0)
    er_allowed = int(stats_node.get("earnedRuns") or 0)
    hr_allowed = int(stats_node.get("homeRuns") or 0)
    bb_allowed = int(stats_node.get("baseOnBalls") or 0)
    ibb_allowed = int(stats_node.get("intentionalWalks") or 0)
    hbp_allowed = int(stats_node.get("hitByPitch") or 0)
    k_rec = int(stats_node.get("strikeOuts") or 0)
    gb_cnt = int(stats_node.get("groundOuts") or 0)
    fb_cnt = int(stats_node.get("airOuts") or stats_node.get("flyOuts") or 0)
    ld_cnt = int(stats_node.get("lineOuts") or 0)

    qs = 1 if (is_starter and outs >= 18 and er_allowed <= 3) else 0

    return {
        "game_id": game.game_id,
        "event_seq": game.event_seq,
        "game_date": game.game_date,
        "start_time_utc": game.start_time_utc,
        "season": game.season,
        "league": "MLB",
        "player_id": pid,
        "player_name": p_name,
        "team": side.team_code,
        "opponent": side.opp_code,
        "is_home": side.is_home,
        "pitch_hand": p_hand if p_hand in {"L", "R"} else "R",
        "is_starter": is_starter,
        "outs_pitched": outs,
        "innings_pitched": true_ip,
        "batters_faced": bf,
        "pitches_thrown": pitches,
        "strikes_thrown": strikes,
        "hits_allowed": h_allowed,
        "runs_allowed": r_allowed,
        "er_allowed": er_allowed,
        "hr_allowed": hr_allowed,
        "bb_allowed": bb_allowed,
        "ibb_allowed": ibb_allowed,
        "hbp_allowed": hbp_allowed,
        "k_recorded": k_rec,
        "gb_count": gb_cnt,
        "fb_count": fb_cnt,
        "ld_count": ld_cnt,
        "quality_start": qs,
        "xwoba_against": None,
        "barrel_pct_against": None,
        "swstr_pct": None,
        "avg_fastball_velo": None,
    }


def _mlb_side_pitcher_rows(
    game: _BoxGame, side: _BoxSide, side_node: Any, players_dict: Any
) -> tuple[list[dict[str, Any]], int, int, int]:
    """Return `(pitcher_rows, bullpen_outs, bullpen_pitches, bullpen_er)` for one side."""
    rows: list[dict[str, Any]] = []
    bp_outs = 0
    bp_pitches = 0
    bp_er = 0
    pitcher_ids_ordered = [int(pid) for pid in (side_node.get("pitchers") or [])]
    for idx, pid in enumerate(pitcher_ids_ordered):
        row = _mlb_pitcher_row(game, side, pid, idx == 0, players_dict)
        if not row["is_starter"]:
            bp_outs += row["outs_pitched"]
            bp_pitches += row["pitches_thrown"]
            bp_er += row["er_allowed"]
        rows.append(row)
    return rows, bp_outs, bp_pitches, bp_er


def _mlb_batter_row(
    game: _BoxGame, side: _BoxSide, bid: int, players_dict: Any
) -> dict[str, Any] | None:
    b_node = _mlb_player_node(players_dict, bid)
    b_stats = (b_node.get("stats") or {}).get("batting") or {}
    if not b_stats and b_node.get("battingOrder") is None:
        return None

    person = b_node.get("person") or {}
    b_name = str(person.get("fullName") or b_node.get("fullName") or f"Player {bid}")
    bat_side_node = b_node.get("batSide") or person.get("batSide") or {}
    bat_side = (
        str(bat_side_node.get("code") or "R").upper()
        if isinstance(bat_side_node, Mapping)
        else str(bat_side_node or "R").upper()
    )
    pos_node = b_node.get("position") or {}
    pos_abbrev = (
        str(pos_node.get("abbreviation") or "DH") if isinstance(pos_node, Mapping) else "DH"
    )
    slot, is_starter = _parse_batting_order_slot(b_node.get("battingOrder"))

    ab = int(b_stats.get("atBats") or 0)
    hits = int(b_stats.get("hits") or 0)
    doubles = int(b_stats.get("doubles") or 0)
    triples = int(b_stats.get("triples") or 0)
    hr = int(b_stats.get("homeRuns") or 0)
    singles = max(0, hits - doubles - triples - hr)
    tb = int(b_stats.get("totalBases") or (singles + 2 * doubles + 3 * triples + 4 * hr))
    runs = int(b_stats.get("runs") or 0)
    rbi = int(b_stats.get("rbi") or 0)
    bb = int(b_stats.get("baseOnBalls") or 0)
    ibb = int(b_stats.get("intentionalWalks") or 0)
    hbp = int(b_stats.get("hitByPitch") or 0)
    k = int(b_stats.get("strikeOuts") or 0)
    sf = int(b_stats.get("sacFlies") or 0)
    sb = int(b_stats.get("stolenBases") or 0)
    cs = int(b_stats.get("caughtStealing") or 0)
    pa = int(b_stats.get("plateAppearances") or (ab + bb + hbp + sf))

    if pa == 0 and not is_starter:
        return None

    woba_num = _compute_woba_numerator(
        singles=singles,
        doubles=doubles,
        triples=triples,
        hr=hr,
        bb=bb,
        ibb=ibb,
        hbp=hbp,
    )

    return {
        "game_id": game.game_id,
        "event_seq": game.event_seq,
        "game_date": game.game_date,
        "start_time_utc": game.start_time_utc,
        "season": game.season,
        "league": "MLB",
        "player_id": bid,
        "player_name": b_name,
        "team": side.team_code,
        "opponent": side.opp_code,
        "is_home": side.is_home,
        "bat_side": bat_side if bat_side in {"L", "R", "S"} else "R",
        "batting_order_slot": slot,
        "position_group": _map_position_group(pos_abbrev),
        "is_starter": is_starter,
        "pa": pa,
        "ab": ab,
        "hits": hits,
        "singles": singles,
        "doubles": doubles,
        "triples": triples,
        "hr": hr,
        "total_bases": tb,
        "runs": runs,
        "rbi": rbi,
        "bb": bb,
        "ibb": ibb,
        "hbp": hbp,
        "k": k,
        "sf": sf,
        "sb": sb,
        "cs": cs,
        "woba_num": woba_num,
        "xwoba": None,
        "hard_hit_rate": None,
        "barrel_rate": None,
    }


def _mlb_side_batter_rows(
    game: _BoxGame, side: _BoxSide, side_node: Any, players_dict: Any
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for bid in [int(b) for b in (side_node.get("batters") or [])]:
        row = _mlb_batter_row(game, side, bid, players_dict)
        if row is not None:
            rows.append(row)
    return rows


def _mlb_woba(
    *,
    hits: int,
    doubles: int,
    triples: int,
    hr: int,
    bb: int,
    ibb: int,
    hbp: int,
    sf: int,
    ab: int,
) -> float:
    singles = max(0, hits - doubles - triples - hr)
    woba_num = _compute_woba_numerator(
        singles=singles,
        doubles=doubles,
        triples=triples,
        hr=hr,
        bb=bb,
        ibb=ibb,
        hbp=hbp,
    )
    woba_denom = max(1, ab + bb - ibb + sf + hbp)
    return woba_num / float(woba_denom)


def _mlb_team_row(
    game: _BoxGame,
    side: _BoxSide,
    side_node: Any,
    opp_node: Any,
    bullpen: tuple[int, int, int],
) -> dict[str, Any]:
    bp_outs, bp_pitches, bp_er = bullpen
    t_bat = (side_node.get("teamStats") or {}).get("batting") or {}
    t_pit = (side_node.get("teamStats") or {}).get("pitching") or {}
    t_fld = (side_node.get("teamStats") or {}).get("fielding") or {}
    opp_bat = (opp_node.get("teamStats") or {}).get("batting") or {}

    runs_for = int(t_bat.get("runs") or 0)
    runs_against = int(opp_bat.get("runs") or t_pit.get("runs") or 0)
    hits_for = int(t_bat.get("hits") or 0)
    hits_against = int(opp_bat.get("hits") or t_pit.get("hits") or 0)
    doubles_for = int(t_bat.get("doubles") or 0)
    triples_for = int(t_bat.get("triples") or 0)
    hr_for = int(t_bat.get("homeRuns") or 0)
    hr_against = int(opp_bat.get("homeRuns") or t_pit.get("homeRuns") or 0)
    bb_for = int(t_bat.get("baseOnBalls") or 0)
    bb_against = int(opp_bat.get("baseOnBalls") or t_pit.get("baseOnBalls") or 0)
    k_for = int(t_bat.get("strikeOuts") or 0)
    k_against = int(opp_bat.get("strikeOuts") or t_pit.get("strikeOuts") or 0)
    hbp_for = int(t_bat.get("hitByPitch") or 0)
    sf_for = int(t_bat.get("sacFlies") or 0)
    ab_for = int(t_bat.get("atBats") or 0)
    ibb_for = int(t_bat.get("intentionalWalks") or 0)
    pa_for = int(t_bat.get("plateAppearances") or (ab_for + bb_for + hbp_for + sf_for))
    outs_pitched_team = (
        int(t_pit["outs"])
        if t_pit.get("outs") is not None
        else parse_baseball_ip_to_outs(t_pit.get("inningsPitched") or "9.0")
    )
    lob_for = int(t_bat.get("leftOnBase") or 0)
    errors_comm = int(t_fld.get("errors") or 0)

    team_woba = _mlb_woba(
        hits=hits_for,
        doubles=doubles_for,
        triples=triples_for,
        hr=hr_for,
        bb=bb_for,
        ibb=ibb_for,
        hbp=hbp_for,
        sf=sf_for,
        ab=ab_for,
    )
    opp_woba = _mlb_woba(
        hits=hits_against,
        doubles=int(opp_bat.get("doubles") or 0),
        triples=int(opp_bat.get("triples") or 0),
        hr=hr_against,
        bb=bb_against,
        ibb=int(opp_bat.get("intentionalWalks") or 0),
        hbp=int(opp_bat.get("hitByPitch") or 0),
        sf=int(opp_bat.get("sacFlies") or 0),
        ab=int(opp_bat.get("atBats") or 0),
    )

    return {
        "game_id": game.game_id,
        "event_seq": game.event_seq,
        "game_date": game.game_date,
        "start_time_utc": game.start_time_utc,
        "season": game.season,
        "league": "MLB",
        "team": side.team_code,
        "opponent": side.opp_code,
        "is_home": side.is_home,
        "runs_for": runs_for,
        "runs_against": runs_against,
        "hits_for": hits_for,
        "hits_against": hits_against,
        "doubles_for": doubles_for,
        "triples_for": triples_for,
        "hr_for": hr_for,
        "hr_against": hr_against,
        "bb_for": bb_for,
        "bb_against": bb_against,
        "k_for": k_for,
        "k_against": k_against,
        "hbp_for": hbp_for,
        "sf_for": sf_for,
        "pa_for": pa_for,
        "outs_pitched": outs_pitched_team,
        "lob_for": lob_for,
        "errors_committed": errors_comm,
        "bullpen_outs_pitched": bp_outs,
        "bullpen_pitches": bp_pitches,
        "bullpen_er": bp_er,
        "team_woba": team_woba,
        "opp_woba": opp_woba,
        "team_xwoba": None,
        "opp_xwoba": None,
        "has_statcast_metrics": False,
    }


def parse_mlb_boxscore_payload(
    payload: Mapping[str, Any],
    *,
    game_id: int,
    event_seq: int = 1,
    game_date: date,
    start_time_utc: datetime,
    season: int,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Parse MLB StatsAPI `/api/v1/game/{gamePk}/boxscore` into team, pitcher, and batter logs."""
    game = _BoxGame(game_id, event_seq, game_date, start_time_utc, season)
    teams_node = payload.get("teams") or {}
    home_node = (teams_node.get("home") or {}) if isinstance(teams_node, Mapping) else {}
    away_node = (teams_node.get("away") or {}) if isinstance(teams_node, Mapping) else {}

    home_team = _extract_team_code(home_node.get("team") or home_node)
    away_team = _extract_team_code(away_node.get("team") or away_node)

    team_rows: list[dict[str, Any]] = []
    pitcher_rows: list[dict[str, Any]] = []
    batter_rows: list[dict[str, Any]] = []

    sides = [
        (_BoxSide(True, home_team, away_team), home_node, away_node),
        (_BoxSide(False, away_team, home_team), away_node, home_node),
    ]

    for side, side_node, opp_node in sides:
        players_dict = side_node.get("players") or {}
        side_pitchers, bp_outs, bp_pitches, bp_er = _mlb_side_pitcher_rows(
            game, side, side_node, players_dict
        )
        pitcher_rows.extend(side_pitchers)
        batter_rows.extend(_mlb_side_batter_rows(game, side, side_node, players_dict))
        team_rows.append(
            _mlb_team_row(game, side, side_node, opp_node, (bp_outs, bp_pitches, bp_er))
        )

    return (
        _cast_to_schema(
            pl.DataFrame(team_rows, schema=SILVER_BASEBALL_TEAM_LOGS_SCHEMA),
            SILVER_BASEBALL_TEAM_LOGS_SCHEMA,
        ),
        _cast_to_schema(
            pl.DataFrame(pitcher_rows, schema=SILVER_BASEBALL_PITCHER_LOGS_SCHEMA),
            SILVER_BASEBALL_PITCHER_LOGS_SCHEMA,
        ),
        _cast_to_schema(
            pl.DataFrame(batter_rows, schema=SILVER_BASEBALL_BATTER_LOGS_SCHEMA),
            SILVER_BASEBALL_BATTER_LOGS_SCHEMA,
        ),
    )
