"""NPB boxscore and roster parsers (`baseball/ingestion/npb_boxscore.py`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
    NPB_SABERMETRIC_PRIORS,
    SILVER_BASEBALL_BATTER_LOGS_SCHEMA,
    SILVER_BASEBALL_PITCHER_LOGS_SCHEMA,
    SILVER_BASEBALL_TEAM_LOGS_SCHEMA,
    normalize_baseball_team,
)
from sports_ml.sports.baseball.ingestion.npb_schedule import namespace_npb_game_id


def _compute_npb_woba_num(
    *,
    singles: int,
    doubles: int,
    triples: int,
    hr: int,
    bb: int,
    ibb: int,
    hbp: int,
) -> float:
    priors = NPB_SABERMETRIC_PRIORS
    ubb = max(0, bb - ibb)
    return float(
        priors.w_ubb * ubb
        + priors.w_hbp * hbp
        + priors.w_1b * singles
        + priors.w_2b * doubles
        + priors.w_3b * triples
        + priors.w_hr * hr
    )


@dataclass(frozen=True)
class _NpbBoxGame:
    game_id: int
    event_seq: int
    game_date: date
    start_time_utc: datetime
    season: int


@dataclass(frozen=True)
class _NpbBoxSide:
    is_home: bool
    team_code: str
    opp_code: str


def _npb_pitcher_row(
    game: _NpbBoxGame, side: _NpbBoxSide, idx: int, p: Mapping[str, Any]
) -> dict[str, Any]:
    pid = int(p["player_id"])
    pname = str(p.get("player_name") or f"NPB Pitcher {pid}")
    phand = str(p.get("pitch_hand") or "R").upper()
    is_starter = bool(p.get("is_starter", idx == 0))
    outs = (
        int(p["outs_pitched"])
        if p.get("outs_pitched") is not None
        else parse_baseball_ip_to_outs(p.get("ip") or p.get("innings_pitched") or "0.0")
    )
    true_ip = outs_to_true_innings(outs)
    bf = int(p.get("batters_faced") or max(outs, 0))
    pitches = int(p.get("pitches_thrown") or p.get("pitches") or 0)
    strikes = int(p.get("strikes_thrown") or int(round(pitches * 0.64)))
    h_all = int(p.get("hits_allowed") or p.get("h") or 0)
    r_all = int(p.get("runs_allowed") or p.get("r") or 0)
    er_all = int(p.get("er_allowed") or p.get("er") or 0)
    hr_all = int(p.get("hr_allowed") or p.get("hr") or 0)
    bb_all = int(p.get("bb_allowed") or p.get("bb") or 0)
    ibb_all = int(p.get("ibb_allowed") or p.get("ibb") or 0)
    hbp_all = int(p.get("hbp_allowed") or p.get("hbp") or 0)
    k_rec = int(p.get("k_recorded") or p.get("k") or p.get("so") or 0)
    gb_cnt = int(p.get("gb_count") or 0)
    fb_cnt = int(p.get("fb_count") or 0)
    ld_cnt = int(p.get("ld_count") or 0)

    qs = 1 if (is_starter and outs >= 18 and er_all <= 3) else 0
    return {
        "game_id": game.game_id,
        "event_seq": game.event_seq,
        "game_date": game.game_date,
        "start_time_utc": game.start_time_utc,
        "season": game.season,
        "league": "NPB",
        "player_id": pid,
        "player_name": pname,
        "team": side.team_code,
        "opponent": side.opp_code,
        "is_home": side.is_home,
        "pitch_hand": phand if phand in {"L", "R"} else "R",
        "is_starter": is_starter,
        "outs_pitched": outs,
        "innings_pitched": true_ip,
        "batters_faced": bf,
        "pitches_thrown": pitches,
        "strikes_thrown": strikes,
        "hits_allowed": h_all,
        "runs_allowed": r_all,
        "er_allowed": er_all,
        "hr_allowed": hr_all,
        "bb_allowed": bb_all,
        "ibb_allowed": ibb_all,
        "hbp_allowed": hbp_all,
        "k_recorded": k_rec,
        "gb_count": gb_cnt,
        "fb_count": fb_cnt,
        "ld_count": ld_cnt,
        "quality_start": qs,
        "xwoba_against": p.get("xwoba_against"),
        "barrel_pct_against": p.get("barrel_pct_against"),
        "swstr_pct": p.get("swstr_pct"),
        "avg_fastball_velo": p.get("avg_fastball_velo"),
    }


def _npb_batter_row(
    game: _NpbBoxGame, side: _NpbBoxSide, idx: int, b: Mapping[str, Any]
) -> dict[str, Any]:
    bid = int(b["player_id"])
    bname = str(b.get("player_name") or f"NPB Batter {bid}")
    bside = str(b.get("bat_side") or "R").upper()
    slot = int(b.get("batting_order_slot") or (idx + 1 if idx < 9 else 0))
    is_starter = bool(b.get("is_starter", 1 <= slot <= 9))
    pos_grp = str(b.get("position_group") or "INF").upper()

    ab = int(b.get("ab") or 0)
    hits = int(b.get("hits") or b.get("h") or 0)
    doubles = int(b.get("doubles") or b.get("2b") or 0)
    triples = int(b.get("triples") or b.get("3b") or 0)
    hr = int(b.get("hr") or 0)
    singles = max(0, hits - doubles - triples - hr)
    tb = int(b.get("total_bases") or (singles + 2 * doubles + 3 * triples + 4 * hr))
    runs = int(b.get("runs") or b.get("r") or 0)
    rbi = int(b.get("rbi") or 0)
    bb = int(b.get("bb") or 0)
    ibb = int(b.get("ibb") or 0)
    hbp = int(b.get("hbp") or 0)
    k = int(b.get("k") or b.get("so") or 0)
    sf = int(b.get("sf") or 0)
    sb = int(b.get("sb") or 0)
    cs = int(b.get("cs") or 0)
    pa = int(b.get("pa") or (ab + bb + hbp + sf))

    woba_num = _compute_npb_woba_num(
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
        "league": "NPB",
        "player_id": bid,
        "player_name": bname,
        "team": side.team_code,
        "opponent": side.opp_code,
        "is_home": side.is_home,
        "bat_side": bside if bside in {"L", "R", "S"} else "R",
        "batting_order_slot": slot,
        "position_group": pos_grp if pos_grp in {"C", "INF", "OF", "DH"} else "INF",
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
        "xwoba": b.get("xwoba"),
        "hard_hit_rate": b.get("hard_hit_rate"),
        "barrel_rate": b.get("barrel_rate"),
    }


def _npb_listed_rows(entries: Any) -> list[tuple[int, Mapping[str, Any]]]:
    """Return `(position_in_list, entry)` for mapping entries that carry a `player_id`."""
    return [
        (idx, e)
        for idx, e in enumerate(entries)
        if isinstance(e, Mapping) and e.get("player_id") is not None
    ]


def _npb_side_summary(
    side: _NpbBoxSide,
    side_node: Mapping[str, Any],
    pitcher_rows: list[dict[str, Any]],
    batter_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate one side's pitcher/batter rows into the team-level box totals."""
    bullpen = [r for r in pitcher_rows if not r["is_starter"]]
    total_outs_pitched = sum(r["outs_pitched"] for r in pitcher_rows)

    hits_for = sum(r["hits"] for r in batter_rows)
    doubles_for = sum(r["doubles"] for r in batter_rows)
    triples_for = sum(r["triples"] for r in batter_rows)
    hr_for = sum(r["hr"] for r in batter_rows)
    bb_for = sum(r["bb"] for r in batter_rows)
    ibb_for = sum(r["ibb"] for r in batter_rows)
    hbp_for = sum(r["hbp"] for r in batter_rows)
    sf_for = sum(r["sf"] for r in batter_rows)
    ab_for = sum(r["ab"] for r in batter_rows)

    singles_for = max(0, hits_for - doubles_for - triples_for - hr_for)
    woba_num_team = _compute_npb_woba_num(
        singles=singles_for,
        doubles=doubles_for,
        triples=triples_for,
        hr=hr_for,
        bb=bb_for,
        ibb=ibb_for,
        hbp=hbp_for,
    )
    woba_denom = max(1, ab_for + bb_for - ibb_for + sf_for + hbp_for)
    team_woba = woba_num_team / float(woba_denom)

    side_runs_raw = side_node.get("runs")
    return {
        "team_code": side.team_code,
        "opp_code": side.opp_code,
        "runs_for": (
            int(side_runs_raw) if side_runs_raw is not None else sum(r["runs"] for r in batter_rows)
        ),
        "hits_for": hits_for,
        "doubles_for": doubles_for,
        "triples_for": triples_for,
        "hr_for": hr_for,
        "bb_for": bb_for,
        "k_for": sum(r["k"] for r in batter_rows),
        "hbp_for": hbp_for,
        "sf_for": sf_for,
        "pa_for": sum(r["pa"] for r in batter_rows),
        "outs_pitched": total_outs_pitched if total_outs_pitched > 0 else 27,
        "lob_for": int(side_node.get("lob") or 0),
        "errors_committed": int(side_node.get("errors") or 0),
        "bullpen_outs_pitched": sum(r["outs_pitched"] for r in bullpen),
        "bullpen_pitches": sum(r["pitches_thrown"] for r in bullpen),
        "bullpen_er": sum(r["er_allowed"] for r in bullpen),
        "team_woba": team_woba,
        "hits_against": sum(r["hits_allowed"] for r in pitcher_rows),
        "runs_against": sum(r["runs_allowed"] for r in pitcher_rows),
        "hr_against": sum(r["hr_allowed"] for r in pitcher_rows),
        "bb_against": sum(r["bb_allowed"] for r in pitcher_rows),
        "k_against": sum(r["k_recorded"] for r in pitcher_rows),
    }


def _npb_team_row(
    game: _NpbBoxGame, is_home: bool, mine: Mapping[str, Any], theirs: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "game_id": game.game_id,
        "event_seq": game.event_seq,
        "game_date": game.game_date,
        "start_time_utc": game.start_time_utc,
        "season": game.season,
        "league": "NPB",
        "team": mine["team_code"],
        "opponent": mine["opp_code"],
        "is_home": is_home,
        "runs_for": mine["runs_for"],
        "runs_against": theirs["runs_for"],
        "hits_for": mine["hits_for"],
        "hits_against": theirs["hits_for"],
        "doubles_for": mine["doubles_for"],
        "triples_for": mine["triples_for"],
        "hr_for": mine["hr_for"],
        "hr_against": theirs["hr_for"],
        "bb_for": mine["bb_for"],
        "bb_against": theirs["bb_for"],
        "k_for": mine["k_for"],
        "k_against": theirs["k_for"],
        "hbp_for": mine["hbp_for"],
        "sf_for": mine["sf_for"],
        "pa_for": mine["pa_for"],
        "outs_pitched": mine["outs_pitched"],
        "lob_for": mine["lob_for"],
        "errors_committed": mine["errors_committed"],
        "bullpen_outs_pitched": mine["bullpen_outs_pitched"],
        "bullpen_pitches": mine["bullpen_pitches"],
        "bullpen_er": mine["bullpen_er"],
        "team_woba": mine["team_woba"],
        "opp_woba": theirs["team_woba"],
        "team_xwoba": None,
        "opp_xwoba": None,
        "has_statcast_metrics": False,
    }


def parse_npb_boxscore_payload(
    payload: Mapping[str, Any],
    *,
    game_id: int,
    event_seq: int = 1,
    game_date: date,
    start_time_utc: datetime,
    season: int,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Parse an NPB game boxscore payload into team, pitcher, and batter Silver DataFrames."""
    game = _NpbBoxGame(namespace_npb_game_id(game_id), event_seq, game_date, start_time_utc, season)
    home_team = normalize_baseball_team(str(payload.get("home_team") or "YOM"))
    away_team = normalize_baseball_team(str(payload.get("away_team") or "HAN"))

    pitcher_rows: list[dict[str, Any]] = []
    batter_rows: list[dict[str, Any]] = []

    sides = [
        (_NpbBoxSide(True, home_team, away_team), payload.get("home") or {}),
        (_NpbBoxSide(False, away_team, home_team), payload.get("away") or {}),
    ]

    parsed_side_summaries: dict[bool, dict[str, Any]] = {}

    for side, side_node in sides:
        if not isinstance(side_node, Mapping):
            side_node = {}
        side_pitchers = [
            _npb_pitcher_row(game, side, idx, p)
            for idx, p in _npb_listed_rows(side_node.get("pitchers") or [])
        ]
        side_batters = [
            _npb_batter_row(game, side, idx, b)
            for idx, b in _npb_listed_rows(side_node.get("batters") or [])
        ]
        pitcher_rows.extend(side_pitchers)
        batter_rows.extend(side_batters)
        parsed_side_summaries[side.is_home] = _npb_side_summary(
            side, side_node, side_pitchers, side_batters
        )

    team_rows = [
        _npb_team_row(
            game, is_home, parsed_side_summaries[is_home], parsed_side_summaries[not is_home]
        )
        for is_home in (True, False)
    ]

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


def parse_npb_roster_payload(
    payload: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    team: str | None = None,
) -> pl.DataFrame:
    """Parse NPB active first-team (`ichi-gun`) registrations into a roster DataFrame."""
    entries: Sequence[Mapping[str, Any]] = (
        payload.get("roster") or [] if isinstance(payload, Mapping) else payload
    )
    rows: list[dict[str, Any]] = []
    for item in entries:
        if not isinstance(item, Mapping) or item.get("player_id") is None:
            continue
        pid = int(item["player_id"])
        pname = str(item.get("player_name") or f"NPB Player {pid}")
        raw_team = str(item.get("team") or team or "YOM")
        norm_team = normalize_baseball_team(raw_team)
        pos_grp = str(item.get("position_group") or "INF").upper()
        is_pitcher = bool(item.get("is_pitcher", pos_grp == "P"))
        bat_side = str(item.get("bat_side") or "R").upper()
        pitch_hand = str(item.get("pitch_hand") or "R").upper()
        status_code = str(item.get("status_code") or "ICHI_GUN").upper()
        is_available = status_code in {"ICHI_GUN", "ACTIVE", "A", "1ST"}

        rows.append(
            {
                "player_id": pid,
                "player_name": pname,
                "team": norm_team,
                "league": "NPB",
                "position_group": "P" if is_pitcher else pos_grp,
                "is_pitcher": is_pitcher,
                "bat_side": bat_side if bat_side in {"L", "R", "S"} else "R",
                "pitch_hand": pitch_hand if pitch_hand in {"L", "R"} else "R",
                "status_code": status_code,
                "is_available": is_available,
            }
        )
    if not rows:
        return pl.DataFrame(
            schema={
                "player_id": pl.Int64,
                "player_name": pl.Utf8,
                "team": pl.Utf8,
                "league": pl.Utf8,
                "position_group": pl.Utf8,
                "is_pitcher": pl.Boolean,
                "bat_side": pl.Utf8,
                "pitch_hand": pl.Utf8,
                "status_code": pl.Utf8,
                "is_available": pl.Boolean,
            }
        )
    return pl.DataFrame(rows)
