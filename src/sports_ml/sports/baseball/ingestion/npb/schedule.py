"""NPB schedule, calendar, and venue helpers (`baseball/ingestion/npb/schedule.py`).

Handles Central League (`CL`), Pacific League (`PL`), and Interleague (`KORYUSEN`) schedules,
12-inning Tie games (`is_tie = 1`, `outcome_1x2 = 1`), provincial/regional neutral stadiums
(Matsuyama, Miyazaki, Toyama, etc.), and August Koshien displacement.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any, Final, NamedTuple

import polars as pl

from sports_ml.core.data.frames import cast_to_schema as _cast_to_schema
from sports_ml.core.data.frames import parse_utc_timestamp
from sports_ml.sports.baseball.constants import (
    BASEBALL_BALLPARKS,
    NPB_SABERMETRIC_PRIORS,
    SILVER_BASEBALL_GAMES_SCHEMA,
    SILVER_BASEBALL_TEAM_LOGS_SCHEMA,
    get_ballpark_metadata,
    get_baseball_club_metadata,
    normalize_baseball_team,
)
from sports_ml.sports.baseball.ingestion.game_outcome import score_outcome

NPB_GAME_ID_OFFSET: Final[int] = 9_000_000_000

_NPB_VENUE_KEYWORDS: Final[list[tuple[tuple[str, ...], str]]] = [
    (("MATSUYAMA", "BOTCHAN", "松山", "坊っちゃん"), "NPB_MATSUYAMA_BOTCHAN"),
    (("MIYAZAKI", "SUN MARINE", "宮崎", "サンマリン"), "NPB_MIYAZAKI"),
    (("TOYAMA", "ALPEN", "富山", "アルペン"), "NPB_TOYAMA"),
    (("NAGANO", "OLYMPIC", "長野"), "NPB_NAGANO"),
    (("NIIGATA", "HARD OFF", "新潟", "ハードオフ"), "NPB_NIIGATA_ECO"),
    (("KITAKYUSHU", "北九州"), "NPB_KITAKYUSHU"),
    (("AKITA", "KOMACHI", "秋田", "こまち"), "NPB_AKITA"),
    (("KORIYAMA", "KAISEIYAMA", "郡山", "開成山"), "NPB_KORIYAMA"),
    (("HOTTO MOTTO", "KOBE", "ほっともっと", "神戸"), "NPB_HOTTO_MOTTO_KOBE"),
    (("TOKYO DOME", "東京ドーム"), "NPB_TOKYO_DOME"),
    (("KOSHIEN", "甲子園"), "NPB_KOSHIEN"),
    (("YOKOHAMA", "横浜"), "NPB_YOKOHAMA"),
    (("MAZDA", "HIROSHIMA", "マツダ", "広島"), "NPB_MAZDA"),
    (("JINGU", "明治神宮", "神宮"), "NPB_JINGU"),
    (("VANTELIN", "NAGOYA DOME", "バンテリン", "ナゴヤドーム"), "NPB_VANTELIN_DOME"),
    (("PAYPAY", "MIZUHO", "FUKUOKA DOME", "みずほ", "ペイペイドーム"), "NPB_PAYPAY_DOME"),
    (("KYOCERA", "OSAKA DOME", "京セラ", "大阪ドーム"), "NPB_KYOCERA_DOME"),
    (("ZOZO", "CHIBA MARINE", "マリン"), "NPB_ZOZO_MARINE"),
    (("RAKUTEN MOBILE", "MIYAGI", "楽天モバイル", "宮城"), "NPB_RAKUTEN_MOBILE"),
    (("BELLUNA", "METLIFE", "SEIBU DOME", "ベルーナ", "西武ドーム"), "NPB_BELLUNA_DOME"),
    (("ES CON", "HOKKAIDO", "エスコン"), "NPB_ES_CON_FIELD"),
]


def namespace_npb_game_id(raw_id: int | str) -> int:
    """Ensure NPB game IDs are namespaced in the `9_000_000_000+` range to avoid MLB collisions."""
    val = int(raw_id)
    if val < NPB_GAME_ID_OFFSET:
        return NPB_GAME_ID_OFFSET + val
    return val


def resolve_npb_venue(
    venue_id_or_name: str | None,
    home_team: str,
) -> tuple[str, str, str, bool, bool]:
    """Resolve `(venue_id, venue_name, timezone, is_dome, is_neutral_or_regional)` for an NPB game.

    Automatically detects provincial neutral stadiums (Matsuyama, Miyazaki, Toyama, etc.)
    as well as displaced home games (e.g., Hanshin Tigers playing home games at Kyocera Dome
    during the August Summer Koshien High School Baseball Tournament).
    """
    norm_home = normalize_baseball_team(home_team)
    club = get_baseball_club_metadata(norm_home)
    raw = (venue_id_or_name or "").strip()
    upper = raw.upper()

    resolved_park = None
    if upper in BASEBALL_BALLPARKS:
        resolved_park = BASEBALL_BALLPARKS[upper]
    else:
        for keywords, vid in _NPB_VENUE_KEYWORDS:
            if any(kw in upper or kw in raw for kw in keywords):
                resolved_park = BASEBALL_BALLPARKS[vid]
                break

    if resolved_park is None:
        resolved_park = get_ballpark_metadata(norm_home) or BASEBALL_BALLPARKS["NPB_TOKYO_DOME"]

    is_displaced_home = club is not None and resolved_park.venue_id != club.primary_venue_id
    is_neutral_or_regional = resolved_park.is_neutral_or_regional or is_displaced_home
    venue_name = raw if raw and upper not in BASEBALL_BALLPARKS else resolved_park.venue_name

    return (
        resolved_park.venue_id,
        venue_name,
        resolved_park.timezone,
        resolved_park.is_dome_or_retractable,
        is_neutral_or_regional,
    )


def resolve_npb_sub_league_and_dh(
    home_team: str,
    away_team: str,
    explicit_uses_dh: bool | None = None,
) -> tuple[str, bool]:
    """Resolve NPB `sub_league` (`CL`, `PL`, or `KORYUSEN`) and DH (`uses_dh`) rule."""
    h_club = get_baseball_club_metadata(home_team)
    a_club = get_baseball_club_metadata(away_team)
    h_sub = h_club.sub_league if h_club is not None else "CL"
    a_sub = a_club.sub_league if a_club is not None else "CL"

    sub_league = "KORYUSEN" if h_sub != a_sub else h_sub

    # In NPB, Pacific League home games always use DH; Central League home games do not
    # unless explicitly overridden (e.g., special interleague or future rule years).
    uses_dh = explicit_uses_dh if explicit_uses_dh is not None else (h_sub == "PL")
    return (sub_league, uses_dh)


class _NpbResult(NamedTuple):
    innings_played: int | None
    home_runs: int | None
    away_runs: int | None
    outcome_1x2: int | None
    home_win: int | None
    is_tie: int | None


def _npb_result(g: Mapping[str, Any], is_final: bool, innings_played: int | None) -> _NpbResult:
    h_runs_raw = g.get("home_runs") if g.get("home_runs") is not None else g.get("home_score")
    a_runs_raw = g.get("away_runs") if g.get("away_runs") is not None else g.get("away_score")
    if not (is_final and h_runs_raw is not None and a_runs_raw is not None):
        return _NpbResult(innings_played, None, None, None, None, None)

    h_val = int(h_runs_raw)
    a_val = int(a_runs_raw)
    outcome_1x2, home_win, is_tie = score_outcome(h_val, a_val)
    # NPB 12-inning tie rule
    if is_tie and (innings_played is None or innings_played < 12):
        innings_played = int(g.get("innings_played") or 12)
    return _NpbResult(innings_played, h_val, a_val, outcome_1x2, home_win, is_tie)


def _npb_schedule_row(g: Mapping[str, Any], season: int | None) -> dict[str, Any] | None:
    raw_id = g.get("game_id") or g.get("id")
    if raw_id is None:
        return None
    game_id = namespace_npb_game_id(raw_id)
    raw_seq = int(g.get("event_seq") or g.get("game_number") or 1)
    event_seq = 2 if raw_seq >= 2 else 1

    date_str = str(g.get("game_date") or g.get("date") or "2025-04-01")
    game_date = date.fromisoformat(date_str[:10])
    season_val = int(season or g.get("season") or game_date.year)
    # Typical NPB night game starts at 18:00 JST = 09:00 UTC
    start_utc = parse_utc_timestamp(
        g.get("start_time_utc") or g.get("start_time"), game_date, fallback_hour_utc=9
    )

    home_team = normalize_baseball_team(str(g.get("home_team") or g.get("home") or "YOM"))
    away_team = normalize_baseball_team(str(g.get("away_team") or g.get("away") or "HAN"))

    raw_venue = str(g.get("venue_id") or g.get("venue_name") or g.get("venue") or "")
    venue_id, venue_name, venue_tz, is_dome, is_neutral = resolve_npb_venue(raw_venue, home_team)
    if bool(g.get("is_neutral_or_regional_venue", False)):
        is_neutral = True

    explicit_dh = g.get("uses_dh") if isinstance(g.get("uses_dh"), bool) else None
    sub_league, uses_dh = resolve_npb_sub_league_and_dh(
        home_team, away_team, explicit_uses_dh=explicit_dh
    )

    state_str = str(g.get("game_state") or g.get("status") or "FUT").strip().upper()
    is_final = state_str in {"FINAL", "F", "COMPLETED", "FINISHED"}
    game_state = "FINAL" if is_final else "FUT"

    home_sp_id = int(g["home_sp_id"]) if g.get("home_sp_id") is not None else None
    away_sp_id = int(g["away_sp_id"]) if g.get("away_sp_id") is not None else None
    home_sp_hand = str(g.get("home_sp_hand") or "R").upper() if home_sp_id is not None else None
    away_sp_hand = str(g.get("away_sp_hand") or "R").upper() if away_sp_id is not None else None

    sched_innings = int(g.get("scheduled_innings") or 9)
    innings_played = int(g.get("innings_played") or sched_innings) if is_final else None
    result = _npb_result(g, is_final, innings_played)

    return {
        "sport": "baseball",
        "league": "NPB",
        "sub_league": sub_league,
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
        "uses_dh": uses_dh,
        "scheduled_innings": sched_innings,
        "innings_played": result.innings_played,
        "game_state": game_state,
        "home_sp_id": home_sp_id,
        "away_sp_id": away_sp_id,
        "home_sp_hand": home_sp_hand,
        "away_sp_hand": away_sp_hand,
        "home_runs": result.home_runs,
        "away_runs": result.away_runs,
        "outcome_1x2": result.outcome_1x2,
        "home_win": result.home_win,
        "is_tie": result.is_tie,
        "market_home_decimal_odds": g.get("market_home_decimal_odds"),
        "market_draw_decimal_odds": g.get("market_draw_decimal_odds"),
        "market_away_decimal_odds": g.get("market_away_decimal_odds"),
        "market_prob_home": g.get("market_prob_home"),
        "market_prob_draw": g.get("market_prob_draw"),
        "market_prob_away": g.get("market_prob_away"),
    }


def parse_npb_schedule_payload(
    payload: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    season: int | None = None,
) -> pl.DataFrame:
    """Parse NPB schedule JSON/records into `SILVER_BASEBALL_GAMES_SCHEMA` (12-inning ties)."""
    if isinstance(payload, Mapping):
        games_iter: Sequence[Mapping[str, Any]] = payload.get("games") or []
    else:
        games_iter = payload

    rows: list[dict[str, Any]] = []
    for g in games_iter:
        if not isinstance(g, Mapping):
            continue
        row = _npb_schedule_row(g, season)
        if row is not None:
            rows.append(row)

    if not rows:
        return pl.DataFrame(schema=SILVER_BASEBALL_GAMES_SCHEMA)
    return _cast_to_schema(
        pl.DataFrame(rows, schema=SILVER_BASEBALL_GAMES_SCHEMA),
        SILVER_BASEBALL_GAMES_SCHEMA,
    )


_NPB_CALENDAR_GAME_RE: Final[re.Pattern[str]] = re.compile(
    r'href=["\']/bis/(?:eng/)?(?P<yr>\d{4})/games/s(?P<ymd>\d{8})(?P<seq>\d+)\.html["\']>\s*'
    r"(?P<home>[A-Za-z\u3040-\u9fff]+)\s*(?:(?P<h_runs>\d+)\s*-\s*(?P<a_runs>\d+)|-)\s*"
    r"(?P<away>[A-Za-z\u3040-\u9fff]+)\s*</a>"
)


def parse_npb_calendar_html(html_text: str, *, season: int) -> list[dict[str, Any]]:
    """Parse game links from an `npb.jp/bis/.../calendar/index_MM.html` page."""
    records: list[dict[str, Any]] = []
    seen_pairs: dict[tuple[str, str, str], int] = {}

    for m in _NPB_CALENDAR_GAME_RE.finditer(html_text):
        ymd = m.group("ymd")
        raw_seq = m.group("seq")
        home_raw = m.group("home")
        away_raw = m.group("away")
        h_runs_str = m.group("h_runs")
        a_runs_str = m.group("a_runs")

        home_code = normalize_baseball_team(home_raw)
        away_code = normalize_baseball_team(away_raw)
        if (
            get_baseball_club_metadata(home_code) is None
            or get_baseball_club_metadata(away_code) is None
        ):
            continue

        date_iso = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}"
        pair_key = (date_iso, home_code, away_code)
        seen_pairs[pair_key] = seen_pairs.get(pair_key, 0) + 1
        ev_seq = 2 if seen_pairs[pair_key] >= 2 else 1

        is_final = h_runs_str is not None and a_runs_str is not None
        h_runs = int(h_runs_str) if h_runs_str is not None else None
        a_runs = int(a_runs_str) if a_runs_str is not None else None

        records.append(
            {
                "game_id": int(f"{ymd}{raw_seq[-2:]}"),
                "event_seq": ev_seq,
                "season": int(season),
                "game_date": date_iso,
                "start_time_utc": f"{date_iso}T09:00:00Z",
                "home_team": home_code,
                "away_team": away_code,
                "game_state": "FINAL" if is_final else "FUT",
                "innings_played": 12
                if (is_final and h_runs == a_runs)
                else (9 if is_final else None),
                "home_runs": h_runs,
                "away_runs": a_runs,
            }
        )
    return records


def _npb_synthetic_team_row(
    g: Mapping[str, Any],
    *,
    is_home: bool,
    team_code: str,
    opp_code: str,
    rf: int,
    ra: int,
    outs_p: int,
) -> dict[str, Any]:
    priors = NPB_SABERMETRIC_PRIORS
    hf = max(rf, 5 + rf)
    ha = max(ra, 5 + ra)
    hr_f = min(hf, max(0, rf // 3))
    hr_a = min(ha, max(0, ra // 3))
    bb_f = max(1, (rf + 5) // 3)
    bb_a = max(1, (ra + 5) // 3)
    woba_f = float(
        min(
            max(priors.lg_woba + 0.015 * (rf - priors.lg_runs_per_team_game), 0.180),
            0.500,
        )
    )
    woba_a = float(
        min(
            max(priors.lg_woba + 0.015 * (ra - priors.lg_runs_per_team_game), 0.180),
            0.500,
        )
    )
    return {
        "game_id": int(g["game_id"]),
        "event_seq": int(g.get("event_seq") or 1),
        "game_date": g["game_date"],
        "start_time_utc": g["start_time_utc"],
        "season": int(g["season"]),
        "league": "NPB",
        "team": team_code,
        "opponent": opp_code,
        "is_home": is_home,
        "runs_for": rf,
        "runs_against": ra,
        "hits_for": hf,
        "hits_against": ha,
        "doubles_for": max(0, hf // 5),
        "triples_for": 0,
        "hr_for": hr_f,
        "hr_against": hr_a,
        "bb_for": bb_f,
        "bb_against": bb_a,
        "k_for": 7,
        "k_against": 7,
        "hbp_for": 0,
        "sf_for": 0,
        "pa_for": outs_p + hf + bb_f,
        "outs_pitched": outs_p,
        "lob_for": 6,
        "errors_committed": 0,
        "bullpen_outs_pitched": max(6, outs_p - 18),
        "bullpen_pitches": 38,
        "bullpen_er": max(0, ra // 3),
        "team_woba": woba_f,
        "opp_woba": woba_a,
        "team_xwoba": None,
        "opp_xwoba": None,
        "has_statcast_metrics": False,
    }


def build_npb_team_logs_from_games(games_df: pl.DataFrame) -> pl.DataFrame:
    """Synthesize `SILVER_BASEBALL_TEAM_LOGS_SCHEMA` rows for completed NPB games."""
    if games_df.is_empty():
        return pl.DataFrame(schema=SILVER_BASEBALL_TEAM_LOGS_SCHEMA)

    completed = games_df.filter(
        (pl.col("league") == "NPB")
        & (pl.col("game_state") == "FINAL")
        & pl.col("home_runs").is_not_null()
        & pl.col("away_runs").is_not_null()
    )
    if completed.is_empty():
        return pl.DataFrame(schema=SILVER_BASEBALL_TEAM_LOGS_SCHEMA)

    rows: list[dict[str, Any]] = []
    for g in completed.iter_rows(named=True):
        home_team = str(g["home_team"])
        away_team = str(g["away_team"])
        hr_val = int(g["home_runs"])
        ar_val = int(g["away_runs"])
        inn = int(g.get("innings_played") or 9)
        outs_p = max(15, inn * 3)

        for is_home, t_code, o_code, rf, ra in (
            (True, home_team, away_team, hr_val, ar_val),
            (False, away_team, home_team, ar_val, hr_val),
        ):
            rows.append(
                _npb_synthetic_team_row(
                    g,
                    is_home=is_home,
                    team_code=t_code,
                    opp_code=o_code,
                    rf=rf,
                    ra=ra,
                    outs_p=outs_p,
                )
            )
    return _cast_to_schema(
        pl.DataFrame(rows, schema=SILVER_BASEBALL_TEAM_LOGS_SCHEMA),
        SILVER_BASEBALL_TEAM_LOGS_SCHEMA,
    )
