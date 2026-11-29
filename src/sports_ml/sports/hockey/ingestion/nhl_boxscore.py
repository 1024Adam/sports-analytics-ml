"""NHL Web API boxscore parsing into Silver game logs (`ingestion/nhl_boxscore.py`)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import polars as pl

from sports_ml.sports.hockey.constants import (
    SILVER_GOALIE_GAME_LOGS_SCHEMA,
    SILVER_SKATER_GAME_LOGS_SCHEMA,
    SILVER_TEAM_GAME_LOGS_SCHEMA,
    normalize_tricode,
)


def parse_toi_minutes(toi_str: str | float | int | None) -> float:
    """Convert NHL API `'MM:SS'` string (or numeric minutes) to decimal minutes."""
    if toi_str is None:
        return 0.0
    if isinstance(toi_str, (int, float)):
        return float(toi_str)
    cleaned = str(toi_str).strip()
    if not cleaned:
        return 0.0
    if ":" not in cleaned:
        try:
            return float(cleaned)
        except ValueError:
            return 0.0
    parts = cleaned.split(":")
    try:
        minutes = int(parts[0])
        seconds = int(parts[1]) if len(parts) > 1 else 0
        return float(minutes) + float(seconds) / 60.0
    except ValueError:
        return 0.0


def compute_single_game_score(
    goals: int,
    assists: int,
    sog: int,
    blocked_shots: int = 0,
    pim: int = 0,
) -> float:
    """Compute baseline boxscore Game Score approximation when MoneyPuck inputs are absent."""
    return (
        0.75 * float(goals)
        + 0.63 * float(assists)
        + 0.075 * float(sog)
        + 0.05 * float(blocked_shots)
        - 0.075 * float(pim)
    )


@dataclass(frozen=True)
class _BoxscoreContext:
    game_id: int
    season: int
    game_date: date
    start_utc: datetime
    home_team: str
    away_team: str
    home_reg_goals: int
    away_reg_goals: int


def _parse_boxscore_context(boxscore: dict[str, Any]) -> _BoxscoreContext:
    game_id = int(boxscore["id"])
    season = int(boxscore.get("season") or f"{str(game_id)[:4]}{int(str(game_id)[:4]) + 1}")
    start_str = str(
        boxscore.get("startTimeUTC") or f"{boxscore.get('gameDate', '2024-10-10')}T23:00:00Z"
    )
    start_utc = datetime.fromisoformat(start_str.replace("Z", "+00:00")).astimezone(UTC)
    game_date_str = boxscore.get("gameDate")
    game_date_val = date.fromisoformat(str(game_date_str)) if game_date_str else start_utc.date()

    outcome = boxscore.get("gameOutcome") or {}
    period_desc = boxscore.get("periodDescriptor") or {}
    finish_type = str(
        outcome.get("lastPeriodType") or period_desc.get("periodType") or "REG"
    ).upper()

    home_meta = boxscore.get("homeTeam", {})
    away_meta = boxscore.get("awayTeam", {})
    home_team = normalize_tricode(str(home_meta.get("abbrev", "")))
    away_team = normalize_tricode(str(away_meta.get("abbrev", "")))

    home_score = int(home_meta.get("score", 0))
    away_score = int(away_meta.get("score", 0))
    if finish_type == "SO":
        if home_score > away_score:
            home_reg_goals = home_score - 1
            away_reg_goals = away_score
        else:
            home_reg_goals = home_score
            away_reg_goals = max(0, away_score - 1)
    else:
        home_reg_goals = home_score
        away_reg_goals = away_score

    return _BoxscoreContext(
        game_id=game_id,
        season=season,
        game_date=game_date_val,
        start_utc=start_utc,
        home_team=home_team,
        away_team=away_team,
        home_reg_goals=home_reg_goals,
        away_reg_goals=away_reg_goals,
    )


def _parse_skater_row(
    ctx: _BoxscoreContext,
    p: dict[str, Any],
    pos_group: str,
    team_code: str,
    opp_code: str,
    is_home: bool,
) -> dict[str, Any]:
    player_id = int(p["playerId"])
    name_obj = p.get("name", {})
    player_name = (
        str(name_obj.get("default"))
        if isinstance(name_obj, dict) and "default" in name_obj
        else str(p.get("name", f"Player {player_id}"))
    )
    toi_total = parse_toi_minutes(p.get("toi"))
    toi_pp = parse_toi_minutes(p.get("powerPlayToi"))
    toi_pk = parse_toi_minutes(p.get("shorthandedToi"))
    pp_g = int(p.get("powerPlayGoals", 0))
    if toi_pp == 0.0 and pp_g > 0 and toi_total > 0.0:
        toi_pp = min(toi_total * 0.20, 3.5)
    toi_ev = max(0.0, toi_total - toi_pp - toi_pk)

    goals = int(p.get("goals", 0))
    assists = int(p.get("assists", 0))
    points = int(p.get("points", goals + assists))
    sog = int(p.get("sog", 0))
    blocked = int(p.get("blockedShots", 0))
    pim = int(p.get("pim", 0))

    # Fallback individual xG approximation (~0.095 per SOG) until MoneyPuck joins
    approx_ixg_all = round(0.095 * float(sog), 4)
    ev_share = (toi_ev / toi_total) if toi_total > 0.0 else 0.85
    approx_ixg_5v5 = round(approx_ixg_all * ev_share, 4)
    gs_val = compute_single_game_score(goals, assists, sog, blocked, pim)

    return {
        "game_id": ctx.game_id,
        "game_date": ctx.game_date,
        "start_time_utc": ctx.start_utc,
        "season": ctx.season,
        "player_id": player_id,
        "player_name": player_name,
        "team": team_code,
        "opponent": opp_code,
        "is_home": is_home,
        "position_group": pos_group,
        "toi_total_min": toi_total,
        "toi_ev_min": toi_ev,
        "toi_pp_min": toi_pp,
        "toi_pk_min": toi_pk,
        "goals": goals,
        "assists": assists,
        "points": points,
        "sog": sog,
        "ixg_all": approx_ixg_all,
        "ixg_5v5": approx_ixg_5v5,
        "icf_all": float(sog + blocked),
        "on_ice_xgf_5v5": 0.0,
        "on_ice_xga_5v5": 0.0,
        "game_score": gs_val,
    }


def _parse_goalie_rows(
    ctx: _BoxscoreContext,
    goalies: list[dict[str, Any]],
    team_code: str,
    opp_code: str,
    is_home: bool,
) -> list[dict[str, Any]]:
    # Determine starter goalie (check explicit `starter` flag, fallback to max TOI)
    has_explicit_starter = any(bool(g.get("starter")) for g in goalies)
    max_toi_idx = -1
    max_toi_val = -1.0
    for g_idx, g in enumerate(goalies):
        g_toi = parse_toi_minutes(g.get("toi"))
        if g_toi > max_toi_val:
            max_toi_val = g_toi
            max_toi_idx = g_idx

    goalie_rows: list[dict[str, Any]] = []
    for g_idx, g in enumerate(goalies):
        g_id = int(g["playerId"])
        g_toi = parse_toi_minutes(g.get("toi"))
        if g_toi <= 0.0 and not bool(g.get("starter")):
            # Backup goalie who did not play
            continue

        is_starter = bool(g.get("starter")) if has_explicit_starter else (g_idx == max_toi_idx)
        sa = int(g.get("shotsAgainst", 0))
        ga = int(g.get("goalsAgainst", 0))
        saves = int(g.get("saves", max(0, sa - ga)))
        approx_xga = round(0.095 * float(sa), 4)
        approx_gsax = round(approx_xga - float(ga), 4)

        goalie_rows.append(
            {
                "game_id": ctx.game_id,
                "game_date": ctx.game_date,
                "start_time_utc": ctx.start_utc,
                "season": ctx.season,
                "player_id": g_id,
                "team": team_code,
                "opponent": opp_code,
                "is_home": is_home,
                "is_starter": is_starter,
                "toi_min": g_toi,
                "shots_against": sa,
                "saves": saves,
                "goals_against": ga,
                "xga_all": approx_xga,
                "gsax": approx_gsax,
            }
        )
    return goalie_rows


def _build_team_row(
    ctx: _BoxscoreContext,
    *,
    team: str,
    opponent: str,
    is_home: bool,
    goals_for: int,
    goals_against: int,
    sog_for: int,
    sog_against: int,
    pp_goals_for: float,
    pp_goals_against: float,
) -> dict[str, Any]:
    return {
        "game_id": ctx.game_id,
        "game_date": ctx.game_date,
        "start_time_utc": ctx.start_utc,
        "season": ctx.season,
        "team": team,
        "opponent": opponent,
        "is_home": is_home,
        "goals_for": goals_for,
        "goals_against": goals_against,
        "sog_for": sog_for,
        "sog_against": sog_against,
        "xgf_5v5": round(0.08 * float(sog_for), 4),
        "xga_5v5": round(0.08 * float(sog_against), 4),
        "cf_5v5": sog_for,
        "ca_5v5": sog_against,
        "ff_5v5": sog_for,
        "fa_5v5": sog_against,
        "hd_xgf_5v5": round(0.03 * float(sog_for), 4),
        "hd_xga_5v5": round(0.03 * float(sog_against), 4),
        "toi_5v5_minutes": 50.0,
        "pp_goals": pp_goals_for,
        "pp_opportunities": max(1.0, pp_goals_for),
        "pp_xgf": round(0.20 * max(1.0, pp_goals_for), 4),
        "pp_toi_min": 4.0,
        "pk_goals_against": pp_goals_against,
        "pk_times_shorthanded": max(1.0, pp_goals_against),
        "pk_xga": round(0.20 * max(1.0, pp_goals_against), 4),
        "pk_toi_min": 4.0,
        "has_moneypuck_xg": False,
    }


def parse_boxscore_payload(
    boxscore: dict[str, Any],
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Parse an NHL Web API `/v1/gamecenter/{GAME_ID}/boxscore` payload.

    Returns `(team_game_logs_df, skater_game_logs_df, goalie_game_logs_df)` adhering to
    Silver Parquet schemas (with MoneyPuck columns defaulted to fallback values).
    """
    ctx = _parse_boxscore_context(boxscore)
    home_team = ctx.home_team
    away_team = ctx.away_team
    home_meta = boxscore.get("homeTeam", {})
    away_meta = boxscore.get("awayTeam", {})
    player_by_game = boxscore.get("playerByGameStats") or {}

    skater_rows: list[dict[str, Any]] = []
    goalie_rows: list[dict[str, Any]] = []
    team_pp_goals: dict[str, float] = {home_team: 0.0, away_team: 0.0}
    team_sog: dict[str, int] = {
        home_team: int(home_meta.get("sog", 0)),
        away_team: int(away_meta.get("sog", 0)),
    }

    side_configs = [
        ("homeTeam", home_team, away_team, True),
        ("awayTeam", away_team, home_team, False),
    ]

    for side_key, team_code, opp_code, is_home in side_configs:
        side_stats = player_by_game.get(side_key) or {}
        forwards = side_stats.get("forwards", [])
        defense = side_stats.get("defense", [])
        goalies = side_stats.get("goalies", [])

        summed_sog = 0
        for pos_group, group_list in (("F", forwards), ("D", defense)):
            for p in group_list:
                row = _parse_skater_row(ctx, p, pos_group, team_code, opp_code, is_home)
                summed_sog += int(row["sog"])
                team_pp_goals[team_code] += float(int(p.get("powerPlayGoals", 0)))
                skater_rows.append(row)

        if team_sog[team_code] == 0 and summed_sog > 0:
            team_sog[team_code] = summed_sog

        goalie_rows.extend(_parse_goalie_rows(ctx, goalies, team_code, opp_code, is_home))

    home_sog = team_sog[home_team]
    away_sog = team_sog[away_team]

    team_rows: list[dict[str, Any]] = [
        _build_team_row(
            ctx,
            team=home_team,
            opponent=away_team,
            is_home=True,
            goals_for=ctx.home_reg_goals,
            goals_against=ctx.away_reg_goals,
            sog_for=home_sog,
            sog_against=away_sog,
            pp_goals_for=team_pp_goals[home_team],
            pp_goals_against=team_pp_goals[away_team],
        ),
        _build_team_row(
            ctx,
            team=away_team,
            opponent=home_team,
            is_home=False,
            goals_for=ctx.away_reg_goals,
            goals_against=ctx.home_reg_goals,
            sog_for=away_sog,
            sog_against=home_sog,
            pp_goals_for=team_pp_goals[away_team],
            pp_goals_against=team_pp_goals[home_team],
        ),
    ]

    team_df = pl.DataFrame(team_rows, schema=SILVER_TEAM_GAME_LOGS_SCHEMA)
    skater_df = (
        pl.DataFrame(skater_rows, schema=SILVER_SKATER_GAME_LOGS_SCHEMA)
        if skater_rows
        else pl.DataFrame(schema=SILVER_SKATER_GAME_LOGS_SCHEMA)
    )
    goalie_df = (
        pl.DataFrame(goalie_rows, schema=SILVER_GOALIE_GAME_LOGS_SCHEMA)
        if goalie_rows
        else pl.DataFrame(schema=SILVER_GOALIE_GAME_LOGS_SCHEMA)
    )
    return team_df, skater_df, goalie_df
