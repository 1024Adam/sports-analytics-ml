"""Active-roster skater/goalie selection and goalie-name enrichment for hockey predictions."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

from sports_ml.config import Settings
from sports_ml.core.data.cache import list_cached_files, read_cached_json
from sports_ml.sports.hockey.ingestion.lineups import (
    fetch_dailyfaceoff_starting_goalies,
    normalize_player_name,
)
from sports_ml.sports.hockey.ingestion.nhl_api import (
    NHLWebAPIClient,
    derive_active_nhl_season,
    parse_roster_payload,
)


def select_active_team_skaters(
    settings: Settings,
    stage2_df: pl.DataFrame,
    team_code: str,
    opp_code: str,
    is_home: bool,
    game_id_val: int | None,
    game_date: date,
    *,
    offline: bool = False,
) -> pl.DataFrame:
    """Select active roster skaters for `team_code` on `game_date` without historical ghosts."""
    target_season = derive_active_nhl_season(game_date)
    team_hist = stage2_df.filter(pl.col("team") == team_code)

    # Restrict to the target season (or latest available season for this team)
    season_hist = team_hist.filter(pl.col("season") == target_season)
    if season_hist.is_empty() and not team_hist.is_empty():
        max_season_val = team_hist["season"].cast(pl.Int32).to_list()
        max_season = max(max_season_val) if max_season_val else target_season
        season_hist = team_hist.filter(pl.col("season") == max_season)

    # Filter to Official NHL active roster if available (online or cached)
    roster_ids: set[int] = set()
    raw_nhl_dir = settings.paths.raw_dir / "nhl_api"
    cached_roster_path = raw_nhl_dir / "rosters" / f"{team_code}_current.json.gz"
    try:
        roster_payload = None
        if not offline and target_season == derive_active_nhl_season():
            nhl_client = NHLWebAPIClient(cache_dir=raw_nhl_dir)
            roster_payload = nhl_client.fetch_team_roster(team_code)
        else:
            roster_payload = read_cached_json(cached_roster_path)
        if isinstance(roster_payload, dict):
            roster_df = parse_roster_payload(team_code, roster_payload)
            roster_ids = set(
                roster_df.filter(pl.col("position_group") != "G")["player_id"].to_list()
            )
    except Exception:
        roster_ids = set()

    if roster_ids:
        filtered_by_roster = season_hist.filter(pl.col("player_id").is_in(roster_ids))
        if not filtered_by_roster.is_empty():
            season_hist = filtered_by_roster

    unique_skaters = season_hist.sort(["start_time_utc", "game_id"]).unique(
        subset=["player_id"], keep="last", maintain_order=True
    )
    forwards = unique_skaters.filter(pl.col("position_group") == "F").tail(12)
    defencemen = unique_skaters.filter(pl.col("position_group") == "D").tail(6)
    latest_skaters = pl.concat([forwards, defencemen], how="vertical")
    if latest_skaters.is_empty():
        latest_skaters = unique_skaters.tail(18)

    return latest_skaters.with_columns(
        pl.lit(game_id_val or -1, dtype=pl.Int64).alias("game_id"),
        pl.lit(is_home).alias("is_home"),
        pl.lit(opp_code).alias("opponent"),
    )


def select_active_team_starting_goalie(
    settings: Settings,
    starters_df: pl.DataFrame,
    team_code: str,
    opp_code: str,
    is_home: bool,
    game_id_val: int | None,
    game_date: date,
    *,
    offline: bool = False,
) -> pl.DataFrame:
    """Select active starting goalie for `team_code` on `game_date`."""
    team_hist = starters_df.filter(pl.col("team") == team_code)
    if team_hist.is_empty():
        return team_hist

    target_season = derive_active_nhl_season(game_date)
    season_hist = (
        team_hist.filter(pl.col("season") == target_season)
        if "season" in team_hist.columns
        else team_hist
    )
    if season_hist.is_empty():
        if "season" in team_hist.columns:
            max_season_val = team_hist["season"].cast(pl.Int32).to_list()
            max_season = max(max_season_val) if max_season_val else target_season
            season_hist = team_hist.filter(pl.col("season") == max_season)
        else:
            season_hist = team_hist

    roster_goalie_ids: set[int] = set()
    name_to_id: dict[str, int] = {}
    raw_nhl_dir = settings.paths.raw_dir / "nhl_api"
    cached_roster_path = raw_nhl_dir / "rosters" / f"{team_code}_current.json.gz"
    try:
        roster_payload = None
        if not offline and target_season == derive_active_nhl_season():
            nhl_client = NHLWebAPIClient(cache_dir=raw_nhl_dir)
            roster_payload = nhl_client.fetch_team_roster(team_code)
        else:
            roster_payload = read_cached_json(cached_roster_path)
        if isinstance(roster_payload, dict):
            roster_df = parse_roster_payload(team_code, roster_payload)
            g_roster = roster_df.filter(pl.col("position_group") == "G")
            roster_goalie_ids = {int(pid) for pid in g_roster["player_id"].to_list()}
            for r_row in g_roster.iter_rows(named=True):
                name_to_id[normalize_player_name(str(r_row["player_name"]))] = int(
                    r_row["player_id"]
                )
    except Exception:
        roster_goalie_ids = set()

    # Check if DailyFaceoff morning skate specifies a specific starter for game_date
    preferred_goalie_id: int | None = None
    if not offline and name_to_id:
        df_starters = fetch_dailyfaceoff_starting_goalies(game_date)
        entry = df_starters.get(team_code)
        if entry is not None:
            df_name = normalize_player_name(str(entry.get("starting_goalie_name", "")))
            preferred_goalie_id = name_to_id.get(df_name)

    if preferred_goalie_id is not None:
        pref_rows = season_hist.filter(pl.col("player_id") == preferred_goalie_id)
        if not pref_rows.is_empty():
            season_hist = pref_rows
    elif roster_goalie_ids:
        filtered_by_roster = season_hist.filter(pl.col("player_id").is_in(roster_goalie_ids))
        if not filtered_by_roster.is_empty():
            season_hist = filtered_by_roster

    sort_cols = (
        ["start_time_utc", "game_id"]
        if {"start_time_utc", "game_id"}.issubset(season_hist.columns)
        else [c for c in ("game_date", "game_id", "event_id") if c in season_hist.columns]
    )
    latest_goalie = season_hist.sort(sort_cols).tail(1) if sort_cols else season_hist.tail(1)
    return latest_goalie.with_columns(
        pl.lit(game_id_val or -1, dtype=pl.Int64).alias("game_id"),
        pl.lit(is_home).alias("is_home"),
        pl.lit(opp_code).alias("opponent"),
    )


def _names_from_rosters(
    raw_nhl_dir: Path, team_codes: list[str], *, offline: bool, name_map: dict[int, str]
) -> None:
    for t_code in team_codes:
        cached_roster = raw_nhl_dir / "rosters" / f"{t_code}_current.json.gz"
        try:
            r_payload = read_cached_json(cached_roster)
            if r_payload is None and not offline:
                nhl_client = NHLWebAPIClient(cache_dir=raw_nhl_dir)
                r_payload = nhl_client.fetch_team_roster(t_code)
            if isinstance(r_payload, dict):
                r_df = parse_roster_payload(t_code, r_payload)
                for r_row in r_df.filter(pl.col("position_group") == "G").iter_rows(named=True):
                    name_map[int(r_row["player_id"])] = str(r_row["player_name"])
        except Exception:
            continue


def _names_from_moneypuck(
    raw_mp_dir: Path, target_pids: set[int], name_map: dict[int, str]
) -> None:
    missing_pids = target_pids - name_map.keys()
    if missing_pids and raw_mp_dir.exists():
        for g_csv in reversed(list_cached_files(raw_mp_dir, "goalies_*.csv")):
            try:
                mp_g = pl.read_csv(g_csv, columns=["playerId", "name"]).unique(
                    subset=["playerId"], keep="last"
                )
                for row in mp_g.filter(pl.col("playerId").is_in(missing_pids)).iter_rows(
                    named=True
                ):
                    if row.get("name"):
                        name_map[int(row["playerId"])] = str(row["name"])
                missing_pids = target_pids - name_map.keys()
                if not missing_pids:
                    break
            except Exception:
                continue


def _names_from_boxscores(box_dir: Path, target_pids: set[int], name_map: dict[int, str]) -> None:
    missing_pids = target_pids - name_map.keys()
    if missing_pids and box_dir.exists():
        for box_file in reversed(list_cached_files(box_dir, "*.json")):
            try:
                payload = read_cached_json(box_file)
                if not isinstance(payload, dict):
                    continue
                pbg = payload.get("playerByGameStats") or {}
                for side in ("homeTeam", "awayTeam"):
                    for g in (pbg.get(side) or {}).get("goalies", []):
                        pid = int(g.get("playerId", -1))
                        if pid in missing_pids:
                            n_obj = g.get("name", {})
                            g_name = (
                                str(n_obj.get("default"))
                                if isinstance(n_obj, dict) and "default" in n_obj
                                else str(n_obj or f"Goalie {pid}")
                            )
                            name_map[pid] = g_name
                missing_pids = target_pids - name_map.keys()
                if not missing_pids:
                    break
            except Exception:
                continue


def enrich_goalie_names(
    settings: Settings,
    goalies_df: pl.DataFrame,
    team_codes: list[str],
    *,
    offline: bool = False,
) -> pl.DataFrame:
    """Ensure `player_name` is present and populated on `goalies_df`."""
    if goalies_df.is_empty():
        return goalies_df.with_columns(pl.lit("", dtype=pl.Utf8).alias("player_name"))

    if "player_name" in goalies_df.columns and not goalies_df["player_name"].is_null().any():
        return goalies_df

    target_pids = {int(pid) for pid in goalies_df["player_id"].to_list()}
    name_map: dict[int, str] = {}
    raw_nhl_dir = settings.paths.raw_dir / "nhl_api"
    raw_mp_dir = settings.paths.raw_dir / "moneypuck"

    # 1. Check cached or live team rosters
    _names_from_rosters(raw_nhl_dir, team_codes, offline=offline, name_map=name_map)
    # 2. Check MoneyPuck goalie CSVs for full names if any target goalie is still unresolved
    _names_from_moneypuck(raw_mp_dir, target_pids, name_map)
    # 3. Check cached NHL boxscore JSONs for remaining goalie IDs
    _names_from_boxscores(raw_nhl_dir / "boxscores", target_pids, name_map)

    names = [
        name_map.get(int(pid), f"Goalie {int(pid)}") for pid in goalies_df["player_id"].to_list()
    ]
    return goalies_df.with_columns(
        pl.Series("player_name", names, dtype=pl.Utf8),
        pl.lit("G", dtype=pl.Utf8).alias("position_group"),
    )
