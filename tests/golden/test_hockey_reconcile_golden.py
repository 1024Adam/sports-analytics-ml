"""Golden digests for hockey Silver reconciler and shift QoC/QoT (Phase 5 regression guard)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from sports_ml.sports.hockey.ingestion.moneypuck import MoneyPuckClient
from sports_ml.sports.hockey.ingestion.nhl_api import parse_boxscore_payload, parse_schedule_payload
from sports_ml.sports.hockey.ingestion.reconciler import HockeySilverReconciler
from sports_ml.sports.hockey.ingestion.shifts import (
    compute_shift_overlap_qoc_qot,
    enrich_skater_micro_logs_with_shifts,
)
from tests.golden.digest import digest
from tests.sports.hockey.test_ingestion import (
    _sample_boxscore_payload,
    _sample_schedule_payload,
)

_MP_TEAMS_CSV = (
    b"gameId,team,situation,xGoalsFor,xGoalsAgainst,shotAttemptsFor,shotAttemptsAgainst,"
    b"unblockedShotAttemptsFor,unblockedShotAttemptsAgainst,highDangerxGoalsFor,"
    b"highDangerxGoalsAgainst,iceTime,goalsFor,goalsAgainst\n"
    b"2024020001,BOS,5on5,2.75,1.85,55,44,41,32,1.20,0.75,2940,3,1\n"
    b"2024020001,BOS,5on4,0.85,0.05,12,1,9,1,0.45,0.0,360,1,0\n"
    b"2024020001,BOS,4on5,0.05,0.60,2,10,1,8,0.0,0.30,240,0,1\n"
    b"2024020001,TOR,5on5,1.85,2.75,44,55,32,41,0.75,1.20,2940,1,3\n"
    b"2024020001,TOR,5on4,0.60,0.05,10,2,8,1,0.30,0.0,240,1,0\n"
    b"2024020001,TOR,4on5,0.05,0.85,1,12,1,9,0.0,0.45,360,0,1\n"
)


def _odds_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "game_id": [2024020001, None, None],
            "game_date": [date(2024, 10, 10), date(2024, 10, 13), date(2024, 10, 10)],
            "home_team": ["BOS", "S.J", "BOS"],
            "away_team": ["TOR", "ARI", "TOR"],
            "market_home_decimal_odds": [1.8, 2.1, 1.7],
            "market_away_decimal_odds": [2.1, 1.8, 2.2],
            "market_prob_home": [0.54, 0.46, 0.56],
            "market_prob_away": [0.46, 0.54, 0.44],
            "market_overround": [0.03, 0.04, 0.05],
        }
    )


def _games_results(tmp_path: Path) -> dict[str, str]:
    reconciler = HockeySilverReconciler(silver_dir=tmp_path / "games")
    fut = parse_schedule_payload(_sample_schedule_payload(game2_state="FUT"))
    final = parse_schedule_payload(_sample_schedule_payload(game2_state="FINAL"))
    out: dict[str, str] = {}
    out["empty_nopersist"] = digest(reconciler.reconcile_games(pl.DataFrame(), persist=False))
    out["v1_fut"] = digest(reconciler.reconcile_games(fut))
    out["v2_final_with_odds"] = digest(reconciler.reconcile_games(final, odds_df=_odds_df()))
    out["v3_preserve_odds"] = digest(reconciler.reconcile_games(final))
    out["v4_empty_odds"] = digest(reconciler.reconcile_games(final, odds_df=pl.DataFrame()))
    return out


def _team_log_results(tmp_path: Path) -> dict[str, str]:
    mp_df = MoneyPuckClient(cache_dir=tmp_path / "mp").load_team_game_stats(
        2024, csv_bytes=_MP_TEAMS_CSV
    )
    t1, _, _ = parse_boxscore_payload(_sample_boxscore_payload(2024020001))
    t2, _, _ = parse_boxscore_payload(_sample_boxscore_payload(2024020002))
    t3, _, _ = parse_boxscore_payload(_sample_boxscore_payload(2024020003))
    games = parse_schedule_payload(_sample_schedule_payload(game2_state="FINAL"))
    out: dict[str, str] = {}

    plain = HockeySilverReconciler(silver_dir=tmp_path / "plain")
    out["plain"] = digest(plain.reconcile_team_game_logs(t1, persist=False))

    with_mp = HockeySilverReconciler(silver_dir=tmp_path / "mp_rec")
    out["with_mp"] = digest(with_mp.reconcile_team_game_logs(pl.concat([t1, t2]), mp_df))
    out["with_mp_upsert"] = digest(with_mp.reconcile_team_game_logs(t3, mp_df))

    synth = HockeySilverReconciler(silver_dir=tmp_path / "synth")
    out["synth_from_games"] = digest(
        synth.reconcile_team_game_logs(t1, mp_df, games_df=games, persist=False)
    )
    out["synth_empty_base"] = digest(
        synth.reconcile_team_game_logs(t1.clear(), None, games_df=games, persist=False)
    )
    return out


def _shift_records() -> list[dict[str, Any]]:
    def rec(gid: int, pid: int, team: str, period: int, start: float, end: float) -> dict[str, Any]:
        return {
            "game_id": gid,
            "player_id": pid,
            "team": team,
            "period": period,
            "start_sec": start,
            "end_sec": end,
        }

    rows = [
        rec(2024020001, 1, "BOS", 1, 0.0, 50.0),
        rec(2024020001, 2, "BOS", 1, 30.0, 80.0),
        rec(2024020001, 3, "TOR", 1, 10.0, 60.0),
        rec(2024020001, 4, "TOR", 1, 70.0, 110.0),
        rec(2024020001, 1, "BOS", 2, 0.0, 40.0),
        rec(2024020001, 3, "TOR", 2, 20.0, 45.0),
        rec(2024020001, 5, "BOS", 2, 100.0, 100.0),
        rec(2024020001, 0, "BOS", 1, 0.0, 10.0),
        rec(2024020002, 7, "SJS", 1, 0.0, 30.0),
        rec(2024020002, 8, "ARI", 1, 100.0, 130.0),
        {
            "gameId": 2024020002,
            "playerId": 9,
            "teamAbbrev": "S.J",
            "period": 1,
            "startTime": "00:10",
            "endTime": "00:55",
        },
    ]
    return rows


def _shift_results() -> dict[str, str]:
    records = _shift_records()
    qoc = compute_shift_overlap_qoc_qot(records)
    qoc_ixg = compute_shift_overlap_qoc_qot(
        records, skater_pregame_ixg_per_60={1: 1.1, 2: 0.9, 3: 0.8, 4: 1.4, 7: 0.5}
    )
    summary = compute_shift_overlap_qoc_qot(
        [
            {"game_id": 2024020001, "player_id": 1, "team": "BOS", "qoc_opponent_toi_share": 0.4},
            {"game_id": 2024020001, "player_id": 2, "qot_teammate_ixg_per_60": 0.9},
            {"game_id": 2024020001, "player_id": 2, "qoc_opponent_toi_share": 0.2},
        ]
    )
    micro = pl.DataFrame(
        {
            "game_id": [2024020001, 2024020001, 2024020002],
            "player_id": [1, 6, 7],
            "qoc_opponent_toi_share": [0.3, 0.3, 0.3],
            "qot_teammate_ixg_per_60": [0.72, 0.72, 0.72],
        }
    )
    return {
        "records": digest(qoc),
        "records_ixg": digest(qoc_ixg),
        "summary": digest(summary.sort(["game_id", "player_id"])),
        "empty": digest(compute_shift_overlap_qoc_qot([])),
        "enriched": digest(enrich_skater_micro_logs_with_shifts(micro, qoc_ixg)),
    }


EXPECTED_GAMES: dict[str, str] = {
    "empty_nopersist": "d4db8f97a0a6f721",
    "v1_fut": "78d0ceb7ccac6756",
    "v2_final_with_odds": "a67a3c1a22a27813",
    "v3_preserve_odds": "a67a3c1a22a27813",
    "v4_empty_odds": "a67a3c1a22a27813",
}
EXPECTED_TEAM_LOGS: dict[str, str] = {
    "plain": "7dfaee43c3e52034",
    "with_mp": "48c1885144a15666",
    "with_mp_upsert": "394e3c236c39a0ed",
    "synth_from_games": "08783fc12febce86",
    "synth_empty_base": "dfbdf4fe5bc750dc",
}
EXPECTED_SHIFTS: dict[str, str] = {
    "records": "c59b8f02b56dfbd5",
    "records_ixg": "1f09a80045cff755",
    "summary": "fab18a5517348547",
    "empty": "ecd2d2ad0e3f0af4",
    "enriched": "17618c728e758ca3",
}


def test_reconcile_games_golden(tmp_path: Path) -> None:
    assert _games_results(tmp_path) == EXPECTED_GAMES


def test_reconcile_team_game_logs_golden(tmp_path: Path) -> None:
    assert _team_log_results(tmp_path) == EXPECTED_TEAM_LOGS


def test_shift_qoc_qot_golden() -> None:
    assert _shift_results() == EXPECTED_SHIFTS
