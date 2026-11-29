"""Decayed running state and pre-game lookups for the Stage 2 player features.

Split out of `features/player/player.py`: the per-player / per-defense / per-team accumulators, the
pure lookup builders over the Silver inputs, and the leak-free availability helper. Nothing in
this module reads outcomes of the game being featurized.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Final

import polars as pl

from sports_ml.sports.football.constants import (
    DRAFT_SHARE_BONUS,
    POSITION_PRIORS,
    normalize_football_team,
)
from sports_ml.sports.football.features.player.columns import (
    POSITION_ALIASES,
    STAGE2_POSITIONS,
)
from sports_ml.sports.football.ids import gsis_id_to_int
from sports_ml.sports.football.ingestion.lineups import GAME_STATUS_MULTIPLIER

PLAYER_DECAY: Final[float] = 0.93
TEAM_DECAY: Final[float] = 0.94
CUTOFF_MINUTES: Final[int] = 90
ROSTER_LOOKBACK_GAMES: Final[int] = 4
ROSTER_LIMITS: Final[dict[str, int]] = {"QB": 2, "RB": 4, "WR": 5, "TE": 3}
PRACTICE_STATUS_MULTIPLIER: Final[dict[str, float]] = {
    "did not participate": 0.85,
    "limited": 0.95,
}
QB_SHARE_K: Final[float] = 40.0
QB_TEAM_DECAY: Final[float] = 0.90
LEAGUE_PASS_YDS_PG: Final[float] = 230.0
LEAGUE_RUSH_YDS_PG: Final[float] = 115.0
LEAGUE_REC_YDS_PG: Final[float] = 190.0
LEAGUE_PLAYS_PG: Final[float] = 63.0
LEAGUE_PASS_RATE: Final[float] = 0.58
YPRR_SHRINK_K: Final[float] = 80.0
RYOE_SHRINK_K: Final[float] = 40.0


def normalize_position(raw: object) -> str | None:
    """Map nflverse positions (`HB`, `FB`, ...) onto `QB`/`RB`/`WR`/`TE` (else None)."""
    pos = str(raw or "").strip().upper()
    mapped = POSITION_ALIASES.get(pos, pos)
    return mapped if mapped in STAGE2_POSITIONS else None


@dataclass
class _Player:
    position: str = "WR"
    team: str = ""
    name: str = ""
    career_games: int = 0
    games: float = 0.0
    snap: float = 0.0
    targets: float = 0.0
    rec: float = 0.0
    rec_yds: float = 0.0
    rec_td: float = 0.0
    air: float = 0.0
    rz_t: float = 0.0
    carries: float = 0.0
    rush_yds: float = 0.0
    rush_td: float = 0.0
    gl: float = 0.0
    rz_c: float = 0.0
    att: float = 0.0
    comp: float = 0.0
    pass_yds: float = 0.0
    pass_td: float = 0.0
    ints: float = 0.0
    routes: float = 0.0
    ryoe: float = 0.0
    ryoe_att: float = 0.0
    ngs_seen: int = 0
    t_targets: float = 0.0
    t_air: float = 0.0
    t_rz_t: float = 0.0
    t_carries: float = 0.0
    t_gl: float = 0.0
    t_rz_c: float = 0.0
    t_att: float = 0.0

    def decay(self, g: float) -> None:
        for name in [
            "games",
            "snap",
            "targets",
            "rec",
            "rec_yds",
            "rec_td",
            "air",
            "rz_t",
            "carries",
            "rush_yds",
            "rush_td",
            "gl",
            "rz_c",
            "att",
            "comp",
            "pass_yds",
            "pass_td",
            "ints",
            "routes",
            "ryoe",
            "ryoe_att",
            "t_targets",
            "t_air",
            "t_rz_t",
            "t_carries",
            "t_gl",
            "t_rz_c",
            "t_att",
        ]:
            setattr(self, name, getattr(self, name) * g)


@dataclass
class _Defense:
    games: float = 0.0
    pass_yds: float = 0.0
    rush_yds: float = 0.0
    rec_yds: float = 0.0

    def decay(self, g: float) -> None:
        self.games *= g
        self.pass_yds *= g
        self.rush_yds *= g
        self.rec_yds *= g


@dataclass
class _TeamStyle:
    games: float = 0.0
    plays: float = 0.0
    dropbacks: float = 0.0

    def decay(self, g: float) -> None:
        self.games *= g
        self.plays *= g
        self.dropbacks *= g


@dataclass
class _League:
    games: float = 0.0
    pass_yds: float = 0.0
    rush_yds: float = 0.0
    rec_yds: float = 0.0
    recent: dict[str, deque[dict[int, float]]] = field(
        default_factory=lambda: defaultdict(lambda: deque(maxlen=ROSTER_LOOKBACK_GAMES))
    )


@dataclass
class _Stage2State:
    """Mutable decayed state; updated only after a game's pre-game rows were emitted."""

    players: dict[int, _Player] = field(default_factory=lambda: defaultdict(_Player))
    defenses: dict[str, _Defense] = field(default_factory=lambda: defaultdict(_Defense))
    styles: dict[str, _TeamStyle] = field(default_factory=lambda: defaultdict(_TeamStyle))
    team_qb: dict[str, dict[int, float]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(float))
    )
    team_qb_total: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    league: _League = field(default_factory=_League)


@dataclass(frozen=True)
class _Stage2Inputs:
    """Pre-indexed read-only lookups over the Silver inputs."""

    avail: dict[tuple[int, str, int], list[dict[str, object]]]
    draft: dict[int, float]
    ngs_by: dict[tuple[int, str, int], tuple[float, float]]
    env_penalty: dict[int, float]
    forced_qbs: dict[tuple[int, str], list[int]]
    elo_prob: dict[tuple[int, str], float]
    positions: dict[int, str | None]
    logs_by: dict[tuple[int, str], list[dict[str, object]]]
    team_tot: dict[tuple[int, str], dict[str, float]]
    team_style_obs: dict[tuple[int, str], tuple[float, float]]


def _f(row: dict[str, object], key: str) -> float:
    value = row.get(key)
    return float(value) if value is not None else 0.0  # type: ignore[arg-type]


def _ratio(num: float, den: float) -> float | None:
    return num / den if den > 0.0 else None


def _share_prior(position: str, key: str, draft_factor: float) -> float:
    base = POSITION_PRIORS[position].get(key, 0.0)
    return base + DRAFT_SHARE_BONUS.get(position, {}).get(key, 0.0) * draft_factor


def _p_active_from_snapshots(rows: list[dict[str, object]], cutoff: datetime) -> tuple[float, bool]:
    """Return `(p_active, imputed)` from availability rows stamped at/before `cutoff`."""
    usable = [r for r in rows if r["as_of_time_utc"] <= cutoff]  # type: ignore[operator]
    if not usable:
        return 1.0, True
    if any(r["source"] == "inactives" and r["is_inactive"] for r in usable):
        return 0.0, False
    reports = sorted(
        (r for r in usable if r["source"] == "injury_report"),
        key=lambda r: r["as_of_time_utc"],  # type: ignore[arg-type,return-value]
    )
    if not reports:
        return 1.0, True
    last = reports[-1]
    game = str(last.get("report_status") or "").strip().lower()
    if game in GAME_STATUS_MULTIPLIER:
        return GAME_STATUS_MULTIPLIER[game], False
    practice = str(last.get("practice_status") or "").strip().lower()
    for token, mult in PRACTICE_STATUS_MULTIPLIER.items():
        if practice.startswith(token):
            return mult, False
    return 1.0, False


def _draft_lookup(draft_picks: pl.DataFrame | None) -> dict[int, float]:
    if draft_picks is None or draft_picks.is_empty():
        return {}
    out: dict[int, float] = {}
    for r in draft_picks.iter_rows(named=True):
        raw = r.get("gsis_id")
        pick = r.get("pick")
        if raw is None or pick is None:
            continue
        try:
            out[gsis_id_to_int(raw)] = float(pick)
        except (TypeError, ValueError):
            continue
    return out


def _availability_index(
    availability: pl.DataFrame | None,
) -> dict[tuple[int, str, int], list[dict[str, object]]]:
    index: dict[tuple[int, str, int], list[dict[str, object]]] = defaultdict(list)
    if availability is None or availability.is_empty():
        return index
    wanted = availability.filter(pl.col("source").is_in(["injury_report", "inactives"]))
    for r in wanted.iter_rows(named=True):
        index[(int(r["game_id"]), str(r["team"]), int(r["player_id"]))].append(r)
    return index


def _opp_index(rate: float, league: float) -> float:
    return rate / league if league > 0.0 else 1.0


def _ngs_lookup(
    player_micro: pl.DataFrame | None,
) -> dict[tuple[int, str, int], tuple[float, float]]:
    ngs_by: dict[tuple[int, str, int], tuple[float, float]] = {}
    if player_micro is not None and not player_micro.is_empty():
        for r in player_micro.filter(pl.col("ngs_rush_attempts") > 0).iter_rows(named=True):
            ngs_by[(int(r["game_id"]), str(r["team"]), int(r["player_id"]))] = (
                float(r["ngs_ryoe_sum"]),
                float(r["ngs_rush_attempts"]),
            )
    return ngs_by


def _env_penalty_lookup(environment: pl.DataFrame | None) -> dict[int, float]:
    env_penalty: dict[int, float] = {}
    if environment is not None and not environment.is_empty():
        env_penalty = {
            int(r["game_id"]): float(r["env_passing_penalty"])
            for r in environment.select("game_id", "env_passing_penalty").iter_rows(named=True)
        }
    return env_penalty


def _forced_qb_lookup(starting_qbs: pl.DataFrame | None) -> dict[tuple[int, str], list[int]]:
    # Resolver-named QBs are always rows for upcoming games (prior-based if they have no history)
    forced_qbs: dict[tuple[int, str], list[int]] = defaultdict(list)
    if starting_qbs is not None:
        for r in starting_qbs.iter_rows(named=True):
            forced_qbs[(int(r["game_id"]), str(r["team"]))].append(int(r["qb_id"]))
    return forced_qbs


def _elo_lookup(stage1_df: pl.DataFrame | None) -> dict[tuple[int, str], float]:
    elo_prob: dict[tuple[int, str], float] = {}
    if stage1_df is not None and not stage1_df.is_empty():
        src = "qb_elo_home_win_prob" if "qb_elo_home_win_prob" in stage1_df.columns else None
        src = src or ("elo_home_win_prob" if "elo_home_win_prob" in stage1_df.columns else None)
        if src is not None:
            for r in stage1_df.select("game_id", "home_team", "away_team", src).iter_rows(
                named=True
            ):
                elo_prob[(int(r["game_id"]), str(r["home_team"]))] = float(r[src])
                elo_prob[(int(r["game_id"]), str(r["away_team"]))] = 1.0 - float(r[src])
    return elo_prob


def _log_indexes(
    player_logs: pl.DataFrame,
) -> tuple[
    dict[int, str | None],
    dict[tuple[int, str], list[dict[str, object]]],
    dict[tuple[int, str], dict[str, float]],
]:
    """Return `(positions, logs_by_game_team, team_totals)` from the player game logs."""
    positions: dict[int, str | None] = {
        int(r["player_id"]): normalize_position(r["position"])
        for r in player_logs.select("player_id", "position")
        .unique(subset=["player_id"], keep="last")
        .iter_rows(named=True)
    }
    logs = player_logs.filter(pl.col("player_id").is_not_null())
    logs_by: dict[tuple[int, str], list[dict[str, object]]] = defaultdict(list)
    team_tot: dict[tuple[int, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for r in logs.iter_rows(named=True):
        key = (int(r["game_id"]), normalize_football_team(str(r["team"])))
        logs_by[key].append(r)
        t = team_tot[key]
        t["targets"] += _f(r, "targets")
        t["air"] += _f(r, "rec_air_yards")
        t["rz_t"] += _f(r, "rz_targets")
        t["carries"] += _f(r, "carries")
        t["gl"] += _f(r, "gl_carries")
        t["rz_c"] += _f(r, "rz_carries")
        t["att"] += _f(r, "pass_attempts")
    return positions, logs_by, team_tot


def _team_style_lookup(team_logs: pl.DataFrame) -> dict[tuple[int, str], tuple[float, float]]:
    team_style_obs: dict[tuple[int, str], tuple[float, float]] = {}
    for r in team_logs.select("game_id", "team", "off_plays", "off_dropbacks").iter_rows(
        named=True
    ):
        team_style_obs[(int(r["game_id"]), str(r["team"]))] = (
            float(r["off_plays"] or 0.0),
            float(r["off_dropbacks"] or 0.0),
        )
    return team_style_obs
