"""Per-player pre-game feature row for the Stage 2 matrix (split out of `features/player.py`).

Reads only the decayed state accumulated from games strictly before the one being featurized;
the realized stats of that game (when it has been played) are attached afterwards as targets.
"""

from __future__ import annotations

from dataclasses import dataclass

from sports_ml.core.features.shrinkage import shrink_scalar
from sports_ml.sports.football.constants import POSITION_PRIORS, STAGE2_SHRINK_K, YPRR_PRIORS
from sports_ml.sports.football.features.player_columns import STAGE2_TARGET_COLUMNS
from sports_ml.sports.football.features.player_state import (
    LEAGUE_PASS_RATE,
    LEAGUE_PLAYS_PG,
    QB_SHARE_K,
    RYOE_SHRINK_K,
    YPRR_SHRINK_K,
    _f,
    _Player,
    _ratio,
    _share_prior,
    _Stage2Inputs,
    _Stage2State,
)
from sports_ml.sports.football.features.qb import draft_capital_factor


@dataclass(frozen=True)
class _Shares:
    t_share: float
    air_share: float
    carry_share: float
    gl_share: float
    rz_c_share: float
    rz_t_share: float
    att_share: float
    snap: float


@dataclass(frozen=True)
class _Efficiency:
    catch: float
    ypt: float
    td_t: float
    ypc: float
    td_c: float


def _usage_shares(
    st: _Player, pos: str, dfac: float, team_qb_pid: float, qb_total: float
) -> _Shares:
    pri = POSITION_PRIORS[pos]
    ks = STAGE2_SHRINK_K["share"]
    t_share = shrink_scalar(
        _ratio(st.targets, st.t_targets),
        st.t_targets,
        _share_prior(pos, "target_share", dfac),
        ks,
    )
    air_share = shrink_scalar(
        _ratio(st.air, st.t_air), st.t_air, _share_prior(pos, "air_yards_share", dfac), ks * 4
    )
    carry_share = shrink_scalar(
        _ratio(st.carries, st.t_carries),
        st.t_carries,
        _share_prior(pos, "carry_share", dfac) if pos == "RB" else 0.02,
        ks,
    )
    gl_share = shrink_scalar(
        _ratio(st.gl, st.t_gl),
        st.t_gl,
        pri.get("gl_carry_share", 0.02) if pos == "RB" else 0.02,
        12.0,
    )
    rz_c_share = shrink_scalar(
        _ratio(st.rz_c, st.t_rz_c),
        st.t_rz_c,
        pri.get("rz_carry_share", 0.02) if pos == "RB" else 0.02,
        25.0,
    )
    rz_t_share = shrink_scalar(
        _ratio(st.rz_t, st.t_rz_t), st.t_rz_t, pri.get("rz_target_share", 0.08), 20.0
    )
    att_share = shrink_scalar(_ratio(team_qb_pid, qb_total), qb_total, 0.5, QB_SHARE_K)
    snap = shrink_scalar(_ratio(st.snap, st.games), st.games, pri.get("snap_share", 0.5), 4.0)
    return _Shares(
        t_share, air_share, carry_share, gl_share, rz_c_share, rz_t_share, att_share, snap
    )


def _efficiency(st: _Player, pos: str) -> _Efficiency:
    pri = POSITION_PRIORS[pos]
    ky, kt = STAGE2_SHRINK_K["yards"], STAGE2_SHRINK_K["td"]
    catch = (
        shrink_scalar(_ratio(st.rec, st.targets), st.targets, pri["catch_rate"], ky)
        if pos != "QB"
        else 0.0
    )
    ypt = (
        shrink_scalar(_ratio(st.rec_yds, st.targets), st.targets, pri["rec_yds_per_target"], ky)
        if pos != "QB"
        else 0.0
    )
    td_t = (
        shrink_scalar(_ratio(st.rec_td, st.targets), st.targets, pri["rec_td_per_target"], kt)
        if pos != "QB"
        else 0.0
    )
    rush_prior_ypc = POSITION_PRIORS["RB" if pos != "QB" else "QB"]["rush_ypc"]
    rush_prior_td = POSITION_PRIORS["RB" if pos != "QB" else "QB"]["rush_td_per_carry"]
    ypc = shrink_scalar(_ratio(st.rush_yds, st.carries), st.carries, rush_prior_ypc, ky)
    td_c = shrink_scalar(_ratio(st.rush_td, st.carries), st.carries, rush_prior_td, kt)
    return _Efficiency(catch, ypt, td_t, ypc, td_c)


def _identity_columns(
    st: _Player,
    pid: int,
    team: str,
    opp: str,
    is_home: bool,
    g: dict[str, object],
    p_active: float,
    imputed: bool,
    dfac: float,
) -> dict[str, object]:
    pos = st.position
    return {
        "game_id": int(g["game_id"]),  # type: ignore[call-overload]
        "event_seq": int(g["event_seq"]),  # type: ignore[call-overload]
        "season": int(g["season"]),  # type: ignore[call-overload]
        "season_type": str(g["season_type"]),
        "week": int(g["week"]),  # type: ignore[call-overload]
        "start_time_utc": g["start_time_utc"],
        "game_state": str(g["game_state"]),
        "team": team,
        "opponent": opp,
        "player_id": pid,
        "player_name": st.name,
        "position": pos,
        "is_home_flag": int(is_home),
        "pos_is_qb": int(pos == "QB"),
        "pos_is_rb": int(pos == "RB"),
        "pos_is_wr": int(pos == "WR"),
        "pos_is_te": int(pos == "TE"),
        "p_active": p_active,
        "p_active_is_imputed": int(imputed),
        "is_debut_flag": int(st.career_games == 0),
        "career_games_pre": st.career_games,
        "draft_capital_factor": dfac,
    }


def _usage_columns(st: _Player, pos: str, sh: _Shares) -> dict[str, object]:
    return {
        "snap_share": sh.snap,
        "target_share": sh.t_share if pos != "QB" else 0.0,
        "air_yards_share": sh.air_share if pos != "QB" else 0.0,
        "wopr": (1.5 * sh.t_share + 0.7 * sh.air_share) if pos != "QB" else 0.0,
        "route_participation": sh.snap
        if pos in ("WR", "TE")
        else (sh.snap * 0.5 if pos == "RB" else 0.0),
        "yprr": shrink_scalar(
            _ratio(st.rec_yds, st.routes), st.routes, YPRR_PRIORS[pos], YPRR_SHRINK_K
        )
        if pos in YPRR_PRIORS
        else 0.0,
        "rush_yards_over_expected_per_att": shrink_scalar(
            _ratio(st.ryoe, st.ryoe_att), st.ryoe_att, 0.0, RYOE_SHRINK_K
        )
        if pos in ("RB", "QB")
        else 0.0,
        "ngs_is_imputed": int(st.ngs_seen == 0),
        "rz_target_share": sh.rz_t_share if pos != "QB" else 0.0,
        "carry_share": sh.carry_share if pos in ("RB", "QB") else 0.0,
        "gl_carry_share": sh.gl_share if pos in ("RB", "QB") else 0.0,
        "rz_carry_share": sh.rz_c_share if pos in ("RB", "QB") else 0.0,
        "pass_att_share": sh.att_share if pos == "QB" else 0.0,
    }


def _qb_columns(st: _Player, pos: str, eff: _Efficiency) -> dict[str, object]:
    qp = POSITION_PRIORS["QB"]
    ka, kq = STAGE2_SHRINK_K["qb_att"], STAGE2_SHRINK_K["qb_td"]
    return {
        "qb_comp_rate": shrink_scalar(_ratio(st.comp, st.att), st.att, qp["comp_rate"], ka)
        if pos == "QB"
        else 0.0,
        "qb_yds_per_att": shrink_scalar(_ratio(st.pass_yds, st.att), st.att, qp["yds_per_att"], ka)
        if pos == "QB"
        else 0.0,
        "qb_td_per_att": shrink_scalar(_ratio(st.pass_td, st.att), st.att, qp["td_per_att"], kq)
        if pos == "QB"
        else 0.0,
        "qb_int_per_att": shrink_scalar(_ratio(st.ints, st.att), st.att, qp["int_per_att"], kq)
        if pos == "QB"
        else 0.0,
        "qb_rush_att_per_game": shrink_scalar(
            _ratio(st.carries, st.games), st.games, qp["rush_att_pg"], 6.0
        )
        if pos == "QB"
        else 0.0,
        "qb_rush_ypc": eff.ypc if pos == "QB" else 0.0,
        "qb_rush_td_per_carry": eff.td_c if pos == "QB" else 0.0,
        "rush_ypc": eff.ypc if pos != "QB" else 0.0,
        "rush_td_per_carry": eff.td_c if pos != "QB" else 0.0,
        "catch_rate": eff.catch,
        "rec_yds_per_target": eff.ypt,
        "rec_td_per_target": eff.td_t,
    }


def _context_columns(
    defn: tuple[float, float, float],
    elo: float,
    style: tuple[float, float, float],
    env_penalty: float,
) -> dict[str, object]:
    plays_pg = shrink_scalar(_ratio(style[0], style[2]), style[2], LEAGUE_PLAYS_PG, 6.0)
    pass_rate = shrink_scalar(_ratio(style[1], style[0]), style[0], LEAGUE_PASS_RATE, 300.0)
    return {
        "opp_def_pass_yds_idx": defn[0],
        "opp_def_rush_yds_idx": defn[1],
        "opp_def_rec_yds_idx": defn[2],
        "team_elo_win_prob": elo,
        "team_pace_plays_pg": plays_pg,
        "team_pass_rate": pass_rate,
        "env_passing_penalty": env_penalty,
    }


def _attach_targets(row: dict[str, object], completed: object) -> None:
    for col in STAGE2_TARGET_COLUMNS:
        row[col] = None
    if completed is not None:
        lg_row: dict[str, object] = completed  # type: ignore[assignment]
        row.update(
            {
                "actual_pass_att": _f(lg_row, "pass_attempts"),
                "actual_completions": _f(lg_row, "completions"),
                "actual_pass_yds": _f(lg_row, "pass_yards"),
                "actual_pass_td": _f(lg_row, "pass_tds"),
                "actual_int": _f(lg_row, "interceptions"),
                "actual_carries": _f(lg_row, "carries"),
                "actual_rush_yds": _f(lg_row, "rush_yards"),
                "actual_rush_td": _f(lg_row, "rush_tds"),
                "actual_targets": _f(lg_row, "targets"),
                "actual_rec": _f(lg_row, "receptions"),
                "actual_rec_yds": _f(lg_row, "rec_yards"),
                "actual_rec_td": _f(lg_row, "rec_tds"),
            }
        )


def build_player_row(
    inputs: _Stage2Inputs,
    state: _Stage2State,
    pid: int,
    team: str,
    opp: str,
    is_home: bool,
    g: dict[str, object],
    p_active: float,
    imputed: bool,
    defn: tuple[float, float, float],
    style: tuple[float, float, float],
    elo: float,
) -> dict[str, object]:
    """One `(game, team, player)` pre-game feature row (+ targets when `g["_logs"]` is set)."""
    st = state.players[pid]
    pos = st.position
    dfac = draft_capital_factor(inputs.draft.get(pid))
    shares = _usage_shares(
        st, pos, dfac, state.team_qb[team].get(pid, 0.0), state.team_qb_total[team]
    )
    eff = _efficiency(st, pos)
    env = inputs.env_penalty.get(int(g["game_id"]), 0.0)  # type: ignore[call-overload]
    row: dict[str, object] = {
        **_identity_columns(st, pid, team, opp, is_home, g, p_active, imputed, dfac),
        **_usage_columns(st, pos, shares),
        **_qb_columns(st, pos, eff),
        **_context_columns(defn, elo, style, env),
    }
    _attach_targets(row, g.get("_logs"))
    return row
