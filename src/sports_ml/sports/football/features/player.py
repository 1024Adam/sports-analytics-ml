"""Leak-free Stage 2 player feature matrix (`features/player.py`).

One row per `(game, team, player)` for QB / RB / WR / TE. Every feature uses only the player's
(and opposing defense's) games *strictly before* kickoff: decayed running sums are read to
produce a row and only then updated with that game's outcomes, so mutating the stats of any
game at index `>= t` leaves rows for games `< t` bit-for-bit unchanged.

* Shares and per-opportunity rates are Bayesian-shrunk toward fixed position priors
  (`(n * current + k * prior) / (n + k)`), with draft-capital bonuses for drafted players so
  rookies/debutants never evaluate to NaN.
* `route_participation` is a proxy (decayed snap share): nflverse's free releases carry no
  route data. `wopr = 1.5 * target_share + 0.7 * air_yards_share`.
* `p_active` is the probability the player suits up, from the latest injury-report status /
  inactive designation stamped at or before `min(as_of, kickoff - 90 min)`; missing status
  imputes `1.0` (`p_active_is_imputed`).
* Historical games (with player logs) yield one row per actual participant (targets are the
  realized stats); upcoming games yield rows for the team's recent contributors.

The decayed state and lookups live in `player_state.py`; per-player row assembly in
`player_row.py`. This module drives the chronological loop (emit rows, then update state).
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta

import polars as pl

from sports_ml.core.features.shrinkage import shrink_scalar
from sports_ml.sports.football.constants import (
    POSITION_PRIORS,
    STAGE2_SHRINK_K,
    YPRR_PRIORS,
)
from sports_ml.sports.football.features.player_columns import (
    STAGE2_IDENTIFIER_COLUMNS,
    STAGE2_PLAYER_FEATURE_COLUMNS,
    STAGE2_TARGET_COLUMNS,
)
from sports_ml.sports.football.features.player_row import build_player_row
from sports_ml.sports.football.features.player_state import (
    CUTOFF_MINUTES,
    LEAGUE_PASS_RATE,
    LEAGUE_PASS_YDS_PG,
    LEAGUE_REC_YDS_PG,
    LEAGUE_RUSH_YDS_PG,
    PLAYER_DECAY,
    QB_TEAM_DECAY,
    ROSTER_LIMITS,
    TEAM_DECAY,
    _availability_index,
    _draft_lookup,
    _elo_lookup,
    _env_penalty_lookup,
    _f,
    _forced_qb_lookup,
    _log_indexes,
    _ngs_lookup,
    _opp_index,
    _p_active_from_snapshots,
    _ratio,
    _Stage2Inputs,
    _Stage2State,
    _team_style_lookup,
    normalize_position,
)

_Sides = tuple[tuple[str, str, bool], tuple[str, str, bool]]


def _prepare_inputs(
    player_logs: pl.DataFrame,
    team_logs: pl.DataFrame,
    availability: pl.DataFrame | None,
    draft_picks: pl.DataFrame | None,
    stage1_df: pl.DataFrame | None,
    starting_qbs: pl.DataFrame | None,
    environment: pl.DataFrame | None,
    player_micro: pl.DataFrame | None,
) -> _Stage2Inputs:
    avail = _availability_index(availability)
    draft = _draft_lookup(draft_picks)
    ngs_by = _ngs_lookup(player_micro)
    env_penalty = _env_penalty_lookup(environment)
    forced_qbs = _forced_qb_lookup(starting_qbs)
    elo_prob = _elo_lookup(stage1_df)
    positions, logs_by, team_tot = _log_indexes(player_logs)
    team_style_obs = _team_style_lookup(team_logs)
    return _Stage2Inputs(
        avail=avail,
        draft=draft,
        ngs_by=ngs_by,
        env_penalty=env_penalty,
        forced_qbs=forced_qbs,
        elo_prob=elo_prob,
        positions=positions,
        logs_by=logs_by,
        team_tot=team_tot,
        team_style_obs=team_style_obs,
    )


def _defense_features(state: _Stage2State, opp: str) -> tuple[float, float, float]:
    league = state.league
    d = state.defenses[opp]
    k = STAGE2_SHRINK_K["defense_games"]
    lg = max(league.games, 1.0)
    lg_pass, lg_rush, lg_rec = (
        league.pass_yds / lg if league.games else LEAGUE_PASS_YDS_PG,
        league.rush_yds / lg if league.games else LEAGUE_RUSH_YDS_PG,
        league.rec_yds / lg if league.games else LEAGUE_REC_YDS_PG,
    )
    out_idx: list[float] = []
    for total, lg_rate in ((d.pass_yds, lg_pass), (d.rush_yds, lg_rush), (d.rec_yds, lg_rec)):
        rate = _ratio(total, d.games)
        out_idx.append(_opp_index(shrink_scalar(rate, d.games, lg_rate, k), lg_rate))
    return out_idx[0], out_idx[1], out_idx[2]


def _participant_candidates(
    participants: list[dict[str, object]], state: _Stage2State
) -> list[tuple[int, dict[str, object] | None]]:
    """Players with logged usage in a played game (targets are their realized stats)."""
    candidates: list[tuple[int, dict[str, object] | None]] = []
    for r in participants:
        pid = int(r["player_id"])  # type: ignore[call-overload]
        pos = normalize_position(r.get("position"))
        if pos is None:
            continue
        opp_amt = _f(r, "pass_attempts") + _f(r, "carries") + _f(r, "targets")
        if opp_amt <= 0.0 and pos != "QB":
            continue
        if pos == "QB" and opp_amt <= 0.0:
            continue
        state.players[pid].position = pos
        state.players[pid].name = str(r.get("player_name") or state.players[pid].name)
        candidates.append((pid, r))
    return candidates


def _recent_contributor_candidates(
    gid: int, team: str, inputs: _Stage2Inputs, state: _Stage2State
) -> list[tuple[int, dict[str, object] | None]]:
    """Upcoming game: the team's recent contributors plus resolver-named starting QBs."""
    candidates: list[tuple[int, dict[str, object] | None]] = []
    usage: dict[int, float] = defaultdict(float)
    for game_totals in state.league.recent[team]:
        for pid, amt in game_totals.items():
            usage[pid] += amt
    by_pos: dict[str, list[int]] = defaultdict(list)
    for pid, _amt in sorted(usage.items(), key=lambda kv: (-kv[1], kv[0])):
        st = state.players[pid]
        if st.team == team and st.position in ROSTER_LIMITS:
            by_pos[st.position].append(pid)
    for pos, limit in ROSTER_LIMITS.items():
        candidates.extend((pid, None) for pid in by_pos[pos][:limit])
    listed = {pid for pid, _ in candidates}
    for qb in inputs.forced_qbs.get((gid, team), []):
        if qb not in listed:
            state.players[qb].position = inputs.positions.get(qb) or "QB"
            state.players[qb].team = team
            candidates.append((qb, None))
    return candidates


def _emit_pregame_rows(
    g: dict[str, object],
    gid: int,
    cutoff: datetime,
    sides: _Sides,
    inputs: _Stage2Inputs,
    state: _Stage2State,
) -> list[dict[str, object]]:
    pre_rows: list[dict[str, object]] = []
    for team, opp, is_home in sides:
        defn = _defense_features(state, opp)
        ts = state.styles[team]
        style = (ts.plays, ts.dropbacks, ts.games)
        elo = inputs.elo_prob.get((gid, team), 0.5)
        participants = inputs.logs_by.get((gid, team))
        if participants:
            candidates = _participant_candidates(participants, state)
        else:
            candidates = _recent_contributor_candidates(gid, team, inputs, state)
        for pid, log_row in candidates:
            rows = inputs.avail.get((gid, team, pid), [])
            p_active, imputed = _p_active_from_snapshots(rows, cutoff)
            gg = dict(g)
            gg["_logs"] = log_row
            pre_rows.append(
                build_player_row(
                    inputs, state, pid, team, opp, is_home, gg, p_active, imputed, defn, style, elo
                )
            )
    return pre_rows


def _update_player_state(
    r: dict[str, object],
    pid: int,
    pos: str,
    gid: int,
    team: str,
    tot: dict[str, float] | None,
    inputs: _Stage2Inputs,
    state: _Stage2State,
) -> None:
    st = state.players[pid]
    st.decay(PLAYER_DECAY)
    st.position, st.team = pos, team
    snap_raw = r.get("snap_share")
    st.games += 1.0
    st.career_games += 1
    st.snap += (
        float(snap_raw)  # type: ignore[arg-type]
        if snap_raw is not None
        else POSITION_PRIORS[pos].get("snap_share", 0.5)
    )
    st.targets += _f(r, "targets")
    st.rec += _f(r, "receptions")
    st.rec_yds += _f(r, "rec_yards")
    st.rec_td += _f(r, "rec_tds")
    st.air += _f(r, "rec_air_yards")
    st.rz_t += _f(r, "rz_targets")
    st.carries += _f(r, "carries")
    st.rush_yds += _f(r, "rush_yards")
    st.rush_td += _f(r, "rush_tds")
    st.gl += _f(r, "gl_carries")
    st.rz_c += _f(r, "rz_carries")
    st.att += _f(r, "pass_attempts")
    st.comp += _f(r, "completions")
    st.pass_yds += _f(r, "pass_yards")
    st.pass_td += _f(r, "pass_tds")
    st.ints += _f(r, "interceptions")
    if pos in YPRR_PRIORS:
        snaps = r.get("snaps")
        plays_obs = inputs.team_style_obs.get((gid, team))
        db_rate = (
            plays_obs[1] / plays_obs[0]
            if plays_obs is not None and plays_obs[0] > 0
            else LEAGUE_PASS_RATE
        )
        if snaps is not None:
            st.routes += float(snaps) * db_rate  # type: ignore[arg-type]
        elif snap_raw is not None and plays_obs is not None:
            st.routes += float(snap_raw) * plays_obs[1]  # type: ignore[arg-type]
    ngs = inputs.ngs_by.get((gid, team, pid))
    if ngs is not None:
        st.ryoe += ngs[0]
        st.ryoe_att += ngs[1]
        st.ngs_seen += 1
    if tot is not None:
        st.t_targets += tot["targets"]
        st.t_air += tot["air"]
        st.t_rz_t += tot["rz_t"]
        st.t_carries += tot["carries"]
        st.t_gl += tot["gl"]
        st.t_rz_c += tot["rz_c"]
        st.t_att += tot["att"]


def _update_team_players(gid: int, team: str, inputs: _Stage2Inputs, state: _Stage2State) -> None:
    tot = inputs.team_tot.get((gid, team))
    recent_game: dict[int, float] = {}
    for r in inputs.logs_by.get((gid, team), []):
        pid = int(r["player_id"])  # type: ignore[call-overload]
        pos = normalize_position(r.get("position")) or inputs.positions.get(pid)
        if pos is None:
            continue
        _update_player_state(r, pid, pos, gid, team, tot, inputs, state)
        amt = _f(r, "pass_attempts") + _f(r, "carries") + _f(r, "targets")
        if amt > 0:
            recent_game[pid] = amt
    state.league.recent[team].append(recent_game)


def _update_qb_attempt_shares(
    gid: int, team: str, inputs: _Stage2Inputs, state: _Stage2State
) -> None:
    team_qb = state.team_qb
    for qid in team_qb[team]:
        team_qb[team][qid] *= QB_TEAM_DECAY
    state.team_qb_total[team] *= QB_TEAM_DECAY
    for r in inputs.logs_by.get((gid, team), []):
        if normalize_position(r.get("position")) == "QB":
            team_qb[team][int(r["player_id"])] += _f(r, "pass_attempts")  # type: ignore[call-overload]
            state.team_qb_total[team] += _f(r, "pass_attempts")


def _update_defense_and_style(
    gid: int, team: str, opp: str, inputs: _Stage2Inputs, state: _Stage2State
) -> None:
    d = state.defenses[opp]
    d.decay(TEAM_DECAY)
    d.games += 1.0
    opp_logs = inputs.logs_by.get((gid, team), [])
    d.pass_yds += sum(_f(r, "pass_yards") for r in opp_logs)
    d.rush_yds += sum(_f(r, "rush_yards") for r in opp_logs)
    d.rec_yds += sum(
        _f(r, "rec_yards")
        for r in opp_logs
        if normalize_position(r.get("position")) in ("WR", "TE")
    )
    obs = inputs.team_style_obs.get((gid, team))
    if obs is not None:
        s = state.styles[team]
        s.decay(TEAM_DECAY)
        s.games += 1.0
        s.plays += obs[0]
        s.dropbacks += obs[1]


def _update_league(gid: int, sides: _Sides, inputs: _Stage2Inputs, state: _Stage2State) -> None:
    league = state.league
    for team, _opp, _h in sides:
        league.games += 1.0
        league.pass_yds += sum(_f(r, "pass_yards") for r in inputs.logs_by.get((gid, team), []))
        league.rush_yds += sum(_f(r, "rush_yards") for r in inputs.logs_by.get((gid, team), []))
        league.rec_yds += sum(
            _f(r, "rec_yards")
            for r in inputs.logs_by.get((gid, team), [])
            if normalize_position(r.get("position")) in ("WR", "TE")
        )


def _update_after_game(gid: int, sides: _Sides, inputs: _Stage2Inputs, state: _Stage2State) -> None:
    """Fold a played game into the decayed state (strictly after its pre-game rows)."""
    for team, opp, _h in sides:
        if (gid, team) not in inputs.logs_by:
            continue
        _update_team_players(gid, team, inputs, state)
        _update_qb_attempt_shares(gid, team, inputs, state)
        _update_defense_and_style(gid, team, opp, inputs, state)
    _update_league(gid, sides, inputs, state)


def _stage2_frame(out: list[dict[str, object]]) -> pl.DataFrame:
    schema: dict[str, pl.DataType | type[pl.DataType]] = {
        "game_id": pl.Int64,
        "event_seq": pl.Int32,
        "season": pl.Int32,
        "season_type": pl.Utf8,
        "week": pl.Int16,
        "start_time_utc": pl.Datetime("us", "UTC"),
        "game_state": pl.Utf8,
        "team": pl.Utf8,
        "opponent": pl.Utf8,
        "player_id": pl.Int64,
        "player_name": pl.Utf8,
        "position": pl.Utf8,
        **{c: pl.Float64 for c in STAGE2_PLAYER_FEATURE_COLUMNS},
        **{c: pl.Float64 for c in STAGE2_TARGET_COLUMNS},
    }
    for c in (
        "is_home_flag",
        "pos_is_qb",
        "pos_is_rb",
        "pos_is_wr",
        "pos_is_te",
        "p_active_is_imputed",
        "ngs_is_imputed",
        "is_debut_flag",
        "career_games_pre",
    ):
        schema[c] = pl.Int32
    frame = pl.DataFrame(out, schema=schema)
    cols = [*STAGE2_IDENTIFIER_COLUMNS, *STAGE2_PLAYER_FEATURE_COLUMNS, *STAGE2_TARGET_COLUMNS]
    return frame.select(cols).sort("start_time_utc", "event_seq", "game_id", "team", "player_id")


def build_football_stage2_features(
    games_df: pl.DataFrame,
    player_logs: pl.DataFrame,
    team_logs: pl.DataFrame,
    *,
    availability: pl.DataFrame | None = None,
    draft_picks: pl.DataFrame | None = None,
    stage1_df: pl.DataFrame | None = None,
    as_of_time_utc: datetime | None = None,
    starting_qbs: pl.DataFrame | None = None,
    environment: pl.DataFrame | None = None,
    player_micro: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Build the Stage 2 Gold matrix (`identifiers + STAGE2_PLAYER_FEATURE_COLUMNS + targets`)."""
    inputs = _prepare_inputs(
        player_logs,
        team_logs,
        availability,
        draft_picks,
        stage1_df,
        starting_qbs,
        environment,
        player_micro,
    )
    state = _Stage2State()
    out: list[dict[str, object]] = []
    ordered = games_df.sort("start_time_utc", "event_seq", "game_id")

    for g in ordered.iter_rows(named=True):
        gid = int(g["game_id"])
        kickoff: datetime = g["start_time_utc"]
        cutoff = kickoff - timedelta(minutes=CUTOFF_MINUTES)
        if as_of_time_utc is not None:
            cutoff = min(cutoff, as_of_time_utc)
        sides: _Sides = (
            (str(g["home_team"]), str(g["away_team"]), True),
            (str(g["away_team"]), str(g["home_team"]), False),
        )
        played = [(gid, t) in inputs.logs_by for t, _, _ in sides]
        out.extend(_emit_pregame_rows(g, gid, cutoff, sides, inputs, state))
        if any(played):
            _update_after_game(gid, sides, inputs, state)

    return _stage2_frame(out)
