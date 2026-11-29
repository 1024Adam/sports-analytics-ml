"""Starting-QB resolution, QB cards, and Stage 2 QB start-probability scaling.

Split out of `models/predictor.py`. `resolved` maps `(game_id, team)` to the resolver's Tier 1
result and is filled in place by `resolve_starters`.
"""

from __future__ import annotations

from datetime import datetime
from typing import Final

import polars as pl

from sports_ml.sports.football.ingestion.lineups import (
    FootballStartingQBResolver,
    ResolvedStartingQB,
)
from sports_ml.sports.football.models.predictor_silver import SilverBundle
from sports_ml.sports.football.models.predictor_types import FootballQBCard

CONFIRMED_SOURCES: Final[frozenset[str]] = frozenset({"confirmed_starter", "depth_chart+inactives"})
PROBABLE_QB_MIN_P: Final[float] = 0.80

ResolvedStarters = dict[tuple[int, str], ResolvedStartingQB]


def resolve_starters(
    silver: SilverBundle, resolved: ResolvedStarters, as_of: datetime
) -> pl.DataFrame | None:
    """Tier 1 -> Tier 2 starter for every not-yet-final team-game (injected into Gold)."""
    if silver.availability is None or silver.availability.is_empty():
        return None
    resolver = FootballStartingQBResolver(silver.availability, silver.games)
    rows: list[dict[str, object]] = []
    pending = silver.games.filter(pl.col("game_state") != "FINAL")
    for g in pending.iter_rows(named=True):
        gid = int(g["game_id"])
        for team in (str(g["home_team"]), str(g["away_team"])):
            res = resolver.resolve_tier1(gid, team, as_of)
            resolved[(gid, team)] = res
            if res.starter_id is not None:
                rows.append({"game_id": gid, "team": team, "qb_id": res.starter_id})
    if not rows:
        return None
    return pl.DataFrame(rows, schema={"game_id": pl.Int64, "team": pl.Utf8, "qb_id": pl.Int64})


def qb_card(
    row: dict[str, object], side: str, silver: SilverBundle, resolved: ResolvedStarters
) -> FootballQBCard:
    team = str(row[f"{side}_team"])
    gid = int(row["game_id"])  # type: ignore[call-overload]
    final = str(row["game_state"]).upper() == "FINAL"
    res = resolved.get((gid, team))
    game = silver.games.filter(pl.col("game_id") == gid)
    qb_id: int | None = res.starter_id if res is not None else None
    if qb_id is None and not game.is_empty():
        raw = game[f"{side}_qb_id"][0]
        qb_id = int(raw) if raw is not None else None
    if qb_id is None:
        qb_id = silver.incumbents.get(team)
    p_starts: float | None = None
    if res is not None:
        for cand in res.candidates:
            if cand.qb_id == qb_id:
                p_starts = cand.p_starts
    imputed = bool(row.get(f"{side}_qb_is_imputed"))
    if final:
        status, p_starts = "CONFIRMED_QB", 1.0
    elif res is not None and res.source in CONFIRMED_SOURCES:
        status = "CONFIRMED_QB"
    elif res is not None and res.starter_id is not None:
        ok = (p_starts or 0.0) >= PROBABLE_QB_MIN_P
        status = "PROBABLE_QB" if ok else "QB_UNCERTAIN"
    else:
        status = "QB_UNCERTAIN" if imputed else "PROBABLE_QB"
    qb_value_raw = row.get(f"{side}_qb_value")
    return FootballQBCard(
        team=team,
        qb_id=qb_id,
        qb_name=silver.names.get(qb_id) if qb_id is not None else None,
        status=status,
        p_starts=p_starts,
        source=res.source if res is not None else ("actual" if final else "incumbent"),
        is_backup=bool(row.get(f"{side}_qb_is_backup")),
        is_debut=bool(row.get(f"{side}_qb_is_rookie_or_debut"))
        or int(row.get(f"{side}_qb_games_with_team") or 0) == 0,  # type: ignore[call-overload]
        qb_value=None if qb_value_raw is None else float(qb_value_raw),  # type: ignore[arg-type]
    )


def starting_qb_frame(resolved: ResolvedStarters, game_ids: list[int]) -> pl.DataFrame | None:
    wanted = set(game_ids)
    rows = [
        {"game_id": gid, "team": team, "qb_id": cand.qb_id}
        for (gid, team), res in resolved.items()
        if gid in wanted
        for cand in res.candidates
    ]
    if not rows:
        return None
    return pl.DataFrame(rows, schema={"game_id": pl.Int64, "team": pl.Utf8, "qb_id": pl.Int64})


def apply_qb_start_probabilities(rows: pl.DataFrame, resolved: ResolvedStarters) -> pl.DataFrame:
    """Scale each QB row's `p_active` by the resolver's `P(starts)` for that team-game."""
    probs: dict[tuple[int, str, int], float] = {}
    for (gid, team), res in resolved.items():
        for cand in res.candidates:
            probs[(gid, team, cand.qb_id)] = cand.p_starts
    if not probs:
        return rows
    qb_ids_in_frame: dict[tuple[int, str], set[int]] = {}
    for r in rows.filter(pl.col("position") == "QB").iter_rows(named=True):
        qb_ids_in_frame.setdefault((int(r["game_id"]), str(r["team"])), set()).add(
            int(r["player_id"])
        )
    gid_col, team_col, pid_col, pos_col, act_col = (
        rows["game_id"].to_list(),
        rows["team"].to_list(),
        rows["player_id"].to_list(),
        rows["position"].to_list(),
        rows["p_active"].to_list(),
    )
    adjusted = list(act_col)
    for i, (gid, team, pid, pos) in enumerate(
        zip(gid_col, team_col, pid_col, pos_col, strict=True)
    ):
        if pos != "QB":
            continue
        known = qb_ids_in_frame.get((int(gid), str(team)), set())
        if not any((int(gid), str(team), q) in probs for q in known):
            continue
        adjusted[i] = float(act_col[i]) * probs.get((int(gid), str(team), int(pid)), 0.0)
    return rows.with_columns(pl.Series("p_active", adjusted, dtype=pl.Float64))
