"""Pre-game confidence warnings and Stage 2 player projection for the football predictor.

Split out of `models/predictor/predictor.py`.
"""

from __future__ import annotations

from datetime import datetime
from typing import Final

import polars as pl

from sports_ml.sports.football.features.environment import build_environment_features
from sports_ml.sports.football.features.pipeline import strip_forbidden_columns
from sports_ml.sports.football.features.player import build_football_stage2_features
from sports_ml.sports.football.models.predictor.qb import (
    ResolvedStarters,
    apply_qb_start_probabilities,
    starting_qb_frame,
)
from sports_ml.sports.football.models.predictor.silver import SilverBundle
from sports_ml.sports.football.models.predictor.types import FootballQBCard
from sports_ml.sports.football.models.stage2_player import Stage2FootballPlayerModel

EARLY_SEASON_GAMES: Final[int] = 4
OUT_P_ACTIVE: Final[float] = 0.5
KEY_TARGET_SHARE: Final[float] = 0.12
KEY_CARRY_SHARE: Final[float] = 0.30
KEY_PASS_SHARE: Final[float] = 0.50


def build_warnings(
    row: dict[str, object],
    cards: tuple[FootballQBCard, FootballQBCard],
    *,
    include_players: bool,
    player_rows_available: bool,
    key_player_out: bool,
) -> list[str]:
    out: list[str] = []
    statuses = {c.status for c in cards}
    for code in ("QB_UNCERTAIN", "PROBABLE_QB", "CONFIRMED_QB"):
        if code in statuses:
            out.append(code)
            break
    if any(c.is_backup for c in cards):
        out.append("BACKUP_QB")
    early = min(
        int(row.get("home_games_played_pre") or 0),  # type: ignore[call-overload]
        int(row.get("away_games_played_pre") or 0),  # type: ignore[call-overload]
    )
    if early < EARLY_SEASON_GAMES:
        out.append("EARLY_SEASON_SHRINKAGE")
    if any(c.is_debut for c in cards):
        out.append("DEBUT_OR_NEW_QB_PRIOR")
    if bool(row.get("is_neutral_site")) or bool(row.get("is_international")):
        out.append("NEUTRAL_OR_INTERNATIONAL_SITE")
    if key_player_out:
        out.append("KEY_OFFENSIVE_PLAYER_OUT")
    if include_players and not player_rows_available:
        out.append("STAGE1_ONLY_NO_PLAYER_DATA")
    return out


def stage2_projection(
    model: Stage2FootballPlayerModel | None,
    silver: SilverBundle,
    resolved: ResolvedStarters,
    *,
    gold: pl.DataFrame,
    preds: pl.DataFrame,
    game_ids: list[int],
    as_of_time_utc: datetime | None,
) -> tuple[pl.DataFrame | None, set[tuple[int, str]]]:
    """Stage 2 projections for `game_ids` plus the `(game_id, team)` pairs with a key player out."""
    if (
        model is None
        or not model.is_fitted
        or silver.player_logs is None
        or silver.player_logs.is_empty()
    ):
        return None, set()
    # Dropping the target games' realized participants makes them behave as upcoming games.
    logs = silver.player_logs.filter(~pl.col("game_id").is_in(game_ids))
    rows = build_football_stage2_features(
        silver.games,
        logs,
        silver.team_logs,
        availability=silver.availability,
        draft_picks=silver.draft_picks,
        stage1_df=gold,
        as_of_time_utc=as_of_time_utc,
        starting_qbs=starting_qb_frame(resolved, game_ids),
        player_micro=silver.player_micro,
        environment=build_environment_features(
            strip_forbidden_columns(silver.games), silver.weather
        ),
    ).filter(pl.col("game_id").is_in(game_ids))
    if rows.is_empty():
        return None, set()

    key_out = {
        (int(r["game_id"]), str(r["team"]))
        for r in rows.filter(
            (pl.col("p_active") < OUT_P_ACTIVE)
            & (
                (pl.col("target_share") >= KEY_TARGET_SHARE)
                | (pl.col("carry_share") >= KEY_CARRY_SHARE)
                | ((pl.col("position") == "QB") & (pl.col("pass_att_share") >= KEY_PASS_SHARE))
            )
        ).iter_rows(named=True)
    }
    rows = apply_qb_start_probabilities(rows, resolved)
    proj = model.predict(rows, preds).with_columns(
        pl.when(pl.col("player_name").fill_null("") == "")
        .then(
            pl.col("player_id").map_elements(
                lambda pid: silver.names.get(int(pid)) or f"Player {int(pid)}",
                return_dtype=pl.Utf8,
            )
        )
        .otherwise(pl.col("player_name"))
        .alias("player_name")
    )
    return proj, key_out
