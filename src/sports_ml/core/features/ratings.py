"""Dynamic pairwise Elo and multi-entrant skill rating engines (`core/features/ratings.py`).

Records pre-event ratings strictly before applying post-event updates.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import polars as pl
from pydantic import BaseModel, ConfigDict

from sports_ml.core.contracts import StarterModifierHook, VenueModifierHook
from sports_ml.core.features.temporal import sort_events_chronologically


class EloConfig(BaseModel):
    """Configuration for pairwise Elo rating updates.

    Supports both binary head-to-head sports (NHL, MLB) and 3-way (`1X2`) match
    sports with draws and promotion/relegation (EPL Soccer).
    """

    model_config = ConfigDict(frozen=True)

    base_rating: float = 1500.0
    home_field_advantage: float = 24.0
    k_factor: float = 8.0
    shootout_winner_score: float = 0.60
    offseason_retention: float = 0.72
    use_mov_multiplier: bool = True
    draw_param: float = 0.0
    promoted_team_rating: float | None = None
    playoff_k_multiplier: float = 1.0
    mov_winner_perspective: bool = False


def compute_elo_win_probability(elo_diff: float) -> float:
    """Compute analytical logistic Elo win probability `1 / (1 + 10 ** (-elo_diff / 400))`."""
    return 1.0 / (1.0 + math.pow(10.0, -elo_diff / 400.0))


def compute_elo_1x2_probabilities(
    elo_diff: float,
    draw_param: float = 0.26,
) -> tuple[float, float, float]:
    """Compute analytical 3-way (`1X2`) Elo probabilities `(p_home, p_draw, p_away)`.

    Given logistic expected score `e_home = 1 / (1 + 10 ** (-elo_diff / 400))` and
    baseline draw parameter `nu in [0.0, 0.5)`:
        `p_draw = nu * 4.0 * e_home * (1.0 - e_home)`
        `p_home = e_home - 0.5 * p_draw`
        `p_away = (1.0 - e_home) - 0.5 * p_draw`

    Guarantees `p_home + p_draw + p_away == 1.0` and `e_home == p_home + 0.5 * p_draw`.
    """
    if not (0.0 <= draw_param < 0.5):
        raise ValueError(f"draw_param must be in [0.0, 0.5), got {draw_param}.")
    e_home = compute_elo_win_probability(elo_diff)
    p_draw = draw_param * 4.0 * e_home * (1.0 - e_home)
    p_home = e_home - 0.5 * p_draw
    p_away = (1.0 - e_home) - 0.5 * p_draw
    return (p_home, p_draw, p_away)


def compute_mov_multiplier(goal_diff: int | float, elo_diff: float) -> float:
    """Compute MOV multiplier `ln(|GoalDiff| + 1) * 2.2 / (0.001 * |elo_diff| + 2.2)`."""
    eff_diff = max(abs(float(goal_diff)), 1.0)
    return math.log(eff_diff + 1.0) * (2.2 / (0.001 * abs(elo_diff) + 2.2))


def compute_winner_perspective_mov_multiplier(
    point_diff: int | float,
    winner_elo_diff: float,
) -> float:
    """Compute `ln(|PD| + 1) * 2.2 / (0.001 * (Elo_winner - Elo_loser) + 2.2)`.

    Unlike `compute_mov_multiplier`, the sign of the winner's pre-game Elo edge is kept so
    favorites that blow out opponents are damped while upsets are amplified.
    """
    eff_diff = max(abs(float(point_diff)), 1.0)
    denom = max(0.001 * float(winner_elo_diff) + 2.2, 0.1)
    return math.log(eff_diff + 1.0) * (2.2 / denom)


class _EloColumns(NamedTuple):
    home: str
    away: str
    home_score: str
    away_score: str


@dataclass
class _EloRunState:
    ratings: dict[str, float]
    current_season: int | None = None
    has_completed_prior_season: bool = False
    season_active_entities: set[str] = field(default_factory=set)


@dataclass
class _EloOutputs:
    home_pre: list[float] = field(default_factory=list)
    away_pre: list[float] = field(default_factory=list)
    diff_pre: list[float] = field(default_factory=list)
    home_prob: list[float] = field(default_factory=list)
    draw_prob: list[float] = field(default_factory=list)
    away_prob: list[float] = field(default_factory=list)
    home_post: list[float] = field(default_factory=list)
    away_post: list[float] = field(default_factory=list)

    def to_series(self, emit_draw: bool) -> list[pl.Series]:
        out_cols = [
            pl.Series("elo_home_pre", self.home_pre, dtype=pl.Float64),
            pl.Series("elo_away_pre", self.away_pre, dtype=pl.Float64),
            pl.Series("elo_diff_pre", self.diff_pre, dtype=pl.Float64),
            pl.Series("elo_home_win_prob", self.home_prob, dtype=pl.Float64),
        ]
        if emit_draw:
            out_cols.append(pl.Series("elo_draw_prob", self.draw_prob, dtype=pl.Float64))
        out_cols.extend(
            [
                pl.Series("elo_away_win_prob", self.away_prob, dtype=pl.Float64),
                pl.Series("elo_home_post", self.home_post, dtype=pl.Float64),
                pl.Series("elo_away_post", self.away_post, dtype=pl.Float64),
            ]
        )
        return out_cols


def _empty_rating_columns(emit_draw: bool) -> list[pl.Expr]:
    empty_cols = [
        pl.lit(None, dtype=pl.Float64).alias("elo_home_pre"),
        pl.lit(None, dtype=pl.Float64).alias("elo_away_pre"),
        pl.lit(None, dtype=pl.Float64).alias("elo_diff_pre"),
        pl.lit(None, dtype=pl.Float64).alias("elo_home_win_prob"),
    ]
    if emit_draw:
        empty_cols.append(pl.lit(None, dtype=pl.Float64).alias("elo_draw_prob"))
    empty_cols.extend(
        [
            pl.lit(None, dtype=pl.Float64).alias("elo_away_win_prob"),
            pl.lit(None, dtype=pl.Float64).alias("elo_home_post"),
            pl.lit(None, dtype=pl.Float64).alias("elo_away_post"),
        ]
    )
    return empty_cols


class PairwiseEloEngine:
    """Dynamic pairwise Elo engine supporting HFA, MOV, OT/SO dampening, 1X2 draws & promotion."""

    def __init__(
        self,
        config: EloConfig | None = None,
        starter_hook: StarterModifierHook | None = None,
        venue_hook: VenueModifierHook | None = None,
    ) -> None:
        self.config = config or EloConfig()
        self.starter_hook = starter_hook
        self.venue_hook = venue_hook

    def regress_rating(self, rating: float) -> float:
        """Apply between-season regression toward `base_rating` (`0.67 * E + 0.33 * 1500`)."""
        ret = self.config.offseason_retention
        return ret * rating + (1.0 - ret) * self.config.base_rating

    def regress_ratings_offseason(
        self,
        ratings: Mapping[str, float],
        *,
        active_entities: set[str] | None = None,
    ) -> dict[str, float]:
        """Regress a dictionary of entity Elo ratings toward `base_rating` between seasons.

        If `active_entities` is provided, only entities active in the previous season are
        retained so relegated clubs that later re-promote enter at `promoted_team_rating`.
        """
        source = (
            {k: v for k, v in ratings.items() if k in active_entities}
            if active_entities is not None
            else ratings
        )
        return {entity: self.regress_rating(rating) for entity, rating in source.items()}

    def compute_ratings(
        self,
        games_df: pl.DataFrame,
        *,
        initial_ratings: Mapping[str, float] | None = None,
    ) -> pl.DataFrame:
        """Compute leak-free pre-game Elo ratings, win probabilities, and post-game updates.

        Input DataFrame must contain `start_time_utc`, `season`, `home_team` (or `home_entity`),
        `away_team` (or `away_entity`), and `event_id` (or `game_id`).
        Outcome columns (`home_goals`/`away_goals` or `home_score`/`away_score` or `home_win`)
        may be null for upcoming (`FUT`) games, in which case pre-game ratings are emitted
        without mutating post-game ratings.
        """
        sorted_df = sort_events_chronologically(games_df)
        emit_draw = self.config.draw_param > 0.0
        if sorted_df.is_empty():
            return sorted_df.with_columns(*_empty_rating_columns(emit_draw))

        columns = _EloColumns(
            home="home_team" if "home_team" in sorted_df.columns else "home_entity",
            away="away_team" if "away_team" in sorted_df.columns else "away_entity",
            home_score="home_goals" if "home_goals" in sorted_df.columns else "home_score",
            away_score="away_goals" if "away_goals" in sorted_df.columns else "away_score",
        )
        state = _EloRunState(ratings=dict(initial_ratings) if initial_ratings is not None else {})
        outputs = _EloOutputs()
        for row in sorted_df.iter_rows(named=True):
            self._rate_event(row, columns, state, outputs, emit_draw)
        return sorted_df.with_columns(*outputs.to_series(emit_draw))

    def _roll_season(self, state: _EloRunState, season_val: int) -> None:
        if state.current_season is not None and season_val != state.current_season:
            state.ratings = self.regress_ratings_offseason(
                state.ratings,
                active_entities=(
                    state.season_active_entities
                    if self.config.promoted_team_rating is not None
                    else None
                ),
            )
            state.has_completed_prior_season = True
            state.season_active_entities = set()
        state.current_season = season_val

    def _pre_event_elo_diff(
        self,
        row: Mapping[str, Any],
        event_id: int,
        home_entity: str,
        away_entity: str,
        r_home_pre: float,
        r_away_pre: float,
    ) -> float:
        starter_delta_home = float(row.get("home_starter_elo_delta") or 0.0)
        starter_delta_away = float(row.get("away_starter_elo_delta") or 0.0)
        if self.starter_hook is not None:
            starter_delta_home += self.starter_hook.get_starter_elo_delta(event_id, home_entity)
            starter_delta_away += self.starter_hook.get_starter_elo_delta(event_id, away_entity)

        venue_delta = float(row.get("venue_elo_delta") or 0.0)
        if self.venue_hook is not None:
            venue_delta += self.venue_hook.get_venue_elo_delta(event_id, home_entity, away_entity)

        is_neutral = bool(row.get("is_neutral_site", False))
        hfa = 0.0 if is_neutral else self.config.home_field_advantage

        return (
            (r_home_pre + starter_delta_home)
            + hfa
            + venue_delta
            - (r_away_pre + starter_delta_away)
        )

    def _rate_event(
        self,
        row: Mapping[str, Any],
        columns: _EloColumns,
        state: _EloRunState,
        outputs: _EloOutputs,
        emit_draw: bool,
    ) -> None:
        self._roll_season(state, int(row["season"]))

        event_id = int(row["event_id"])
        home_entity = str(row[columns.home])
        away_entity = str(row[columns.away])
        state.season_active_entities.add(home_entity)
        state.season_active_entities.add(away_entity)

        default_new_entity_rating = (
            self.config.promoted_team_rating
            if (state.has_completed_prior_season and self.config.promoted_team_rating is not None)
            else self.config.base_rating
        )

        # 1. Record strictly pre-event ratings
        ratings = state.ratings
        if home_entity not in ratings:
            ratings[home_entity] = default_new_entity_rating
        if away_entity not in ratings:
            ratings[away_entity] = default_new_entity_rating
        r_home_pre = ratings[home_entity]
        r_away_pre = ratings[away_entity]

        elo_diff = self._pre_event_elo_diff(
            row, event_id, home_entity, away_entity, r_home_pre, r_away_pre
        )
        expected_home_score = compute_elo_win_probability(elo_diff)
        if emit_draw:
            p_home, p_draw, p_away = compute_elo_1x2_probabilities(
                elo_diff, draw_param=self.config.draw_param
            )
        else:
            p_home = expected_home_score
            p_draw = 0.0
            p_away = 1.0 - p_home

        outputs.home_pre.append(r_home_pre)
        outputs.away_pre.append(r_away_pre)
        outputs.diff_pre.append(elo_diff)
        outputs.home_prob.append(p_home)
        outputs.draw_prob.append(p_draw)
        outputs.away_prob.append(p_away)

        # 2. Check if game is completed before applying post-event update
        game_state = str(row.get("game_state") or "FINAL").upper()
        h_score = row.get(columns.home_score)
        a_score = row.get(columns.away_score)
        home_win_flag = row.get("home_win")

        is_completed = game_state in {"FINAL", "OFF"} and (
            (h_score is not None and a_score is not None) or home_win_flag is not None
        )

        if not is_completed:
            outputs.home_post.append(r_home_pre)
            outputs.away_post.append(r_away_pre)
            return

        delta = self._rating_delta(
            row, elo_diff, expected_home_score, h_score, a_score, home_win_flag
        )
        r_home_post = r_home_pre + delta
        r_away_post = r_away_pre - delta

        ratings[home_entity] = r_home_post
        ratings[away_entity] = r_away_post

        outputs.home_post.append(r_home_post)
        outputs.away_post.append(r_away_post)

    def _rating_delta(
        self,
        row: Mapping[str, Any],
        elo_diff: float,
        expected_home_score: float,
        h_score: Any,
        a_score: Any,
        home_win_flag: Any,
    ) -> float:
        finish_type = str(row.get("finish_period_type") or "REG").upper()
        if h_score is not None and a_score is not None:
            h_goals = float(h_score)
            a_goals = float(a_score)
            goal_diff = abs(h_goals - a_goals)
            home_won = h_goals > a_goals
            is_tie = h_goals == a_goals
        else:
            goal_diff = 1.0
            home_won = bool(home_win_flag is not None and int(home_win_flag) == 1)
            is_tie = False

        if is_tie:
            actual_s_home = 0.5
        elif finish_type == "SO":
            actual_s_home = (
                self.config.shootout_winner_score
                if home_won
                else (1.0 - self.config.shootout_winner_score)
            )
        else:
            actual_s_home = 1.0 if home_won else 0.0

        if not self.config.use_mov_multiplier or is_tie:
            mov_mult = 1.0
        elif self.config.mov_winner_perspective:
            mov_mult = compute_winner_perspective_mov_multiplier(
                goal_diff, elo_diff if home_won else -elo_diff
            )
        else:
            mov_mult = compute_mov_multiplier(goal_diff, elo_diff)

        k_eff = self.config.k_factor * (
            self.config.playoff_k_multiplier if bool(row.get("is_playoff", False)) else 1.0
        )
        return k_eff * mov_mult * (actual_s_home - expected_home_score)


class FieldSkillConfig(BaseModel):
    """Configuration for multi-entrant field skill ratings (e.g., PGA tournaments)."""

    model_config = ConfigDict(frozen=True)

    base_skill: float = 0.0
    learning_rate: float = 0.15
    temperature: float = 1.0
    offseason_retention: float = 0.75


class MultiEntrantSkillEngine:
    """Extensible field-adjusted skill rating engine for `multi_entrant_field` events."""

    def __init__(self, config: FieldSkillConfig | None = None) -> None:
        self.config = config or FieldSkillConfig()

    def compute_ratings(
        self,
        field_df: pl.DataFrame,
        *,
        entity_col: str = "entity_id",
        performance_col: str = "strokes_gained",
    ) -> pl.DataFrame:
        """Compute leak-free pre-event skill ratings and Plackett-Luce field win probabilities."""
        sorted_df = sort_events_chronologically(field_df, extra_tiebreakers=[entity_col])
        if sorted_df.is_empty():
            return sorted_df.with_columns(
                pl.lit(None, dtype=pl.Float64).alias("skill_rating_pre"),
                pl.lit(None, dtype=pl.Float64).alias("field_win_prob"),
                pl.lit(None, dtype=pl.Float64).alias("skill_rating_post"),
            )

        skills: dict[str, float] = {}
        current_season: int | None = None

        rows = sorted_df.to_dicts()
        n_rows = len(rows)
        skill_pre_out = [0.0] * n_rows
        win_prob_out = [0.0] * n_rows
        skill_post_out = [0.0] * n_rows

        idx = 0
        while idx < n_rows:
            season_val = int(rows[idx]["season"])
            if current_season is not None and season_val != current_season:
                ret = self.config.offseason_retention
                base = self.config.base_skill
                skills = {k: ret * v + (1.0 - ret) * base for k, v in skills.items()}
            current_season = season_val

            # Group all entrants sharing the same (start_time_utc, event_seq, event_id)
            group_key = (
                rows[idx]["start_time_utc"],
                rows[idx]["event_seq"],
                rows[idx]["event_id"],
            )
            end_idx = idx + 1
            while (
                end_idx < n_rows
                and (
                    rows[end_idx]["start_time_utc"],
                    rows[end_idx]["event_seq"],
                    rows[end_idx]["event_id"],
                )
                == group_key
            ):
                end_idx += 1

            group_indices = list(range(idx, end_idx))
            group_pre = [
                skills.get(str(rows[i][entity_col]), self.config.base_skill) for i in group_indices
            ]
            max_skill = max(group_pre)
            temp = max(self.config.temperature, 1e-6)
            exp_weights = [math.exp((s - max_skill) / temp) for s in group_pre]
            total_weight = sum(exp_weights)

            for local_i, row_i in enumerate(group_indices):
                skill_pre_out[row_i] = group_pre[local_i]
                win_prob_out[row_i] = exp_weights[local_i] / total_weight

            # Update skills strictly after recording pre-event state for the entire field
            perf_vals = [rows[i].get(performance_col) for i in group_indices]
            valid_perfs = [float(v) for v in perf_vals if v is not None]
            field_mean_perf = sum(valid_perfs) / len(valid_perfs) if valid_perfs else 0.0

            lr = self.config.learning_rate
            for local_i, row_i in enumerate(group_indices):
                ent = str(rows[row_i][entity_col])
                raw_perf = rows[row_i].get(performance_col)
                if raw_perf is None:
                    skill_post_out[row_i] = group_pre[local_i]
                else:
                    rel_perf = float(raw_perf) - field_mean_perf
                    new_skill = (1.0 - lr) * group_pre[local_i] + lr * rel_perf
                    skills[ent] = new_skill
                    skill_post_out[row_i] = new_skill

            idx = end_idx

        return sorted_df.with_columns(
            pl.Series("skill_rating_pre", skill_pre_out, dtype=pl.Float64),
            pl.Series("field_win_prob", win_prob_out, dtype=pl.Float64),
            pl.Series("skill_rating_post", skill_post_out, dtype=pl.Float64),
        )
