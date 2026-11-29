"""Leak-free pre-match EPL team rolling, pressing (PPDA), and regression features.

Strictly pre-match rolling (5, 10, 19 matches) and EWMA (alpha=0.14) features for:
- Underlying Shot & Chance Quality: `npxgf_per_90`, `npxga_per_90`, `npxgd_per_90`,
  `npxgf_pct`, `xgf_per_90`, `xga_per_90`, `shots_per_90`, `sot_pct`.
- Tactical & Territorial Control: `ppda`, `opp_ppda`, `deep_completions_per_90`, `corner_share`.
- Finishing & Defensive Luck / Regression Signals: `finishing_above_xg_w10` (`GF - xGF`) and
  `defensive_ga_above_xga_w10` (`GA - xGA`).
- Schedule Congestion & Promoted Status: `rest_days`, `is_midweek_turnaround` (`rest_days <= 3`),
  `matches_last_14d`, geodesic stadium travel distance, and `is_promoted_team`.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime

import polars as pl

from sports_ml.core.features.schedule import compute_schedule_features
from sports_ml.core.features.shrinkage import bayesian_shrinkage
from sports_ml.core.features.temporal import (
    pregame_ewma,
    pregame_exposure_rate,
    pregame_rolling_mean,
    pregame_sample_count,
    sort_events_chronologically,
)
from sports_ml.core.features.temporal import pregame_share_expr as _pregame_share_expr
from sports_ml.sports.soccer.constants import get_stadium_metadata, normalize_soccer_club
from sports_ml.sports.soccer.features.team.fatigue import compute_cross_competition_fatigue_features
from sports_ml.sports.soccer.features.team.priors import (
    DEFAULT_SOCCER_EWMA_ALPHA,
    DEFAULT_SOCCER_TEAM_WINDOWS,
    PRIOR_BOX_SHOT_SHARE,
    PRIOR_DEEP_PER_90,
    PRIOR_NPXGA_PER_90,
    PRIOR_NPXGF_PER_90,
    PRIOR_OPEN_PLAY_XGA_PER_90,
    PRIOR_OPEN_PLAY_XGF_PER_90,
    PRIOR_PPDA,
    PRIOR_PROMOTED_NPXGA_PER_90,
    PRIOR_PROMOTED_NPXGF_PER_90,
    PRIOR_PROMOTED_SHARE,
    PRIOR_PROMOTED_XGA_PER_90,
    PRIOR_PROMOTED_XGF_PER_90,
    PRIOR_SET_PIECE_XGA_PER_90,
    PRIOR_SET_PIECE_XGF_PER_90,
    PRIOR_SHARE_50,
    PRIOR_SHOTS_PER_90,
    PRIOR_SOT_AGAINST_PER_90,
    PRIOR_SOT_PCT,
    PRIOR_THROUGHBALL_XGF_PER_90,
    PRIOR_XGA_PER_90,
    PRIOR_XGF_PER_90,
    SOCCER_TEAM_SHRINKAGE_K,
)
from sports_ml.sports.soccer.ingestion.non_league_fixtures import normalize_competition_type


def _ensure_soccer_team_log_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Populate optional team match-log columns with defaults so minimal fixtures work cleanly."""
    working = df
    if "match_id" in working.columns and "event_id" not in working.columns:
        working = working.with_columns(pl.col("match_id").cast(pl.Int64).alias("event_id"))
    if "match_date" in working.columns and "game_date" not in working.columns:
        working = working.with_columns(pl.col("match_date").cast(pl.Date).alias("game_date"))

    defaults: list[tuple[str, float | int, pl.DataType]] = [
        ("shots_for", 12, pl.Int16()),
        ("shots_against", 12, pl.Int16()),
        ("sot_for", 4, pl.Int16()),
        ("sot_against", 4, pl.Int16()),
        ("xgf", 1.40, pl.Float64()),
        ("xga", 1.40, pl.Float64()),
        ("npxgf", 1.30, pl.Float64()),
        ("npxga", 1.30, pl.Float64()),
        ("ppda", 11.5, pl.Float64()),
        ("opp_ppda", 11.5, pl.Float64()),
        ("deep_completions", 6, pl.Int16()),
        ("opp_deep_completions", 6, pl.Int16()),
        ("corners_for", 5, pl.Int16()),
        ("corners_against", 5, pl.Int16()),
        ("fouls_for", 11, pl.Int16()),
        ("fouls_against", 11, pl.Int16()),
        ("yellow_cards", 2, pl.Int16()),
        ("red_cards", 0, pl.Int16()),
    ]
    missing_exprs = [
        pl.lit(val, dtype=dtype).alias(col)
        for col, val, dtype in defaults
        if col not in working.columns
    ]
    return working.with_columns(missing_exprs) if missing_exprs else working


def _annotate_promoted_and_matches_14d(sorted_df: pl.DataFrame) -> pl.DataFrame:
    """Compute leak-free `is_promoted_team` and `matches_last_14d` per `(team, season)`."""
    if sorted_df.is_empty():
        return sorted_df.with_columns(
            pl.lit(False, dtype=pl.Boolean).alias("is_promoted_team"),
            pl.lit(1, dtype=pl.Int32).alias("matches_last_14d"),
            pl.lit(None, dtype=pl.Float64).alias("venue_lat"),
            pl.lit(None, dtype=pl.Float64).alias("venue_lon"),
            pl.lit("Europe/London", dtype=pl.Utf8).alias("venue_timezone"),
        )

    rows = sorted_df.to_dicts()
    n_rows = len(rows)

    promoted_out = [False] * n_rows
    matches_14d_out = [1] * n_rows
    lat_out: list[float | None] = [None] * n_rows
    lon_out: list[float | None] = [None] * n_rows
    tz_out: list[str] = ["Europe/London"] * n_rows

    current_season: int | None = None
    prev_season_teams: set[str] = set()
    active_season_teams: set[str] = set()
    has_prior_season = False

    date_hist: dict[tuple[str, int], list[date]] = {}

    for idx, row in enumerate(rows):
        season = int(row["season"])
        if current_season is not None and season != current_season:
            prev_season_teams = set(active_season_teams)
            active_season_teams = set()
            has_prior_season = True
        current_season = season

        team = normalize_soccer_club(str(row["team"]))
        opp = normalize_soccer_club(str(row.get("opponent") or ""))
        is_home = bool(row.get("is_home", True))
        active_season_teams.add(team)

        explicit_prom = row.get("is_promoted_team")
        if explicit_prom is not None:
            promoted_out[idx] = bool(explicit_prom)
        elif has_prior_season:
            promoted_out[idx] = team not in prev_season_teams
        else:
            promoted_out[idx] = False

        # Resolve stadium coordinates of the match venue (home team's stadium)
        venue_club = team if is_home else (opp or team)
        meta = get_stadium_metadata(venue_club)
        if meta is not None:
            lat_out[idx] = meta.latitude
            lon_out[idx] = meta.longitude
            tz_out[idx] = meta.timezone

        start_utc: datetime = row["start_time_utc"]
        ev_date: date = (
            row["match_date"]
            if "match_date" in row and row["match_date"] is not None
            else start_utc.date()
        )
        t_hist = date_hist.setdefault((team, season), [])
        t_hist.append(ev_date)
        matches_14d_out[idx] = sum(1 for d in t_hist if 0 <= (ev_date - d).days <= 13)

    return sorted_df.with_columns(
        pl.Series("is_promoted_team", promoted_out, dtype=pl.Boolean),
        pl.Series("matches_last_14d", matches_14d_out, dtype=pl.Int32),
        pl.Series("venue_lat", lat_out, dtype=pl.Float64),
        pl.Series("venue_lon", lon_out, dtype=pl.Float64),
        pl.Series("venue_timezone", tz_out, dtype=pl.Utf8),
    )


def _route_non_epl_logs(
    team_match_logs: pl.DataFrame, all_comp_schedule_df: pl.DataFrame | None
) -> tuple[pl.DataFrame, pl.DataFrame | None]:
    """Split non-EPL rows into the cross-competition schedule; return (EPL logs, schedule)."""
    extra_sched_rows: pl.DataFrame | None = all_comp_schedule_df
    working_logs = team_match_logs
    if "competition_type" in working_logs.columns:
        non_epl_logs = working_logs.filter(
            pl.col("competition_type").map_elements(
                normalize_competition_type, return_dtype=pl.Utf8
            )
            != "EPL"
        )
        if not non_epl_logs.is_empty():
            extra_sched_rows = (
                pl.concat([extra_sched_rows, non_epl_logs], how="diagonal_relaxed")
                if extra_sched_rows is not None and not extra_sched_rows.is_empty()
                else non_epl_logs
            )
        working_logs = working_logs.filter(
            pl.col("competition_type").map_elements(
                normalize_competition_type, return_dtype=pl.Utf8
            )
            == "EPL"
        )
    return working_logs, extra_sched_rows


def _merge_team_shot_micro(
    prepared: pl.DataFrame, team_shot_micro_logs: pl.DataFrame | None, event_col: str
) -> pl.DataFrame:
    """Left-join Understat shot-micro team columns, preferring micro values over existing ones."""
    if team_shot_micro_logs is None or team_shot_micro_logs.is_empty():
        return prepared
    sm_ev_col = "match_id" if "match_id" in team_shot_micro_logs.columns else "event_id"
    sm_cols = [
        "open_play_xgf",
        "open_play_xga",
        "set_piece_xgf",
        "set_piece_xga",
        "tied_state_npxgd_per_90",
        "box_shot_share",
        "throughball_xgf",
    ]
    avail_sm = [c for c in sm_cols if c in team_shot_micro_logs.columns]
    sm_lookup = (
        team_shot_micro_logs.with_columns(
            pl.col("team").map_elements(normalize_soccer_club, return_dtype=pl.Utf8)
        )
        .select(
            [
                pl.col(sm_ev_col).cast(pl.Int64).alias(event_col),
                pl.col("team"),
                *[pl.col(c).cast(pl.Float64).alias(f"_sm_{c}") for c in avail_sm],
            ]
        )
        .unique(subset=[event_col, "team"], keep="last")
    )
    prepared = prepared.join(sm_lookup, on=[event_col, "team"], how="left")
    for c in avail_sm:
        if c in prepared.columns:
            prepared = prepared.with_columns(
                pl.coalesce([pl.col(f"_sm_{c}"), pl.col(c).cast(pl.Float64)]).alias(c)
            )
        else:
            prepared = prepared.with_columns(pl.col(f"_sm_{c}").alias(c))
    return prepared.drop([f"_sm_{c}" for c in avail_sm])


def _fill_shot_micro_defaults(prepared: pl.DataFrame) -> pl.DataFrame:
    shot_micro_defaults: list[tuple[str, pl.Expr]] = [
        ("open_play_xgf", 0.74 * pl.col("npxgf").cast(pl.Float64)),
        ("open_play_xga", 0.74 * pl.col("npxga").cast(pl.Float64)),
        ("set_piece_xgf", 0.26 * pl.col("npxgf").cast(pl.Float64)),
        ("set_piece_xga", 0.26 * pl.col("npxga").cast(pl.Float64)),
        (
            "tied_state_npxgd_per_90",
            pl.col("npxgf").cast(pl.Float64) - pl.col("npxga").cast(pl.Float64),
        ),
        ("box_shot_share", pl.lit(PRIOR_BOX_SHOT_SHARE, dtype=pl.Float64)),
        ("throughball_xgf", 0.10 * pl.col("npxgf").cast(pl.Float64)),
    ]
    for col_name, fallback_expr in shot_micro_defaults:
        if col_name in prepared.columns:
            prepared = prepared.with_columns(
                pl.col(col_name).cast(pl.Float64).fill_null(fallback_expr).alias(col_name)
            )
        else:
            prepared = prepared.with_columns(fallback_expr.alias(col_name))
    return prepared


def _derive_match_and_prior_columns(with_sched: pl.DataFrame) -> pl.DataFrame:
    """Add per-match raw signals, promoted-aware priors, and the pre-game sample count."""
    is_prom = pl.col("is_promoted_team")
    return with_sched.with_columns(
        (pl.col("rest_days") <= 3).alias("is_midweek_turnaround"),
        (pl.col("npxgf").cast(pl.Float64) - pl.col("npxga").cast(pl.Float64)).alias("_match_npxgd"),
        (
            pl.col("npxgf").cast(pl.Float64)
            / pl.when((pl.col("npxgf") + pl.col("npxga")) > 0.0)
            .then(pl.col("npxgf") + pl.col("npxga"))
            .otherwise(0.50)
        ).alias("_match_npxgf_share"),
        (pl.col("goals_for").cast(pl.Float64) - pl.col("xgf").cast(pl.Float64)).alias(
            "_match_finishing_above_xg"
        ),
        (pl.col("goals_against").cast(pl.Float64) - pl.col("xga").cast(pl.Float64)).alias(
            "_match_ga_above_xga"
        ),
        pl.when(is_prom)
        .then(PRIOR_PROMOTED_NPXGF_PER_90)
        .otherwise(PRIOR_NPXGF_PER_90)
        .alias("_p_npxgf"),
        pl.when(is_prom)
        .then(PRIOR_PROMOTED_NPXGA_PER_90)
        .otherwise(PRIOR_NPXGA_PER_90)
        .alias("_p_npxga"),
        pl.when(is_prom)
        .then(PRIOR_PROMOTED_XGF_PER_90)
        .otherwise(PRIOR_XGF_PER_90)
        .alias("_p_xgf"),
        pl.when(is_prom)
        .then(PRIOR_PROMOTED_XGA_PER_90)
        .otherwise(PRIOR_XGA_PER_90)
        .alias("_p_xga"),
        pl.when(is_prom).then(PRIOR_PROMOTED_SHARE).otherwise(PRIOR_SHARE_50).alias("_p_share"),
        pregame_sample_count("npxgf", group_by="team").alias("team_prior_matches_n"),
    )


def _window_feature_exprs(w: int, shrinkage_k: float) -> list[pl.Expr]:
    """Shrunk pre-game rolling expressions for one window length."""
    n_w = pregame_sample_count("npxgf", group_by="team", window=w)
    r_npxgf = pregame_rolling_mean("npxgf", window=w, group_by="team")
    r_npxga = pregame_rolling_mean("npxga", window=w, group_by="team")
    r_xgf = pregame_rolling_mean("xgf", window=w, group_by="team")
    r_xga = pregame_rolling_mean("xga", window=w, group_by="team")
    r_npxgf_pct = _pregame_share_expr("npxgf", "npxga", window=w, group_by="team")
    r_shots = pregame_rolling_mean("shots_for", window=w, group_by="team")
    r_sot_against = pregame_rolling_mean("sot_against", window=w, group_by="team")
    r_sot_pct = pregame_exposure_rate(
        "sot_for", "shots_for", window=w, group_by="team", scale_factor=1.0
    )
    r_ppda = pregame_rolling_mean("ppda", window=w, group_by="team")
    r_opp_ppda = pregame_rolling_mean("opp_ppda", window=w, group_by="team")
    r_deep = pregame_rolling_mean("deep_completions", window=w, group_by="team")
    r_corner_share = _pregame_share_expr(
        "corners_for", "corners_against", window=w, group_by="team"
    )
    r_finishing = pregame_rolling_mean("_match_finishing_above_xg", window=w, group_by="team")
    r_ga_luck = pregame_rolling_mean("_match_ga_above_xga", window=w, group_by="team")
    r_op_xgf = pregame_rolling_mean("open_play_xgf", window=w, group_by="team")
    r_op_xga = pregame_rolling_mean("open_play_xga", window=w, group_by="team")
    r_sp_xgf = pregame_rolling_mean("set_piece_xgf", window=w, group_by="team")
    r_sp_xga = pregame_rolling_mean("set_piece_xga", window=w, group_by="team")
    r_tied_npxgd = pregame_rolling_mean("tied_state_npxgd_per_90", window=w, group_by="team")
    r_box_share = pregame_rolling_mean("box_shot_share", window=w, group_by="team")
    r_tb_xgf = pregame_rolling_mean("throughball_xgf", window=w, group_by="team")

    shrunk_npxgf = bayesian_shrinkage(r_npxgf, n_w, pl.col("_p_npxgf"), shrinkage_k)
    shrunk_npxga = bayesian_shrinkage(r_npxga, n_w, pl.col("_p_npxga"), shrinkage_k)
    shrunk_op_xgf = bayesian_shrinkage(r_op_xgf, n_w, PRIOR_OPEN_PLAY_XGF_PER_90, shrinkage_k)
    shrunk_op_xga = bayesian_shrinkage(r_op_xga, n_w, PRIOR_OPEN_PLAY_XGA_PER_90, shrinkage_k)
    shrunk_sp_xgf = bayesian_shrinkage(r_sp_xgf, n_w, PRIOR_SET_PIECE_XGF_PER_90, shrinkage_k)
    shrunk_sp_xga = bayesian_shrinkage(r_sp_xga, n_w, PRIOR_SET_PIECE_XGA_PER_90, shrinkage_k)

    return [
        shrunk_npxgf.alias(f"npxgf_per_90_w{w}"),
        shrunk_npxga.alias(f"npxga_per_90_w{w}"),
        (shrunk_npxgf - shrunk_npxga).alias(f"npxgd_per_90_w{w}"),
        shrunk_op_xgf.alias(f"open_play_xgf_per_90_w{w}"),
        shrunk_op_xga.alias(f"open_play_xga_per_90_w{w}"),
        (shrunk_op_xgf - shrunk_op_xga).alias(f"open_play_npxgd_per_90_w{w}"),
        shrunk_sp_xgf.alias(f"set_piece_xgf_per_90_w{w}"),
        shrunk_sp_xga.alias(f"set_piece_xga_per_90_w{w}"),
        bayesian_shrinkage(r_tied_npxgd, n_w, 0.0, shrinkage_k).alias(
            f"tied_state_npxgd_per_90_w{w}"
        ),
        bayesian_shrinkage(r_box_share, n_w, PRIOR_BOX_SHOT_SHARE, shrinkage_k).alias(
            f"box_shot_share_w{w}"
        ),
        bayesian_shrinkage(r_tb_xgf, n_w, PRIOR_THROUGHBALL_XGF_PER_90, shrinkage_k).alias(
            f"throughball_xgf_per_90_w{w}"
        ),
        bayesian_shrinkage(r_npxgf_pct, n_w, pl.col("_p_share"), shrinkage_k).alias(
            f"npxgf_pct_w{w}"
        ),
        bayesian_shrinkage(r_xgf, n_w, pl.col("_p_xgf"), shrinkage_k).alias(f"xgf_per_90_w{w}"),
        bayesian_shrinkage(r_xga, n_w, pl.col("_p_xga"), shrinkage_k).alias(f"xga_per_90_w{w}"),
        bayesian_shrinkage(r_shots, n_w, PRIOR_SHOTS_PER_90, shrinkage_k).alias(
            f"shots_per_90_w{w}"
        ),
        bayesian_shrinkage(r_sot_against, n_w, PRIOR_SOT_AGAINST_PER_90, shrinkage_k).alias(
            f"sot_against_per_90_w{w}"
        ),
        bayesian_shrinkage(r_sot_pct, n_w, PRIOR_SOT_PCT, shrinkage_k).alias(f"sot_pct_w{w}"),
        bayesian_shrinkage(r_ppda, n_w, PRIOR_PPDA, shrinkage_k).alias(f"ppda_w{w}"),
        bayesian_shrinkage(r_opp_ppda, n_w, PRIOR_PPDA, shrinkage_k).alias(f"opp_ppda_w{w}"),
        bayesian_shrinkage(r_deep, n_w, PRIOR_DEEP_PER_90, shrinkage_k).alias(
            f"deep_completions_per_90_w{w}"
        ),
        bayesian_shrinkage(r_corner_share, n_w, PRIOR_SHARE_50, shrinkage_k).alias(
            f"corner_share_w{w}"
        ),
        bayesian_shrinkage(r_finishing, n_w, 0.0, shrinkage_k).alias(f"finishing_above_xg_w{w}"),
        bayesian_shrinkage(r_ga_luck, n_w, 0.0, shrinkage_k).alias(f"defensive_ga_above_xga_w{w}"),
    ]


def _ewma_feature_exprs(ewma_alpha: float, shrinkage_k: float) -> list[pl.Expr]:
    n_tot = pl.col("team_prior_matches_n")
    raw_ewma_npxgf_share = pregame_ewma("_match_npxgf_share", alpha=ewma_alpha, group_by="team")
    raw_ewma_npxgd = pregame_ewma("_match_npxgd", alpha=ewma_alpha, group_by="team")
    return [
        bayesian_shrinkage(raw_ewma_npxgf_share, n_tot, pl.col("_p_share"), shrinkage_k).alias(
            "npxgf_pct_ewma"
        ),
        bayesian_shrinkage(
            raw_ewma_npxgd,
            n_tot,
            pl.col("_p_npxgf") - pl.col("_p_npxga"),
            shrinkage_k,
        ).alias("npxgd_per_90_ewma"),
    ]


_TEAM_INTERNAL_COLUMNS = [
    "_match_npxgd",
    "_match_npxgf_share",
    "_match_finishing_above_xg",
    "_match_ga_above_xga",
    "_p_npxgf",
    "_p_npxga",
    "_p_xgf",
    "_p_xga",
    "_p_share",
    "open_play_xgf",
    "open_play_xga",
    "set_piece_xgf",
    "set_piece_xga",
    "tied_state_npxgd_per_90",
    "box_shot_share",
    "throughball_xgf",
]


def build_soccer_team_rolling_features(
    team_match_logs: pl.DataFrame,
    *,
    all_comp_schedule_df: pl.DataFrame | None = None,
    team_shot_micro_logs: pl.DataFrame | None = None,
    windows: Sequence[int] = DEFAULT_SOCCER_TEAM_WINDOWS,
    ewma_alpha: float = DEFAULT_SOCCER_EWMA_ALPHA,
    shrinkage_k: float = SOCCER_TEAM_SHRINKAGE_K,
) -> pl.DataFrame:
    """Compute leak-free pre-match EPL team rolling, tactical (PPDA), and regression features.

    Tactical Isolation Guarantee:
    If `team_match_logs` contains non-EPL rows (`competition_type != "EPL"`), they are
    routed into the cross-competition schedule timeline and strictly filtered out before
    computing rolling `npxGF/90`, `npxGA/90`, `PPDA`, or finishing regression.
    """
    working_logs, extra_sched_rows = _route_non_epl_logs(team_match_logs, all_comp_schedule_df)

    prepared = _ensure_soccer_team_log_columns(working_logs).with_columns(
        pl.col("team").map_elements(normalize_soccer_club, return_dtype=pl.Utf8),
        pl.col("opponent").map_elements(normalize_soccer_club, return_dtype=pl.Utf8),
    )
    event_col = "match_id" if "match_id" in prepared.columns else "event_id"

    prepared = _merge_team_shot_micro(prepared, team_shot_micro_logs, event_col)
    prepared = _fill_shot_micro_defaults(prepared)

    sorted_df = sort_events_chronologically(prepared, extra_tiebreakers=["team"])
    annotated = _annotate_promoted_and_matches_14d(sorted_df)
    with_sched = compute_schedule_features(annotated, entity_col="team", date_col="game_date")
    with_sched = compute_cross_competition_fatigue_features(
        with_sched, extra_sched_rows
    ).with_columns(
        pl.col("true_all_comp_rest_days").round(0).cast(pl.Int32).alias("rest_days"),
        pl.col("all_comp_matches_last_14d").cast(pl.Int32).alias("matches_last_14d"),
    )

    with_derived = _derive_match_and_prior_columns(with_sched)

    exprs: list[pl.Expr] = []
    for w in windows:
        exprs.extend(_window_feature_exprs(w, shrinkage_k))
    exprs.extend(_ewma_feature_exprs(ewma_alpha, shrinkage_k))

    ref_w = 10 if 10 in windows else windows[0]
    result = with_derived.with_columns(exprs).with_columns(
        pl.col(f"npxgf_per_90_w{ref_w}").alias("npxgf_per_90"),
        pl.col(f"npxga_per_90_w{ref_w}").alias("npxga_per_90"),
        pl.col(f"npxgd_per_90_w{ref_w}").alias("npxgd_per_90"),
        pl.col(f"xga_per_90_w{ref_w}").alias("xga_per_90"),
        pl.col(f"sot_against_per_90_w{ref_w}").alias("sot_against_per_90"),
        pl.col(f"ppda_w{ref_w}").alias("ppda_rolling"),
        pl.col(f"opp_ppda_w{ref_w}").alias("opp_ppda_rolling"),
    )

    return result.drop(_TEAM_INTERNAL_COLUMNS)


def _compute_postmatch_team_features(team_feat: pl.DataFrame) -> pl.DataFrame:
    """Compute post-match rolling state so upcoming `FUT` fixtures inherit latest team form."""
    sorted_t = sort_events_chronologically(team_feat, extra_tiebreakers=["team"])
    w = 10
    f_npxg = (
        pl.col("npxgf").cast(pl.Float64).rolling_mean(window_size=w, min_samples=1).over("team")
    )
    a_npxg = (
        pl.col("npxga").cast(pl.Float64).rolling_mean(window_size=w, min_samples=1).over("team")
    )
    f_xg = pl.col("xgf").cast(pl.Float64).rolling_mean(window_size=w, min_samples=1).over("team")
    a_xg = pl.col("xga").cast(pl.Float64).rolling_mean(window_size=w, min_samples=1).over("team")
    n_post = (
        pl.col("npxgf")
        .is_not_null()
        .cast(pl.Int32)
        .rolling_sum(window_size=w, min_samples=1)
        .over("team")
    )
    post_npxgf = bayesian_shrinkage(f_npxg, n_post, PRIOR_NPXGF_PER_90, SOCCER_TEAM_SHRINKAGE_K)
    post_npxga = bayesian_shrinkage(a_npxg, n_post, PRIOR_NPXGA_PER_90, SOCCER_TEAM_SHRINKAGE_K)
    return sorted_t.with_columns(
        post_npxgf.alias("_post_npxgf_per_90_w10"),
        post_npxga.alias("_post_npxga_per_90_w10"),
        (post_npxgf - post_npxga).alias("_post_npxgd_per_90_w10"),
        bayesian_shrinkage(
            f_npxg / pl.when((f_npxg + a_npxg) > 0.0).then(f_npxg + a_npxg).otherwise(1.0),
            n_post,
            PRIOR_SHARE_50,
            SOCCER_TEAM_SHRINKAGE_K,
        ).alias("_post_npxgf_pct_w10"),
        bayesian_shrinkage(f_xg, n_post, PRIOR_XGF_PER_90, SOCCER_TEAM_SHRINKAGE_K).alias(
            "_post_xgf_per_90_w10"
        ),
        bayesian_shrinkage(a_xg, n_post, PRIOR_XGA_PER_90, SOCCER_TEAM_SHRINKAGE_K).alias(
            "_post_xga_per_90_w10"
        ),
    )
