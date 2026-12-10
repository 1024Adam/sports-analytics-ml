"""Pre-prediction input resolution, confidence warnings, and ledger I/O for hockey matchups."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import polars as pl

from sports_ml.config import Settings
from sports_ml.core.data.cache import read_cached_json
from sports_ml.core.data.concurrency import LoadOnceCache, active_budget
from sports_ml.core.features.ratings import compute_elo_win_probability
from sports_ml.core.modeling.evaluation import BenchmarkComparisonReport, compare_against_baselines
from sports_ml.core.modeling.ledger import select_team_games
from sports_ml.core.modeling.predictor import append_ledger_row, coalesce_right_columns
from sports_ml.core.modeling.registry import ModelMetadata
from sports_ml.sports.hockey.features.goalie import GOALIE_SHRINKAGE_K
from sports_ml.sports.hockey.features.team import TEAM_SHRINKAGE_K
from sports_ml.sports.hockey.ingestion.lineups import fetch_dailyfaceoff_starting_goalies
from sports_ml.sports.hockey.ingestion.odds import NHLOddsIngestor
from sports_ml.sports.hockey.models.prediction_types import MatchupPrediction


def _latest_team_val(
    stage1_df: pl.DataFrame, t_code: str, col_base: str, default_val: float
) -> float:
    t_rows = stage1_df.filter((pl.col("home_team") == t_code) | (pl.col("away_team") == t_code))
    if t_rows.is_empty():
        return default_val
    last_r = t_rows.row(-1, named=True)
    side = "home" if last_r["home_team"] == t_code else "away"
    if col_base == "elo":
        val = last_r.get(f"elo_{side}_post") or last_r.get(f"elo_{side}_pre")
        return float(val) if val is not None else default_val
    val = last_r.get(f"{col_base}_{side}")
    return float(val) if val is not None else default_val


def synthesize_matchup_row_if_missing(
    stage1_df: pl.DataFrame,
    home_code: str,
    away_code: str,
    game_date: date,
) -> pl.DataFrame:
    """Synthesize a pre-game matchup feature row from each team's latest state if absent."""
    exact = stage1_df.filter(
        (pl.col("game_date") == game_date)
        & (pl.col("home_team") == home_code)
        & (pl.col("away_team") == away_code)
    )
    if not exact.is_empty():
        return exact.tail(1)

    elo_h = _latest_team_val(stage1_df, home_code, "elo", 1500.0)
    elo_a = _latest_team_val(stage1_df, away_code, "elo", 1500.0)
    elo_diff = elo_h + 35.0 - elo_a
    elo_prob = compute_elo_win_probability(elo_diff)

    xgf_h = _latest_team_val(stage1_df, home_code, "xgf_pct_5v5_w10", 0.50)
    xgf_a = _latest_team_val(stage1_df, away_code, "xgf_pct_5v5_w10", 0.50)
    cf_h = _latest_team_val(stage1_df, home_code, "cf_pct_5v5_w10", 0.50)
    cf_a = _latest_team_val(stage1_df, away_code, "cf_pct_5v5_w10", 0.50)
    gsax_h = _latest_team_val(stage1_df, home_code, "gsax_per_60_shrunk", 0.0)
    gsax_a = _latest_team_val(stage1_df, away_code, "gsax_per_60_shrunk", 0.0)
    fwd_h = _latest_team_val(stage1_df, home_code, "forward_weighted_ixg_per_60", 0.75)
    fwd_a = _latest_team_val(stage1_df, away_code, "forward_weighted_ixg_per_60", 0.75)
    def_h = _latest_team_val(stage1_df, home_code, "defense_weighted_xgd_per_60", 0.0)
    def_a = _latest_team_val(stage1_df, away_code, "defense_weighted_xgd_per_60", 0.0)

    latest_row = stage1_df.tail(1)
    synth_id = int(f"{game_date.year}029999")
    return latest_row.with_columns(
        pl.lit(synth_id, dtype=pl.Int64).alias("game_id"),
        pl.lit(synth_id, dtype=pl.Int64).alias("event_id"),
        pl.lit(game_date, dtype=pl.Date).alias("game_date"),
        pl.lit(home_code, dtype=pl.Utf8).alias("home_team"),
        pl.lit(away_code, dtype=pl.Utf8).alias("away_team"),
        pl.lit("FUT", dtype=pl.Utf8).alias("game_state"),
        pl.lit(elo_h, dtype=pl.Float64).alias("elo_home_pre"),
        pl.lit(elo_a, dtype=pl.Float64).alias("elo_away_pre"),
        pl.lit(elo_diff, dtype=pl.Float64).alias("elo_diff_pre"),
        pl.lit(elo_prob, dtype=pl.Float64).alias("elo_home_win_prob"),
        pl.lit(xgf_h, dtype=pl.Float64).alias("xgf_pct_5v5_w10_home"),
        pl.lit(xgf_a, dtype=pl.Float64).alias("xgf_pct_5v5_w10_away"),
        pl.lit(xgf_h - xgf_a, dtype=pl.Float64).alias("xgf_pct_5v5_w10_diff"),
        pl.lit(cf_h, dtype=pl.Float64).alias("cf_pct_5v5_w10_home"),
        pl.lit(cf_a, dtype=pl.Float64).alias("cf_pct_5v5_w10_away"),
        pl.lit(cf_h - cf_a, dtype=pl.Float64).alias("cf_pct_5v5_w10_diff"),
        pl.lit(gsax_h, dtype=pl.Float64).alias("gsax_per_60_shrunk_home"),
        pl.lit(gsax_a, dtype=pl.Float64).alias("gsax_per_60_shrunk_away"),
        pl.lit(gsax_h - gsax_a, dtype=pl.Float64).alias("goalie_gsax_per_60_diff"),
        pl.lit(fwd_h, dtype=pl.Float64).alias("forward_weighted_ixg_per_60_home"),
        pl.lit(fwd_a, dtype=pl.Float64).alias("forward_weighted_ixg_per_60_away"),
        pl.lit(fwd_h - fwd_a, dtype=pl.Float64).alias("forward_ixg_per_60_diff"),
        pl.lit(def_h, dtype=pl.Float64).alias("defense_weighted_xgd_per_60_home"),
        pl.lit(def_a, dtype=pl.Float64).alias("defense_weighted_xgd_per_60_away"),
        pl.lit(def_h - def_a, dtype=pl.Float64).alias("defense_xgd_per_60_diff"),
    )


def collect_confidence_warnings(
    team_feat_df: pl.DataFrame,
    goalie_feat_df: pl.DataFrame,
    home_code: str,
    away_code: str,
    home_goalie_status: str,
    away_goalie_status: str,
) -> tuple[list[str], str | None, bool]:
    """Pre-prediction warnings plus the latest Silver game date and MoneyPuck availability."""
    warnings: list[str] = []

    if "CONFIRMED" not in home_goalie_status.upper():
        warnings.append(
            f"Home starting goalie ({home_code}) is {home_goalie_status} (not yet confirmed)."
        )
    if "CONFIRMED" not in away_goalie_status.upper():
        warnings.append(
            f"Away starting goalie ({away_code}) is {away_goalie_status} (not yet confirmed)."
        )

    latest_date_str: str | None = None
    has_mp = True
    if not team_feat_df.is_empty():
        if "game_date" in team_feat_df.columns:
            latest_date_str = str(team_feat_df["game_date"].max())
        if "has_moneypuck_xg" in team_feat_df.columns:
            matchup_latest_mp: list[bool] = []
            for t_code in (home_code, away_code):
                t_rows = team_feat_df.filter(pl.col("team") == t_code)
                if not t_rows.is_empty():
                    matchup_latest_mp.append(bool(t_rows["has_moneypuck_xg"][-1]))
            has_mp = (
                all(matchup_latest_mp)
                if matchup_latest_mp
                else bool(team_feat_df["has_moneypuck_xg"].tail(2).all())
            )
            if not has_mp:
                warnings.append(
                    "MoneyPuck xG lag detected on latest games; using NHL API fallback."
                )

        for t_code in (home_code, away_code):
            t_rows = team_feat_df.filter(pl.col("team") == t_code)
            if not t_rows.is_empty() and "team_prior_games_n" in t_rows.columns:
                n_g = int(t_rows["team_prior_games_n"][-1])
                if n_g < TEAM_SHRINKAGE_K:
                    warnings.append(
                        f"Early-season shrinkage active for {t_code} "
                        f"({n_g} prior games < k={int(TEAM_SHRINKAGE_K)}; >50% prior weight)."
                    )

    if not goalie_feat_df.is_empty():
        for t_code in (home_code, away_code):
            g_rows = goalie_feat_df.filter(pl.col("team") == t_code)
            if not g_rows.is_empty() and "goalie_prior_games_n" in g_rows.columns:
                n_starts = int(g_rows["goalie_prior_games_n"][-1])
                if n_starts < GOALIE_SHRINKAGE_K:
                    warnings.append(
                        f"Low-sample goalie shrinkage active for {t_code} starter "
                        f"({n_starts} prior starts < k={int(GOALIE_SHRINKAGE_K)})."
                    )

    return warnings, latest_date_str, has_mp


def append_to_prediction_ledger(
    settings: Settings, metadata: ModelMetadata, prediction: MatchupPrediction
) -> Path:
    """Append prediction record to `data/predictions/hockey_predictions.parquet`."""
    ledger_dir = settings.paths.predictions_dir
    ledger_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = ledger_dir / "hockey_predictions.parquet"

    new_row = pl.DataFrame(
        {
            "predicted_at_utc": [datetime.now(tz=UTC)],
            "sport": ["hockey"],
            "model_version": [metadata.model_version],
            "game_id": [int(prediction.game_id or -1)],
            "game_date": [prediction.game_date],
            "home_team": [prediction.home_team],
            "away_team": [prediction.away_team],
            "home_win_prob": [prediction.home_win_prob],
            "away_win_prob": [prediction.away_win_prob],
            "expected_home_goals": [prediction.expected_home_goals],
            "expected_away_goals": [prediction.expected_away_goals],
            "market_prob_home": [prediction.market_prob_home],
            "market_prob_away": [prediction.market_prob_away],
            "market_home_decimal_odds": [prediction.market_home_decimal_odds],
            "market_away_decimal_odds": [prediction.market_away_decimal_odds],
            "home_goalie_status": [prediction.home_goalie_status],
            "away_goalie_status": [prediction.away_goalie_status],
            "has_moneypuck_xg": [prediction.has_moneypuck_xg],
            "included_stage2_players": [prediction.player_projections is not None],
        }
    )

    append_ledger_row(ledger_path, new_row)
    return ledger_path


def resolve_matchup_market_odds(
    settings: Settings,
    live_odds_cache: LoadOnceCache[date, pl.DataFrame],
    s1_row: dict[str, object],
    home_code: str,
    away_code: str,
    game_date: date,
    *,
    offline: bool = False,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Resolve evaluation-only de-vigged market probabilities and decimal odds for a matchup."""
    raw_ph = s1_row.get("market_prob_home")
    raw_pa = s1_row.get("market_prob_away")
    raw_dh = s1_row.get("market_home_decimal_odds")
    raw_da = s1_row.get("market_away_decimal_odds")
    if isinstance(raw_ph, (int, float)) and isinstance(raw_pa, (int, float)):
        dh_val = float(raw_dh) if isinstance(raw_dh, (int, float)) else None
        da_val = float(raw_da) if isinstance(raw_da, (int, float)) else None
        return (float(raw_ph), float(raw_pa), dh_val, da_val)

    if offline:
        return (None, None, None, None)

    def load_day_odds() -> pl.DataFrame:
        # Each request inside the ingestor holds its own "odds" provider slot.
        ing = NHLOddsIngestor(cache_dir=settings.paths.raw_dir / "odds", budget=active_budget())
        espn_df = ing.fetch_espn_date_odds(game_date, offline=False)
        live_df = ing.fetch_live_odds_snapshot(offline=False)
        return (
            pl.concat([espn_df, live_df], how="vertical")
            if not espn_df.is_empty() and not live_df.is_empty()
            else (espn_df if not espn_df.is_empty() else live_df)
        )

    day_odds = live_odds_cache.get_or_load(game_date, load_day_odds)
    if day_odds.is_empty():
        return (None, None, None, None)

    matched = day_odds.filter(
        (pl.col("home_team") == home_code) & (pl.col("away_team") == away_code)
    )
    if matched.is_empty():
        return (None, None, None, None)

    r = matched.row(-1, named=True)
    return (
        float(r["market_prob_home"]) if r.get("market_prob_home") is not None else None,
        float(r["market_prob_away"]) if r.get("market_prob_away") is not None else None,
        float(r["market_home_decimal_odds"])
        if r.get("market_home_decimal_odds") is not None
        else None,
        float(r["market_away_decimal_odds"])
        if r.get("market_away_decimal_odds") is not None
        else None,
    )


def resolve_matchup_goalie_statuses(
    settings: Settings,
    game_id_val: int | None,
    game_date: date,
    home_code: str,
    away_code: str,
    goalie_feat_df: pl.DataFrame,
    *,
    home_goalie_status_override: str | None = None,
    away_goalie_status_override: str | None = None,
    offline: bool = False,
) -> tuple[str, str]:
    """Resolve starting goalie confirmation statuses via Tier 1 & Tier 2 waterfall."""
    if home_goalie_status_override and away_goalie_status_override:
        return home_goalie_status_override, away_goalie_status_override

    h_status = home_goalie_status_override or "PROJECTED_HEURISTIC"
    a_status = away_goalie_status_override or "PROJECTED_HEURISTIC"

    # Tier 1a: Check if starter is already recorded in Silver goalie_game_logs for this game_id
    if game_id_val is not None and not goalie_feat_df.is_empty():
        g_ev_col = "game_id" if "game_id" in goalie_feat_df.columns else "event_id"
        game_goalies = goalie_feat_df.filter(
            (pl.col(g_ev_col) == game_id_val) & pl.col("is_starter")
        )
        if not game_goalies.is_empty():
            teams_with_starter = set(game_goalies["team"].to_list())
            if home_code in teams_with_starter and not home_goalie_status_override:
                h_status = "CONFIRMED_NHL_OFFICIAL"
            if away_code in teams_with_starter and not away_goalie_status_override:
                a_status = "CONFIRMED_NHL_OFFICIAL"

    if "CONFIRMED" in h_status and "CONFIRMED" in a_status:
        return h_status, a_status

    # Tier 1b: Check cached raw boxscore JSON if present on disk
    if game_id_val is not None:
        box_path = settings.paths.raw_dir / "nhl_api" / "boxscores" / f"{game_id_val}.json.gz"
        box_payload = read_cached_json(box_path)
        if isinstance(box_payload, dict):
            pbg = box_payload.get("playerByGameStats") or {}
            if (pbg.get("homeTeam") or {}).get("goalies") and not home_goalie_status_override:
                h_status = "CONFIRMED_NHL_OFFICIAL"
            if (pbg.get("awayTeam") or {}).get("goalies") and not away_goalie_status_override:
                a_status = "CONFIRMED_NHL_OFFICIAL"

    if "CONFIRMED" in h_status and "CONFIRMED" in a_status:
        return h_status, a_status

    # Tier 2: Query DailyFaceoff morning-skate feed for target date when online
    if not offline:
        df_starters = fetch_dailyfaceoff_starting_goalies(game_date)
        for code_side, is_home_side in ((home_code, True), (away_code, False)):
            curr_st = h_status if is_home_side else a_status
            if "CONFIRMED" in curr_st:
                continue
            entry = df_starters.get(code_side)
            if entry is not None:
                raw_strength = str(entry.get("goalie_status", "Expected")).upper()
                mapped = (
                    "CONFIRMED_MORNING_SKATE"
                    if "CONFIRM" in raw_strength
                    else "EXPECTED_MORNING_SKATE"
                )
                if is_home_side and not home_goalie_status_override:
                    h_status = mapped
                elif not is_home_side and not away_goalie_status_override:
                    a_status = mapped

    return h_status, a_status


def load_hockey_scored_games(
    settings: Settings,
    *,
    team: str | None = None,
    last_games: int | None = None,
) -> pl.DataFrame:
    """Join eligible hockey rows and apply the optional team/recent-game selection."""
    ledger_path = settings.paths.predictions_dir / "hockey_predictions.parquet"
    games_path = settings.paths.silver_dir / "hockey" / "games.parquet"
    if not ledger_path.exists():
        raise FileNotFoundError(
            f"Prediction ledger not found at '{ledger_path}'. Run 'sports-ml predict' first."
        )
    if not games_path.exists():
        raise FileNotFoundError(f"Silver games table not found at '{games_path}'.")

    ledger_df = pl.read_parquet(ledger_path).unique(
        subset=["game_date", "home_team", "away_team"], keep="last"
    )
    raw_games = pl.read_parquet(games_path).filter(
        (pl.col("game_state") == "FINAL") & pl.col("home_win").is_not_null()
    )
    sel_cols = ["game_date", "home_team", "away_team", "home_win"]
    if "start_time_utc" in raw_games.columns and "start_time_utc" not in ledger_df.columns:
        sel_cols.append("start_time_utc")
    for m_col in ("market_prob_home", "market_home_decimal_odds", "market_away_decimal_odds"):
        if m_col in raw_games.columns:
            sel_cols.append(m_col)
    completed_games = raw_games.select(sel_cols)

    joined = ledger_df.join(
        completed_games, on=["game_date", "home_team", "away_team"], how="inner"
    )
    joined = coalesce_right_columns(
        joined, ("market_prob_home", "market_home_decimal_odds", "market_away_decimal_odds")
    )
    if "away_win_prob" not in joined.columns and "home_win_prob" in joined.columns:
        joined = joined.with_columns((1.0 - pl.col("home_win_prob")).alias("away_win_prob"))
    return select_team_games(
        joined,
        team=team,
        last_games=last_games,
        date_col="game_date",
        home_col="home_team",
        away_col="away_team",
        sort_cols=("game_id",) if "game_id" in joined.columns else (),
    )


def score_prediction_ledger(
    settings: Settings,
    *,
    team: str | None = None,
    last_games: int | None = None,
) -> BenchmarkComparisonReport:
    """Score exactly the eligible selected hockey ledger rows."""
    joined = load_hockey_scored_games(settings, team=team, last_games=last_games)
    if joined.is_empty():
        raise ValueError("No predictions in the ledger match completed FINAL games yet.")

    probs = np.asarray(joined["home_win_prob"].to_numpy(), dtype=np.float64)
    y_true = np.asarray(joined["home_win"].cast(pl.Int64).to_numpy(), dtype=np.int64)

    joined = coalesce_right_columns(
        joined, ("market_prob_home", "market_home_decimal_odds", "market_away_decimal_odds")
    )
    market_probs = (
        np.asarray(joined["market_prob_home"].cast(pl.Float64).to_numpy(), dtype=np.float64)
        if "market_prob_home" in joined.columns
        else None
    )
    market_odds = (
        np.column_stack(
            [
                joined["market_home_decimal_odds"].cast(pl.Float64).to_numpy(),
                joined["market_away_decimal_odds"].cast(pl.Float64).to_numpy(),
            ]
        )
        if {"market_home_decimal_odds", "market_away_decimal_odds"}.issubset(joined.columns)
        else None
    )
    return compare_against_baselines(
        probs,
        y_true,
        market_probs=market_probs,
        market_decimal_odds=market_odds,
    )
