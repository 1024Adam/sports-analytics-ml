"""Pre-match confidence warnings and market-odds resolution for the soccer predictor."""

from __future__ import annotations

from datetime import date

import polars as pl

from sports_ml.core.data.concurrency import LoadOnceCache, ambient_provider_slot
from sports_ml.sports.soccer.features.goalkeeper import (
    GK_SHRINKAGE_K,
    resolve_team_starting_gk_features,
)
from sports_ml.sports.soccer.features.team import SOCCER_TEAM_SHRINKAGE_K
from sports_ml.sports.soccer.ingestion.odds import fetch_espn_epl_date_odds

MarketOdds = tuple[
    float | None, float | None, float | None, float | None, float | None, float | None
]

_NO_MARKET_ODDS: MarketOdds = (None, None, None, None, None, None)


def collect_confidence_warnings(
    team_feat_df: pl.DataFrame,
    gk_feat_df: pl.DataFrame,
    squad_df: pl.DataFrame | None,
    home_code: str,
    away_code: str,
    home_lineup_status: str,
    away_lineup_status: str,
    home_doubtful_ids: list[int],
    away_doubtful_ids: list[int],
) -> tuple[list[str], str | None, bool]:
    """Return `(warnings, latest Silver match date, has_understat_xg)` for a matchup."""
    warnings: list[str] = []
    latest_date_str: str | None = None
    has_understat = True

    if not team_feat_df.is_empty():
        date_col = "match_date" if "match_date" in team_feat_df.columns else "game_date"
        max_d = team_feat_df[date_col].max()
        if max_d is not None:
            latest_date_str = str(max_d)[:10]

        for t_code in (home_code, away_code):
            t_rows = team_feat_df.filter(pl.col("team") == t_code)
            if not t_rows.is_empty():
                last_row = t_rows.row(-1, named=True)
                if not bool(last_row.get("has_understat_xg", True)):
                    has_understat = False
                    warnings.append(
                        f"{t_code}: Understat xG/PPDA not yet published for most recent match "
                        "(using shot-based fallback)."
                    )
                if bool(last_row.get("is_promoted_team", False)):
                    warnings.append(
                        f"{t_code}: Promoted EFL Championship club prior applied "
                        "(promoted_team_rating=1390.0)."
                    )
                prior_n = int(last_row.get("team_prior_matches_n", 0))
                if prior_n < SOCCER_TEAM_SHRINKAGE_K:
                    warnings.append(
                        f"{t_code}: Early-season team sample "
                        f"(n={prior_n} < k={int(SOCCER_TEAM_SHRINKAGE_K)}); "
                        "Bayesian prior shrinkage active."
                    )

    if home_lineup_status != "CONFIRMED_OFFICIAL_XI":
        warnings.append(
            f"{home_code}: Starting XI not yet officially confirmed ({home_lineup_status})."
        )
    if away_lineup_status != "CONFIRMED_OFFICIAL_XI":
        warnings.append(
            f"{away_code}: Starting XI not yet officially confirmed ({away_lineup_status})."
        )

    if squad_df is not None and not squad_df.is_empty():
        for t_code, d_ids in ((home_code, home_doubtful_ids), (away_code, away_doubtful_ids)):
            if d_ids:
                d_names = (
                    squad_df.filter(pl.col("player_id").is_in(d_ids))["web_name"].to_list()
                    if "web_name" in squad_df.columns
                    else [str(i) for i in d_ids]
                )
                warnings.append(
                    f"{t_code}: Doubtful squad players (<100% chance of playing): "
                    f"{', '.join(d_names[:4])}."
                )

    if not gk_feat_df.is_empty():
        starters = resolve_team_starting_gk_features(gk_feat_df)
        for t_code in (home_code, away_code):
            g_rows = starters.filter(pl.col("team") == t_code)
            if not g_rows.is_empty():
                last_g = g_rows.row(-1, named=True)
                g_n = int(last_g.get("gk_prior_matches_n", 0))
                if g_n < GK_SHRINKAGE_K:
                    warnings.append(
                        f"{t_code}: Starting GK has low sample size "
                        f"(n={g_n} < k={int(GK_SHRINKAGE_K)}); shrunk toward league mean."
                    )

    return warnings, latest_date_str, has_understat


def _opt_float(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) else None


def resolve_matchup_market_odds(
    p_row: dict[str, object],
    home_code: str,
    away_code: str,
    match_date: date,
    *,
    offline: bool,
    live_odds_cache: LoadOnceCache[date, pl.DataFrame],
) -> MarketOdds:
    """Resolve evaluation-only de-vigged `1X2` market probabilities and decimal odds."""
    raw_ph = p_row.get("market_prob_home")
    raw_pd = p_row.get("market_prob_draw")
    raw_pa = p_row.get("market_prob_away")
    if (
        isinstance(raw_ph, (int, float))
        and isinstance(raw_pd, (int, float))
        and isinstance(raw_pa, (int, float))
    ):
        return (
            float(raw_ph),
            float(raw_pd),
            float(raw_pa),
            _opt_float(p_row.get("market_home_decimal_odds")),
            _opt_float(p_row.get("market_draw_decimal_odds")),
            _opt_float(p_row.get("market_away_decimal_odds")),
        )

    if offline:
        return _NO_MARKET_ODDS

    def load_day_odds() -> pl.DataFrame:
        with ambient_provider_slot("odds"):
            return fetch_espn_epl_date_odds(match_date, offline=False)

    day_odds = live_odds_cache.get_or_load(match_date, load_day_odds)
    if day_odds.is_empty():
        return _NO_MARKET_ODDS

    matched = day_odds.filter(
        (pl.col("home_team") == home_code) & (pl.col("away_team") == away_code)
    )
    if matched.is_empty():
        return _NO_MARKET_ODDS

    r = matched.row(-1, named=True)
    # Live rows are only checked for None (not numeric type), as before.
    return (
        float(r["market_prob_home"]) if r.get("market_prob_home") is not None else None,
        float(r["market_prob_draw"]) if r.get("market_prob_draw") is not None else None,
        float(r["market_prob_away"]) if r.get("market_prob_away") is not None else None,
        float(r["market_home_decimal_odds"])
        if r.get("market_home_decimal_odds") is not None
        else None,
        float(r["market_draw_decimal_odds"])
        if r.get("market_draw_decimal_odds") is not None
        else None,
        float(r["market_away_decimal_odds"])
        if r.get("market_away_decimal_odds") is not None
        else None,
    )
