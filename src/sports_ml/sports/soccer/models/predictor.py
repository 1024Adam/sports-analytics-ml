"""Unified two-stage EPL soccer matchup predictor service (`soccer/models/predictor.py`).

Exposes `SoccerMatchupPredictor.predict_matchup(..., include_players=...)` and
`predict_date(...)`, surfaces pre-match confidence warnings (unconfirmed starting XI
vs. confirmed lineup, doubtful players with `chance_of_playing < 75%`, promoted-club
early-season prior, Understat lag fallback), appends to
`data/predictions/soccer_predictions.parquet`, and scores the live prediction ledger
against completed Silver EPL matches (`1X2` RPS, Log Loss, Brier Score, ECE).
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from sports_ml.config import Settings, get_settings
from sports_ml.core.cache import resolve_cache_read_path
from sports_ml.core.registry import ModelMetadata, ModelRegistry
from sports_ml.sports.soccer.constants import normalize_soccer_club
from sports_ml.sports.soccer.features.goalkeeper import (
    GK_SHRINKAGE_K,
    resolve_team_starting_gk_features,
)
from sports_ml.sports.soccer.features.team import SOCCER_TEAM_SHRINKAGE_K
from sports_ml.sports.soccer.ingestion.fpl_api import (
    FPLAPIClient,
    parse_bootstrap_squad_df,
)
from sports_ml.sports.soccer.ingestion.lineups import (
    ResolvedSoccerTeamLineup,
    SoccerPreMatchLineupResolver,
)
from sports_ml.sports.soccer.ingestion.odds import fetch_espn_epl_date_odds
from sports_ml.sports.soccer.models.gold_features import build_and_persist_soccer_gold_features
from sports_ml.sports.soccer.models.ledger_scoring import score_soccer_prediction_ledger
from sports_ml.sports.soccer.models.matchup_row import synthesize_matchup_row_if_missing
from sports_ml.sports.soccer.models.player_projections import (
    SoccerPlayerMatchupProjections,
    project_players,
)
from sports_ml.sports.soccer.models.stage1_match import Stage1SoccerMatchModel
from sports_ml.sports.soccer.models.stage2_player import Stage2SoccerPlayerModel

__all__ = [
    "SoccerMatchupPrediction",
    "SoccerMatchupPredictor",
    "SoccerPlayerMatchupProjections",
    "build_and_persist_soccer_gold_features",
    "score_soccer_prediction_ledger",
]


class SoccerMatchupPrediction(BaseModel):
    """Structured Stage 1 (`1X2` + goals) and Stage 2 (optional) EPL matchup prediction."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    match_id: int | None = None
    match_date: date
    home_team: str
    away_team: str
    home_win_prob: float
    draw_prob: float
    away_win_prob: float
    expected_home_goals: float
    expected_away_goals: float
    market_prob_home: float | None = None
    market_prob_draw: float | None = None
    market_prob_away: float | None = None
    market_home_decimal_odds: float | None = None
    market_draw_decimal_odds: float | None = None
    market_away_decimal_odds: float | None = None
    home_lineup_status: str = "HEURISTIC_XI"
    away_lineup_status: str = "HEURISTIC_XI"
    latest_silver_match_date: str | None = None
    has_understat_xg: bool = True
    warnings: list[str] = Field(default_factory=list)
    player_projections: SoccerPlayerMatchupProjections | None = None


class SoccerMatchupPredictor:
    """Unified two-stage inference service for EPL soccer matchups."""

    def __init__(
        self,
        *,
        metadata: ModelMetadata,
        stage1_model: Stage1SoccerMatchModel,
        stage2_model: Stage2SoccerPlayerModel | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.metadata = metadata
        self.stage1_model = stage1_model
        self.stage2_model = stage2_model
        self.settings = settings or get_settings()
        self._live_odds_cache: dict[date, pl.DataFrame] = {}

    @classmethod
    def from_artifacts(
        cls,
        artifact_dir: str | Path,
        *,
        settings: Settings | None = None,
    ) -> SoccerMatchupPredictor:
        """Load a fingerprinted EPL model bundle from `artifact_dir`."""
        bundle = ModelRegistry.load_bundle(artifact_dir)
        resolved_settings = settings or get_settings(root_dir=bundle.bundle_dir.parents[2])
        return cls(
            metadata=bundle.metadata,
            stage1_model=bundle.stage1_model,
            stage2_model=bundle.stage2_model,
            settings=resolved_settings,
        )

    def _load_cached_squad_df(self) -> pl.DataFrame | None:
        bootstrap_cache = resolve_cache_read_path(
            self.settings.paths.raw_dir / "fpl_api" / "bootstrap_static.json.gz"
        )
        if bootstrap_cache is None:
            return None
        try:
            fpl_client = FPLAPIClient(cache_dir=self.settings.paths.raw_dir / "fpl_api")
            bootstrap = fpl_client.fetch_bootstrap_static(ttl_seconds=None)
            return parse_bootstrap_squad_df(bootstrap)
        except Exception:
            return None

    def _collect_confidence_warnings(
        self,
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

    def _append_to_prediction_ledger(self, pred: SoccerMatchupPrediction) -> Path:
        ledger_dir = self.settings.paths.predictions_dir
        ledger_dir.mkdir(parents=True, exist_ok=True)
        ledger_path = ledger_dir / "soccer_predictions.parquet"

        new_row = pl.DataFrame(
            {
                "predicted_at_utc": [datetime.now(tz=UTC)],
                "model_version": [self.metadata.model_version],
                "schema_sha256": [self.metadata.schema_sha256],
                "match_id": [int(pred.match_id) if pred.match_id is not None else -1],
                "match_date": [pred.match_date],
                "home_team": [pred.home_team],
                "away_team": [pred.away_team],
                "home_win_prob": [pred.home_win_prob],
                "draw_prob": [pred.draw_prob],
                "away_win_prob": [pred.away_win_prob],
                "expected_home_goals": [pred.expected_home_goals],
                "expected_away_goals": [pred.expected_away_goals],
                "market_prob_home": [pred.market_prob_home],
                "market_prob_draw": [pred.market_prob_draw],
                "market_prob_away": [pred.market_prob_away],
                "market_home_decimal_odds": [pred.market_home_decimal_odds],
                "market_draw_decimal_odds": [pred.market_draw_decimal_odds],
                "market_away_decimal_odds": [pred.market_away_decimal_odds],
                "home_lineup_status": [pred.home_lineup_status],
                "away_lineup_status": [pred.away_lineup_status],
                "included_stage2": [pred.player_projections is not None],
            }
        )
        if ledger_path.exists():
            existing = pl.read_parquet(ledger_path)
            combined = pl.concat([existing, new_row], how="diagonal_relaxed").unique(
                subset=["match_date", "home_team", "away_team", "model_version"],
                keep="last",
            )
        else:
            combined = new_row
        combined.write_parquet(ledger_path, compression="zstd")
        return ledger_path

    def _resolve_matchup_market_odds(
        self,
        p_row: dict[str, object],
        home_code: str,
        away_code: str,
        match_date: date,
        *,
        offline: bool = False,
    ) -> tuple[float | None, float | None, float | None, float | None, float | None, float | None]:
        """Resolve evaluation-only de-vigged `1X2` market probabilities and decimal odds."""
        raw_ph = p_row.get("market_prob_home")
        raw_pd = p_row.get("market_prob_draw")
        raw_pa = p_row.get("market_prob_away")
        raw_dh = p_row.get("market_home_decimal_odds")
        raw_dd = p_row.get("market_draw_decimal_odds")
        raw_da = p_row.get("market_away_decimal_odds")
        if (
            isinstance(raw_ph, (int, float))
            and isinstance(raw_pd, (int, float))
            and isinstance(raw_pa, (int, float))
        ):
            return (
                float(raw_ph),
                float(raw_pd),
                float(raw_pa),
                float(raw_dh) if isinstance(raw_dh, (int, float)) else None,
                float(raw_dd) if isinstance(raw_dd, (int, float)) else None,
                float(raw_da) if isinstance(raw_da, (int, float)) else None,
            )

        if offline:
            return (None, None, None, None, None, None)

        if match_date not in self._live_odds_cache:
            self._live_odds_cache[match_date] = fetch_espn_epl_date_odds(match_date, offline=False)

        day_odds = self._live_odds_cache[match_date]
        if day_odds.is_empty():
            return (None, None, None, None, None, None)

        matched = day_odds.filter(
            (pl.col("home_team") == home_code) & (pl.col("away_team") == away_code)
        )
        if matched.is_empty():
            return (None, None, None, None, None, None)

        r = matched.row(-1, named=True)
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

    def _resolve_lineups(
        self,
        home_code: str,
        away_code: str,
        squad_df: pl.DataFrame | None,
        stage2_df: pl.DataFrame,
        gk_feat_df: pl.DataFrame,
    ) -> tuple[ResolvedSoccerTeamLineup, ResolvedSoccerTeamLineup]:
        resolver = SoccerPreMatchLineupResolver()
        home_lineup = resolver.resolve_team_lineup(
            home_code,
            squad_df=squad_df,
            historical_outfield_logs=stage2_df if not stage2_df.is_empty() else None,
            historical_gk_logs=gk_feat_df if not gk_feat_df.is_empty() else None,
        )
        away_lineup = resolver.resolve_team_lineup(
            away_code,
            squad_df=squad_df,
            historical_outfield_logs=stage2_df if not stage2_df.is_empty() else None,
            historical_gk_logs=gk_feat_df if not gk_feat_df.is_empty() else None,
        )
        return home_lineup, away_lineup

    def _predict_stage1(
        self, matchup_row: pl.DataFrame
    ) -> tuple[pl.DataFrame, dict[str, Any], int | None, float, float, float, float, float]:
        """Validate the schema; return `(preds, row, match_id, P(H), P(D), P(A), E[Gh], E[Ga])`."""
        ModelRegistry.validate_features(
            matchup_row,
            self.metadata,
            stage=1,
            enforce_column_order=True,
        )

        s1_pred_df = self.stage1_model.predict(matchup_row)
        p_row = s1_pred_df.row(0, named=True)
        ev_col = "match_id" if "match_id" in s1_pred_df.columns else "event_id"
        match_id_val = int(p_row[ev_col]) if p_row.get(ev_col) is not None else None
        home_prob = float(p_row["home_win_prob"])
        draw_prob = float(p_row["draw_prob"])
        away_prob = float(p_row["away_win_prob"])
        exp_home_g = float(p_row["expected_home_goals"])
        exp_away_g = float(p_row["expected_away_goals"])
        return (
            s1_pred_df,
            p_row,
            match_id_val,
            home_prob,
            draw_prob,
            away_prob,
            exp_home_g,
            exp_away_g,
        )

    def predict_matchup(
        self,
        home_team: str,
        away_team: str,
        match_date: date,
        *,
        include_players: bool = False,
        offline: bool = False,
        persist_ledger: bool = True,
        _gold_bundle: tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame] | None = None,
    ) -> SoccerMatchupPrediction:
        """Predict calibrated Stage 1 `1X2` probabilities and optional Stage 2 projections."""
        _ = offline
        home_code = normalize_soccer_club(home_team)
        away_code = normalize_soccer_club(away_team)

        stage1_df, stage2_df, team_feat_df, gk_feat_df = (
            _gold_bundle
            if _gold_bundle is not None
            else build_and_persist_soccer_gold_features(self.settings)
        )
        matchup_row = synthesize_matchup_row_if_missing(stage1_df, home_code, away_code, match_date)

        squad_df = self._load_cached_squad_df()
        home_lineup, away_lineup = self._resolve_lineups(
            home_code, away_code, squad_df, stage2_df, gk_feat_df
        )

        (
            s1_pred_df,
            p_row,
            match_id_val,
            home_prob,
            draw_prob,
            away_prob,
            exp_home_g,
            exp_away_g,
        ) = self._predict_stage1(matchup_row)

        warnings, latest_silver_date, has_us = self._collect_confidence_warnings(
            team_feat_df,
            gk_feat_df,
            squad_df,
            home_code,
            away_code,
            home_lineup.lineup_status,
            away_lineup.lineup_status,
            home_lineup.doubtful_player_ids,
            away_lineup.doubtful_player_ids,
        )

        player_projections: SoccerPlayerMatchupProjections | None = None
        if include_players:
            player_projections = project_players(
                self.stage2_model,
                self.metadata,
                stage2_df=stage2_df,
                gk_feat_df=gk_feat_df,
                home_code=home_code,
                away_code=away_code,
                match_id=match_id_val,
                match_date=match_date,
                home_lineup=home_lineup,
                away_lineup=away_lineup,
                stage1_probs=(home_prob, draw_prob, away_prob),
                stage1_goals=(exp_home_g, exp_away_g),
                s1_pred_df=s1_pred_df,
            )

        (
            mkt_p_home,
            mkt_p_draw,
            mkt_p_away,
            mkt_d_home,
            mkt_d_draw,
            mkt_d_away,
        ) = self._resolve_matchup_market_odds(
            p_row,
            home_code,
            away_code,
            match_date,
            offline=offline,
        )

        pred_obj = SoccerMatchupPrediction(
            match_id=match_id_val,
            match_date=match_date,
            home_team=home_code,
            away_team=away_code,
            home_win_prob=home_prob,
            draw_prob=draw_prob,
            away_win_prob=away_prob,
            expected_home_goals=exp_home_g,
            expected_away_goals=exp_away_g,
            market_prob_home=mkt_p_home,
            market_prob_draw=mkt_p_draw,
            market_prob_away=mkt_p_away,
            market_home_decimal_odds=mkt_d_home,
            market_draw_decimal_odds=mkt_d_draw,
            market_away_decimal_odds=mkt_d_away,
            home_lineup_status=home_lineup.lineup_status,
            away_lineup_status=away_lineup.lineup_status,
            latest_silver_match_date=latest_silver_date,
            has_understat_xg=has_us,
            warnings=warnings,
            player_projections=player_projections,
        )

        if persist_ledger:
            self._append_to_prediction_ledger(pred_obj)

        return pred_obj

    def predict_date(
        self,
        match_date: date,
        *,
        include_players: bool = False,
        matchup_filter: str | None = None,
        offline: bool = False,
        persist_ledger: bool = True,
    ) -> list[SoccerMatchupPrediction]:
        """Predict all scheduled EPL matches on `match_date` (or a specific `AWAY@HOME` filter)."""
        if matchup_filter:
            cleaned = matchup_filter.upper().replace(" ", "")
            if "@" in cleaned:
                away_part, home_part = cleaned.split("@", maxsplit=1)
            elif "VS" in cleaned:
                home_part, away_part = cleaned.split("VS", maxsplit=1)
            else:
                raise ValueError(
                    f"Invalid --matchup format '{matchup_filter}'. Expected 'AWAY@HOME'."
                )
            return [
                self.predict_matchup(
                    home_team=home_part,
                    away_team=away_part,
                    match_date=match_date,
                    include_players=include_players,
                    offline=offline,
                    persist_ledger=persist_ledger,
                )
            ]

        matches_path = self.settings.paths.silver_dir / "soccer" / "matches.parquet"
        if not matches_path.exists():
            raise FileNotFoundError(
                f"Silver matches table not found at '{matches_path}'. "
                "Run 'sports-ml ingest --sport soccer' first."
            )

        matches_df = pl.read_parquet(matches_path)
        slate_df = matches_df.filter(pl.col("match_date") == match_date)
        if slate_df.is_empty():
            slate_df = matches_df.tail(1)

        gold_bundle = build_and_persist_soccer_gold_features(self.settings)
        results: list[SoccerMatchupPrediction] = []
        for row in slate_df.iter_rows(named=True):
            results.append(
                self.predict_matchup(
                    home_team=str(row["home_team"]),
                    away_team=str(row["away_team"]),
                    match_date=row["match_date"],
                    include_players=include_players,
                    offline=offline,
                    persist_ledger=persist_ledger,
                    _gold_bundle=gold_bundle,
                )
            )
        return results

    def predict_team_next_games(
        self,
        team: str,
        n_games: int = 1,
        *,
        from_date: date | None = None,
        include_players: bool = False,
        offline: bool = False,
        persist_ledger: bool = True,
    ) -> list[SoccerMatchupPrediction]:
        """Predict the next `n_games` scheduled EPL matches for `team` in chronological order."""
        if n_games < 1:
            raise ValueError(f"n_games must be >= 1, got {n_games}.")

        team_code = normalize_soccer_club(team)
        matches_path = self.settings.paths.silver_dir / "soccer" / "matches.parquet"
        if not matches_path.exists():
            raise FileNotFoundError(
                f"Silver matches table not found at '{matches_path}'. "
                "Run 'sports-ml ingest --sport soccer' first."
            )

        matches_df = pl.read_parquet(matches_path).sort(
            ["match_date", "start_time_utc", "match_id"]
        )
        team_matches_df = matches_df.filter(
            (pl.col("home_team") == team_code) | (pl.col("away_team") == team_code)
        )
        if team_matches_df.is_empty():
            raise ValueError(f"No scheduled matches found in Silver table for team '{team_code}'.")

        if from_date is not None:
            on_or_after = team_matches_df.filter(pl.col("match_date") >= from_date)
            if on_or_after.is_empty():
                raise ValueError(
                    f"No scheduled matches found for team '{team_code}' on or after "
                    f"{from_date.isoformat()}."
                )
            target_df = on_or_after.head(n_games)
        else:
            today_utc = datetime.now(tz=UTC).date()
            fut_matches = team_matches_df.filter(pl.col("game_state") != "FINAL")
            fut_upcoming = fut_matches.filter(pl.col("match_date") >= today_utc)
            if not fut_upcoming.is_empty():
                target_df = fut_upcoming.head(n_games)
            elif not fut_matches.is_empty():
                target_df = fut_matches.head(n_games)
            else:
                target_df = team_matches_df.tail(n_games)

        gold_bundle = build_and_persist_soccer_gold_features(self.settings)
        results: list[SoccerMatchupPrediction] = []
        for row in target_df.iter_rows(named=True):
            results.append(
                self.predict_matchup(
                    home_team=str(row["home_team"]),
                    away_team=str(row["away_team"]),
                    match_date=row["match_date"],
                    include_players=include_players,
                    offline=offline,
                    persist_ledger=persist_ledger,
                    _gold_bundle=gold_bundle,
                )
            )
        return results
