"""Golden digests for football predictor entry points and error branches (Phase 6 guard)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest

from sports_ml.config import get_settings
from sports_ml.sports.football.features import (
    build_and_persist_football_gold_features,
    build_and_persist_football_stage2_features,
)
from sports_ml.sports.football.models import (
    FootballMatchupPredictor,
    score_football_prediction_ledger,
    train_football_stage1_bundle,
)
from sports_ml.sports.football.models.predictor import parse_matchup
from tests.fixtures.football.golden_helpers import (
    build_predictor,
    clear_ledgers,
    plain,
    read_ledgers,
)
from tests.fixtures.football.synthetic import build_synthetic_silver, write_synthetic_silver
from tests.golden.digest import digest


@pytest.fixture(scope="module")
def seeded_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("football_predictor_paths_golden")
    write_synthetic_silver(root, build_synthetic_silver(future_weeks=1))
    settings = get_settings(root_dir=root)
    gold = build_and_persist_football_gold_features(settings)
    stage2 = build_and_persist_football_stage2_features(settings, stage1_df=gold)
    train_football_stage1_bundle(
        gold, settings.paths.artifacts_dir, model_version="t1", stage2_df=stage2
    )
    return root


def _upcoming(predictor: FootballMatchupPredictor) -> tuple[int, int]:
    upcoming = predictor.upcoming_week()
    assert upcoming is not None
    return upcoming


def test_from_artifacts_with_and_without_as_of(seeded_root: Path) -> None:
    latest = get_settings(root_dir=seeded_root).paths.artifacts_dir / "football" / "latest"
    as_of = datetime(2030, 1, 1, tzinfo=UTC)
    explicit = FootballMatchupPredictor.from_artifacts(
        latest, settings=get_settings(root_dir=seeded_root), as_of_time_utc=as_of
    )
    default = FootballMatchupPredictor.from_artifacts(latest)
    expected_artifacts = get_settings(root_dir=seeded_root).paths.artifacts_dir
    summary = [
        [
            type(p).__name__,
            p.metadata.model_version,
            type(p.stage1_model).__name__,
            type(p.stage2_model).__name__,
            p.as_of_time_utc,
            p.settings.paths.artifacts_dir == expected_artifacts,
            p._silver is None,
            p._gold is None,
            p._resolved,
        ]
        for p in (explicit, default)
    ]
    assert digest(summary) == "920d9b6ee4655348"


def test_predict_week_matchup_filter_and_parse_errors(seeded_root: Path) -> None:
    predictor = build_predictor(seeded_root)
    season, week = _upcoming(predictor)
    one = predictor.predict_week(
        season, week, include_players=True, persist_ledger=False, matchup_filter="kc @ buf"
    )
    with pytest.raises(ValueError, match="No scheduled game BUF@KC"):
        predictor.predict_week(season, week, persist_ledger=False, matchup_filter="BUF@KC")
    with pytest.raises(ValueError) as bad:
        predictor.predict_week(season, week, persist_ledger=False, matchup_filter="KCBUF")
    assert str(bad.value) == "Invalid matchup format 'KCBUF'. Expected 'AWAY@HOME' (e.g., KC@BUF)."
    assert digest(plain(one)) == "0e00ec4b66da1e1f"


def test_parse_matchup_valid_and_invalid() -> None:
    parsed = [parse_matchup("KC@BUF"), parse_matchup(" kc @ buf "), parse_matchup("KC@BUF@X")]
    assert digest(parsed) == "589c607bbb6647fb"
    with pytest.raises(ValueError) as bad:
        parse_matchup("KC vs BUF")
    expected = "Invalid matchup format 'KC vs BUF'. Expected 'AWAY@HOME' (e.g., KC@BUF)."
    assert str(bad.value) == expected


def test_predict_date_all_and_filtered(seeded_root: Path) -> None:
    predictor = build_predictor(seeded_root)
    season, week = _upcoming(predictor)
    first = predictor.predict_matchup(
        season, week, "KC", "BUF", include_players=False, persist_ledger=False
    )
    whole_day = predictor.predict_date(first.game_date, include_players=True, persist_ledger=False)
    no_match = predictor.predict_date(
        first.game_date, matchup_filter="BUF@KC", persist_ledger=False
    )
    none_that_day = predictor.predict_date(date(1999, 1, 1), persist_ledger=False)
    assert predictor.predict_games([], persist_ledger=False) == []
    assert digest([plain(whole_day), no_match, none_that_day]) == "92e523bddccb6e56"


def test_predict_matchup_missing_game_and_unknown_team(seeded_root: Path) -> None:
    predictor = build_predictor(seeded_root)
    season, week = _upcoming(predictor)
    with pytest.raises(ValueError) as missing:
        predictor.predict_matchup(season, week, "BUF", "KC", persist_ledger=False)
    with pytest.raises(ValueError) as wrong_week:
        predictor.predict_matchup(season, 99, "KC", "BUF", persist_ledger=False)
    with pytest.raises(ValueError) as no_team:
        predictor.predict_team_next_games("ZZZ", persist_ledger=False)
    assert digest([str(missing.value), str(wrong_week.value), str(no_team.value)]) == (
        "b2f3055ae9b239b2"
    )


def test_predict_team_next_games_from_date_and_fallbacks(seeded_root: Path) -> None:
    predictor = build_predictor(seeded_root)
    silver_games = predictor._load_silver().games
    mid = silver_games.filter(pl.col("game_state") == "FINAL").sort("start_time_utc")["game_date"][
        20
    ]
    from_mid = predictor.predict_team_next_games(
        "KC", n_games=2, from_date=mid, include_players=True, persist_ledger=False
    )
    past_end = predictor.predict_team_next_games(
        "KC", n_games=3, from_date=date(2099, 1, 1), persist_ledger=False
    )
    zero = predictor.predict_team_next_games("kc", n_games=0, persist_ledger=False)
    assert digest([plain(from_mid), plain(past_end), plain(zero)]) == "6adf60f8583d2a95"


def test_qb_cards_and_warnings_across_all_games(seeded_root: Path) -> None:
    predictor = build_predictor(seeded_root)
    ids = sorted(int(g) for g in predictor._load_silver().games["game_id"].to_list())
    with_players = predictor.predict_games(ids, include_players=True, persist_ledger=False)
    stage1_only = predictor.predict_games(ids, persist_ledger=False)
    stage1_only_flagged = predictor.predict_games(
        ids[-3:], include_players=True, persist_ledger=False
    )
    seen = sorted({w for p in with_players + stage1_only for w in p.warnings})
    assert len(seen) >= 3
    assert (
        digest(
            [
                seen,
                [(p.game_id, p.home_qb, p.away_qb, p.warnings) for p in with_players],
                [(p.game_id, p.home_qb, p.away_qb, p.warnings) for p in stage1_only],
                plain(stage1_only_flagged),
            ]
        )
        == "57c299400e68163d"
    )


def test_ledger_appends_twice_and_scores(seeded_root: Path) -> None:
    clear_ledgers(seeded_root)
    predictor = build_predictor(seeded_root)
    season, week = _upcoming(predictor)
    final_games = predictor._load_silver().games.filter(pl.col("game_state") == "FINAL")
    last_final = final_games.sort("start_time_utc").tail(4)["game_id"].to_list()
    predictor.predict_week(season, week, include_players=True)
    predictor.predict_games(last_final, include_players=True)
    predictor.predict_games(last_final)
    ledgers = read_ledgers(seeded_root)
    score = score_football_prediction_ledger(get_settings(root_dir=seeded_root))
    clear_ledgers(seeded_root)
    assert digest([ledgers, plain(score)]) == "e4b2bf9225d04afd"
