"""Shared predictor template and Stage 1 split helpers (`core/modeling/predictor.py`,
`validation.py`)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from sports_ml.config import get_settings
from sports_ml.core.modeling.predictor import (
    BaseMatchupPredictor,
    ScheduleMatchupPredictor,
    ScheduleSpec,
    append_ledger_row,
    coalesce_right_columns,
    scheduled_start_time,
    select_next_team_games,
    split_away_home,
    split_matchup_filter,
)
from sports_ml.core.modeling.validation import (
    WalkForwardSplit,
    split_fit_and_calibration,
    split_fold_windows,
)

SPEC = ScheduleSpec(
    sport="golf",
    table="games.parquet",
    noun="rounds",
    date_col="game_date",
    sort_cols=("game_date", "start_time_utc", "game_id"),
    ingest_hint="Run 'sports-ml ingest --sport golf' first.",
)


def _schedule(today: date) -> pl.DataFrame:
    rows = [
        (1, today - timedelta(days=3), "FINAL", "AAA", "BBB"),
        (2, today - timedelta(days=1), "FINAL", "BBB", "AAA"),
        (3, today + timedelta(days=1), "FUT", "AAA", "CCC"),
        (4, today + timedelta(days=2), "FUT", "CCC", "AAA"),
        (5, today + timedelta(days=2), "FUT", "BBB", "CCC"),
    ]
    return pl.DataFrame(
        {
            "game_id": [r[0] for r in rows],
            "game_date": [r[1] for r in rows],
            "start_time_utc": [
                datetime(r[1].year, r[1].month, r[1].day, 23, tzinfo=UTC) for r in rows
            ],
            "game_state": [r[2] for r in rows],
            "home_team": [r[3] for r in rows],
            "away_team": [r[4] for r in rows],
        }
    )


@dataclass
class _Pred:
    home: str
    away: str
    day: date
    gold: Any


class _FakePredictor(ScheduleMatchupPredictor[object, object, _Pred]):
    schedule = SPEC

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.gold_builds = 0

    def _normalize_team(self, team: str) -> str:
        return team.strip().upper()

    def _build_gold_bundle(self) -> Any:
        self.gold_builds += 1
        return "GOLD"

    def _predict_one(
        self,
        *,
        home_team: str,
        away_team: str,
        day: date,
        include_players: bool,
        offline: bool,
        persist_ledger: bool,
        gold_bundle: Any | None,
    ) -> _Pred:
        return _Pred(home_team, away_team, day, gold_bundle)


@pytest.fixture
def predictor(tmp_path: Path) -> tuple[_FakePredictor, date]:
    settings = get_settings(root_dir=tmp_path)
    today = datetime.now(tz=UTC).date()
    silver = settings.paths.silver_dir / "golf"
    silver.mkdir(parents=True)
    _schedule(today).write_parquet(silver / "games.parquet")
    fake = _FakePredictor(
        metadata=object(),
        stage1_model=object(),
        settings=settings,
    )
    return fake, today


def test_base_predictor_keeps_models_and_settings(tmp_path: Path) -> None:
    settings = get_settings(root_dir=tmp_path)
    s1, s2 = object(), object()
    base: BaseMatchupPredictor[object, object] = BaseMatchupPredictor(
        metadata=object(),  # type: ignore[arg-type]
        stage1_model=s1,
        stage2_model=s2,
        settings=settings,
    )
    assert base.stage1_model is s1 and base.stage2_model is s2 and base.settings is settings


def test_kickoff_matches_exact_league_and_doubleheader_game() -> None:
    day = date(2026, 7, 14)
    early = datetime(2026, 7, 14, 17, tzinfo=UTC)
    late = datetime(2026, 7, 15, 0, 30, tzinfo=UTC)
    games = pl.DataFrame(
        {
            "game_date": [day, day, day],
            "home_team": ["AAA"] * 3,
            "away_team": ["BBB"] * 3,
            "league": ["MLB", "MLB", "NPB"],
            "event_seq": [1, 2, 2],
            "start_time_utc": [early, late, early],
        }
    )
    assert (
        scheduled_start_time(
            games,
            home_team="AAA",
            away_team="BBB",
            day=day,
            date_col="game_date",
            league="mlb",
            event_seq=2,
        )
        == late
    )
    assert (
        scheduled_start_time(
            games,
            home_team="AAA",
            away_team="BBB",
            day=day,
            date_col="game_date",
        )
        is None
    )
    assert (
        scheduled_start_time(
            games,
            home_team="AAA",
            away_team="BBB",
            day=date(2026, 7, 16),
            date_col="game_date",
            league="mlb",
            event_seq=2,
        )
        is None
    )


@pytest.mark.parametrize("kickoff", [None, datetime(2026, 1, 15, 12)])
def test_missing_or_naive_schedule_kickoff_is_not_inferred(kickoff: datetime | None) -> None:
    games = pl.DataFrame(
        {
            "game_date": [date(2026, 1, 15)],
            "home_team": ["AAA"],
            "away_team": ["BBB"],
            "start_time_utc": [kickoff],
        }
    )
    assert (
        scheduled_start_time(
            games,
            home_team="AAA",
            away_team="BBB",
            day=date(2026, 1, 15),
            date_col="game_date",
        )
        is None
    )


def test_schedule_predictor_reads_matched_silver_kickoff(
    predictor: tuple[_FakePredictor, date],
) -> None:
    fake, today = predictor
    day = today + timedelta(days=1)
    assert fake._scheduled_start_time("AAA", "CCC", day) == datetime.combine(
        day, datetime.min.time(), tzinfo=UTC
    ) + timedelta(hours=23)
    assert fake._scheduled_start_time("AAA", "BBB", day) is None


def test_matchup_parsers() -> None:
    assert split_matchup_filter(" tor @ bos ") == ("TOR", "BOS")
    assert split_matchup_filter("bos vs tor") == ("TOR", "BOS")
    with pytest.raises(ValueError, match="Invalid --matchup format 'TORBOS'"):
        split_matchup_filter("TORBOS")
    assert split_away_home("KC@BUF", example="e.g., KC@BUF") == ("KC", "BUF")
    with pytest.raises(ValueError, match=r"Invalid matchup format 'KC-BUF'.*\(e.g., KC@BUF\)"):
        split_away_home("KC-BUF", example="e.g., KC@BUF")


def test_append_ledger_row_aligns_columns_and_dedupes(tmp_path: Path) -> None:
    path = tmp_path / "ledger.parquet"
    first = pl.DataFrame({"k": [1, 2], "v": ["a", "b"]})
    append_ledger_row(path, first)
    second = pl.DataFrame({"k": [2, 3], "v": ["B", "c"], "extra": [1.0, 2.0]})
    append_ledger_row(path, second, dedupe_subset=["k"])
    out = pl.read_parquet(path)
    assert out["k"].to_list() == [1, 2, 3]
    assert out["v"].to_list() == ["a", "B", "c"]
    assert out["extra"].to_list() == [None, 1.0, 2.0]

    append_ledger_row(path, pl.DataFrame({"k": [3], "v": ["d"]}))
    assert pl.read_parquet(path).height == 4


def test_coalesce_right_columns_prefers_left_then_right() -> None:
    joined = pl.DataFrame({"m": [None, 2.0], "m_right": [9.0, 8.0], "other": [1, 2]})
    out = coalesce_right_columns(joined, ("m", "absent"))
    assert out.columns == ["m", "other"]
    assert out["m"].to_list() == [9.0, 2.0]


def test_slate_for_a_day_and_fallback_to_latest_game(
    predictor: tuple[_FakePredictor, date],
) -> None:
    fake, today = predictor
    day = today + timedelta(days=2)
    preds = fake._predict_slate(
        day, include_players=False, matchup_filter=None, offline=False, persist_ledger=False
    )
    assert [(p.home, p.away) for p in preds] == [("CCC", "AAA"), ("BBB", "CCC")]
    assert {p.gold for p in preds} == {"GOLD"} and fake.gold_builds == 1

    fallback = fake._predict_slate(
        today + timedelta(days=30),
        include_players=False,
        matchup_filter=None,
        offline=False,
        persist_ledger=False,
    )
    assert [(p.home, p.away) for p in fallback] == [("BBB", "CCC")]


def test_matchup_filter_skips_schedule_and_gold(predictor: tuple[_FakePredictor, date]) -> None:
    fake, today = predictor
    (pred,) = fake._predict_slate(
        today,
        include_players=False,
        matchup_filter="aaa@bbb",
        offline=False,
        persist_ledger=False,
    )
    assert (pred.home, pred.away, pred.day, pred.gold) == ("BBB", "AAA", today, None)
    assert fake.gold_builds == 0


def test_team_next_games_selection_rules(predictor: tuple[_FakePredictor, date]) -> None:
    fake, today = predictor

    def run(team: str, n: int = 1, from_date: date | None = None) -> list[int]:
        preds = fake._predict_team_next(
            team,
            n,
            from_date=from_date,
            include_players=False,
            offline=False,
            persist_ledger=False,
        )
        return [(p.day - today).days for p in preds]

    assert run(" aaa ", 2) == [1, 2]  # upcoming, chronological
    assert run("CCC", 1) == [1]
    assert run("BBB", 5) == [2]  # only one non-FINAL game for BBB
    assert run("AAA", 1, from_date=today - timedelta(days=1)) == [-1]
    with pytest.raises(ValueError, match="on or after"):
        run("AAA", 1, from_date=today + timedelta(days=10))
    with pytest.raises(
        ValueError, match="No scheduled rounds found in Silver table for team 'ZZZ'"
    ):
        run("ZZZ")
    with pytest.raises(ValueError, match="n_games must be >= 1"):
        run("AAA", 0)


def test_select_next_team_games_falls_back_to_latest_when_everything_is_final() -> None:
    today = datetime.now(tz=UTC).date()
    finished = _schedule(today).filter(pl.col("game_state") == "FINAL")
    chosen = select_next_team_games(finished, spec=SPEC, team_code="AAA", n_games=1, from_date=None)
    assert chosen["game_id"].to_list() == [2]


def test_missing_schedule_raises_with_ingest_hint(tmp_path: Path) -> None:
    fake = _FakePredictor(
        metadata=object(),
        stage1_model=object(),
        settings=get_settings(root_dir=tmp_path),
    )
    with pytest.raises(
        FileNotFoundError, match=r"Silver rounds table not found.*ingest --sport golf"
    ):
        fake._predict_slate(
            date(2025, 1, 1),
            include_players=False,
            matchup_filter=None,
            offline=False,
            persist_ledger=False,
        )


def _timeline(n_days: int) -> pl.DataFrame:
    start = datetime(2024, 1, 1, 12, tzinfo=UTC)
    return pl.DataFrame(
        {
            "game_id": list(range(n_days)),
            "start_time_utc": [start + timedelta(days=i) for i in range(n_days)],
            "y": [i % 2 for i in range(n_days)],
        }
    )


def test_fit_calibration_split_is_chronological_and_disjoint() -> None:
    df = _timeline(10).sample(fraction=1.0, shuffle=True, seed=7)
    gbdt, cal = split_fit_and_calibration(df, None)
    gbdt_max = gbdt["start_time_utc"].max()
    cal_min = cal["start_time_utc"].min()
    assert isinstance(gbdt_max, datetime) and isinstance(cal_min, datetime)
    assert gbdt_max < cal_min
    assert gbdt.height + cal.height == 10 and gbdt.height == 8

    small = _timeline(3)
    gbdt_s, cal_s = split_fit_and_calibration(small, None)
    assert (gbdt_s.height, cal_s.height) == (2, 1)


def test_explicit_calibration_frame_must_be_strictly_later() -> None:
    df = _timeline(6)
    train, val = df.head(4), df.tail(2)
    gbdt, cal = split_fit_and_calibration(train, val)
    assert gbdt is train and cal is val
    with pytest.raises(ValueError, match="Temporal leakage detected"):
        split_fit_and_calibration(df.head(4), df.slice(3, 3))
    with pytest.raises(ValueError, match="val_df cannot be empty"):
        split_fit_and_calibration(df, df.head(0))


def test_fold_windows_respect_gbdt_calibration_validation_order() -> None:
    df = _timeline(20)
    split = WalkForwardSplit(fold_index=3, train_df=df.head(15), val_df=df.tail(5))
    windows = split_fold_windows(split, calibration_start_fraction=0.75)
    assert windows is not None
    audit = windows.audit
    assert audit.fold_index == 3
    assert (
        audit.gbdt_train_max_time
        < audit.calibrator_min_time
        <= audit.calibrator_max_time
        < audit.val_min_time
        <= audit.val_max_time
    )
    assert windows.gbdt_sub_train.height + windows.cal_sub_val.height == 15
    assert windows.gbdt_sub_train.height == 11  # int(15 * 0.75)

    later = split_fold_windows(split, calibration_start_fraction=0.8)
    assert later is not None and later.gbdt_sub_train.height == 12


def test_fold_windows_need_two_training_timestamps() -> None:
    df = _timeline(5)
    one_ts = WalkForwardSplit(fold_index=0, train_df=df.head(1), val_df=df.tail(2))
    assert split_fold_windows(one_ts, calibration_start_fraction=0.8) is None
