"""Offline end-to-end tests for `watchlist` and `predict --watchlist` across all four sports.

Hockey uses a stubbed predictor (no hockey Silver fixtures exist); baseball, soccer and football
run the real offline pipeline (ingest -> features -> train) on tiny fixtures.
"""

from __future__ import annotations

import os
import re
import shutil
import smtplib
import time
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from rich.console import Console
from typer.testing import CliRunner

from sports_ml.cli import app
from sports_ml.cli import context as cli_context
from sports_ml.sports.baseball import service as baseball_service
from sports_ml.sports.baseball import watchlist as baseball_watchlist
from sports_ml.sports.football import service as football_service
from sports_ml.sports.football import watchlist as football_watchlist
from sports_ml.sports.hockey import service as hockey_service
from sports_ml.sports.hockey import watchlist as hockey_watchlist
from sports_ml.sports.hockey.models.predictor import HockeyMatchupPredictor, MatchupPrediction
from sports_ml.sports.soccer import service as soccer_service
from sports_ml.sports.soccer import watchlist as soccer_watchlist
from tests.fixtures.baseball import seed_offline_baseball_raw_cache
from tests.fixtures.football.synthetic import build_synthetic_silver, write_synthetic_silver
from tests.fixtures.soccer import write_offline_soccer_fixtures

runner = CliRunner()

HOCKEY_FUT = datetime(2024, 1, 15, 0, 30, tzinfo=UTC)
HOCKEY_GAMES = [
    # (game_id, kickoff, home, away, state)
    (2023020900, HOCKEY_FUT, "COL", "VGK", "FUT"),
    (2023020100, datetime(2023, 10, 20, 0, 0, tzinfo=UTC), "BOS", "TOR", "FINAL"),
]
HOCKEY_PROBS = {"COL": (0.6123456789, 0.3876543211), "BOS": (0.5512345678, 0.4487654322)}


class _StubHockeyPredictor:
    """Deterministic stand-in for `HockeyMatchupPredictor` (records every call)."""

    calls: list[tuple[str, int, bool]] = []
    matchup_calls: list[tuple[str, str, bool]] = []

    def predict_team_next_games(
        self,
        team: str,
        n_games: int = 1,
        *,
        from_date: date | None = None,
        include_players: bool = False,
        offline: bool = False,
        persist_ledger: bool = True,
    ) -> list[MatchupPrediction]:
        type(self).calls.append((team, n_games, offline))
        gid, kickoff, home, away, _state = next(g for g in HOCKEY_GAMES if team in (g[2], g[3]))
        p_home, p_away = HOCKEY_PROBS[team]
        return [
            MatchupPrediction(
                game_id=gid,
                game_date=kickoff.date(),
                home_team=home,
                away_team=away,
                home_win_prob=p_home,
                away_win_prob=p_away,
                expected_home_goals=3.1,
                expected_away_goals=2.7,
                warnings=["stub hockey warning"],
            )
        ][:n_games]

    def predict_matchup(
        self,
        home_team: str,
        away_team: str,
        game_date: date,
        include_players: bool = False,
        *,
        offline: bool = False,
        persist_ledger: bool = True,
    ) -> MatchupPrediction:
        type(self).matchup_calls.append((home_team, away_team, persist_ledger))
        p_home, p_away = HOCKEY_PROBS[home_team]
        pred = MatchupPrediction(
            game_id=next(g[0] for g in HOCKEY_GAMES if g[2] == home_team),
            game_date=game_date,
            home_team=home_team,
            away_team=away_team,
            home_win_prob=p_home,
            away_win_prob=p_away,
            expected_home_goals=3.1,
            expected_away_goals=2.7,
        )
        if persist_ledger:
            self._append_to_prediction_ledger(pred)
        return pred

    def _append_to_prediction_ledger(self, pred: MatchupPrediction) -> None:
        path = Path(os.environ["SPORTS_ML_ROOT_DIR"]) / "data" / "predictions"
        path.mkdir(parents=True, exist_ok=True)
        row = pl.DataFrame(
            {
                "predicted_at_utc": [datetime.now(tz=UTC)],
                "game_id": [int(pred.game_id or -1)],
                "game_date": [pred.game_date],
                "home_team": [pred.home_team],
                "away_team": [pred.away_team],
                "home_win_prob": [pred.home_win_prob],
                "away_win_prob": [pred.away_win_prob],
            }
        )
        file = path / "hockey_predictions.parquet"
        if file.exists():
            row = pl.concat([pl.read_parquet(file), row], how="diagonal_relaxed")
        row.write_parquet(file)


def _write_hockey_fixture(root: Path) -> None:
    silver = root / "data" / "silver" / "hockey"
    silver.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "game_id": [g[0] for g in HOCKEY_GAMES],
            "game_date": [g[1].date() for g in HOCKEY_GAMES],
            "start_time_utc": [g[1] for g in HOCKEY_GAMES],
            "home_team": [g[2] for g in HOCKEY_GAMES],
            "away_team": [g[3] for g in HOCKEY_GAMES],
            "game_state": [g[4] for g in HOCKEY_GAMES],
        }
    ).write_parquet(silver / "games.parquet")
    bundle = root / "artifacts" / "hockey" / "latest"
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "metadata.json").write_text("{}", encoding="utf-8")


def _strip_ansi(output: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", output)


def _plain(output: str) -> str:
    """Strip ANSI colors and rich panel borders, then collapse wrapping (CI forces color)."""
    return re.sub(r"[│╭╮╰╯─\s]+", " ", _strip_ansi(output))


def _invoke(*args: str, ok: bool = True) -> str:
    result = runner.invoke(app, list(args))
    if ok:
        assert result.exit_code == 0, f"{args}: {result.output}{result.exception!r}"
    return _strip_ansi(result.output)


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("watchlist_world")
    mp = pytest.MonkeyPatch()
    mp.setenv("SPORTS_ML_ROOT_DIR", str(root))
    mp.delenv("SPORTS_ML_WATCHLIST_FILE", raising=False)
    mp.delenv("THE_ODDS_API_KEY", raising=False)
    mp.setattr(cli_context, "console", Console(width=300))
    _StubHockeyPredictor.calls = []
    mp.setattr(
        HockeyMatchupPredictor,
        "from_artifacts",
        classmethod(lambda cls, artifact_dir, *, settings=None: _StubHockeyPredictor()),
    )
    _write_hockey_fixture(root)

    seed_offline_baseball_raw_cache(root / "data" / "raw")
    _invoke("ingest", "--sport", "baseball", "--league", "all", "--offline")
    _invoke("features", "build", "--sport", "baseball", "--league", "all")
    _invoke("train", "--sport", "baseball", "--league", "all")

    write_offline_soccer_fixtures(root / "data" / "raw")
    _invoke("ingest", "--sport", "soccer", "--offline")
    _invoke("features", "build", "--sport", "soccer")
    _invoke("train", "--sport", "soccer")

    write_synthetic_silver(root, build_synthetic_silver(future_weeks=1))
    _invoke("features", "build", "--sport", "football")
    _invoke("train", "--sport", "football")
    try:
        yield root
    finally:
        mp.undo()


@pytest.fixture
def watchlist_file(world: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "watchlist.toml"
    monkeypatch.setenv("SPORTS_ML_WATCHLIST_FILE", str(path))

    def no_live_feed(*_: Any, **__: Any) -> None:
        raise ConnectionError("live schedule feeds are unavailable in offline tests")

    # Online `--today` runs fall back to the (patched) full sync instead of reaching a provider.
    for module in (hockey_watchlist, soccer_watchlist, baseball_watchlist, football_watchlist):
        monkeypatch.setattr(module, "_live_slate", no_live_feed)
    return path


def _watch(*pairs: tuple[str, str]) -> None:
    for sport, team in pairs:
        _invoke("watchlist", "add", "--sport", sport, "--team", team)


def _ledger(world: Path, sport: str) -> pl.DataFrame:
    return pl.read_parquet(world / "data" / "predictions" / f"{sport}_predictions.parquet")


def _float_values(row: dict[str, Any]) -> dict[str, float]:
    return {k: v for k, v in row.items() if isinstance(v, float)}


# --------------------------------------------------------------------------- management CLI


def test_watchlist_add_list_remove_cli(watchlist_file: Path) -> None:
    assert "No teams on your watchlist yet" in _invoke("watchlist", "list")
    assert "Added to watchlist: hockey / nhl / COL" in _invoke(
        "watchlist", "add", "--sport", "hockey", "--team", "COL"
    )
    assert "Added to watchlist: baseball / mlb / ATH" in _invoke(
        "watchlist", "add", "--sport", "baseball", "--team", "OAK"
    )
    out = _invoke("watchlist", "add", "--sport", "baseball", "--team", "ATH")
    assert "Already on watchlist" in out
    _invoke("watchlist", "add", "--sport", "baseball", "--team", "HAN")
    listing = _invoke("watchlist", "list")
    assert "Colorado Avalanche" in listing and "npb" in listing and "Athletics" in listing
    assert watchlist_file.exists()

    bad_sport = _invoke("watchlist", "add", "--sport", "cricket", "--team", "MI", ok=False)
    assert "Unknown sport" in bad_sport
    assert "Unknown NHL team" in _invoke(
        "watchlist", "add", "--sport", "hockey", "--team", "ZZZ", ok=False
    )
    assert "Not on watchlist" in _invoke(
        "watchlist", "remove", "--sport", "hockey", "--team", "BOS", ok=False
    )
    assert "Removed: hockey / nhl / COL" in _invoke(
        "watchlist", "remove", "--sport", "hockey", "--team", "col"
    )
    assert "colorado" not in _invoke("watchlist", "list").lower()


def test_empty_list_prints_hint_and_exits_zero(watchlist_file: Path) -> None:
    out = _invoke("predict", "--watchlist", "--offline")
    assert "sports-ml watchlist add --sport" in out
    assert not watchlist_file.exists()


# --------------------------------------------------------------------- predict --watchlist


def test_watched_predictions_are_chronological_and_identical_to_single_team_runs(
    world: Path, watchlist_file: Path
) -> None:
    _watch(("baseball", "LAD"), ("hockey", "COL"), ("soccer", "ARS"), ("football", "KC"))
    _StubHockeyPredictor.calls.clear()
    out = _invoke("predict", "--watchlist", "--offline")

    # one chronological overview: football 2023 < hockey 2024-01 < soccer 2024-10 < baseball 2025
    order = [out.index(f"│ {s} ") for s in ("football", "hockey", "soccer", "baseball")]
    assert order == sorted(order)
    assert [c in out for c in ("NFL", "NHL", "EPL", "MLB")] == [True] * 4
    assert "Watchlist Games — Upcoming" in out and "SKIPPED" not in out
    assert "KC @ BUF" in out
    # one unified table (no per-sport tables); P(Draw) appears because soccer has draws
    assert out.count("┏") == 1 and "Stage 1 — Calibrated" not in out
    for column in ("Date", "Sport", "League", "Matchup", "Prediction", "P(Away)", "P(Home)"):
        assert column in out
    assert "P(Draw)" in out and "P(Home DNB)" not in out
    assert "stub hockey warning" not in out

    watched_rows = {
        s: _ledger(world, s).tail(1).row(0, named=True) for s in ("baseball", "soccer", "football")
    }
    assert _StubHockeyPredictor.calls == [("COL", 1, True)]

    verbose = _invoke("predict", "--watchlist", "--offline", "--verbose")
    assert "Expected score (A-H)" in verbose and verbose.count("┏") == 1
    assert "2.70 - 3.10" in verbose  # hockey stub (away - home)
    with_warnings = _invoke("predict", "--watchlist", "--offline", "--show-warnings")
    assert "stub hockey warning" in with_warnings

    single = {
        "baseball": _invoke(
            "predict", "--sport", "baseball", "--team", "LAD", "--games", "1", "--offline"
        ),
        "soccer": _invoke(
            "predict", "--sport", "soccer", "--team", "ARS", "--games", "1", "--offline"
        ),
        "football": _invoke(
            "predict", "--sport", "football", "--team", "KC", "--games", "1", "--offline"
        ),
    }
    hockey_single = _invoke(
        "predict", "--sport", "hockey", "--team", "COL", "--games", "1", "--offline"
    )
    assert "61.2%" in hockey_single and "61.2%" in out  # stub probabilities render identically
    for sport, text in single.items():
        assert text.strip()
        again = _ledger(world, sport).tail(1).row(0, named=True)
        a, b = _float_values(watched_rows[sport]), _float_values(again)
        assert a and a.keys() == b.keys()
        assert a == b, f"{sport} probabilities differ between watched and single-team runs"


def test_partial_failure_skips_without_aborting_and_all_failed_exits_nonzero(
    world: Path, watchlist_file: Path
) -> None:
    # BOS: stub team whose only game is already final -> NO_UPCOMING_GAME
    _watch(("hockey", "COL"), ("hockey", "BOS"), ("football", "KC"), ("soccer", "ARS"))
    artifacts = world / "artifacts" / "football" / "latest"
    parked = artifacts.with_name("latest_parked")
    shutil.move(artifacts, parked)
    try:
        result = runner.invoke(app, ["predict", "--watchlist", "--offline"])
        assert result.exit_code == 0, result.output  # other teams still rendered
        out = result.output
        assert "SKIPPED" in out and "hockey/nhl BOS" in out and "NO_UPCOMING_GAME" in out
        assert "football/nfl KC" in out and "NO_TRAINED_ARTIFACTS" in out
        assert "COL" in out and "ARS" in out
        assert "SOURCE_UNAVAILABLE" not in out

        for sport, team in (("hockey", "COL"), ("soccer", "ARS")):
            _invoke("watchlist", "remove", "--sport", sport, "--team", team)
        failed = runner.invoke(app, ["predict", "--watchlist", "--offline"])
        assert failed.exit_code != 0
        assert failed.output.count("SKIPPED") == 2
    finally:
        shutil.move(parked, artifacts)


def test_source_failures_are_reported_per_team(world: Path, watchlist_file: Path) -> None:
    _watch(("baseball", "LAD"), ("baseball", "OAK"))  # ATH has no games in the fixture schedule
    out = _invoke("predict", "--watchlist", "--offline")
    assert "LAD" in out and "SKIPPED" in out and "baseball/mlb ATH" in out
    assert "NO_UPCOMING_GAME" in out or "SOURCE_UNAVAILABLE" in out


def test_each_sport_syncs_once_regardless_of_team_count(
    world: Path, watchlist_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, int] = {"hockey": 0, "football": 0, "soccer": 0, "baseball": 0}

    def counter(sport: str) -> Any:
        def run(*args: Any, **kwargs: Any) -> None:
            calls[sport] += 1

        return run

    monkeypatch.setattr(hockey_service, "run_hockey_ingestion", counter("hockey"))
    monkeypatch.setattr(football_service, "run_football_ingestion", counter("football"))
    monkeypatch.setattr(soccer_service, "run_soccer_ingestion", counter("soccer"))
    monkeypatch.setattr(baseball_service, "run_baseball_ingestion", counter("baseball"))
    _watch(("hockey", "COL"), ("hockey", "BOS"), ("football", "KC"), ("football", "BUF"))
    out = _invoke("predict", "--watchlist")
    assert calls == {"hockey": 1, "football": 1, "soccer": 0, "baseball": 0}  # once per sport
    assert "COL" in out and "BUF" in out

    calls.update(hockey=0, football=0)
    _invoke("predict", "--watchlist", "--offline")
    assert calls == {
        "hockey": 0,
        "football": 0,
        "soccer": 0,
        "baseball": 0,
    }  # --offline never syncs


def test_games_option_and_alias_and_exclusive_options(world: Path, watchlist_file: Path) -> None:
    _watch(("baseball", "LAD"), ("hockey", "COL"))
    flag = _invoke("predict", "--watchlist", "--offline")
    assert flag == _invoke("predict", "watchlist", "--offline")
    assert flag == _invoke("predict", "--watched", "--offline")
    alias = _invoke("predict", "watched", "--offline")
    assert flag == alias

    two = _invoke("predict", "--watchlist", "--games", "2", "--offline")
    assert two.count("MLB") == 2  # LAD has two scheduled games (days 13 and 14)
    assert flag.count("MLB") == 1

    for extra in (
        ["--sport", "hockey"],
        ["--team", "COL"],
        ["--matchup", "COL@BOS"],
        ["--date", "2024-01-15"],
    ):
        bad = runner.invoke(app, ["predict", "--watchlist", *extra])
        assert bad.exit_code != 0
        assert "cannot be combined" in _plain(bad.output) and extra[0] in _plain(bad.output)
        alias_bad = runner.invoke(app, ["predict", "watched", *extra])
        assert alias_bad.exit_code != 0 and "cannot be combined" in _plain(alias_bad.output)
    assert runner.invoke(app, ["predict", "wached"]).exit_code != 0
    # without --watchlist nothing changes: `--sport` still defaults to hockey
    assert "61.2%" in _invoke("predict", "--team", "COL", "--offline")


def test_missing_artifacts_skip_before_any_download_and_progress_is_streamed(
    world: Path, watchlist_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    syncs: list[str] = []
    monkeypatch.setattr(
        football_service, "run_football_ingestion", lambda *a, **k: syncs.append("football")
    )
    monkeypatch.setattr(
        hockey_service, "run_hockey_ingestion", lambda *a, **k: syncs.append("hockey")
    )
    _watch(("football", "KC"), ("hockey", "COL"))
    artifacts = world / "artifacts" / "football" / "latest"
    parked = artifacts.with_name("latest_parked")
    shutil.move(artifacts, parked)
    try:
        quiet = _invoke("predict", "--watchlist")
        out = _invoke("predict", "--watchlist", "--debug")
    finally:
        shutil.move(parked, artifacts)
    assert syncs == ["hockey", "hockey"]  # football has no model, so nothing is downloaded for it
    assert "SKIPPED" in quiet and "NO_TRAINED_ARTIFACTS" in quiet
    assert "syncing live data" not in quiet and "predicted in" not in quiet
    assert "football: skipped (NO_TRAINED_ARTIFACTS)" in out
    assert "hockey: syncing live data..." in out and "hockey COL: predicted in" in out
    assert out.index("hockey COL: predicted in") < out.index("SKIPPED")  # streamed, not deferred


# ------------------------------------------------------------------ predict --watchlist --today

LEDGER_FILES = {
    "hockey": "hockey_predictions.parquet",
    "soccer": "soccer_predictions.parquet",
    "baseball": "baseball_predictions.parquet",
    "football": "football_predictions.parquet",
}
LEAGUE = {"hockey": "nhl", "soccer": "epl", "baseball": "mlb", "football": "nfl"}


@pytest.fixture
def new_york(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    try:
        yield
    finally:
        monkeypatch.undo()
        time.tzset()


def _freeze(monkeypatch: pytest.MonkeyPatch, now: datetime) -> None:
    from sports_ml.cli.render import watchlist as watchlist_render

    monkeypatch.setattr(watchlist_render, "utc_now", lambda: now)


def _next_event(world: Path, sport: str, team: str) -> Any:
    from sports_ml.config import get_settings
    from sports_ml.sports.watchlist import build_watchlist_adapters

    adapters = build_watchlist_adapters(
        get_settings(), include_players=False, offline=True, sync={}
    )
    list_events = adapters[sport].list_events
    assert list_events is not None
    upcoming = [
        e
        for e in list_events()
        if e.state == "FUT" and e.kickoff_utc is not None and team in (e.home_team, e.away_team)
    ]
    return min(upcoming, key=lambda e: e.kickoff_utc or datetime.max.replace(tzinfo=UTC))


def _ledger_len(world: Path, sport: str) -> int:
    path = world / "data" / "predictions" / LEDGER_FILES[sport]
    return pl.read_parquet(path).height if path.exists() else 0


def _ledger_stamp(world: Path, sport: str) -> datetime:
    path = world / "data" / "predictions" / LEDGER_FILES[sport]
    if not path.exists():
        return datetime.min.replace(tzinfo=UTC)
    latest = pl.read_parquet(path)["predicted_at_utc"].max()
    assert isinstance(latest, datetime)
    return latest


def _inject_pregame_row(world: Path, sport: str, at: datetime) -> None:
    """Copy the newest ledger row with an earlier `predicted_at_utc` (a verifiable pregame row)."""
    path = world / "data" / "predictions" / LEDGER_FILES[sport]
    df = pl.read_parquet(path)
    stamp = pl.lit(at).cast(df.schema["predicted_at_utc"]).alias("predicted_at_utc")
    pl.concat([df, df.tail(1).with_columns(stamp)], how="diagonal_relaxed").write_parquet(path)


SPORT_TEAMS = [
    ("hockey", "COL"),
    ("soccer", "ARS"),
    ("baseball", "LAD"),
    ("football", "KC"),
]


@pytest.mark.parametrize(("sport", "team"), SPORT_TEAMS)
def test_today_predicts_unstarted_once_then_shows_status_only_after_kickoff(
    world: Path,
    watchlist_file: Path,
    new_york: None,
    monkeypatch: pytest.MonkeyPatch,
    sport: str,
    team: str,
) -> None:
    _watch((sport, team))
    event = _next_event(world, sport, team)
    kickoff = event.kickoff_utc
    ledger_before = _ledger_len(world, sport)
    stamp_before = _ledger_stamp(world, sport)

    _freeze(monkeypatch, kickoff - timedelta(hours=2))
    before = _invoke("predict", "--watchlist", "--today", "--offline")
    assert "Watchlist Games — Today" in before and "(saved)" not in before
    assert before.count("┏") == 1  # one unified table
    assert f"{event.away_team} @ {event.home_team}" in before
    # Exactly one write (soccer's ledger de-duplicates per match, so it replaces its row).
    written = _ledger_len(world, sport) - ledger_before
    assert written == (0 if sport == "soccer" else 1)
    stamp_after_prediction = _ledger_stamp(world, sport)
    assert stamp_after_prediction > stamp_before

    # Kickoff has passed: status only; no inference, no new ledger row. The row generated
    # above carries today's wall-clock stamp (after this synthetic kickoff), so it is rejected.
    _freeze(monkeypatch, kickoff + timedelta(hours=1))
    during = _invoke("predict", "--watchlist", "--today", "--offline")
    assert "STARTED" in during and "(saved)" not in during
    assert "no verified pregame prediction" in during
    assert _ledger_len(world, sport) == ledger_before + written
    assert _ledger_stamp(world, sport) == stamp_after_prediction

    # A genuinely pregame row is reused and labelled as historical; the latest one wins.
    _inject_pregame_row(world, sport, kickoff - timedelta(hours=5))
    _inject_pregame_row(world, sport, kickoff - timedelta(hours=1))
    reused = _plain(_invoke("predict", "--watchlist", "--today", "--offline"))
    assert "historical" in reused and "(saved)" in reused
    assert "no verified pregame prediction" not in reused
    expected_stamp = (kickoff - timedelta(hours=1)).astimezone().strftime("%Y-%m-%d %H:%M")
    assert f"saved pregame prediction from {expected_stamp}" in reused
    assert _ledger_len(world, sport) == ledger_before + written + 2


def test_today_both_watched_opponents_make_one_matchup_with_both_labels(
    world: Path, watchlist_file: Path, new_york: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _watch(("baseball", "LAD"), ("baseball", "SDP"))
    event = _next_event(world, "baseball", "LAD")
    before = _ledger_len(world, "baseball")
    _freeze(monkeypatch, event.kickoff_utc - timedelta(hours=1))

    out = _invoke("predict", "--watchlist", "--today", "--offline")

    assert out.count("SDP @ LAD") == 1  # both sides watched -> a single row
    assert _ledger_len(world, "baseball") == before + 1


def test_today_with_no_watched_games_is_a_clear_success(
    world: Path, watchlist_file: Path, new_york: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _watch(("hockey", "COL"))
    _freeze(monkeypatch, datetime(2030, 6, 1, 16, tzinfo=UTC))
    out = _invoke("predict", "watched", "--today", "--offline")
    assert "No watchlist games scheduled today" in out and "SKIPPED" not in out
    assert "offline mode" in out


def test_today_with_no_games_does_not_send_email(
    world: Path, watchlist_file: Path, new_york: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _watch(("hockey", "COL"))
    _freeze(monkeypatch, datetime(2030, 6, 1, 16, tzinfo=UTC))
    for key, value in {
        "SPORTS_ML_SMTP_HOST": "smtp.example.com",
        "SPORTS_ML_SMTP_PORT": "587",
        "SPORTS_ML_SMTP_USER": "sender@example.com",
        "SPORTS_ML_SMTP_PASSWORD": "test-only-password",
        "SPORTS_ML_EMAIL_FROM": "sender@example.com",
        "SPORTS_ML_EMAIL_TO": "recipient@example.com",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(smtplib, "SMTP", lambda *a, **k: pytest.fail("SMTP must not be used"))
    out = _invoke("predict", "watched", "--today", "--offline", "--email", "--force-email")
    assert "No watchlist games scheduled today" in out
    assert not list((world / "data" / "predictions" / "email_sent").glob("*.json"))


def test_today_warns_visibly_when_live_sync_fails_even_with_no_games(
    world: Path, watchlist_file: Path, new_york: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_: Any, **__: Any) -> None:
        raise ConnectionError("network down")

    monkeypatch.setattr(hockey_service, "run_hockey_ingestion", boom)
    _watch(("hockey", "COL"))
    _freeze(monkeypatch, datetime(2030, 6, 1, 16, tzinfo=UTC))
    out = _invoke("predict", "--watchlist", "--today")  # no --show-warnings needed
    assert "cached schedules may be incomplete" in out
    assert "No watchlist games scheduled today" in out


def test_today_missing_model_fails_only_for_games_needing_a_prediction(
    world: Path, watchlist_file: Path, new_york: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _watch(("football", "KC"))
    event = _next_event(world, "football", "KC")
    artifacts = world / "artifacts" / "football" / "latest"
    parked = artifacts.with_name("latest_parked")
    shutil.move(artifacts, parked)
    try:
        _freeze(monkeypatch, event.kickoff_utc - timedelta(hours=1))
        needs_model = runner.invoke(app, ["predict", "--watchlist", "--today", "--offline"])
        _freeze(monkeypatch, event.kickoff_utc + timedelta(hours=1))
        status_only = runner.invoke(app, ["predict", "--watchlist", "--today", "--offline"])
    finally:
        shutil.move(parked, artifacts)
    assert needs_model.exit_code == 1
    assert "NO_TRAINED_ARTIFACTS" in _strip_ansi(needs_model.output)
    assert status_only.exit_code == 0 and "STARTED" in _strip_ansi(status_only.output)


def test_today_player_projections_for_started_games_are_reported_unavailable(
    world: Path, watchlist_file: Path, new_york: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _watch(("hockey", "COL"))
    event = _next_event(world, "hockey", "COL")
    _freeze(monkeypatch, event.kickoff_utc + timedelta(hours=1))
    out = _plain(_invoke("predict", "--watchlist", "--today", "--offline", "--include-players"))
    assert "player projections are unavailable" in out


def test_today_option_validation_and_existing_behavior_unchanged(
    world: Path, watchlist_file: Path
) -> None:
    only_today = runner.invoke(app, ["predict", "--today"])
    assert only_today.exit_code != 0 and "only valid with --watchlist" in _plain(only_today.output)
    games = runner.invoke(app, ["predict", "--watchlist", "--today", "--games", "2"])
    assert games.exit_code != 0 and "--games cannot be combined" in _plain(games.output)
    conflict = runner.invoke(app, ["predict", "watched", "--today", "--team", "COL"])
    assert conflict.exit_code != 0 and "cannot be combined" in _plain(conflict.output)

    _watch(("baseball", "LAD"), ("hockey", "COL"))
    normal = _invoke("predict", "--watchlist", "--offline")
    assert "Watchlist Games — Upcoming" in normal and "Watchlist Games — Today" not in normal
    assert normal == _invoke("predict", "watched", "--offline")
