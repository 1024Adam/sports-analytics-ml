"""Tests for the watchlist store and orchestrator (`core/watchlist/watchlist.py`)."""

from __future__ import annotations

import os
import time as _time
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from sports_ml.core.watchlist.watchlist import (
    ArtifactsMissingError,
    GameSlot,
    LedgerSpec,
    ScheduledEvent,
    WatchedSkipReason,
    WatchedTeam,
    WatchlistConfig,
    WatchlistConfigError,
    WatchlistSportAdapter,
    registered_sports,
    resolve_team,
    run_watchlist_predictions,
    watchlist_path,
)
from sports_ml.core.watchlist.watchlist_today import (
    EventStatus,
    classify_event,
    local_day_bounds,
    run_watchlist_today,
    select_pregame_row,
)
from sports_ml.sports.watchlist import register_default_team_resolvers

T0 = datetime(2026, 1, 10, 20, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _resolvers() -> None:
    register_default_team_resolvers()


def test_default_resolvers_cover_every_sport() -> None:
    assert set(registered_sports()) >= {"hockey", "soccer", "baseball", "football"}


def test_add_remove_list_round_trip_through_toml(tmp_path: Path) -> None:
    path = tmp_path / "config" / "watchlist.toml"
    assert WatchlistConfig.load(path).list() == ()

    cfg, col, added = WatchlistConfig().add("hockey", "COL", label='The "Avs" \\ crew')
    assert added and (col.sport, col.league, col.team) == ("hockey", "nhl", "COL")
    cfg, lad, _ = cfg.add("baseball", "LAD")
    assert lad.league == "mlb"  # league auto-resolved and stored
    cfg, han, _ = cfg.add("baseball", "HAN")
    assert han.league == "npb"
    cfg, _, _ = cfg.add("soccer", "Arsenal")
    cfg, kc, _ = cfg.add("football", "KC")
    cfg.save(path)

    loaded = WatchlistConfig.load(path)
    assert loaded == cfg
    assert [t.key for t in loaded.list()] == [
        ("hockey", "nhl", "COL"),
        ("baseball", "mlb", "LAD"),
        ("baseball", "npb", "HAN"),
        ("soccer", "epl", "ARS"),
        ("football", "nfl", "KC"),
    ]
    assert loaded.list()[0].label == 'The "Avs" \\ crew'

    after, removed = loaded.remove("baseball", "LAD")
    assert [t.key for t in removed] == [("baseball", "mlb", "LAD")]
    assert len(after.list()) == 4
    after.save(path)
    assert len(WatchlistConfig.load(path).list()) == 4
    _, nothing = after.remove("hockey", "BOS")
    assert nothing == ()


def test_deduplication_and_cross_sport_collisions() -> None:
    cfg, _, first = WatchlistConfig().add("hockey", "PHI")
    cfg, again, second = cfg.add("hockey", "phi", league="nhl")
    assert first and not second and len(cfg.list()) == 1 and again.team == "PHI"
    cfg, baseball_phi, added = cfg.add("baseball", "PHI")  # Phillies share the tricode
    assert added and baseball_phi.sport == "baseball"
    assert {t.key for t in cfg.list()} == {("hockey", "nhl", "PHI"), ("baseball", "mlb", "PHI")}
    cfg, removed = cfg.remove("hockey", "PHI")
    assert [t.key for t in removed] == [("hockey", "nhl", "PHI")]
    assert [t.key for t in cfg.list()] == [("baseball", "mlb", "PHI")]


def test_alias_normalization_and_league_filtered_removal() -> None:
    assert resolve_team("baseball", "OAK").team == "ATH"
    assert resolve_team("baseball", "WSH").team == resolve_team("baseball", "WAS").team
    assert resolve_team("hockey", "WSH").full_name == "Washington Capitals"
    assert resolve_team("football", "OAK").team == "LV"
    cfg, entry, _ = WatchlistConfig().add("baseball", "OAK")
    assert entry.team == "ATH"
    _, removed = cfg.remove("baseball", "oakland athletics")
    assert [t.team for t in removed] == ["ATH"]


def test_rejects_unknown_sports_teams_and_league_mismatches() -> None:
    with pytest.raises(WatchlistConfigError, match="Unknown sport 'cricket'"):
        resolve_team("cricket", "MI")
    with pytest.raises(WatchlistConfigError, match="Unknown NHL team"):
        resolve_team("hockey", "ZZZ")
    with pytest.raises(WatchlistConfigError, match="Unknown MLB/NPB club"):
        resolve_team("baseball", "ZZZ")
    with pytest.raises(WatchlistConfigError, match="plays in NPB"):
        resolve_team("baseball", "HAN", "mlb")
    with pytest.raises(WatchlistConfigError, match="Unsupported hockey league"):
        resolve_team("hockey", "COL", "khl")
    with pytest.raises(WatchlistConfigError, match="Unknown EPL club"):
        resolve_team("soccer", "Barcelona")
    with pytest.raises(WatchlistConfigError, match="cannot be empty"):
        resolve_team("hockey", "  ")


def test_load_validates_schema_and_renormalizes_hand_edited_entries(tmp_path: Path) -> None:
    path = tmp_path / "s.toml"
    path.write_text(
        '[[watched]]\nsport = "baseball"\nteam = "OAK"\n\n'
        '[[watched]]\nsport = "baseball"\nteam = "ATH"\nleague = "mlb"\n',
        encoding="utf-8",
    )
    loaded = WatchlistConfig.load(path)
    assert [t.key for t in loaded.list()] == [
        ("baseball", "mlb", "ATH")
    ]  # alias + duplicate merged

    path.write_text('[[watched]]\nsport = "curling"\nteam = "X"\n', encoding="utf-8")
    with pytest.raises(WatchlistConfigError, match="Unknown sport 'curling'"):
        WatchlistConfig.load(path)
    path.write_text('[[watched]]\nteam = "COL"\n', encoding="utf-8")
    with pytest.raises(WatchlistConfigError, match="Entry #1"):
        WatchlistConfig.load(path)
    path.write_text("this is = not [valid", encoding="utf-8")
    with pytest.raises(WatchlistConfigError, match="Invalid TOML"):
        WatchlistConfig.load(path)
    path.write_text("watched = 3\n", encoding="utf-8")
    with pytest.raises(WatchlistConfigError, match="array of tables"):
        WatchlistConfig.load(path)


def test_load_rejects_a_legacy_starred_table_with_a_rename_hint(tmp_path: Path) -> None:
    path = tmp_path / "watchlist.toml"
    path.write_text('[[starred]]\nsport = "hockey"\nteam = "COL"\n', encoding="utf-8")
    with pytest.raises(WatchlistConfigError, match=r"legacy \[\[starred\]\] table") as err:
        WatchlistConfig.load(path)
    assert str(path) in str(err.value)
    assert "[[watched]]" in str(err.value)
    assert "SPORTS_ML_WATCHLIST_FILE" in str(err.value)


def test_save_is_atomic_and_never_leaves_partial_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "watchlist.toml"
    original, _, _ = WatchlistConfig().add("hockey", "COL")
    original.save(path)
    before = path.read_text(encoding="utf-8")

    bigger, _, _ = original.add("soccer", "ARS")

    def boom(src: Any, dst: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        bigger.save(path)
    monkeypatch.undo()
    assert path.read_text(encoding="utf-8") == before  # old file untouched
    assert [p.name for p in tmp_path.iterdir()] == ["watchlist.toml"]  # temp file cleaned up

    fresh = tmp_path / "nested" / "dir" / "new.toml"
    bigger.save(fresh)
    assert WatchlistConfig.load(fresh) == bigger


def test_path_resolution_honors_env_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SPORTS_ML_WATCHLIST_FILE", raising=False)
    monkeypatch.setenv("SPORTS_ML_ROOT_DIR", str(tmp_path / "root"))
    assert watchlist_path() == (tmp_path / "root").resolve() / "config" / "watchlist.toml"
    explicit = tmp_path / "elsewhere" / "mine.toml"
    monkeypatch.setenv("SPORTS_ML_WATCHLIST_FILE", str(explicit))
    assert watchlist_path() == explicit.resolve()  # the file override wins over the root
    monkeypatch.delenv("SPORTS_ML_WATCHLIST_FILE")
    monkeypatch.delenv("SPORTS_ML_ROOT_DIR")
    assert watchlist_path(tmp_path) == tmp_path / "config" / "watchlist.toml"


def test_repo_ships_an_example_file_and_ignores_the_personal_one() -> None:
    root = Path(__file__).resolve().parents[3]
    example = root / "config" / "watchlist.example.toml"
    loaded = WatchlistConfig.load(example)
    assert {t.sport for t in loaded.list()} == {"hockey", "soccer", "baseball", "football"}
    assert "config/watchlist.toml" in (root / ".gitignore").read_text(encoding="utf-8")


# ----------------------------------------------------------------------------- orchestrator


class _Pred:
    def __init__(self, tag: str, kickoff: datetime, final: bool = False) -> None:
        self.tag, self.kickoff, self.final = tag, kickoff, final
        self.home_team, self.away_team = "H", "A"


def _adapter(
    sport: str,
    games: dict[str, list[_Pred]],
    log: list[str],
    *,
    load_error: Exception | None = None,
    sync_error: Exception | None = None,
) -> WatchlistSportAdapter:
    def sync() -> None:
        log.append(f"sync:{sport}")
        if sync_error is not None:
            raise sync_error

    def load() -> object:
        log.append(f"load:{sport}")
        if load_error is not None:
            raise load_error
        return object()

    def predict(_p: Any, entry: WatchedTeam, n: int) -> list[_Pred]:
        log.append(f"predict:{sport}:{entry.team}")
        value: Any = games[entry.team]
        if isinstance(value, Exception):
            raise value
        return list(value)[:n]

    return WatchlistSportAdapter(sport, sync, load, predict, lambda p: GameSlot(p.kickoff, p.final))


def _entries(*specs: tuple[str, str]) -> list[WatchedTeam]:
    return [
        WatchedTeam(sport=s, league={"hockey": "nhl", "soccer": "epl"}[s], team=t) for s, t in specs
    ]


def test_orchestrator_syncs_once_per_sport_and_sorts_chronologically() -> None:
    log: list[str] = []
    hockey = _adapter(
        "hockey",
        {
            "COL": [_Pred("col", T0 + timedelta(hours=5))],
            "BOS": [_Pred("bos", T0 + timedelta(hours=1))],
        },
        log,
    )
    soccer = _adapter("soccer", {"ARS": [_Pred("ars", T0 + timedelta(hours=3))]}, log)
    result = run_watchlist_predictions(
        _entries(("hockey", "COL"), ("soccer", "ARS"), ("hockey", "BOS")),
        {"hockey": hockey, "soccer": soccer},
    )
    assert [p.prediction.tag for p in result.predictions] == ["bos", "ars", "col"]
    assert log.count("sync:hockey") == 1 and log.count("sync:soccer") == 1
    assert log.count("load:hockey") == 1 and log.count("load:soccer") == 1
    assert [t for t in log if t.startswith("predict:hockey")] == [
        "predict:hockey:COL",
        "predict:hockey:BOS",
    ]
    assert list(result.by_sport()) == ["hockey", "soccer"]  # ordered by first kickoff
    assert result.succeeded and not result.skips


def test_orchestrator_partial_failures_become_skips() -> None:
    log: list[str] = []
    hockey = _adapter(
        "hockey",
        {
            "COL": [_Pred("col", T0)],
            "BOS": [_Pred("done", T0 - timedelta(days=2), final=True)],  # only finished games
            "TOR": [],
            "MTL": ValueError("No Silver games for team"),  # type: ignore[dict-item]
        },
        log,
    )
    soccer = _adapter("soccer", {"ARS": []}, log, load_error=ArtifactsMissingError("no bundle"))
    result = run_watchlist_predictions(
        _entries(
            ("hockey", "COL"),
            ("hockey", "BOS"),
            ("hockey", "TOR"),
            ("hockey", "MTL"),
            ("soccer", "ARS"),
        ),
        {"hockey": hockey, "soccer": soccer},
    )
    assert [p.entry.team for p in result.predictions] == ["COL"]
    reasons = {s.entry.team: s.reason for s in result.skips}
    assert reasons == {
        "BOS": WatchedSkipReason.NO_UPCOMING_GAME,
        "TOR": WatchedSkipReason.NO_UPCOMING_GAME,
        "MTL": WatchedSkipReason.SOURCE_UNAVAILABLE,
        "ARS": WatchedSkipReason.NO_TRAINED_ARTIFACTS,
    }
    assert "predict:soccer:ARS" not in log  # no predictor, nothing attempted


def test_orchestrator_missing_adapter_file_not_found_and_sync_failures() -> None:
    log: list[str] = []
    cached = _adapter(
        "hockey", {"COL": [_Pred("col", T0)]}, log, sync_error=ConnectionError("offline")
    )
    result = run_watchlist_predictions(
        _entries(("hockey", "COL"), ("soccer", "ARS")), {"hockey": cached}
    )
    assert result.succeeded  # a failed live sync falls back to cached tables
    assert any("hockey: live sync failed (offline)" in w for w in result.warnings)
    assert [(s.entry.team, s.reason) for s in result.skips] == [
        ("ARS", WatchedSkipReason.SOURCE_UNAVAILABLE)
    ]

    missing = _adapter("soccer", {}, [], load_error=FileNotFoundError("Model bundle not found"))
    only = run_watchlist_predictions(_entries(("soccer", "ARS")), {"soccer": missing})
    assert not only.succeeded
    assert only.skips[0].reason is WatchedSkipReason.NO_TRAINED_ARTIFACTS
    assert "Model bundle not found" in only.skips[0].detail

    broken = _adapter("soccer", {}, [], load_error=RuntimeError("corrupt pickle"))
    assert (
        run_watchlist_predictions(_entries(("soccer", "ARS")), {"soccer": broken}).skips[0].reason
        is WatchedSkipReason.SOURCE_UNAVAILABLE
    )


def test_orchestrator_normalizes_naive_kickoffs_to_utc() -> None:
    adapter = _adapter("hockey", {"COL": [_Pred("col", datetime(2026, 1, 1, 12, 0))]}, [])
    result = run_watchlist_predictions(_entries(("hockey", "COL")), {"hockey": adapter})
    assert result.predictions[0].kickoff_utc == datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


def test_preflight_skips_before_sync_and_events_report_progress() -> None:
    log: list[str] = []
    events: list[str] = []

    def no_model() -> None:
        raise ArtifactsMissingError("no bundle")

    guarded = _adapter("soccer", {"ARS": [_Pred("ars", T0)]}, log)
    guarded = WatchlistSportAdapter(
        guarded.sport,
        guarded.sync,
        guarded.load_predictor,
        guarded.predict,
        guarded.locate,
        no_model,
    )
    hockey = _adapter("hockey", {"COL": [_Pred("col", T0)]}, log)
    result = run_watchlist_predictions(
        _entries(("soccer", "ARS"), ("hockey", "COL")),
        {"soccer": guarded, "hockey": hockey},
        on_event=events.append,
    )
    assert "sync:soccer" not in log and "load:soccer" not in log  # nothing touched
    assert result.skips[0].reason is WatchedSkipReason.NO_TRAINED_ARTIFACTS
    assert events[0] == "soccer: skipped (NO_TRAINED_ARTIFACTS)"
    assert any(e.startswith("hockey: sync done") for e in events)
    assert any(e.startswith("hockey COL: predicted in") for e in events)


# ------------------------------------------------------------------------------ `--today`

LA = ZoneInfo("America/Los_Angeles")
NY = ZoneInfo("America/New_York")


def _utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


def _ev(
    kickoff: datetime | None,
    *,
    sport: str = "hockey",
    league: str = "NHL",
    home: str = "COL",
    away: str = "VGK",
    state: str = "FUT",
    event_id: int | None = 1,
    seq: int = 1,
    game_date: date | None = date(2026, 1, 10),
) -> ScheduledEvent:
    return ScheduledEvent(
        sport, league, home, away, game_date, kickoff, state, event_id=event_id, event_seq=seq
    )


def test_local_day_bounds_use_actual_local_midnight_and_half_open_window() -> None:
    day, start, end = local_day_bounds(_utc(2026, 1, 11, 3, 30), LA)  # 19:30 PST on Jan 10
    assert day == date(2026, 1, 10)
    assert (start, end) == (_utc(2026, 1, 10, 8), _utc(2026, 1, 11, 8))
    # A 03:30Z kickoff is still "Jan 10" in LA, while 08:00Z is local midnight = next day.
    assert start <= _utc(2026, 1, 11, 3, 30) < end
    assert not start <= _utc(2026, 1, 11, 8) < end
    next_day = local_day_bounds(_utc(2026, 1, 11, 8), LA)
    assert next_day[0] == date(2026, 1, 11) and next_day[1] == _utc(2026, 1, 11, 8)


def test_local_day_bounds_across_dst_transitions() -> None:
    _, start, end = local_day_bounds(_utc(2026, 3, 8, 18), NY)  # spring forward
    assert (end - start) == timedelta(hours=23) and start == _utc(2026, 3, 8, 5)
    _, start, end = local_day_bounds(_utc(2026, 11, 1, 18), NY)  # fall back
    assert (end - start) == timedelta(hours=25) and start == _utc(2026, 11, 1, 4)


def test_local_day_bounds_default_to_the_machine_timezone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    _time.tzset()
    try:
        day, start, end = local_day_bounds(_utc(2026, 1, 11, 3, 30))
    finally:
        monkeypatch.undo()
        _time.tzset()
    assert day == date(2026, 1, 10) and (start, end) == (_utc(2026, 1, 10, 8), _utc(2026, 1, 11, 8))


@pytest.mark.parametrize(
    ("state", "kickoff_delta", "expected"),
    [
        ("FUT", timedelta(hours=1), EventStatus.UPCOMING),
        ("FUT", timedelta(0), EventStatus.STARTED),  # exactly at kickoff counts as started
        ("FUT", timedelta(hours=-1), EventStatus.STARTED),  # stale cache still says FUT
        ("FINAL", timedelta(hours=-5), EventStatus.FINAL),
        ("PPD", timedelta(hours=1), EventStatus.POSTPONED),
        ("Postponed", timedelta(hours=-1), EventStatus.POSTPONED),
        ("CANCELLED", timedelta(hours=1), EventStatus.CANCELLED),
        ("SUSPENDED", timedelta(hours=1), EventStatus.UNKNOWN),
        ("LIVE", timedelta(hours=-1), EventStatus.STARTED),
        ("", timedelta(hours=1), EventStatus.UNKNOWN),
    ],
)
def test_classify_event_uses_kickoff_and_source_state(
    state: str, kickoff_delta: timedelta, expected: EventStatus
) -> None:
    now = _utc(2026, 1, 10, 18)
    assert classify_event(_ev(now + kickoff_delta, state=state), now) is expected


def test_classify_event_without_kickoff_is_unreliable() -> None:
    assert classify_event(_ev(None), T0) is EventStatus.UNRELIABLE_KICKOFF


SPEC = LedgerSpec(id_key="game_id", date_key="game_date")
KICKOFF = _utc(2026, 1, 10, 20)


def _row(stamp: datetime | None, *, gid: int = 1, **extra: Any) -> dict[str, Any]:
    return {
        "game_id": gid,
        "game_date": date(2026, 1, 10),
        "home_team": "COL",
        "away_team": "VGK",
        "predicted_at_utc": stamp,
        "tag": extra.pop("tag", None),
        **extra,
    }


def test_pregame_selection_takes_latest_strictly_before_kickoff() -> None:
    rows = [
        _row(KICKOFF - timedelta(hours=6), tag="early"),
        _row(KICKOFF - timedelta(hours=1), tag="latest-pregame"),
        _row(KICKOFF, tag="at-kickoff"),
        _row(KICKOFF + timedelta(minutes=1), tag="post-start"),
        _row(None, tag="no-timestamp"),
        _row(KICKOFF - timedelta(hours=1), gid=2, tag="other-game"),
    ]
    pick = select_pregame_row(rows, _ev(KICKOFF), SPEC)
    assert pick.row is not None and pick.row["tag"] == "latest-pregame"


def test_pregame_selection_rejects_post_start_and_unknown_kickoff() -> None:
    late = [_row(KICKOFF + timedelta(hours=1)), _row(KICKOFF)]
    pick = select_pregame_row(late, _ev(KICKOFF), SPEC)
    assert pick.row is None and "after kickoff" in pick.reason
    assert select_pregame_row([], _ev(KICKOFF), SPEC).row is None
    unknown = select_pregame_row([_row(T0)], _ev(None), SPEC)
    assert unknown.row is None and "kickoff time is unknown" in unknown.reason


def test_pregame_selection_never_treats_placeholder_ids_as_ids() -> None:
    stamp = KICKOFF - timedelta(hours=2)
    # An event whose ID is -1 must not match ledger rows whose ID is also -1 by "ID equality".
    placeholder_event = _ev(KICKOFF, event_id=-1)
    assert not placeholder_event.has_real_id
    # ...but an unambiguous date/teams key may match a placeholder-ID row.
    pick = select_pregame_row([_row(stamp, gid=-1, tag="keyed")], placeholder_event, SPEC)
    assert pick.row is not None and pick.row["tag"] == "keyed"
    # A -1 ledger row is not matched to an event with a real ID via the ID...
    other_teams = _row(stamp, gid=-1) | {"home_team": "BOS"}
    assert select_pregame_row([other_teams], _ev(KICKOFF), SPEC).row is None
    # ...and it is rejected when the key is ambiguous.
    ambiguous = select_pregame_row(
        [_row(stamp, gid=-1)], _ev(KICKOFF), SPEC, identity_is_unique=False
    )
    assert ambiguous.row is None and "ambiguous" in ambiguous.reason


def test_pregame_selection_distinguishes_doubleheader_games_and_leagues() -> None:
    spec = LedgerSpec(
        id_key="game_id", date_key="game_date", seq_key="event_seq", league_key="league"
    )
    stamp = KICKOFF - timedelta(hours=3)
    rows = [
        _row(stamp, gid=7, event_seq=1, league="MLB", tag="g1"),
        _row(stamp + timedelta(hours=1), gid=7, event_seq=2, league="MLB", tag="g2"),
        _row(stamp, gid=7, event_seq=1, league="NPB", tag="npb"),
    ]
    g1 = select_pregame_row(rows, _ev(KICKOFF, league="MLB", event_id=7, seq=1), spec)
    g2 = select_pregame_row(rows, _ev(KICKOFF, league="MLB", event_id=7, seq=2), spec)
    assert g1.row is not None and g1.row["tag"] == "g1"
    assert g2.row is not None and g2.row["tag"] == "g2"


# --- orchestrator ---------------------------------------------------------------------------


class _Fake:
    """Fake sport adapter that records every call (and can fail on demand)."""

    def __init__(
        self,
        sport: str,
        events: list[ScheduledEvent],
        *,
        ledger: list[dict[str, Any]] | None = None,
        sync_error: Exception | None = None,
        list_error: Exception | None = None,
        load_error: Exception | None = None,
        predict_error: Exception | None = None,
        on_predict: Callable[[], None] | None = None,
    ) -> None:
        self.sport = sport
        self.events = events
        self.ledger = ledger or []
        self.sync_error, self.list_error = sync_error, list_error
        self.load_error, self.predict_error = load_error, predict_error
        self.on_predict = on_predict
        self.log: list[str] = []

    def adapter(self) -> WatchlistSportAdapter:
        def sync() -> None:
            self.log.append("sync")
            if self.sync_error is not None:
                raise self.sync_error

        def list_events() -> list[ScheduledEvent]:
            if self.list_error is not None:
                raise self.list_error
            return list(self.events)

        def load() -> object:
            self.log.append("load")
            if self.load_error is not None:
                raise self.load_error
            return object()

        def predict(_p: Any, ev: ScheduledEvent) -> _Pred:
            self.log.append(f"predict:{ev.event_id}:{ev.event_seq}")
            if self.predict_error is not None:
                raise self.predict_error
            if self.on_predict is not None:
                self.on_predict()
            return _Pred(f"{ev.event_id}-{ev.event_seq}", ev.kickoff_utc or T0)

        def persist(_p: Any, pred: Any) -> None:
            self.log.append(f"persist:{pred.tag}")

        return WatchlistSportAdapter(
            self.sport,
            sync,
            load,
            lambda *a: [],
            lambda p: GameSlot(T0, False),
            list_events=list_events,
            predict_event=predict,
            persist=persist,
            load_ledger=lambda: list(self.ledger),
            ledger_spec=SPEC
            if self.sport != "baseball"
            else LedgerSpec("game_id", "game_date", "event_seq", "league"),
        )


def _watched(*specs: tuple[str, str, str]) -> list[WatchedTeam]:
    return [WatchedTeam(sport=s, league=lg, team=t) for s, lg, t in specs]


NOW = _utc(2026, 1, 10, 18)  # 10:00 PST Jan 10
FIXED = lambda: NOW  # noqa: E731


def test_today_selects_local_day_across_sports_near_utc_midnight() -> None:
    inside_late = _ev(_utc(2026, 1, 11, 7, 59), event_id=1)  # 23:59 PST Jan 10 -> today
    next_day = _ev(_utc(2026, 1, 11, 8, 0), event_id=2)  # 00:00 PST Jan 11 -> tomorrow
    early = _ev(_utc(2026, 1, 10, 8, 0), event_id=3, home="BOS", away="TOR")  # local midnight
    before = _ev(_utc(2026, 1, 10, 7, 59), event_id=4, home="BOS", away="MTL")  # Jan 9 23:59
    soccer = _ev(_utc(2026, 1, 10, 20), sport="soccer", league="EPL", home="ARS", away="MCI")
    hockey = _Fake("hockey", [inside_late, next_day, early, before])
    soccer_fake = _Fake("soccer", [soccer])
    result = run_watchlist_today(
        _watched(
            ("hockey", "NHL", "COL"),
            ("hockey", "NHL", "BOS"),
            ("soccer", "EPL", "ARS"),
        ),
        {"hockey": hockey.adapter(), "soccer": soccer_fake.adapter()},
        clock=FIXED,
        tz=LA,
    )
    assert result.day == date(2026, 1, 10)
    kickoffs = [g.event.kickoff_utc for g in result.games if g.event.kickoff_utc is not None]
    assert len(kickoffs) == len(result.games) and kickoffs == sorted(
        kickoffs
    )  # chronological by real kickoff
    assert {(g.event.sport, g.event.home_team) for g in result.games} == {
        ("hockey", "BOS"),
        ("hockey", "COL"),
        ("soccer", "ARS"),
    }
    assert len(result.games) == 3  # tomorrow's 00:00 PST and yesterday's 23:59 PST excluded


def test_today_dedupes_when_both_sides_are_watched_and_keeps_doubleheaders() -> None:
    g1 = _ev(_utc(2026, 1, 10, 19), sport="baseball", league="MLB", home="LAD", away="SDP",
             event_id=10, seq=1)  # fmt: skip
    g2 = _ev(_utc(2026, 1, 10, 23), sport="baseball", league="MLB", home="LAD", away="SDP",
             event_id=11, seq=2)  # fmt: skip
    fake = _Fake("baseball", [g2, g1])
    result = run_watchlist_today(
        _watched(("baseball", "MLB", "LAD"), ("baseball", "MLB", "SDP")),
        {"baseball": fake.adapter()},
        clock=FIXED,
        tz=LA,
    )
    assert [(g.event.event_id, g.event.event_seq) for g in result.games] == [(10, 1), (11, 2)]
    assert all({e.team for e in g.entries} == {"LAD", "SDP"} for g in result.games)
    assert result.games[0].labels == "LAD / SDP"
    assert fake.log.count("sync") == 1 and fake.log.count("load") == 1


def test_today_predicts_and_records_unstarted_once_and_never_infers_started_games() -> None:
    upcoming = _ev(NOW + timedelta(hours=3), event_id=1)
    underway = _ev(NOW - timedelta(hours=1), event_id=2, home="BOS", away="TOR")
    stale_future = _ev(NOW - timedelta(minutes=5), event_id=3, home="NYR", away="NJD", state="FUT")
    final = _ev(NOW - timedelta(hours=3), event_id=4, home="CHI", away="DAL", state="FINAL")
    fake = _Fake("hockey", [upcoming, underway, stale_future, final])
    result = run_watchlist_today(
        _watched(*(("hockey", "NHL", t) for t in ("COL", "BOS", "NYR", "CHI"))),
        {"hockey": fake.adapter()},
        clock=FIXED,
        tz=LA,
    )
    assert [e for e in fake.log if e.startswith(("predict", "persist"))] == [
        "predict:1:1",
        "persist:1-1",
    ]
    by_id = {g.event.event_id: g for g in result.games}
    assert by_id[1].status is EventStatus.UPCOMING and by_id[1].prediction is not None
    for gid, status in (
        (2, EventStatus.STARTED),
        (3, EventStatus.STARTED),
        (4, EventStatus.FINAL),
    ):
        assert by_id[gid].status is status and by_id[gid].prediction is None
        saved = by_id[gid].saved
        assert saved is not None and saved.row is None
    assert result.exit_code == 0 and not result.issues


def test_today_game_that_starts_during_the_run_is_not_recorded() -> None:
    kickoff = NOW + timedelta(minutes=10)
    clock_now = [NOW]
    fake = _Fake(
        "hockey",
        [_ev(kickoff, event_id=1)],
        on_predict=lambda: clock_now.__setitem__(0, kickoff + timedelta(seconds=1)),
    )
    result = run_watchlist_today(
        _watched(("hockey", "NHL", "COL")),
        {"hockey": fake.adapter()},
        clock=lambda: clock_now[0],
        tz=LA,
    )
    (game,) = result.games
    assert game.status is EventStatus.STARTED and game.prediction is None
    assert "discarded" in game.note
    assert "persist" not in " ".join(fake.log)


def test_today_reverifies_schedule_state_before_inference() -> None:
    fake = _Fake("hockey", [_ev(NOW + timedelta(hours=1), event_id=1)])
    adapter = fake.adapter()
    reads = {"n": 0}
    original = adapter.list_events
    assert original is not None

    def flaky_list() -> Any:
        reads["n"] += 1
        events = list(original())
        if reads["n"] >= 2:  # the re-read before inference sees the game postponed
            return [_ev(NOW + timedelta(hours=1), event_id=1, state="POSTPONED")]
        return events

    result = run_watchlist_today(
        _watched(("hockey", "NHL", "COL")),
        {"hockey": replace(adapter, list_events=flaky_list)},
        clock=FIXED,
        tz=LA,
    )
    (game,) = result.games
    assert game.status is EventStatus.POSTPONED and game.prediction is None
    assert not [e for e in fake.log if e.startswith(("predict", "persist"))]


def test_today_reports_postponed_cancelled_and_missing_kickoff_explicitly() -> None:
    events = [
        _ev(NOW + timedelta(hours=2), event_id=1, state="PPD"),
        _ev(NOW + timedelta(hours=3), event_id=2, home="BOS", away="TOR", state="CANCELLED"),
        _ev(None, event_id=3, home="NYR", away="NJD", game_date=date(2026, 1, 10)),
        _ev(None, event_id=4, home="NYR", away="CHI", game_date=date(2026, 3, 1)),  # far away
    ]
    fake = _Fake("hockey", events)
    result = run_watchlist_today(
        _watched(*(("hockey", "NHL", t) for t in ("COL", "BOS", "NYR"))),
        {"hockey": fake.adapter()},
        clock=FIXED,
        tz=LA,
    )
    assert [g.status for g in result.games] == [EventStatus.POSTPONED, EventStatus.CANCELLED]
    assert not [e for e in fake.log if e.startswith("predict")]
    missing = [i for i in result.issues if i.reason is EventStatus.UNRELIABLE_KICKOFF]
    assert len(missing) == 1 and "NYR" in missing[0].subject
    assert result.exit_code == 0  # reported, but not a failure


def test_today_attaches_latest_verified_saved_prediction_for_started_games() -> None:
    kickoff = NOW - timedelta(hours=2)
    ledger = [
        _row(kickoff - timedelta(hours=5), tag="early"),
        _row(kickoff - timedelta(hours=1), tag="late"),
        _row(NOW, tag="after-start"),
    ]
    fake = _Fake("hockey", [_ev(kickoff, event_id=1)], ledger=ledger)
    result = run_watchlist_today(
        _watched(("hockey", "NHL", "COL")), {"hockey": fake.adapter()}, clock=FIXED, tz=LA
    )
    (game,) = result.games
    assert game.saved is not None and game.saved.row is not None
    assert game.saved.row["tag"] == "late" and game.prediction is None


def test_today_no_games_is_a_successful_empty_result() -> None:
    fake = _Fake("hockey", [_ev(NOW + timedelta(days=3), event_id=1)])
    result = run_watchlist_today(
        _watched(("hockey", "NHL", "COL")), {"hockey": fake.adapter()}, clock=FIXED, tz=LA
    )
    assert result.games == [] and result.issues == [] and result.exit_code == 0
    assert fake.log == ["sync"]  # nothing to predict, so the model is never loaded


def test_today_sync_failure_warns_that_cached_schedules_may_be_incomplete() -> None:
    fake = _Fake("hockey", [], sync_error=ConnectionError("offline"))
    result = run_watchlist_today(
        _watched(("hockey", "NHL", "COL")), {"hockey": fake.adapter()}, clock=FIXED, tz=LA
    )
    assert result.games == [] and result.exit_code == 0
    assert any("cached schedules may be incomplete" in w for w in result.warnings)


def test_today_failures_and_exit_codes() -> None:
    upcoming = _ev(NOW + timedelta(hours=1), event_id=1)
    underway = _ev(NOW - timedelta(hours=1), event_id=2, home="BOS", away="TOR")
    watched_h = _watched(("hockey", "NHL", "COL"), ("hockey", "NHL", "BOS"))

    missing_model = _Fake("hockey", [upcoming, underway], load_error=ArtifactsMissingError("none"))
    res = run_watchlist_today(watched_h, {"hockey": missing_model.adapter()}, clock=FIXED, tz=LA)
    assert [g.event.event_id for g in res.games] == [2, 1]  # status-only game still shown
    assert [i.reason for i in res.issues] == [WatchedSkipReason.NO_TRAINED_ARTIFACTS]
    assert res.exit_code == 1

    failing = _Fake("hockey", [upcoming], predict_error=RuntimeError("boom"))
    res = run_watchlist_today(watched_h, {"hockey": failing.adapter()}, clock=FIXED, tz=LA)
    assert res.exit_code == 1 and "boom" in res.issues[0].detail

    # Mixed results keep partial success: one sport predicted, another sport's schedule missing.
    ok = _Fake("hockey", [upcoming])
    broken = _Fake("soccer", [], list_error=FileNotFoundError("no matches table"))
    res = run_watchlist_today(
        [*watched_h, *_watched(("soccer", "EPL", "ARS"))],
        {"hockey": ok.adapter(), "soccer": broken.adapter()},
        clock=FIXED,
        tz=LA,
    )
    assert len(res.generated) == 1 and res.issues and res.exit_code == 0

    only_broken = run_watchlist_today(
        _watched(("soccer", "EPL", "ARS")), {"soccer": broken.adapter()}, clock=FIXED, tz=LA
    )
    assert only_broken.exit_code == 1
    no_adapter = run_watchlist_today(_watched(("football", "NFL", "KC")), {}, clock=FIXED, tz=LA)
    assert no_adapter.exit_code == 1
