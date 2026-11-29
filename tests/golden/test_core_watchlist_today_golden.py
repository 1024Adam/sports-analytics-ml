"""Golden regression digests for `run_watchlist_today` (Phase 5 split)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from sports_ml.core.watchlist.watchlist import (
    ArtifactsMissingError,
    GameSlot,
    LedgerSpec,
    ScheduledEvent,
    WatchedTeam,
    WatchlistSportAdapter,
)
from sports_ml.core.watchlist.watchlist_today import run_watchlist_today
from tests.golden.digest import digest

LA = ZoneInfo("America/Los_Angeles")
NOW = datetime(2026, 1, 10, 18, tzinfo=UTC)
SPEC = LedgerSpec("game_id", "game_date", "event_seq", "league")


@dataclass(frozen=True)
class _Pred:
    tag: str
    kickoff: datetime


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


def _team(sport: str, league: str, team: str, label: str | None = None) -> WatchedTeam:
    return WatchedTeam(sport=sport, league=league, team=team, label=label)


def _adapter(
    sport: str,
    events: list[ScheduledEvent],
    *,
    log: list[str],
    ledger: list[dict[str, Any]] | None = None,
    sync_error: Exception | None = None,
    list_error: Exception | None = None,
    load_error: Exception | None = None,
    predict_error: Exception | None = None,
    persist_error: Exception | None = None,
    on_predict: Callable[[], None] | None = None,
) -> WatchlistSportAdapter:
    def sync() -> None:
        log.append(f"{sport}:sync")
        if sync_error is not None:
            raise sync_error

    def list_events() -> list[ScheduledEvent]:
        if list_error is not None:
            raise list_error
        return list(events)

    def load() -> object:
        log.append(f"{sport}:load")
        if load_error is not None:
            raise load_error
        return object()

    def predict(_p: Any, ev: ScheduledEvent) -> _Pred:
        log.append(f"{sport}:predict:{ev.event_id}")
        if predict_error is not None:
            raise predict_error
        if on_predict is not None:
            on_predict()
        return _Pred(f"{ev.event_id}-{ev.event_seq}", ev.kickoff_utc or NOW)

    def persist(_p: Any, pred: Any) -> None:
        log.append(f"{sport}:persist:{pred.tag}")
        if persist_error is not None:
            raise persist_error

    return WatchlistSportAdapter(
        sport,
        sync,
        load,
        lambda *a: [],
        lambda p: GameSlot(NOW, False),
        list_events=list_events,
        predict_event=predict,
        persist=persist,
        load_ledger=lambda: list(ledger or []),
        ledger_spec=SPEC,
        saved_players=lambda ev, row: {"players": row.get("tag")},
    )


def _row(stamp: datetime | None, *, gid: int, tag: str) -> dict[str, Any]:
    return {
        "game_id": gid,
        "game_date": date(2026, 1, 10),
        "home_team": "BOS",
        "away_team": "TOR",
        "event_seq": 1,
        "league": "NHL",
        "predicted_at_utc": stamp,
        "tag": tag,
    }


def _run(adapters: dict[str, WatchlistSportAdapter], teams: list[WatchedTeam], **kw: Any) -> Any:
    messages: list[str] = []
    result = run_watchlist_today(
        teams, adapters, clock=kw.pop("clock", lambda: NOW), tz=LA, on_event=messages.append, **kw
    )
    return {"result": result, "exit": result.exit_code, "messages": messages}


def test_watchlist_today_mixed_sports_golden() -> None:
    log: list[str] = []
    h = NOW + timedelta(hours=1)
    hockey_events = [
        _ev(h, event_id=1),
        _ev(NOW - timedelta(hours=2), event_id=2, home="BOS", away="TOR"),
        _ev(NOW - timedelta(hours=5), event_id=3, home="NYR", away="NJD", state="FINAL"),
        _ev(NOW + timedelta(hours=2), event_id=4, home="CHI", away="DAL", state="PPD"),
        _ev(None, event_id=5, home="NYR", away="CHI"),
        _ev(NOW + timedelta(days=3), event_id=6, home="BOS", away="MTL"),
    ]
    ledger = [
        _row(NOW - timedelta(hours=6), gid=2, tag="early"),
        _row(NOW - timedelta(hours=3), gid=2, tag="late"),
        _row(NOW, gid=2, tag="post"),
    ]
    adapters = {
        "hockey": _adapter("hockey", hockey_events, log=log, ledger=ledger),
        "soccer": _adapter(
            "soccer",
            [_ev(h, sport="soccer", league="EPL", home="ARS", away="MCI", event_id=None)],
            log=log,
            load_error=ArtifactsMissingError("no bundle"),
        ),
        "baseball": _adapter("baseball", [], log=log, list_error=RuntimeError("schedule down")),
        "football": _adapter(
            "football",
            [_ev(h, sport="football", league="NFL", home="KC", away="BUF", event_id=9)],
            log=log,
            sync_error=ConnectionError("offline"),
            predict_error=ValueError("bad features"),
        ),
        "rugby": _adapter(
            "rugby",
            [_ev(h, sport="rugby", league="RU", home="AAA", away="BBB", event_id=11)],
            log=log,
            persist_error=OSError("disk full"),
        ),
        "nolist": replace(_adapter("nolist", [], log=log), list_events=None),
    }
    teams = [
        _team("hockey", "NHL", "COL", "Avs"),
        _team("hockey", "NHL", "BOS"),
        _team("hockey", "NHL", "NYR"),
        _team("hockey", "NHL", "CHI"),
        _team("hockey", "NHL", "VGK"),
        _team("soccer", "EPL", "ARS"),
        _team("baseball", "MLB", "LAD"),
        _team("football", "NFL", "KC"),
        _team("rugby", "RU", "AAA"),
        _team("nolist", "XX", "ZZZ"),
        _team("tennis", "ATP", "XYZ"),
    ]
    out = _run(adapters, teams)
    assert digest([out, log]) == "aabd4a8347248156"


def test_watchlist_today_game_starts_mid_run_and_vanishes_golden() -> None:
    log: list[str] = []
    kickoff = NOW + timedelta(minutes=10)
    clock = [NOW]
    started = _adapter(
        "hockey",
        [_ev(kickoff, event_id=1)],
        log=log,
        on_predict=lambda: clock.__setitem__(0, kickoff + timedelta(seconds=1)),
    )
    out = _run({"hockey": started}, [_team("hockey", "NHL", "COL")], clock=lambda: clock[0])

    base = _adapter("hockey", [_ev(NOW + timedelta(hours=1), event_id=1)], log=log)
    original = base.list_events
    assert original is not None
    upcoming = _ev(NOW + timedelta(hours=1), event_id=1)

    def scripted(script: list[str]) -> Callable[[], Any]:
        """Per-call schedule behavior: ok / gone / boom / ppd (call 1 is the slate read)."""
        calls = {"n": 0}

        def read() -> Any:
            step = script[min(calls["n"], len(script) - 1)]
            calls["n"] += 1
            if step == "boom":
                raise RuntimeError("schedule re-read failed")
            if step == "gone":
                return []
            if step == "ppd":
                return [_ev(NOW + timedelta(hours=1), event_id=1, state="PPD")]
            return [upcoming]

        return read

    runs = [
        _run({"hockey": replace(base, list_events=scripted(s))}, [_team("hockey", "NHL", "COL")])
        for s in (
            ["ok", "gone"],
            ["ok", "ppd"],
            ["ok", "boom"],
            ["ok", "ok", "boom"],
            ["ok", "ok", "gone"],
            ["ok", "ok", "ppd"],
            ["ok", "ok", "ok"],
        )
    ]
    assert digest([out, runs, log]) == "83976e7ce1bf0bdd"


def test_watchlist_today_doubleheader_dedup_and_ledger_errors_golden() -> None:
    log: list[str] = []
    g1 = _ev(NOW - timedelta(hours=1), sport="baseball", league="MLB", home="LAD", away="SDP",
             event_id=-1, seq=1)  # fmt: skip
    g2 = _ev(NOW - timedelta(hours=1), sport="baseball", league="MLB", home="LAD", away="SDP",
             event_id=-1, seq=2)  # fmt: skip
    broken = replace(_adapter("baseball", [g1, g2], log=log), load_ledger=_boom)
    no_ledger = replace(_adapter("baseball", [g1], log=log), load_ledger=None, ledger_spec=None)
    teams = [_team("baseball", "MLB", "LAD"), _team("baseball", "MLB", "SDP")]
    outs = [_run({"baseball": a}, teams) for a in (broken, no_ledger)]
    assert digest([outs, log]) == "12142cdaa9b77fd6"


def _boom() -> list[dict[str, Any]]:
    raise RuntimeError("ledger unreadable")


def test_watchlist_today_empty_golden() -> None:
    assert digest(_run({}, [])) == "ff931b5ba0fde9c1"
