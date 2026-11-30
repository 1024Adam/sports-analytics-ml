"""Bounded concurrent NHL schedule/boxscore ingestion matches the sequential run."""

from __future__ import annotations

import gzip
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import polars as pl
import pytest

from sports_ml.core.data.concurrency import ConcurrencyLimits, ExecutionBudget
from sports_ml.orchestration.refresh import IngestionReport
from sports_ml.sports.hockey.constants import NHL_TEAMS_32
from sports_ml.sports.hockey.ingestion.nhl_api import NHLWebAPIClient
from sports_ml.sports.hockey.ingestion_steps import (
    _fetch_missing_boxscores,
    _ingest_target_seasons,
    _IngestState,
    _LivePlan,
)
from tests.fixtures.hockey import sample_boxscore_payload
from tests.fixtures.providers import FakeProvider, record_retry_sleeps
from tests.golden.digest import digest

SEASON = 20242025
TEAMS = list(NHL_TEAMS_32)
GAME_IDS = [2024020001 + i for i in range(16)]


def _games() -> list[dict[str, Any]]:
    return [
        {
            "id": gid,
            "season": SEASON,
            "gameType": 2,
            "gameDate": f"2024-10-{10 + i:02d}",
            "startTimeUTC": f"2024-10-{10 + i:02d}T23:00:00Z",
            "gameState": "FINAL",
            "homeTeam": {"abbrev": TEAMS[i], "score": 3},
            "awayTeam": {"abbrev": TEAMS[i + 16], "score": 2},
            "gameOutcome": {"lastPeriodType": "REG"},
        }
        for i, gid in enumerate(GAME_IDS)
    ]


def _club_payload(match: Any) -> dict[str, Any]:
    team = match[1]
    return {
        "games": [g for g in _games() if team in (g["homeTeam"]["abbrev"], g["awayTeam"]["abbrev"])]
    }


def _provider(**kwargs: Any) -> FakeProvider:
    return FakeProvider(
        [
            (r"^/v1/club-schedule-season/(\w+)/\d+$", _club_payload),
            (r"^/v1/gamecenter/(\d+)/boxscore$", lambda m: sample_boxscore_payload(int(m[1]))),
        ],
        **kwargs,
    )


def _state(
    tmp_path: Path, provider: FakeProvider, workers: int, *, refresh: IngestionReport | None = None
) -> tuple[_IngestState, ExecutionBudget | None]:
    budget = ExecutionBudget(ConcurrencyLimits(provider_requests=workers)) if workers > 1 else None
    client = NHLWebAPIClient(tmp_path / "nhl_api", transport=provider.transport, budget=budget)
    state = _IngestState(nhl_client=client, max_boxscores=None, refresh=refresh, workers=workers)
    return state, budget


def _ingest(state: _IngestState) -> None:
    _ingest_target_seasons(
        state,
        _LivePlan(
            start_date=None,
            end_date=None,
            target_seasons=[SEASON],
            active_season=SEASON,
            effective_current_season=True,
            team=None,
        ),
    )


def _cache_contents(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): gzip.decompress(p.read_bytes())
        for p in sorted(root.rglob("*.json.gz"))
    }


def _outcome(state: _IngestState) -> dict[str, Any]:
    return {
        "schedules": digest(state.schedule_frames),
        "teams": digest(state.team_frames),
        "skaters": digest(state.skater_frames),
        "goalies": digest(state.goalie_frames),
        "seen": sorted(state.seen_boxscore_ids),
        "failed": sorted(state.boxscore_failures),
        "fetched": state.boxscores_fetched,
    }


@pytest.fixture(autouse=True)
def _instant_backoff(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    return record_retry_sleeps(monkeypatch, NHLWebAPIClient._get_json)


def test_parallel_run_overlaps_within_the_cap_and_matches_sequential(tmp_path: Path) -> None:
    sequential_provider = _provider()
    sequential, _ = _state(tmp_path / "seq", sequential_provider, 1)
    _ingest(sequential)

    parallel_provider = _provider(rendezvous=4)
    parallel, budget = _state(tmp_path / "par", parallel_provider, 4)
    _ingest(parallel)

    assert sequential_provider.overall_peak() == 1
    assert parallel_provider.overall_peak() == 4  # 48 requests, every group of 4 truly overlapped
    assert budget is not None and budget.snapshot().peak_in_flight["provider:nhl"] == 4
    assert parallel_provider.total_requests == sequential_provider.total_requests == 32 + 16
    assert _outcome(parallel) == _outcome(sequential)
    assert _cache_contents(tmp_path / "par" / "nhl_api") == _cache_contents(
        tmp_path / "seq" / "nhl_api"
    )


def test_cap_is_enforced_below_the_pool_size(tmp_path: Path) -> None:
    provider = _provider(latency_s=0.02)
    state, budget = _state(tmp_path, provider, 2)
    # A budget at 2 with a bigger external pool still never exceeds 2 in-flight requests.
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(state.nhl_client.fetch_game_boxscore, GAME_IDS))

    assert provider.overall_peak() == 2
    assert budget is not None and budget.snapshot().acquired["provider:nhl"] == 16


@pytest.mark.parametrize("workers", [1, 4])
def test_partial_failures_and_retries_match_sequential(
    tmp_path: Path, workers: int, _instant_backoff: list[float]
) -> None:
    provider = _provider()
    provider.failures["/v1/gamecenter/2024020003/boxscore"] = [500] * 9  # never recovers
    provider.failures["/v1/gamecenter/2024020005/boxscore"] = [500, 503]  # recovers on retry
    report = IngestionReport("hockey")
    state, _ = _state(tmp_path, provider, workers, refresh=report)
    _ingest(state)

    assert sorted(state.boxscore_failures) == [2024020003]
    assert provider.attempts["/v1/gamecenter/2024020003/boxscore"] == 3
    assert provider.attempts["/v1/gamecenter/2024020005/boxscore"] == 3
    assert 2024020005 in state.seen_boxscore_ids and 2024020003 not in state.seen_boxscore_ids
    assert state.boxscores_fetched == 15
    assert len(_instant_backoff) == 4  # two retries each, never a real sleep


def test_failure_outcomes_are_identical_across_worker_counts(tmp_path: Path) -> None:
    outcomes = []
    for workers in (1, 4):
        provider = _provider()
        provider.failures["/v1/club-schedule-season/BOS/20242025"] = [500] * 9
        provider.failures["/v1/gamecenter/2024020007/boxscore"] = [500] * 9
        report = IngestionReport("hockey")
        state, _ = _state(tmp_path / str(workers), provider, workers, refresh=report)
        _ingest(state)
        outcomes.append(
            (_outcome(state), report.required_failures, provider.attempts.most_common(3))
        )

    assert outcomes[0][:2] == outcomes[1][:2]
    assert "BOS" in outcomes[0][1][0]


@pytest.mark.parametrize("workers", [1, 4])
def test_fail_fast_without_a_report_raises_the_first_error_in_order(
    tmp_path: Path, workers: int
) -> None:
    provider = _provider()
    for gid in (2024020004, 2024020009):
        provider.failures[f"/v1/gamecenter/{gid}/boxscore"] = [500] * 9
    state, _ = _state(tmp_path, provider, workers)

    with pytest.raises(httpx.HTTPStatusError) as excinfo:
        _ingest(state)

    assert excinfo.value.request.url.path == "/v1/gamecenter/2024020004/boxscore"


def test_duplicate_game_ids_are_fetched_once_but_recorded_per_occurrence(tmp_path: Path) -> None:
    games = pl.DataFrame(
        {
            "game_id": GAME_IDS[:4] * 2,
            "game_state": ["FINAL"] * 8,
            "game_date": [date(2024, 10, 10)] * 8,
        }
    )
    outputs = []
    for workers in (1, 4):
        provider = _provider()
        state, _ = _state(tmp_path / str(workers), provider, workers)
        frames = _fetch_missing_boxscores(state.nhl_client, games, set(), workers=workers)
        outputs.append((digest(frames), provider.total_requests))

    assert outputs[0][0] == outputs[1][0]
    assert outputs[1][1] == 4  # no duplicate request for the same cache key


@pytest.mark.parametrize(
    ("header", "expected"),
    [("2", [2.0]), ("999", [30.0]), ("Wed, 21 Oct 2026 07:28:00 GMT", [0.5])],
)
def test_retry_after_is_honored_capped_and_otherwise_ignored(
    tmp_path: Path, _instant_backoff: list[float], header: str, expected: list[float]
) -> None:
    provider = _provider()
    provider.failures["/v1/gamecenter/2024020001/boxscore"] = [(429, {"Retry-After": header})]
    state, _ = _state(tmp_path, provider, 1)

    state.nhl_client.fetch_game_boxscore(2024020001)

    assert _instant_backoff == expected
    assert provider.attempts["/v1/gamecenter/2024020001/boxscore"] == 2
