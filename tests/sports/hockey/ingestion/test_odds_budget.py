"""The ESPN odds pool must respect the per-provider request limit, request by request."""

from __future__ import annotations

import asyncio
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest

from sports_ml.core.data.concurrency import ConcurrencyLimits, ExecutionBudget
from sports_ml.sports.hockey.ingestion.odds import NHLOddsIngestor

EVENTS = 8


def _scoreboard() -> dict[str, Any]:
    teams = (("home", "BOS"), ("away", "TOR"))
    return {
        "events": [
            {
                "id": str(i),
                "date": "2026-11-29T23:00Z",
                "competitions": [
                    {
                        "competitors": [
                            {"homeAway": s, "team": {"abbreviation": n}} for s, n in teams
                        ]
                    }
                ],
            }
            for i in range(EVENTS)
        ]
    }


class _Probe:
    def __init__(self) -> None:
        self.in_flight = 0
        self.peak = 0

    async def get(self, url: str, **_: Any) -> httpx.Response:
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            await asyncio.sleep(0.02)
        finally:
            self.in_flight -= 1
        request = httpx.Request("GET", url)
        if url.endswith("/odds"):
            return httpx.Response(200, json={"items": []}, request=request)
        return httpx.Response(200, json=_scoreboard(), request=request)


@pytest.fixture
def probe(monkeypatch: pytest.MonkeyPatch) -> _Probe:
    fake = _Probe()

    async def get(_client: httpx.AsyncClient, url: str, **kwargs: Any) -> httpx.Response:
        return await fake.get(url, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    return fake


@pytest.mark.parametrize("limit", [1, 3])
def test_odds_requests_never_exceed_the_provider_limit(
    probe: _Probe, tmp_path: Path, limit: int
) -> None:
    budget = ExecutionBudget(ConcurrencyLimits(provider_requests=limit))
    NHLOddsIngestor(cache_dir=tmp_path, budget=budget).fetch_espn_date_odds(date(2026, 11, 29))

    assert probe.peak == limit
    assert budget.snapshot().peak_in_flight["provider:odds"] == limit
    assert budget.snapshot().acquired["provider:odds"] >= EVENTS


def test_odds_pool_is_unchanged_without_a_budget(probe: _Probe, tmp_path: Path) -> None:
    NHLOddsIngestor(cache_dir=tmp_path).fetch_espn_date_odds(date(2026, 11, 29))

    assert probe.peak == EVENTS
