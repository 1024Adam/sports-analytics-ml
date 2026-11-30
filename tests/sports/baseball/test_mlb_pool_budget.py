"""The existing MLB boxscore pool keeps its default workers and obeys an opt-in budget."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from sports_ml.core.data.concurrency import ConcurrencyLimits, ExecutionBudget
from sports_ml.orchestration.refresh import IngestionReport
from sports_ml.sports.baseball import service as baseball_service


class _Client:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._in_flight = 0
        self.peak = 0

    def fetch_boxscore(self, game_id: int, *, is_final: bool = True) -> dict[str, Any]:
        with self._lock:
            self._in_flight += 1
            self.peak = max(self.peak, self._in_flight)
        try:
            threading.Event().wait(0.05)
        finally:
            with self._lock:
                self._in_flight -= 1
        return {}


def _download(tmp_path: Path, budget: ExecutionBudget | None) -> _Client:
    games = pl.DataFrame(
        {
            "game_id": list(range(1, 17)),
            "season": [2026] * 16,
            "game_state": ["FINAL"] * 16,
        }
    )
    client = _Client()
    baseball_service._download_mlb_boxscores(
        client,  # type: ignore[arg-type]
        games,
        tmp_path / "boxscores",
        seasons={2026},
        report=IngestionReport("baseball"),
        budget=budget,
    )
    return client


def test_default_pool_size_is_unchanged_without_a_budget(tmp_path: Path) -> None:
    assert _download(tmp_path, None).peak > 2


@pytest.mark.parametrize("cap", [1, 2])
def test_budget_caps_the_pool_and_counts_provider_requests(tmp_path: Path, cap: int) -> None:
    budget = ExecutionBudget(ConcurrencyLimits(provider_requests=cap))

    client = _download(tmp_path, budget)

    assert client.peak == cap
    assert budget.snapshot().acquired["provider:mlb"] == 16
