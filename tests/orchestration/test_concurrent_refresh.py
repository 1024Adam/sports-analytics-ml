"""Concurrent cross-sport refresh keeps each sport's pipeline, outcome and order intact."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from sports_ml.core.data.concurrency import ConcurrencyLimits, ExecutionBudget
from sports_ml.core.data.locks import file_lock
from sports_ml.orchestration.refresh import (
    IngestionReport,
    InsufficientTrainingDataError,
    SportRefreshResult,
    TrainingSummary,
    run_refresh,
)

SPORTS = ["hockey", "soccer", "baseball", "football"]


def _budget(sports: int, requests: int = 1) -> ExecutionBudget | None:
    if sports == 1 and requests == 1:
        return None
    return ExecutionBudget(ConcurrencyLimits(sport_workers=sports, provider_requests=requests))


class _Pipeline:
    """Fake sport pipeline that records overlap, step order and published bundles."""

    def __init__(self, tmp_path: Path, budget: ExecutionBudget | None = None) -> None:
        self.tmp_path = tmp_path
        self.budget = budget
        self._lock = threading.Lock()
        self._active = 0
        self.peak = 0
        self.steps: dict[str, list[str]] = {}
        self.requests_in_flight = 0
        self.peak_requests = 0
        self.fail_ingest: set[str] = set()
        self.warn_ingest: set[str] = set()
        self.fail_train: dict[str, Exception] = {}

    def _step(self, sport: str, name: str) -> None:
        with self._lock:
            self.steps.setdefault(sport, []).append(name)

    def ingest(self, sport: str, report: IngestionReport) -> None:
        with self._lock:
            self._active += 1
            self.peak = max(self.peak, self._active)
        try:
            self._step(sport, "ingest")
            for _ in range(3):  # a nested pool of requests against this sport's provider
                if self.budget is not None:
                    with self.budget.provider_request("shared-provider"):
                        self._request()
                else:
                    self._request()
            if sport in self.fail_ingest:
                report.fail(f"{sport} required feed failed")
            if sport in self.warn_ingest:
                report.warn(f"{sport} optional feed failed")
            report.note(f"{sport} caught up")
        finally:
            with self._lock:
                self._active -= 1

    def _request(self) -> None:
        with self._lock:
            self.requests_in_flight += 1
            self.peak_requests = max(self.peak_requests, self.requests_in_flight)
        time.sleep(0.02)
        with self._lock:
            self.requests_in_flight -= 1

    def train(self, sport: str) -> TrainingSummary:
        self._step(sport, "train")
        time.sleep(0.03)
        if sport in self.fail_train:
            raise self.fail_train[sport]
        bundle = self.tmp_path / sport / "latest"
        bundle.mkdir(parents=True, exist_ok=True)
        (bundle / "metadata.json").write_text(sport)
        self._step(sport, "publish")
        return TrainingSummary(bundle, "v1", "2020-01-01", "2026-01-01", 100, 50, True)


def _outcome(results: list[SportRefreshResult]) -> list[tuple[str, str, str | None, bool]]:
    return [(r.sport, r.ingestion.outcome, r.error, r.training is not None) for r in results]


def test_concurrent_sports_overlap_but_never_exceed_the_cap(tmp_path: Path) -> None:
    sequential = _Pipeline(tmp_path / "seq")
    expected = run_refresh(SPORTS, sequential.ingest, sequential.train)

    budget = _budget(2)
    concurrent = _Pipeline(tmp_path / "par", budget)
    results = run_refresh(SPORTS, concurrent.ingest, concurrent.train, budget=budget)

    assert sequential.peak == 1 and concurrent.peak == 2
    assert _outcome(results) == _outcome(expected)  # same outcomes, same (original) order
    assert [r.sport for r in results] == SPORTS
    assert budget is not None and budget.snapshot().peak_in_flight["sport"] == 2
    for sport in SPORTS:  # every sport kept its own ingest -> train -> publish order
        assert concurrent.steps[sport] == ["ingest", "train", "publish"]


def test_nested_request_pools_share_the_provider_budget_across_sports(tmp_path: Path) -> None:
    budget = _budget(2, requests=1)
    pipeline = _Pipeline(tmp_path, budget)

    run_refresh(SPORTS, pipeline.ingest, pipeline.train, budget=budget)

    assert pipeline.peak == 2  # two sports ingesting at once...
    assert pipeline.peak_requests == 1  # ...but one request at a time against the same provider
    assert budget is not None
    assert budget.snapshot().acquired["provider:shared-provider"] == 12


def test_a_failing_sport_never_stops_or_changes_the_others(tmp_path: Path) -> None:
    outcomes: list[
        tuple[
            list[tuple[str, str, str | None, bool]], dict[str, list[str]], list[SportRefreshResult]
        ]
    ] = []
    for workers in (1, 2):
        budget = _budget(workers)
        pipeline = _Pipeline(tmp_path / str(workers), budget)
        pipeline.fail_ingest = {"soccer"}  # required feed failure: must not publish
        pipeline.warn_ingest = {"football"}
        pipeline.fail_train = {"baseball": InsufficientTrainingDataError("only 3 games")}
        results = run_refresh(SPORTS, pipeline.ingest, pipeline.train, budget=budget)
        outcomes.append((_outcome(results), pipeline.steps, results))

    assert outcomes[0][0] == outcomes[1][0]
    by_sport = {r.sport: r for r in outcomes[1][2]}
    assert by_sport["hockey"].ok and by_sport["football"].ok
    assert by_sport["football"].ingestion.outcome == "ok with warnings"
    assert not by_sport["soccer"].ok and "training skipped" in str(by_sport["soccer"].error)
    assert "train" not in outcomes[1][1]["soccer"]  # nothing is trained from incomplete ingestion
    assert not by_sport["baseball"].ok and "only 3 games" in str(by_sport["baseball"].error)
    assert not (tmp_path / "2" / "soccer").exists()  # no bundle was exposed for the failed sport
    assert (tmp_path / "2" / "hockey" / "latest" / "metadata.json").exists()


def test_an_unexpected_training_error_is_captured_per_sport(tmp_path: Path) -> None:
    budget = _budget(2)
    pipeline = _Pipeline(tmp_path, budget)
    pipeline.fail_train = {"hockey": RuntimeError("disk full")}

    results = run_refresh(SPORTS[:2], pipeline.ingest, pipeline.train, budget=budget)

    assert "Training failed: RuntimeError: disk full" in str(results[0].error)
    assert results[1].ok


@pytest.mark.parametrize("workers", [1, 2])
def test_a_refresh_already_running_for_a_sport_is_rejected_not_interleaved(
    tmp_path: Path, workers: int
) -> None:
    budget = _budget(workers)
    pipeline = _Pipeline(tmp_path / "out", budget)
    lock_dir = tmp_path / "artifacts"

    with file_lock(lock_dir / "soccer.refresh"):  # another terminal is refreshing soccer
        results = run_refresh(
            SPORTS[:2], pipeline.ingest, pipeline.train, budget=budget, lock_dir=lock_dir
        )

    by_sport = {r.sport: r for r in results}
    assert by_sport["hockey"].ok
    assert not by_sport["soccer"].ok
    assert "already running" in str(by_sport["soccer"].error)
    assert by_sport["soccer"].ingestion.outcome == "failed"
    assert "soccer" not in pipeline.steps  # nothing was ingested, trained or published


def test_the_refresh_lock_is_released_after_each_sport(tmp_path: Path) -> None:
    pipeline = _Pipeline(tmp_path / "out")
    lock_dir = tmp_path / "artifacts"

    first = run_refresh(["hockey"], pipeline.ingest, pipeline.train, lock_dir=lock_dir)
    second = run_refresh(["hockey"], pipeline.ingest, pipeline.train, lock_dir=lock_dir)

    assert first[0].ok and second[0].ok
