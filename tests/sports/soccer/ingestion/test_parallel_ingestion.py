"""Bounded concurrent soccer ingestion (FPL summaries, overlapping feeds) matches sequential."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from sports_ml.config import get_settings
from sports_ml.core.data.concurrency import ConcurrencyLimits, ExecutionBudget
from sports_ml.orchestration.refresh import IngestionReport
from sports_ml.sports.soccer.ingestion import (
    FootballDataClient,
    FPLAPIClient,
    UnderstatClient,
)
from sports_ml.sports.soccer.service import run_soccer_ingestion
from tests.fixtures.providers import FakeProvider, record_retry_sleeps
from tests.fixtures.soccer import write_offline_soccer_fixtures
from tests.golden.digest import digest

SUMMARIES = r"^/api/element-summary/\d+/$"


@pytest.fixture
def capture(tmp_path: Path) -> Path:
    raw = tmp_path / "capture"
    write_offline_soccer_fixtures(raw)
    return raw / "fpl_api"


def _provider(capture: Path, **kwargs: Any) -> FakeProvider:
    def read(relative: str) -> Any:
        return json.loads((capture / relative).read_text())

    return FakeProvider(
        [
            (r"^/api/bootstrap-static/$", lambda m: read("bootstrap_static.json")),
            (r"^/api/fixtures/$", lambda m: read("fixtures.json")),
            (r"^/api/element-summary/(\d+)/$", lambda m: read(f"element_summaries/{m[1]}.json")),
        ],
        **kwargs,
    )


@pytest.fixture(autouse=True)
def _instant_backoff(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    return record_retry_sleeps(
        monkeypatch,
        FPLAPIClient._get_json,
        FootballDataClient._download_csv_text,
        UnderstatClient._fetch_league_json,
    )


def _run(
    root: Path, provider: FakeProvider, workers: int, monkeypatch: pytest.MonkeyPatch
) -> tuple[IngestionReport, ExecutionBudget | None]:
    provider.install(monkeypatch)
    budget = ExecutionBudget(ConcurrencyLimits(provider_requests=workers)) if workers > 1 else None
    report = IngestionReport("soccer")
    run_soccer_ingestion(
        get_settings(root_dir=root), seasons="20242025", refresh=report, budget=budget
    )
    return report, budget


def _silver(root: Path) -> dict[str, str]:
    silver = root / "data" / "silver" / "soccer"
    return {p.name: digest(pl.read_parquet(p)) for p in sorted(silver.glob("*.parquet"))}


def _cache(root: Path) -> dict[str, bytes]:
    raw = root / "data" / "raw"
    return {
        str(p.relative_to(raw)): gzip.decompress(p.read_bytes()) for p in sorted(raw.rglob("*.gz"))
    }


def _snapshot(root: Path, report: IngestionReport, provider: FakeProvider) -> dict[str, Any]:
    return {
        "silver": _silver(root),
        "cache": _cache(root),
        "failures": report.required_failures,
        "warnings": report.warnings,
        "notes": report.notes,
        "attempts": dict(provider.attempts),
    }


def test_parallel_summaries_overlap_and_match_sequential(
    tmp_path: Path, capture: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sequential_provider = _provider(capture)
    sequential_report, _ = _run(tmp_path / "seq", sequential_provider, 1, monkeypatch)
    sequential = _snapshot(tmp_path / "seq", sequential_report, sequential_provider)

    parallel_provider = _provider(capture, rendezvous=4, rendezvous_pattern=SUMMARIES)
    parallel_report, budget = _run(tmp_path / "par", parallel_provider, 4, monkeypatch)
    parallel = _snapshot(tmp_path / "par", parallel_report, parallel_provider)

    assert sequential_provider.peak_in_flight["fantasy.premierleague.com"] == 1
    assert parallel_provider.peak_in_flight["fantasy.premierleague.com"] == 4
    assert budget is not None
    assert budget.snapshot().peak_in_flight["provider:fpl"] == 4
    assert parallel == sequential
    assert any(name.startswith("outfield_match_logs") for name in sequential["silver"])
    # Football-Data and Understat are unpublished here: optional/required outcomes agree too.
    assert any("Football-Data" in w for w in sequential["warnings"])


def test_player_summary_failures_and_retries_match_sequential(
    tmp_path: Path, capture: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshots = []
    for workers in (1, 4):
        provider = _provider(capture)
        provider.failures["/api/element-summary/103/"] = [500] * 9  # never recovers
        provider.failures["/api/element-summary/202/"] = [503, 500]  # recovers on 3rd attempt
        report, _ = _run(tmp_path / str(workers), provider, workers, monkeypatch)
        snapshots.append(_snapshot(tmp_path / str(workers), report, provider))

    assert snapshots[0] == snapshots[1]
    assert any("1 FPL player summaries failed" in w for w in snapshots[0]["warnings"])
    assert snapshots[0]["attempts"]["/api/element-summary/103/"] == 3
    assert snapshots[0]["attempts"]["/api/element-summary/202/"] == 3


def test_summaries_wait_for_a_successful_bootstrap(
    tmp_path: Path, capture: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for workers in (1, 4):
        provider = _provider(capture)
        provider.failures["/api/bootstrap-static/"] = [500] * 9
        report, _ = _run(tmp_path / str(workers), provider, workers, monkeypatch)

        assert not any("element-summary" in path for path in provider.attempts)
        assert any("FPL bootstrap/fixtures refresh failed" in f for f in report.required_failures)
        assert "/api/fixtures/" not in provider.attempts  # fixtures follow a good bootstrap
