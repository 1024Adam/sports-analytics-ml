"""Replay captured provider responses from a raw cache, with injected latency and request logging.

Used only by `benchmarks/baseline.py`. It patches `httpx`'s default transports in the benchmarked
process so that every provider request is answered from the *source* raw cache (responses that
were captured by earlier live ingestion) instead of the network. That makes a cold-cache
ingestion replayable and deterministic, and, unlike the CLI, records every request.

Environment:
    SPORTS_ML_REPLAY_SOURCE      raw cache directory to serve responses from (required)
    SPORTS_ML_REPLAY_LATENCY_MS  simulated per-request latency in ms (default 150)
    SPORTS_ML_REPLAY_LOG         JSON-lines file receiving one record per request

Requests with no captured response get a 404 and are logged as unmapped, so the summary shows
how faithful a replay is. Only the real transports are replaced; clients constructed with an
explicit `transport=` (tests) are unaffected.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse

import httpx

_ROUTES: list[tuple[str, str, Callable[[re.Match[str]], str]]] = [
    (
        "api-web.nhle.com",
        r"^/v1/club-schedule-season/(\w+)/(\d+)$",
        lambda m: f"nhl_api/schedules/club_{m[1]}_{m[2]}.json.gz",
    ),
    (
        "api-web.nhle.com",
        r"^/v1/gamecenter/(\d+)/boxscore$",
        lambda m: f"nhl_api/boxscores/{m[1]}.json.gz",
    ),
    (
        "api-web.nhle.com",
        r"^/v1/gamecenter/(\d+)/landing$",
        lambda m: f"nhl_api/landings/{m[1]}.json.gz",
    ),
    (
        "api-web.nhle.com",
        r"^/v1/schedule/(\d{4}-\d{2}-\d{2})$",
        lambda m: f"nhl_api/schedules/schedule_{m[1]}.json.gz",
    ),
    (
        "moneypuck.com",
        r"^/moneypuck/playerData/careers/gameByGame/all_teams\.csv$",
        lambda m: "moneypuck/teams_all.csv.gz",
    ),
    (
        "peter-tanner.com",
        r"^/moneypuck/downloads/seasonPlayersSummary/(skaters|goalies)/(\d{4})\.zip$",
        lambda m: f"moneypuck/{m[1]}_{m[2]}.csv.gz",
    ),
    (
        "fantasy.premierleague.com",
        r"^/api/bootstrap-static/$",
        lambda m: "fpl_api/bootstrap_static.json.gz",
    ),
    (
        "fantasy.premierleague.com",
        r"^/api/fixtures/$",
        lambda m: "fpl_api/fixtures.json.gz",
    ),
    (
        "fantasy.premierleague.com",
        r"^/api/element-summary/(\d+)/$",
        lambda m: f"fpl_api/element_summaries/{m[1]}.json.gz",
    ),
    (
        "understat.com",
        r"^/getLeagueData/EPL/(\d{4})$",
        lambda m: f"understat/epl_teams_{m[1]}.json.gz",
    ),
    (
        "www.football-data.co.uk",
        r"^/mmz4281/(\d{4})/E0\.csv$",
        lambda m: f"football_data/E0_{m[1]}.csv.gz",
    ),
]


def resolve_capture(source: Path, host: str, path: str) -> Path | None:
    """Captured cache file answering `host`/`path`, or `None` when nothing was captured."""
    if host == "api-web.nhle.com" and re.match(r"^/v1/schedule/(now|\d{4}-\d{2}-\d{2})$", path):
        # Weeks that are not yet final are never cached, so `/schedule/now` and the current
        # window have no capture; the newest captured week stands in for them.
        schedules = source / "nhl_api" / "schedules"
        exact = schedules / f"schedule_{path.rsplit('/', 1)[1]}.json.gz"
        weeks = sorted(schedules.glob("schedule_????-??-??.json.gz"))
        if exact.exists():
            return exact
        return weeks[-1] if weeks else None
    for route_host, pattern, to_rel in _ROUTES:
        if host != route_host:
            continue
        match = re.match(pattern, path)
        if match is None:
            continue
        candidate = source / to_rel(match)
        if candidate.exists():
            return candidate
        legacy = candidate.with_suffix("") if candidate.suffix == ".gz" else candidate
        return legacy if legacy.exists() else None
    return None


def _read_body(path: Path) -> bytes:
    raw = path.read_bytes()
    return gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw


class Replayer:
    def __init__(self, source: Path, latency_s: float, log_path: Path | None) -> None:
        self.source = source
        self.latency_s = latency_s
        self.log_path = log_path
        self._lock = threading.Lock()

    def respond(self, request: httpx.Request, *, sleep: Callable[[float], None]) -> httpx.Response:
        url = urlparse(str(request.url))
        capture = resolve_capture(self.source, url.hostname or "", url.path)
        started = time.time()
        sleep(self.latency_s)
        if capture is None:
            response = httpx.Response(404, content=b"not captured", request=request)
        else:
            response = httpx.Response(200, content=_read_body(capture), request=request)
        self._log(url.hostname or "", url.path, response.status_code, started, capture is not None)
        return response

    def _log(self, host: str, path: str, status: int, started: float, mapped: bool) -> None:
        if self.log_path is None:
            return
        record = {
            "host": host,
            "path": path,
            "status": status,
            "mapped": mapped,
            "t0": started,
            "t1": time.time(),
        }
        with self._lock, self.log_path.open("a") as log:
            log.write(json.dumps(record) + "\n")


def install(source: Path, latency_s: float, log_path: Path | None) -> None:
    replayer = Replayer(source, latency_s, log_path)

    def handle_request(self: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        return replayer.respond(request, sleep=time.sleep)

    async def handle_async_request(
        self: httpx.AsyncHTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        import asyncio  # noqa: PLC0415

        await asyncio.sleep(replayer.latency_s)
        return replayer.respond(request, sleep=lambda _s: None)

    httpx.HTTPTransport.handle_request = handle_request  # type: ignore[method-assign]
    httpx.AsyncHTTPTransport.handle_async_request = handle_async_request  # type: ignore[method-assign]


def install_from_env() -> None:
    source = os.environ.get("SPORTS_ML_REPLAY_SOURCE")
    if not source:
        raise RuntimeError("SPORTS_ML_REPLAY_SOURCE is required for replay.")
    latency_ms = float(os.environ.get("SPORTS_ML_REPLAY_LATENCY_MS", "150"))
    log = os.environ.get("SPORTS_ML_REPLAY_LOG")
    install(Path(source), latency_ms / 1000.0, Path(log) if log else None)


def summarize(log_path: Path) -> dict[str, object]:
    """Request counts per host, unmapped/failed counts, and peak simultaneous requests."""
    records = (
        [json.loads(line) for line in log_path.read_text().splitlines()]
        if log_path.exists()
        else []
    )
    events = sorted([(r["t0"], 1) for r in records] + [(r["t1"], -1) for r in records])
    peak = current = 0
    for _, delta in events:
        current += delta
        peak = max(peak, current)
    by_host: dict[str, int] = {}
    for r in records:
        by_host[r["host"]] = by_host.get(r["host"], 0) + 1
    return {
        "requests": len(records),
        "by_host": by_host,
        "unmapped": sum(1 for r in records if not r["mapped"]),
        "unmapped_examples": [r["path"] for r in records if not r["mapped"]][:5],
        "peak_in_flight": peak,
    }
