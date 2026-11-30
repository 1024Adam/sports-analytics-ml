"""Deterministic fake HTTP providers for concurrency tests.

`FakeProvider` is a thread-safe `httpx` handler that serves canned payloads, records every request
(attempt counts, per-host in-flight peaks) and can inject failures. A `rendezvous` makes
simultaneous requests (those matching `rendezvous_pattern`, default all) wait in groups of N,
which proves real overlap deterministically: a sequential run can never satisfy it, and a run
capped below N cannot either (the wait times out and the peak stays below N).
"""

from __future__ import annotations

import json
import re
import threading
from collections import Counter
from collections.abc import Callable
from typing import Any

import httpx
import pytest

Payload = Callable[[re.Match[str]], Any]


class FakeProvider:
    def __init__(
        self,
        routes: list[tuple[str, Payload]],
        *,
        latency_s: float = 0.01,
        rendezvous: int = 0,
        rendezvous_pattern: str = "",
        rendezvous_timeout_s: float = 0.5,
    ) -> None:
        self._routes = [(re.compile(pattern), payload) for pattern, payload in routes]
        self.latency_s = latency_s
        self.attempts: Counter[str] = Counter()
        self.peak_in_flight: Counter[str] = Counter()
        self.failures: dict[str, list[int | tuple[int, dict[str, str]]]] = {}
        self._in_flight: Counter[str] = Counter()
        self._lock = threading.Lock()
        self._barrier = threading.Barrier(rendezvous) if rendezvous > 1 else None
        self._rendezvous_re = re.compile(rendezvous_pattern)
        self._rendezvous_timeout_s = rendezvous_timeout_s

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    @property
    def total_requests(self) -> int:
        return sum(self.attempts.values())

    def overall_peak(self) -> int:
        return max(self.peak_in_flight.values(), default=0)

    def handle(self, request: httpx.Request) -> httpx.Response:
        host, path = request.url.host, request.url.path
        with self._lock:
            self._in_flight[host] += 1
            self.peak_in_flight[host] = max(self.peak_in_flight[host], self._in_flight[host])
        try:
            self._wait_for_peers(path)
            with self._lock:
                self.attempts[path] += 1
                plan = self.failures.get(path)
                planned = plan.pop(0) if plan else None
            if planned is not None:
                status, headers = planned if isinstance(planned, tuple) else (planned, {})
                return httpx.Response(status, headers=headers, request=request)
            for pattern, payload in self._routes:
                match = pattern.match(path)
                if match is not None:
                    return httpx.Response(200, content=_encode(payload(match)), request=request)
            return httpx.Response(404, request=request)
        finally:
            with self._lock:
                self._in_flight[host] -= 1

    def _wait_for_peers(self, path: str) -> None:
        if self._barrier is not None and self._rendezvous_re.match(path):
            try:
                self._barrier.wait(timeout=self._rendezvous_timeout_s)
            except threading.BrokenBarrierError:
                self._barrier.reset()
        else:
            threading.Event().wait(self.latency_s)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Answer every default-transport request (clients that build their own `httpx.Client`)."""

        def sync(_self: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
            return self.handle(request)

        async def asynchronous(
            _self: httpx.AsyncHTTPTransport, request: httpx.Request
        ) -> httpx.Response:
            return httpx.Response(404, request=request)

        monkeypatch.setattr(httpx.HTTPTransport, "handle_request", sync)
        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", asynchronous)


def _encode(payload: Any) -> bytes:
    return payload if isinstance(payload, bytes) else json.dumps(payload).encode()


def record_retry_sleeps(monkeypatch: pytest.MonkeyPatch, *retried: Any) -> list[float]:
    """Replace tenacity's sleep on each `@retry` function so backoff is instant but recorded."""
    sleeps: list[float] = []
    for function in retried:
        monkeypatch.setattr(function.retry, "sleep", sleeps.append)
    return sleeps
