"""Strict, local HTTPX recording and replay for isolated prediction benchmarks.

Run a command with ``SPORTS_ML_HTTP_MODE=record`` or ``replay`` and
``SPORTS_ML_HTTP_CASSETTE`` set to a private directory. Recorded responses are decoded HTTPX
bodies plus status and response headers; requests are keyed by URL and conditional headers.
No authenticated requests are allowed. Replay never falls back to the network.
Use an isolated lake and artifacts, remove ``THE_ODDS_API_KEY``, and invoke the CLI with
``python -c 'from benchmarks.http_capture import install_from_env; install_from_env();
from sports_ml.cli import app; app()' predict ...``. Restore the same isolated input snapshot
before each replay, keep cache TTLs stable, and check the request log for unmatched requests.
Network transport errors are logged as unmatched, not recorded for replay.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from urllib.parse import parse_qsl

import httpx

_REQUEST_HEADERS = ("if-none-match", "if-modified-since")
_RESPONSE_HEADERS = ("content-type", "etag", "last-modified", "location", "retry-after")
_SECRET_NAMES = ("key", "token", "secret", "password", "auth")


def _request_key(request: httpx.Request) -> str:
    if "authorization" in request.headers or "cookie" in request.headers:
        raise ValueError("Authenticated requests are not supported by the benchmark cassette")
    if any(
        any(secret in name.lower() for secret in _SECRET_NAMES)
        for name, _ in parse_qsl(request.url.query.decode())
    ):
        raise ValueError("Secret-bearing query parameters are not supported")
    identity = {
        "method": request.method,
        "url": str(request.url),
        "headers": {
            name: request.headers[name] for name in _REQUEST_HEADERS if name in request.headers
        },
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


class Cassette:
    """Record each request occurrence or replay it without contacting providers."""

    def __init__(self, directory: Path, mode: str, log: Path) -> None:
        if mode not in {"record", "replay"}:
            raise ValueError(f"Unknown HTTP cassette mode: {mode}")
        self.directory = directory
        self.mode = mode
        self.log = log
        self._counts: dict[str, int] = {}
        self._lock = threading.Lock()
        directory.mkdir(parents=True, exist_ok=True)

    def next_path(self, request: httpx.Request) -> Path:
        key = _request_key(request)
        with self._lock:
            index = self._counts.get(key, 0)
            self._counts[key] = index + 1
        return self.directory / f"{key}-{index}"

    def log_request(self, request: httpx.Request, status: int | None, matched: bool) -> None:
        entry = {
            "host": request.url.host,
            "path": request.url.path,
            "status": status,
            "matched": matched,
        }
        with self._lock, self.log.open("a", encoding="utf-8") as output:
            output.write(json.dumps(entry) + "\n")

    def save(self, path: Path, request: httpx.Request, response: httpx.Response) -> httpx.Response:
        body = response.content
        headers = {
            name: response.headers[name] for name in _RESPONSE_HEADERS if name in response.headers
        }
        metadata = {
            "status": response.status_code,
            "headers": headers,
            "body_sha256": hashlib.sha256(body).hexdigest(),
        }
        path.with_suffix(".bin").write_bytes(body)
        path.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
        self.log_request(request, response.status_code, True)
        return httpx.Response(response.status_code, headers=headers, content=body, request=request)

    def replay(self, path: Path, request: httpx.Request) -> httpx.Response:
        metadata_path = path.with_suffix(".json")
        body_path = path.with_suffix(".bin")
        if not metadata_path.exists() or not body_path.exists():
            self.log_request(request, None, False)
            raise httpx.TransportError("Missing recorded HTTP response", request=request)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        body = body_path.read_bytes()
        if hashlib.sha256(body).hexdigest() != metadata["body_sha256"]:
            self.log_request(request, None, False)
            raise httpx.TransportError("Corrupt recorded HTTP response", request=request)
        status = int(metadata["status"])
        self.log_request(request, status, True)
        return httpx.Response(status, headers=metadata["headers"], content=body, request=request)


def install_from_env() -> None:
    """Install recording/replay in an isolated CLI process."""
    mode = os.environ["SPORTS_ML_HTTP_MODE"]
    cassette = Cassette(
        Path(os.environ["SPORTS_ML_HTTP_CASSETTE"]),
        mode,
        Path(os.environ["SPORTS_ML_HTTP_LOG"]),
    )
    sync_original = httpx.HTTPTransport.handle_request
    async_original = httpx.AsyncHTTPTransport.handle_async_request

    def sync_handle(self: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        path = cassette.next_path(request)
        if mode == "replay":
            return cassette.replay(path, request)
        try:
            response = sync_original(self, request)
            response.read()
        except httpx.TransportError:
            cassette.log_request(request, None, False)
            raise
        return cassette.save(path, request, response)

    async def async_handle(
        self: httpx.AsyncHTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        path = cassette.next_path(request)
        if mode == "replay":
            return cassette.replay(path, request)
        try:
            response = await async_original(self, request)
            await response.aread()
        except httpx.TransportError:
            cassette.log_request(request, None, False)
            raise
        return cassette.save(path, request, response)

    httpx.HTTPTransport.handle_request = sync_handle  # type: ignore[method-assign]
    httpx.AsyncHTTPTransport.handle_async_request = async_handle  # type: ignore[method-assign]
