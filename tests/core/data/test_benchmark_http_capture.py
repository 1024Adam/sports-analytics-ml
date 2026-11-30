"""Strict recording and replay used by isolated prediction benchmarks."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from benchmarks.http_capture import Cassette, install_from_env


def test_cassette_preserves_status_headers_body_and_occurrences(tmp_path: Path) -> None:
    request = httpx.Request("GET", "https://example.test/data", headers={"If-None-Match": "v1"})
    log = tmp_path / "log"
    writer = Cassette(tmp_path / "cassette", "record", log)
    for status, body in [(200, b"PK\x03\x04archive"), (304, b"")]:
        response = httpx.Response(status, headers={"etag": "v1"}, content=body, request=request)
        writer.save(writer.next_path(request), request, response)
    reader = Cassette(tmp_path / "cassette", "replay", log)
    first = reader.replay(reader.next_path(request), request)
    second = reader.replay(reader.next_path(request), request)
    assert (first.status_code, first.headers["etag"], first.content) == (
        200,
        "v1",
        b"PK\x03\x04archive",
    )
    assert second.status_code == 304
    with pytest.raises(httpx.TransportError, match="Missing recorded"):
        reader.replay(reader.next_path(request), request)
    assert json.loads(log.read_text().splitlines()[-1])["matched"] is False


def test_cassette_rejects_secrets_and_corruption(tmp_path: Path) -> None:
    cassette = Cassette(tmp_path, "record", tmp_path / "log")
    with pytest.raises(ValueError, match="Secret-bearing"):
        cassette.next_path(httpx.Request("GET", "https://example.test/?apiKey=secret"))
    with pytest.raises(ValueError, match="Authenticated"):
        cassette.next_path(
            httpx.Request("GET", "https://example.test/", headers={"Authorization": "x"})
        )
    request = httpx.Request("GET", "https://example.test/")
    path = cassette.next_path(request)
    cassette.save(path, request, httpx.Response(200, content=b"original", request=request))
    path.with_suffix(".bin").write_bytes(b"changed")
    with pytest.raises(httpx.TransportError, match="Corrupt"):
        cassette.replay(path, request)


def test_httpx_sync_and_async_replay_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SPORTS_ML_HTTP_MODE", "replay")
    monkeypatch.setenv("SPORTS_ML_HTTP_CASSETTE", str(tmp_path / "cassette"))
    monkeypatch.setenv("SPORTS_ML_HTTP_LOG", str(tmp_path / "log"))
    writer = Cassette(tmp_path / "cassette", "record", tmp_path / "record-log")
    for url in ("https://example.test/sync", "https://example.test/async"):
        request = httpx.Request("GET", url)
        writer.save(
            writer.next_path(request), request, httpx.Response(200, content=b"ok", request=request)
        )
    with monkeypatch.context() as patch:
        patch.setattr(httpx.HTTPTransport, "handle_request", httpx.HTTPTransport.handle_request)
        patch.setattr(
            httpx.AsyncHTTPTransport,
            "handle_async_request",
            httpx.AsyncHTTPTransport.handle_async_request,
        )
        install_from_env()
        with httpx.Client() as client:
            assert client.get("https://example.test/sync").content == b"ok"

        async def fetch() -> None:
            async with httpx.AsyncClient() as client:
                assert (await client.get("https://example.test/async")).content == b"ok"

        asyncio.run(fetch())
