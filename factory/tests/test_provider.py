"""Offline tests for bounded, fail-closed provider requests."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from email.message import Message
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request

import factory.code_automation as code_automation
import factory.provider as provider
import pytest
from factory.issue_source import Issue
from factory.provider import FactoryStop

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeResponse:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self.status = status
        self._body = body

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        return self._body if size < 0 else self._body[:size]


class _FakeOpener:
    def __init__(self, open_request: Callable[[Request, int], _FakeResponse]) -> None:
        self._open_request = open_request

    def open(self, request: Request, timeout: int) -> _FakeResponse:
        return self._open_request(request, timeout)


def test_429_and_provider_failures_stop_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    def rate_limited(*args: object, **kwargs: object) -> _FakeResponse:
        calls.append(1)
        raise HTTPError("https://example.invalid", 429, "quota", Message(), BytesIO())

    monkeypatch.setattr(provider, "_opener_without_redirects", lambda: _FakeOpener(rate_limited))
    with pytest.raises(FactoryStop, match="no retry or model switch"):
        provider.request_once("https://example.invalid", "key", {})
    assert len(calls) == 1

    def unavailable(*args: object, **kwargs: object) -> _FakeResponse:
        calls.append(1)
        raise URLError("unavailable")

    monkeypatch.setattr(provider, "_opener_without_redirects", lambda: _FakeOpener(unavailable))
    with pytest.raises(FactoryStop, match="unavailable"):
        provider.request_once("https://example.invalid", "key", {})
    assert len(calls) == 2


def test_nonretryable_http_status_and_oversized_response_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    def unavailable(*args: object, **kwargs: object) -> _FakeResponse:
        calls.append(1)
        raise HTTPError("https://example.invalid", 503, "unavailable", Message(), BytesIO())

    monkeypatch.setattr(provider, "_opener_without_redirects", lambda: _FakeOpener(unavailable))
    with pytest.raises(FactoryStop, match="non-retryable HTTP 503"):
        provider.request_once("https://example.invalid", "key", {})
    assert len(calls) == 1

    def oversized(*args: object, **kwargs: object) -> _FakeResponse:
        calls.append(1)
        return _FakeResponse(b"x" * (provider.MAX_PROVIDER_RESPONSE_BYTES + 1))

    monkeypatch.setattr(provider, "_opener_without_redirects", lambda: _FakeOpener(oversized))
    with pytest.raises(FactoryStop, match="size limit"):
        provider.request_once("https://example.invalid", "key", {})
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("body", "fallback"),
    [
        (b'{"error":{"status":"UNAVAILABLE"}}', True),
        (b"unavailable", True),
        (b'{"error":{"status":"RESOURCE_EXHAUSTED"}}', False),
        (b'{"error":{"status":"UNAUTHENTICATED"}}', False),
        (b'{"error":{"status":"PERMISSION_DENIED"}}', False),
        (b"x" * (provider.MAX_PROVIDER_RESPONSE_BYTES + 1), False),
    ],
)
def test_503_classification_rejects_quota_and_auth_errors(
    monkeypatch: pytest.MonkeyPatch, body: bytes, fallback: bool
) -> None:
    def unavailable(*args: object, **kwargs: object) -> _FakeResponse:
        raise HTTPError("https://example.invalid", 503, "unavailable", Message(), BytesIO(body))

    monkeypatch.setattr(provider, "_opener_without_redirects", lambda: _FakeOpener(unavailable))
    with pytest.raises(FactoryStop) as error:
        provider.request_once("https://example.invalid", "key", {})
    assert isinstance(error.value, provider.ProviderUnavailable) is fallback


@pytest.mark.parametrize(
    ("body", "fallback"),
    [
        (b'{"error":{"status":"UNAVAILABLE"}}', True),
        (b'{"error":{"status":"RESOURCE_EXHAUSTED"}}', False),
    ],
)
def test_real_503_classification_controls_code_model_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: bytes, fallback: bool
) -> None:
    calls: list[str] = []
    target = "src/pkg/mod.py"
    issue = Issue(1, "Title", "Body", (target,), "digest")
    proposal = {"plan": "Plan.", "files": {target: "# proposal\n"}}
    response = {
        "candidates": [
            {"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(proposal)}]}}
        ]
    }

    def request(request: Request, timeout: int) -> _FakeResponse:
        calls.append(request.full_url)
        if len(calls) == 1:
            raise HTTPError(request.full_url, 503, "unavailable", Message(), BytesIO(body))
        return _FakeResponse(json.dumps(response).encode())

    monkeypatch.setattr(provider, "_opener_without_redirects", lambda: _FakeOpener(request))
    monkeypatch.setattr(time, "sleep", lambda delay: None)
    if fallback:
        code_automation.generate("base", issue, REPO_ROOT, tmp_path / "output", "key")
    else:
        with pytest.raises(FactoryStop):
            code_automation.generate("base", issue, REPO_ROOT, tmp_path / "output", "key")
    expected = [
        code_automation.MODEL_URL.format(model)
        for model in code_automation.MODELS[: 2 if fallback else 1]
    ]
    assert calls[: len(expected)] == expected


def test_unknown_quota_does_not_prevent_request_and_missing_key_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    def available(*args: object, **kwargs: object) -> _FakeResponse:
        calls.append(1)
        return _FakeResponse(b"{}")

    monkeypatch.setattr(provider, "_opener_without_redirects", lambda: _FakeOpener(available))
    assert provider.request_once("https://example.invalid", "key", {}).status == 200
    assert calls == [1]

    with pytest.raises(FactoryStop, match="credentials are missing"):
        provider.request_once("https://example.invalid", "", {})
    assert calls == [1]


def test_provider_opener_does_not_follow_redirects() -> None:
    handler = provider._NoRedirectHandler()
    request = Request("https://example.invalid")
    assert (
        handler.redirect_request(
            request,
            BytesIO(),
            302,
            "Found",
            Message(),
            "https://redirect.invalid",
        )
        is None
    )
