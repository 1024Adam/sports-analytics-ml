"""Bounded, fail-closed provider requests and digests for the issue factory."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from email.message import Message
from typing import IO, Any, NoReturn
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, OpenerDirector, Request, build_opener

MAX_PROVIDER_RESPONSE_BYTES = 1_048_576


class FactoryStop(RuntimeError):
    """A visible, non-retryable factory stop."""


class ProviderUnavailable(FactoryStop):
    """A provider model returned HTTP 503 without a quota or authorization error."""


@dataclass(frozen=True)
class ProviderResult:
    status: int
    body: bytes


def _raise_http_error(status: int, body: bytes) -> NoReturn:
    if status == 429:
        raise FactoryStop("HTTP 429: rate limit or quota stop; no retry or model switch")
    if status == 503 and len(body) <= MAX_PROVIDER_RESPONSE_BYTES:
        try:
            data = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError):
            data = None
        error = data.get("error") if isinstance(data, dict) else None
        provider_status = error.get("status") if isinstance(error, dict) else None
        if provider_status not in ("RESOURCE_EXHAUSTED", "UNAUTHENTICATED", "PERMISSION_DENIED"):
            raise ProviderUnavailable("Provider returned non-retryable HTTP 503")
    raise FactoryStop(f"Provider returned non-retryable HTTP {status}")


def request_once(url: str, api_key: str, payload: dict[str, Any]) -> ProviderResult:
    if not api_key:
        raise FactoryStop("Provider credentials are missing")
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with _opener_without_redirects().open(request, timeout=60) as response:
            status = int(response.status)
            body = response.read()
    except HTTPError as error:
        body = error.read(MAX_PROVIDER_RESPONSE_BYTES + 1) if error.code == 503 else b""
        _raise_http_error(error.code, body)
    except (URLError, TimeoutError, OSError) as error:
        raise FactoryStop("Provider unavailable; no retry") from error

    if len(body) > MAX_PROVIDER_RESPONSE_BYTES:
        raise FactoryStop("Provider response exceeds the configured size limit")
    if status != 200:
        _raise_http_error(status, body)
    return ProviderResult(status=status, body=body)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


class _NoRedirectHandler(HTTPRedirectHandler):
    def redirect_request(
        self,
        req: Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: Message[str, str],
        newurl: str,
    ) -> Request | None:
        return None


def _opener_without_redirects() -> OpenerDirector:
    return build_opener(_NoRedirectHandler())
