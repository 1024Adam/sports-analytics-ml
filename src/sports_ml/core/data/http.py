"""Sport-agnostic HTTP retry predicates for `tenacity` clients (`core/data/http.py`)."""

from __future__ import annotations

import httpx


def is_retryable(exc: BaseException, *, retry_client_errors: bool = False) -> bool:
    """Return `True` for transient HTTP failures worth retrying.

    Transport errors always retry. For HTTP status errors, the default retries only `429` and
    `5xx`; with `retry_client_errors=True` every status except `404` retries.
    """
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if retry_client_errors:
            return status != 404
        return status == 429 or status >= 500
    return False
