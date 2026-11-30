"""Sport-agnostic HTTP retry predicates for `tenacity` clients (`core/data/http.py`)."""

from __future__ import annotations

from collections.abc import Callable

import httpx
from tenacity import RetryCallState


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


def retry_after_wait(
    fallback: Callable[[RetryCallState], float], *, max_seconds: float = 30.0
) -> Callable[[RetryCallState], float]:
    """`tenacity` wait that honors a numeric `Retry-After` on 429/503, else uses `fallback`.

    The header value is capped at `max_seconds` so a hostile or misconfigured server cannot stall
    ingestion; HTTP-date values are ignored and fall back to the exponential schedule.
    """

    def wait(retry_state: RetryCallState) -> float:
        outcome = retry_state.outcome
        exc = outcome.exception() if outcome is not None else None
        if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (429, 503):
            header = exc.response.headers.get("Retry-After", "").strip()
            if header.isdigit():
                return min(float(header), max_seconds)
        return fallback(retry_state)

    return wait
