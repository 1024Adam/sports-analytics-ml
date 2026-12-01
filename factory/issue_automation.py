"""Offline primitives and fail-closed controls for the issue factory."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

APPROVAL_LABEL = "factory-approved"
MAX_REQUESTS = 1


class FactoryStop(RuntimeError):
    """A visible, non-retryable factory stop."""


@dataclass(frozen=True)
class Authorization:
    issue_number: int
    state: str
    labels: frozenset[str]
    actor_permission: str
    live_enabled: bool
    confirmation: str

    def authorize(self) -> None:
        if self.actor_permission not in {"admin", "maintain", "write"}:
            raise FactoryStop("Trigger actor is not an authorized maintainer")
        if self.issue_number <= 0:
            raise FactoryStop("Issue number is missing")
        if self.confirmation != "approve":
            raise FactoryStop("Maintainer confirmation is missing")
        if self.state != "open":
            raise FactoryStop("Only open issues may start a factory run")
        if APPROVAL_LABEL not in self.labels:
            raise FactoryStop(f"Issue is missing required {APPROVAL_LABEL} label")
        if not self.live_enabled:
            raise FactoryStop("Live factory execution is disabled")


def reject_duplicate(existing_heads: set[str], issue_number: int) -> None:
    prefix = f"factory/issue-{issue_number}-"
    if any(head.startswith(prefix) for head in existing_heads):
        raise FactoryStop("Duplicate or concurrent run found for this issue")


def retry_key(issue_number: int) -> str:
    return f"factory-issue-{issue_number}"


@dataclass(frozen=True)
class ProviderResult:
    status: int
    body: bytes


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
        with urlopen(request, timeout=60) as response:
            status = int(response.status)
            body = response.read()
    except HTTPError as error:
        status = int(error.code)
        body = error.read()
        if status == 429:
            raise FactoryStop(
                "HTTP 429: rate limit or quota stop; no retry or model switch"
            ) from error
        raise FactoryStop(f"Provider returned non-retryable HTTP {status}") from error
    except (URLError, TimeoutError) as error:
        raise FactoryStop("Provider unavailable; no retry") from error

    if status != 200:
        raise FactoryStop(f"Provider returned non-retryable HTTP {status}")
    return ProviderResult(status=status, body=body)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def validate_manifest(
    manifest_path: Path,
    patch_path: Path,
    actual_base_sha: str,
) -> dict[str, Any]:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as error:
        raise FactoryStop("Patch manifest is missing or malformed") from error

    required = {"base_sha", "patch_sha", "issue_number", "plan"}
    if not isinstance(manifest, dict) or set(manifest) != required:
        raise FactoryStop("Patch manifest has unexpected fields")
    patch_sha = sha256_file(patch_path)
    if manifest["patch_sha"] != patch_sha:
        raise FactoryStop("Patch artifact failed integrity validation")
    if manifest["base_sha"] != actual_base_sha:
        raise FactoryStop("Patch base revision is stale")
    if not isinstance(manifest["issue_number"], int) or manifest["issue_number"] <= 0:
        raise FactoryStop("Manifest has an invalid issue number")
    if not isinstance(manifest["plan"], str) or not manifest["plan"].strip():
        raise FactoryStop("Manifest has no implementation plan")
    return manifest


def validate_unified_patch(patch_path: Path) -> None:
    patch = patch_path.read_text(encoding="utf-8")
    if "\nGIT binary patch\n" in patch:
        raise FactoryStop("Binary patches are prohibited")
    if not patch.startswith("diff --git ") or "\n@@ " not in patch:
        raise FactoryStop("Patch is not a unified diff")
