"""Offline tests for fail-closed issue factory controls."""

from __future__ import annotations

import json
from email.message import Message
from pathlib import Path
from urllib.error import HTTPError

import factory.issue_automation as automation
import pytest
from factory.issue_automation import (
    APPROVAL_LABEL,
    Authorization,
    FactoryStop,
    reject_duplicate,
    retry_key,
    sha256_file,
    validate_manifest,
    validate_unified_patch,
)


@pytest.mark.parametrize(
    ("permission", "state", "labels", "live", "confirmation", "message"),
    [
        ("read", "open", frozenset({APPROVAL_LABEL}), True, "approve", "not an authorized"),
        ("write", "closed", frozenset({APPROVAL_LABEL}), True, "approve", "open issues"),
        ("write", "open", frozenset(), True, "approve", "missing required"),
        ("write", "open", frozenset({APPROVAL_LABEL}), False, "approve", "disabled"),
        ("write", "open", frozenset({APPROVAL_LABEL}), True, "", "confirmation"),
    ],
)
def test_authorization_fails_closed(
    permission: str,
    state: str,
    labels: frozenset[str],
    live: bool,
    confirmation: str,
    message: str,
) -> None:
    authorization = Authorization(47, state, labels, permission, live, confirmation)
    with pytest.raises(FactoryStop, match=message):
        authorization.authorize()


def test_authorization_accepts_maintainer_approval() -> None:
    Authorization(
        47,
        "open",
        frozenset({APPROVAL_LABEL}),
        "maintain",
        True,
        "approve",
    ).authorize()


def test_deduplication_and_concurrency_are_issue_scoped() -> None:
    reject_duplicate({"factory/issue-46-plan"}, 47)
    assert retry_key(47) == "factory-issue-47"
    with pytest.raises(FactoryStop, match="Duplicate"):
        reject_duplicate({"factory/issue-47-plan"}, 47)


def test_manifest_rejects_tampering_and_stale_revision(tmp_path: Path) -> None:
    patch = tmp_path / "change.diff"
    patch.write_text(
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n+++ b/README.md\n"
        "@@ -1 +1 @@\n"
        "-old\n+new\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "base_sha": "base",
                "patch_sha": sha256_file(patch),
                "issue_number": 47,
                "plan": "Update the README.",
            }
        ),
        encoding="utf-8",
    )
    assert validate_manifest(manifest, patch, "base")["issue_number"] == 47

    patch.write_text(patch.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(FactoryStop, match="integrity"):
        validate_manifest(manifest, patch, "base")

    patch.write_text(
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1 +1 @@\n"
        "-old\n+new\n",
        encoding="utf-8",
    )
    with pytest.raises(FactoryStop, match="stale"):
        validate_manifest(manifest, patch, "different")


def test_unified_patch_rejects_binary_and_malformed(tmp_path: Path) -> None:
    binary = tmp_path / "binary.diff"
    binary.write_text("diff --git a/a b/a\nGIT binary patch\n", encoding="utf-8")
    with pytest.raises(FactoryStop, match="Binary"):
        validate_unified_patch(binary)

    malformed = tmp_path / "malformed.diff"
    malformed.write_text("hello\n", encoding="utf-8")
    with pytest.raises(FactoryStop, match="unified"):
        validate_unified_patch(malformed)


def test_unknown_quota_does_not_trigger_pre_request_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def fake_urlopen(*args: object, **kwargs: object) -> object:
        calls.append("requested")
        raise HTTPError("https://example.invalid", 429, "quota", Message(), None)

    monkeypatch.setattr(automation, "urlopen", fake_urlopen)
    with pytest.raises(FactoryStop, match="no retry or model switch"):
        automation.request_once("https://example.invalid", "key", {})
    assert calls == ["requested"]


def test_missing_credentials_stop_without_request(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_urlopen(*args: object, **kwargs: object) -> object:
        raise AssertionError("provider must not be requested")

    monkeypatch.setattr(automation, "urlopen", unexpected_urlopen)
    with pytest.raises(FactoryStop, match="credentials are missing"):
        automation.request_once("https://example.invalid", "", {})
