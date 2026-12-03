"""Offline tests for fail-closed issue factory controls."""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable
from email.message import Message
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request

import factory.code_automation as code_automation
import factory.issue_automation as automation
import pytest
from factory.issue_automation import (
    APPROVAL_LABEL,
    FIXTURE_LINE,
    FIXTURE_TARGET,
    Authorization,
    FactoryStop,
    reject_duplicate,
    render_pr_body,
    retry_key,
    sha256_file,
    validate_auto_merge_rules,
    validate_fixture_target,
    validate_manifest,
    validate_unified_patch,
)

PATCH = (
    f"diff --git a/{FIXTURE_TARGET} b/{FIXTURE_TARGET}\n"
    f"--- a/{FIXTURE_TARGET}\n"
    f"+++ b/{FIXTURE_TARGET}\n"
    "@@ -7,0 +8 @@\n"
    f"+{FIXTURE_LINE}\n"
)


@pytest.mark.parametrize(
    ("permission", "state", "labels", "live", "confirmation", "message"),
    [
        ("read", "open", frozenset({APPROVAL_LABEL}), True, "approve", "not an authorized"),
        ("write", "open", frozenset({APPROVAL_LABEL}), True, "approve", "not an authorized"),
        ("admin", "closed", frozenset({APPROVAL_LABEL}), True, "approve", "open issues"),
        ("admin", "open", frozenset(), True, "approve", "missing required"),
        ("admin", "open", frozenset({APPROVAL_LABEL}), False, "approve", "disabled"),
        ("admin", "open", frozenset({APPROVAL_LABEL}), True, "", "confirmation"),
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
    Authorization(47, "open", frozenset({APPROVAL_LABEL}), "maintain", True, "approve").authorize()


def test_deduplication_is_issue_scoped() -> None:
    reject_duplicate({"factory/issue-46"}, 47)
    assert retry_key(47) == "factory-issue-47"
    with pytest.raises(FactoryStop, match="Duplicate"):
        reject_duplicate({"factory/issue-47"}, 47)


def _merge_rules() -> list[dict[str, object]]:
    return [
        {
            "type": "pull_request",
            "ruleset_id": 1,
            "parameters": {"required_approving_review_count": 1},
        },
        {
            "type": "required_status_checks",
            "ruleset_id": 1,
            "parameters": {
                "required_status_checks": [
                    {"context": automation.REQUIRED_CI_CONTEXT, "integration_id": 15368}
                ]
            },
        },
    ]


def test_auto_merge_requires_unbypassable_approval_and_ci() -> None:
    rules = _merge_rules()
    validate_auto_merge_rules(rules, {1: "never"})
    with pytest.raises(FactoryStop, match="bypass"):
        validate_auto_merge_rules(rules, {1: "always"})
    with pytest.raises(FactoryStop, match="bypass"):
        validate_auto_merge_rules(rules, {})
    with pytest.raises(FactoryStop, match="approval and the required CI"):
        validate_auto_merge_rules(rules[:1], {1: "never"})
    with pytest.raises(FactoryStop, match="approval and the required CI"):
        validate_auto_merge_rules(rules[1:], {1: "never"})

    rules[1]["parameters"] = {
        "required_status_checks": [
            {"context": automation.REQUIRED_CI_CONTEXT, "integration_id": 123}
        ]
    }
    with pytest.raises(FactoryStop, match="approval and the required CI"):
        validate_auto_merge_rules(rules, {1: "never"})


def test_auto_merge_rules_reject_malformed_input() -> None:
    with pytest.raises(FactoryStop, match="Cannot verify"):
        validate_auto_merge_rules(None, {})
    rules = _merge_rules()
    rules[0]["parameters"] = {"required_approving_review_count": True}
    with pytest.raises(FactoryStop, match="approval and the required CI"):
        validate_auto_merge_rules(rules, {1: "never"})


def test_auto_merge_guardrails_query_rules_with_app_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rules = [{**rule, "ruleset_source_type": "Repository"} for rule in _merge_rules()]
    calls: list[list[str]] = []

    def fake_run(
        command: list[str], *, check: bool, capture_output: bool, text: bool
    ) -> subprocess.CompletedProcess[str]:
        assert check and capture_output and text
        calls.append(command)
        if "/rules/branches/main?" in command[2]:
            return subprocess.CompletedProcess(command, 0, json.dumps([rules]), "")
        return subprocess.CompletedProcess(
            command, 0, json.dumps({"current_user_can_bypass": "never"}), ""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    automation.verify_auto_merge_guardrails("owner/repo")
    assert calls[0][-2:] == ["--paginate", "--slurp"]
    assert all(call[:2] == ["gh", "api"] for call in calls)
    assert any(call[2] == "repos/owner/repo/rulesets/1" for call in calls)


@pytest.mark.parametrize(
    ("source_type", "details", "message"),
    [
        ("Repository", "{}", "Cannot verify Factory App bypass"),
        ("Repository", "not-json", "Cannot query GitHub merge guardrails"),
        ("Organization", "{}", "Cannot verify non-repository ruleset"),
    ],
)
def test_auto_merge_guardrails_fail_closed_on_unverifiable_api_responses(
    monkeypatch: pytest.MonkeyPatch, source_type: str, details: str, message: str
) -> None:
    rules = [{**rule, "ruleset_source_type": source_type} for rule in _merge_rules()]

    def fake_run(
        command: list[str], *, check: bool, capture_output: bool, text: bool
    ) -> subprocess.CompletedProcess[str]:
        assert check and capture_output and text
        response = json.dumps([rules]) if "/rules/branches/main?" in command[2] else details
        return subprocess.CompletedProcess(command, 0, response, "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(FactoryStop, match=message):
        automation.verify_auto_merge_guardrails("owner/repo")


@pytest.mark.parametrize(
    "target",
    [
        "../README.md",
        "/docs/fixture.md",
        "docs/../README.md",
        ".github/workflows/ci.yml",
        "docs/fixture.txt",
        "docs/sample.md",
        "",
    ],
)
def test_fixture_target_rejects_out_of_scope_paths(target: str) -> None:
    with pytest.raises(FactoryStop, match="target"):
        validate_fixture_target(target)


def test_patch_must_change_only_one_approved_existing_markdown_file(tmp_path: Path) -> None:
    patch = tmp_path / "change.diff"
    patch.write_text(PATCH, encoding="utf-8")
    validate_unified_patch(patch, FIXTURE_TARGET)

    patch.write_text(
        PATCH + PATCH.replace(FIXTURE_TARGET, "factory/fixtures/other.md"),
        encoding="utf-8",
    )
    with pytest.raises(FactoryStop, match="exactly"):
        validate_unified_patch(patch, FIXTURE_TARGET)

    patch.write_text(
        f"diff --git a/{FIXTURE_TARGET} b/{FIXTURE_TARGET}\nGIT binary patch\n",
        encoding="utf-8",
    )
    with pytest.raises(FactoryStop, match="Binary"):
        validate_unified_patch(patch, FIXTURE_TARGET)

    patch.write_text("hello\n", encoding="utf-8")
    with pytest.raises(FactoryStop, match="unified"):
        validate_unified_patch(patch, FIXTURE_TARGET)

    patch.write_text(PATCH.replace(FIXTURE_LINE, "another sentence"), encoding="utf-8")
    with pytest.raises(FactoryStop, match="exact approved"):
        validate_unified_patch(patch, FIXTURE_TARGET)


@pytest.mark.parametrize(
    ("additions", "counts"),
    [
        (f"+{FIXTURE_LINE}\n+\n", "added lines: 2; exact sentence lines: 1; blank added lines: 1"),
        ("+untrusted text\n", "added lines: 1; exact sentence lines: 0; blank added lines: 0"),
        ("", "added lines: 0; exact sentence lines: 0; blank added lines: 0"),
    ],
)
def test_invalid_additions_report_counts_without_provider_content(
    tmp_path: Path, additions: str, counts: str
) -> None:
    patch = tmp_path / "change.diff"
    patch.write_text(PATCH.replace(f"+{FIXTURE_LINE}\n", additions), encoding="utf-8")
    with pytest.raises(FactoryStop) as error:
        validate_unified_patch(patch, FIXTURE_TARGET)
    assert counts in str(error.value)
    assert "untrusted text" not in str(error.value)


@pytest.mark.parametrize("existing_completion", [False, True])
def test_fixture_patch_applies_to_the_real_fixture_document(
    tmp_path: Path, existing_completion: bool
) -> None:
    source = Path(__file__).resolve().parents[1] / "fixtures" / "documentation-fixture.md"
    target = tmp_path / FIXTURE_TARGET
    target.parent.mkdir(parents=True)
    original = source.read_text(encoding="utf-8")
    if existing_completion and FIXTURE_LINE not in original:
        original += f"{FIXTURE_LINE}\n"
    target.write_text(original, encoding="utf-8")
    patch = tmp_path / "change.diff"
    patch.write_text(PATCH, encoding="utf-8")

    check = subprocess.run(
        ["git", "apply", "--check", str(patch)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert check.returncode == 0, check.stderr
    apply = subprocess.run(
        ["git", "apply", str(patch)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert apply.returncode == 0, apply.stderr
    lines = original.splitlines(keepends=True)
    expected = "".join(lines[:7]) + f"{FIXTURE_LINE}\n" + "".join(lines[7:])
    assert target.read_text(encoding="utf-8") == expected


def _write_proposal(tmp_path: Path) -> tuple[Path, Path, Path, dict[str, str]]:
    patch = tmp_path / "change.diff"
    plan = tmp_path / "plan.md"
    manifest_path = tmp_path / "manifest.json"
    patch.write_text(PATCH, encoding="utf-8")
    plan.write_text("Update the fixture documentation.", encoding="utf-8")
    manifest = {
        "base_sha": "base",
        "patch_sha": sha256_file(patch),
        "plan_sha": sha256_file(plan),
        "issue_number": 47,
        "target": FIXTURE_TARGET,
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    expected_hashes = {"patch_sha": sha256_file(patch), "plan_sha": sha256_file(plan)}
    return manifest_path, patch, plan, expected_hashes


def _validate_proposal(
    manifest: Path,
    patch: Path,
    plan: Path,
    expected: dict[str, str],
    *,
    base: str = "base",
) -> dict[str, object]:
    return validate_manifest(
        manifest,
        patch,
        plan,
        actual_base_sha=base,
        issue_number=47,
        target=FIXTURE_TARGET,
        expected_patch_sha=expected["patch_sha"],
        expected_plan_sha=expected["plan_sha"],
    )


def test_manifest_rejects_tampered_artifacts_and_stale_revisions(tmp_path: Path) -> None:
    manifest_path, patch, plan, manifest = _write_proposal(tmp_path)
    original_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert _validate_proposal(manifest_path, patch, plan, manifest)["issue_number"] == 47

    patch.write_text(PATCH.replace(FIXTURE_LINE, "tampered sentence"), encoding="utf-8")
    tampered_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tampered_manifest["patch_sha"] = sha256_file(patch)
    manifest_path.write_text(json.dumps(tampered_manifest), encoding="utf-8")
    with pytest.raises(FactoryStop, match="integrity"):
        _validate_proposal(manifest_path, patch, plan, manifest)

    patch.write_text(PATCH, encoding="utf-8")
    manifest_path.write_text(
        json.dumps({**tampered_manifest, "patch_sha": manifest["patch_sha"]}), encoding="utf-8"
    )
    plan.write_text("Tampered plan.", encoding="utf-8")
    tampered_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tampered_manifest["plan_sha"] = sha256_file(plan)
    manifest_path.write_text(json.dumps(tampered_manifest), encoding="utf-8")
    with pytest.raises(FactoryStop, match="integrity"):
        _validate_proposal(manifest_path, patch, plan, manifest)

    plan.write_text("Update the fixture documentation.", encoding="utf-8")
    manifest_path.write_text(json.dumps(original_manifest), encoding="utf-8")
    with pytest.raises(FactoryStop, match="stale"):
        _validate_proposal(manifest_path, patch, plan, manifest, base="different")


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


def _provider_response(plan: str, diff: str) -> bytes:
    text = json.dumps({"plan": plan, "diff": diff})
    return json.dumps(
        {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {"parts": [{"text": text}]},
                }
            ]
        }
    ).encode()


def _proposal_input() -> dict[str, object]:
    return {
        "issue": {
            "title": 'Fixture "title"',
            "body": "Update this guide.",
            "comments": ['Please include a quoted phrase: "sample".'],
        },
        "issue_number": 47,
        "target": FIXTURE_TARGET,
        "source": "Old documentation.",
        "base_sha": "base",
        "implementation_guidance": "Follow issue acceptance criteria.",
        "documentation_guidance": "Update only relevant docs.",
        "pull_request_guidance": "Use the repository PR template.",
        "pull_request_template": "## Summary\nCloses #",
    }


def test_proposal_prompt_requires_complete_git_diff_headers() -> None:
    prompt = automation._proposal_prompt(_proposal_input())

    assert f"`diff --git a/{FIXTURE_TARGET} b/{FIXTURE_TARGET}`" in prompt
    assert f"`--- a/{FIXTURE_TARGET}` and `+++ b/{FIXTURE_TARGET}`" in prompt
    assert "exactly one valid hunk whose first line starts with `@@ `" in prompt
    assert f"exactly one addition line: `+{FIXTURE_LINE}`" in prompt
    assert "Do not add blank lines" in prompt
    assert "Do not put any prefix or Markdown fences around the diff string" in prompt
    assert "end it with a newline" in prompt


def test_proposal_request_is_single_bounded_and_normalizes_patch_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, object]] = []

    def fake_urlopen(request: Request, timeout: int) -> _FakeResponse:
        assert timeout == 60
        assert request.full_url == automation.GEMINI_URL
        assert isinstance(request.data, bytes)
        payload = json.loads(request.data)
        prompt = payload["contents"][0]["parts"][0]["text"]
        assert 'Fixture \\"title\\"' in prompt
        assert 'quoted phrase: \\"sample\\"' in prompt
        calls.append(payload)
        return _FakeResponse(_provider_response("Update the guide.", PATCH.rstrip("\n")))

    monkeypatch.setattr(
        automation,
        "_opener_without_redirects",
        lambda: _FakeOpener(fake_urlopen),
    )
    input_path = tmp_path / "input.json"
    input_path.write_text(json.dumps(_proposal_input()), encoding="utf-8")
    output = tmp_path / "proposal"
    hashes = automation.generate_proposal(input_path, output, "test-key")
    assert len(calls) == 1
    assert hashes == {
        "patch_sha": sha256_file(output / "change.diff"),
        "plan_sha": sha256_file(output / "plan.md"),
    }
    assert (output / "manifest.json").is_file()
    generated_patch = output / "change.diff"
    assert generated_patch.read_text(encoding="utf-8") == PATCH

    apply_root = tmp_path / "apply"
    target_path = apply_root / FIXTURE_TARGET
    target_path.parent.mkdir(parents=True)
    target_path.write_text(
        (Path(__file__).resolve().parents[1] / "fixtures" / "documentation-fixture.md").read_text(
            encoding="utf-8"
        ),
        encoding="utf-8",
    )
    check = subprocess.run(
        ["git", "apply", "--check", str(generated_patch)],
        cwd=apply_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert check.returncode == 0, check.stderr


def test_proposal_with_extra_addition_stops_without_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def fake_urlopen(request: Request, timeout: int) -> _FakeResponse:
        nonlocal calls
        calls += 1
        return _FakeResponse(_provider_response("Update the guide.", PATCH + "+\n"))

    monkeypatch.setattr(automation, "_opener_without_redirects", lambda: _FakeOpener(fake_urlopen))
    input_path = tmp_path / "input.json"
    input_path.write_text(json.dumps(_proposal_input()), encoding="utf-8")
    output = tmp_path / "proposal"

    with pytest.raises(FactoryStop, match="blank added lines: 1"):
        automation.generate_proposal(input_path, output, "test-key")
    assert calls == 1
    assert not (output / "manifest.json").exists()


def test_429_and_provider_failures_stop_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    def rate_limited(*args: object, **kwargs: object) -> _FakeResponse:
        calls.append(1)
        raise HTTPError("https://example.invalid", 429, "quota", Message(), BytesIO())

    monkeypatch.setattr(
        automation,
        "_opener_without_redirects",
        lambda: _FakeOpener(rate_limited),
    )
    with pytest.raises(FactoryStop, match="no retry or model switch"):
        automation.request_once("https://example.invalid", "key", {})
    assert len(calls) == 1

    def unavailable(*args: object, **kwargs: object) -> _FakeResponse:
        calls.append(1)
        raise URLError("unavailable")

    monkeypatch.setattr(
        automation,
        "_opener_without_redirects",
        lambda: _FakeOpener(unavailable),
    )
    with pytest.raises(FactoryStop, match="unavailable"):
        automation.request_once("https://example.invalid", "key", {})
    assert len(calls) == 2


def test_nonretryable_http_status_and_oversized_response_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    def unavailable(*args: object, **kwargs: object) -> _FakeResponse:
        calls.append(1)
        raise HTTPError("https://example.invalid", 503, "unavailable", Message(), BytesIO())

    monkeypatch.setattr(
        automation,
        "_opener_without_redirects",
        lambda: _FakeOpener(unavailable),
    )
    with pytest.raises(FactoryStop, match="non-retryable HTTP 503"):
        automation.request_once("https://example.invalid", "key", {})
    assert len(calls) == 1

    def oversized(*args: object, **kwargs: object) -> _FakeResponse:
        calls.append(1)
        return _FakeResponse(b"x" * (automation.MAX_PROVIDER_RESPONSE_BYTES + 1))

    monkeypatch.setattr(
        automation,
        "_opener_without_redirects",
        lambda: _FakeOpener(oversized),
    )
    with pytest.raises(FactoryStop, match="size limit"):
        automation.request_once("https://example.invalid", "key", {})
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("body", "fallback"),
    [
        (b'{"error":{"status":"UNAVAILABLE"}}', True),
        (b"unavailable", True),
        (b'{"error":{"status":"RESOURCE_EXHAUSTED"}}', False),
        (b'{"error":{"status":"UNAUTHENTICATED"}}', False),
        (b'{"error":{"status":"PERMISSION_DENIED"}}', False),
        (b"x" * (automation.MAX_PROVIDER_RESPONSE_BYTES + 1), False),
    ],
)
def test_503_classification_rejects_quota_and_auth_errors(
    monkeypatch: pytest.MonkeyPatch, body: bytes, fallback: bool
) -> None:
    def unavailable(*args: object, **kwargs: object) -> _FakeResponse:
        raise HTTPError("https://example.invalid", 503, "unavailable", Message(), BytesIO(body))

    monkeypatch.setattr(automation, "_opener_without_redirects", lambda: _FakeOpener(unavailable))
    with pytest.raises(FactoryStop) as error:
        automation.request_once("https://example.invalid", "key", {})
    assert isinstance(error.value, automation.ProviderUnavailable) is fallback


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
    proposal = {
        "plan": "Plan.",
        "files": {target: "# proposal\n" for target in code_automation.TARGETS},
    }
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

    monkeypatch.setattr(automation, "_opener_without_redirects", lambda: _FakeOpener(request))
    monkeypatch.setattr(time, "sleep", lambda delay: None)
    if fallback:
        code_automation.generate("base", tmp_path / "output", "key")
    else:
        with pytest.raises(FactoryStop):
            code_automation.generate("base", tmp_path / "output", "key")
    assert calls == [
        code_automation.MODEL_URL.format(model)
        for model in code_automation.MODELS[: 2 if fallback else 1]
    ]


def test_unknown_quota_does_not_prevent_request_and_missing_key_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    def available(*args: object, **kwargs: object) -> _FakeResponse:
        calls.append(1)
        return _FakeResponse(b"{}")

    monkeypatch.setattr(
        automation,
        "_opener_without_redirects",
        lambda: _FakeOpener(available),
    )
    assert automation.request_once("https://example.invalid", "key", {}).status == 200
    assert calls == [1]

    with pytest.raises(FactoryStop, match="credentials are missing"):
        automation.request_once("https://example.invalid", "", {})
    assert calls == [1]


def test_provider_opener_does_not_follow_redirects() -> None:
    handler = automation._NoRedirectHandler()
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


def test_rendered_pr_uses_repository_template_and_truthful_gate_results() -> None:
    template = Path(__file__).resolve().parents[2] / ".github" / "pull_request_template.md"
    body = render_pr_body(template, 47, FIXTURE_TARGET, "Update the guide.")
    assert body.index("## Summary") < body.index("## Changes") < body.index("## Verification")
    assert body.index("## Verification") < body.index("## Checklist")
    assert "Closes #47" in body
    assert "Update the guide." in body
    assert "`uv run pytest --cov=sports_ml --cov-fail-under=90` — passed" in body
    assert "N/A: documentation-only fixture" in body
    assert f"Updates `{FIXTURE_TARGET}`" in body
