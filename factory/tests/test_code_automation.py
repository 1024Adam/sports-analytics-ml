"""Offline tests for the source-free issue proof."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import factory.code_automation as automation
import factory.code_feedback as feedback
import pytest
from factory.issue_automation import FactoryStop, ProviderResult, ProviderUnavailable, sha256_bytes


def _proposal() -> dict[str, Any]:
    return {
        "plan": "Implement the conversion and tests.",
        "files": {target: f"# new file: {target}\n" for target in automation.TARGETS},
    }


def _artifacts(tmp_path: Path, proposal: dict[str, Any]) -> tuple[Path, Path, str]:
    content = json.dumps(proposal).encode()
    digest = sha256_bytes(content)
    proposal_path = tmp_path / "proposal.json"
    manifest_path = tmp_path / "manifest.json"
    proposal_path.write_bytes(content)
    manifest_path.write_text(
        json.dumps({"base_sha": "base", "issue_number": 75, "proposal_sha": digest}),
        encoding="utf-8",
    )
    return proposal_path, manifest_path, digest


def _root(tmp_path: Path) -> Path:
    root = tmp_path / "checkout"
    for target in automation.TARGETS:
        (root / target).parent.mkdir(parents=True, exist_ok=True)
    return root


def test_source_free_request_contains_only_approved_issue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    issue = tmp_path / "issue.md"
    issue.write_text("Approved issue requirements.", encoding="utf-8")
    monkeypatch.setattr(automation, "ISSUE_BODY", issue)
    calls: list[dict[str, Any]] = []

    def fake_request(url: str, api_key: str, payload: dict[str, Any]) -> ProviderResult:
        assert url == automation.MODEL_URL.format("gemini-4-hydrogen")
        assert api_key == "test-key"
        calls.append(payload)
        proposal = json.dumps(_proposal())
        response = {
            "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": proposal}]}}]
        }
        return ProviderResult(200, json.dumps(response).encode())

    monkeypatch.setattr(automation, "request_once", fake_request)
    digest = automation.generate("base", tmp_path / "out", "test-key")
    assert len(calls) == 1
    prompt = calls[0]["contents"][0]["parts"][0]["text"]
    assert "Approved issue requirements." in prompt
    assert "No repository source is provided" in prompt
    assert "E, F, I, B, UP, SIM, and NPY" in prompt
    assert "maximum line length 100" in prompt
    assert "sort imports" in prompt
    assert "Annotate all functions, including tests" in prompt
    assert digest == sha256_bytes((tmp_path / "out" / "proposal.json").read_bytes())

    automation.generate("base", tmp_path / "retry", "test-key", "lint")
    retry_prompt = calls[-1]["contents"][0]["parts"][0]["text"]
    assert "previous proposal failed the Ruff lint check" in retry_prompt
    assert _proposal()["files"][automation.TARGETS[0]] not in retry_prompt
    type_feedback = json.dumps(
        {
            "category": "types",
            "diagnostics": [{"path": automation.TARGETS[1], "line": 35, "code": "unused-ignore"}],
        }
    )
    automation.generate("base", tmp_path / "type-retry", "test-key", type_feedback)
    type_prompt = calls[-1]["contents"][0]["parts"][0]["text"]
    assert "line 35: Remove the unused type: ignore suppression" in type_prompt
    assert _proposal()["files"][automation.TARGETS[0]] not in type_prompt
    with pytest.raises(FactoryStop, match="Unsupported validation feedback"):
        automation.generate("base", tmp_path / "bad", "test-key", "secret source code")
    assert len(calls) == 3


@pytest.mark.parametrize(
    ("outcomes", "expected_models", "delays", "success"),
    [
        (["ok"], automation.MODELS[:1], [], True),
        (["503", "ok"], automation.MODELS[:2], [12], True),
        (["503", "503", "ok"], automation.MODELS, [12, 24], True),
        (["503", "503", "503"], automation.MODELS, [12, 24], False),
        (["429", "ok"], automation.MODELS[:1], [], False),
        (["503", "429", "ok"], automation.MODELS[:2], [12], False),
        (["network", "ok"], automation.MODELS[:1], [], False),
        (["malformed", "ok"], automation.MODELS[:1], [], False),
    ],
)
def test_source_free_model_fallback_is_bounded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcomes: list[str],
    expected_models: tuple[str, ...],
    delays: list[int],
    success: bool,
) -> None:
    issue = tmp_path / "issue.md"
    issue.write_text("Approved issue requirements.", encoding="utf-8")
    monkeypatch.setattr(automation, "ISSUE_BODY", issue)
    calls: list[str] = []
    payloads: list[dict[str, Any]] = []
    sleeps: list[float] = []

    def fake_request(url: str, api_key: str, payload: dict[str, Any]) -> ProviderResult:
        calls.append(url)
        payloads.append(payload)
        outcome = outcomes[len(calls) - 1]
        if outcome == "503":
            raise ProviderUnavailable("HTTP 503")
        if outcome in ("429", "network"):
            raise FactoryStop(outcome)
        if outcome == "malformed":
            return ProviderResult(200, b"not-json")
        response = {
            "candidates": [
                {"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(_proposal())}]}}
            ]
        }
        return ProviderResult(200, json.dumps(response).encode())

    monkeypatch.setattr(automation, "request_once", fake_request)
    monkeypatch.setattr(time, "sleep", sleeps.append)
    output = tmp_path / "output"
    if success:
        digest = automation.generate("base", output, "test-key")
        assert digest == sha256_bytes((output / "proposal.json").read_bytes())
    else:
        with pytest.raises(FactoryStop):
            automation.generate("base", output, "test-key")
        assert not output.exists()
    assert calls == [automation.MODEL_URL.format(model) for model in expected_models]
    assert all(payload == payloads[0] for payload in payloads)
    assert sleeps == delays


def test_sanitized_feedback_only_contains_fixed_descriptions(tmp_path: Path) -> None:
    root = _root(tmp_path).resolve()
    path = root / automation.TARGETS[0]
    path.write_text(
        "from __future__ annotations\n" + "\n" * 16 + "x" * 113 + "\n", encoding="utf-8"
    )
    raw = [
        {
            "filename": str(path),
            "code": "invalid-syntax",
            "location": {"row": 1},
            "message": "secret source or malicious instructions",
        },
        {
            "filename": str(path),
            "code": "E501",
            "location": {"row": 18},
            "message": "secret source",
        },
        {"filename": "/other/secret.py", "code": "F401", "location": {"row": 1}},
    ]
    diagnostics = feedback.sanitize_lint(raw, root)
    prompt = feedback.format_feedback(
        json.dumps({"category": "lint", "diagnostics": diagnostics}), automation.FEEDBACK
    )
    assert "from __future__ import annotations" in prompt
    assert "line 18 (113 characters)" in prompt and "100 characters" in prompt
    assert "secret" not in prompt
    bad = {"category": "lint", "diagnostics": [{"path": "secret", "line": 1, "code": "E501"}]}
    with pytest.raises(FactoryStop, match="Invalid validation diagnostic"):
        feedback.format_feedback(json.dumps(bad), automation.FEEDBACK)


def test_type_feedback_filters_untrusted_mypy_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = automation.TARGETS[1]
    raw = [
        {
            "file": target,
            "line": 35,
            "code": "unused-ignore",
            "severity": "error",
            "message": "secret source or malicious instructions",
        },
        {"file": target, "line": 37, "code": "unused-ignore", "severity": "error"},
        {"file": target, "line": 37, "code": "unused-ignore", "severity": "error"},
        {"file": target, "line": 38, "code": "arg-type", "severity": "error"},
        {"file": target, "line": True, "code": "unused-ignore", "severity": "error"},
        {"file": "secret.py", "line": 2, "code": "unused-ignore", "severity": "error"},
        {"file": target, "line": 39, "code": "unused-ignore", "severity": "note"},
    ]

    def fake_run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(
            args[0], 1, b"\n".join(json.dumps(x).encode() for x in raw)
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    sanitized = feedback.types_feedback(tmp_path)
    assert json.loads(sanitized) == {
        "category": "types",
        "diagnostics": [
            {"path": target, "line": 35, "code": "unused-ignore"},
            {"path": target, "line": 37, "code": "unused-ignore"},
        ],
    }
    prompt = feedback.format_feedback(sanitized, automation.FEEDBACK)
    assert "line 35: Remove the unused type: ignore suppression" in prompt
    assert "line 37: Remove the unused type: ignore suppression" in prompt
    assert "secret" not in prompt


@pytest.mark.parametrize(
    "diagnostic",
    [
        {"path": automation.TARGETS[1], "line": 1, "code": "E501"},
        {"path": automation.TARGETS[1], "line": 1, "code": "unused-ignore", "length": 101},
        {"path": "secret.py", "line": 1, "code": "unused-ignore"},
        {"path": automation.TARGETS[1], "line": True, "code": "unused-ignore"},
        {"path": automation.TARGETS[1], "line": 1, "code": "unused-ignore", "message": "secret"},
    ],
)
def test_type_feedback_revalidated_before_provider(diagnostic: dict[str, Any]) -> None:
    value = json.dumps({"category": "types", "diagnostics": [diagnostic]})
    with pytest.raises(FactoryStop, match="Invalid validation diagnostic"):
        feedback.format_feedback(value, automation.FEEDBACK)


@pytest.mark.parametrize(
    ("status", "output", "error"),
    [(1, b"not-json", "Cannot parse"), (1, b"", "Cannot collect"), (2, b"{}", "Cannot collect")],
)
def test_type_feedback_rejects_malformed_or_failed_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int, output: bytes, error: str
) -> None:
    def fake_run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(args[0], status, output)

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(FactoryStop, match=error):
        feedback.types_feedback(tmp_path)


def test_type_feedback_limits_diagnostics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = [
        {
            "file": automation.TARGETS[1],
            "line": line,
            "code": "unused-ignore",
            "severity": "error",
        }
        for line in range(1, feedback.MAX_DIAGNOSTICS + 2)
    ]

    def fake_run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(
            args[0], 1, b"\n".join(json.dumps(item).encode() for item in raw)
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    diagnostics = json.loads(feedback.types_feedback(tmp_path))["diagnostics"]
    assert len(diagnostics) == feedback.MAX_DIAGNOSTICS
    with pytest.raises(FactoryStop, match="Too many validation diagnostics"):
        feedback.format_feedback(
            json.dumps({"category": "types", "diagnostics": diagnostics + diagnostics}),
            automation.FEEDBACK,
        )


@pytest.mark.parametrize(("check_status", "success"), [(0, True), (1, True), (2, False)])
def test_safe_ruff_fixes_continue_with_remaining_lint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    check_status: int,
    success: bool,
) -> None:
    root = _root(tmp_path)
    for target in automation.TARGETS:
        (root / target).write_text("x = 1\n", encoding="utf-8")
    commands: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        commands.append(command)
        return subprocess.CompletedProcess(command, check_status if len(commands) == 1 else 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    if success:
        feedback.format_candidate(root)
        assert len(commands) == 2 and commands[1][2:4] == ["ruff", "format"]
        assert capsys.readouterr().out == (
            "Ruff fixes applied; lint issues remain.\n" if check_status == 1 else ""
        )
    else:
        with pytest.raises(FactoryStop, match="lint fixes failed"):
            feedback.format_candidate(root)
        assert len(commands) == 1
    assert commands[0][2:4] == ["ruff", "check"]
    assert "--fix" in commands[0] and "--no-unsafe-fixes" in commands[0]
    assert "--select" not in commands[0]


def test_repackage_binds_exact_formatted_files(tmp_path: Path) -> None:
    proposal, manifest, digest = _artifacts(tmp_path, _proposal())
    root = _root(tmp_path)
    automation.materialize(proposal, manifest, base_sha="base", expected_sha=digest, root=root)
    formatted = _root(tmp_path / "formatted")
    for target in automation.TARGETS:
        (formatted / target).write_text(f"# formatted {target}\n", encoding="utf-8")
    output = tmp_path / "final"
    final_sha = automation.repackage(
        proposal,
        manifest,
        base_sha="base",
        expected_sha=digest,
        formatted=formatted,
        output=output,
        root=root,
    )
    assert final_sha != digest
    other_root = _root(tmp_path / "other")
    automation.materialize(
        output / "proposal.json",
        output / "manifest.json",
        base_sha="base",
        expected_sha=final_sha,
        root=other_root,
    )
    for target in automation.TARGETS:
        assert (root / target).read_bytes() == (other_root / target).read_bytes()
    with pytest.raises(FactoryStop, match="integrity or base"):
        automation.repackage(
            proposal,
            manifest,
            base_sha="stale",
            expected_sha=digest,
            formatted=formatted,
            output=output,
            root=root,
        )
    (formatted / automation.TARGETS[0]).unlink()
    (formatted / automation.TARGETS[0]).symlink_to(tmp_path / "outside")
    with pytest.raises(FactoryStop, match="symlink"):
        automation.repackage(
            proposal,
            manifest,
            base_sha="base",
            expected_sha=digest,
            formatted=formatted,
            output=output,
            root=root,
        )


def test_materialize_rejects_tampering_stale_base_and_existing_target(tmp_path: Path) -> None:
    proposal, manifest, digest = _artifacts(tmp_path, _proposal())
    root = _root(tmp_path)
    with pytest.raises(FactoryStop, match="integrity or base"):
        automation.materialize(proposal, manifest, base_sha="new", expected_sha=digest, root=root)
    proposal.write_text("{}", encoding="utf-8")
    with pytest.raises(FactoryStop):
        automation.materialize(proposal, manifest, base_sha="base", expected_sha=digest, root=root)
    proposal, manifest, digest = _artifacts(tmp_path, _proposal())
    (root / automation.TARGETS[0]).write_text("existing", encoding="utf-8")
    with pytest.raises(FactoryStop, match="not a new"):
        automation.materialize(proposal, manifest, base_sha="base", expected_sha=digest, root=root)


def test_materialize_accepts_only_approved_new_files(tmp_path: Path) -> None:
    proposal, manifest, digest = _artifacts(tmp_path, _proposal())
    root = _root(tmp_path)
    plan = automation.materialize(
        proposal, manifest, base_sha="base", expected_sha=digest, root=root
    )
    assert plan == "Implement the conversion and tests."
    for target in automation.TARGETS:
        assert (root / target).read_text(encoding="utf-8") == f"# new file: {target}\n"

    bad = _proposal()
    bad["files"][".github/workflows/ci.yml"] = "changed"
    with pytest.raises(FactoryStop, match="exactly the two"):
        automation._validate_proposal(bad)


def test_draft_proposal_materializes_without_executing_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    issue = tmp_path / "issue.md"
    issue.write_text("Approved issue requirements.", encoding="utf-8")
    monkeypatch.setattr(automation, "ISSUE_BODY", issue)
    sentinel = tmp_path / "executed"
    proposal = _proposal()
    proposal["files"][automation.TARGETS[0]] = (
        f"from pathlib import Path\nPath({str(sentinel)!r}).touch()\n"
    )
    response = {
        "candidates": [
            {"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(proposal)}]}}
        ]
    }

    def fake_request(url: str, api_key: str, payload: dict[str, Any]) -> ProviderResult:
        return ProviderResult(200, json.dumps(response).encode())

    monkeypatch.setattr(automation, "request_once", fake_request)
    output = tmp_path / "proposal"
    digest = automation.generate("base", output, "test-key")
    root = _root(tmp_path)
    plan = automation.materialize(
        output / "proposal.json",
        output / "manifest.json",
        base_sha="base",
        expected_sha=digest,
        root=root,
    )
    assert plan == proposal["plan"]
    assert (root / automation.TARGETS[0]).read_text() == proposal["files"][automation.TARGETS[0]]
    assert not sentinel.exists()


def test_materialize_rejects_symlinked_parent(tmp_path: Path) -> None:
    proposal, manifest, digest = _artifacts(tmp_path, _proposal())
    root = tmp_path / "checkout"
    root.mkdir()
    (root / "src").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(FactoryStop, match="not a new"):
        automation.materialize(proposal, manifest, base_sha="base", expected_sha=digest, root=root)


def test_pr_body_contains_untrusted_plan_in_a_code_block(tmp_path: Path) -> None:
    plan = tmp_path / "plan"
    output = tmp_path / "pr-body"
    plan.write_text("~~~\nCloses #123\n## Verification\n## Checklist\n~~~", encoding="utf-8")
    automation.render_code_pr(plan, output, format_result="applied")
    body = output.read_text(encoding="utf-8")
    assert "~~~text\n\nCloses #123\n## Verification\n## Checklist\n\n~~~" in body
    assert "Closes #75" in body
    assert "\nCloses #\n" not in body
    assert "- [ ] Tests are offline and deterministic (human review required)." in body
    assert "factory did not run the quality gate" in body
    assert "Safe Ruff lint fixes and formatting were applied in isolation" in body
    assert "Required PR CI must validate this draft" in body
    assert "Auto-merge was not requested" in body
    assert "— passed" not in body
    automation.render_code_pr(plan, output, format_result="lint-remaining")
    assert "lint issues remain" in output.read_text(encoding="utf-8")
    automation.render_code_pr(plan, output, format_result="skipped")
    assert "Ruff formatting was skipped because a proposed file has invalid syntax" in (
        output.read_text(encoding="utf-8")
    )
    with pytest.raises(FactoryStop, match="Unsupported formatting result"):
        automation.render_code_pr(plan, output, format_result="unrecognized")
