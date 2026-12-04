"""Offline tests for general issue implementation proposals."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import factory.code_automation as automation
import factory.code_format as code_format
import pytest
from factory.issue_source import Issue, issue_digest
from factory.provider import FactoryStop, ProviderResult, ProviderUnavailable, sha256_bytes

NEW = "src/sports_ml/core/market/fractional_odds.py"
OLD = "tests/core/market/test_existing.py"
TARGETS = (NEW, OLD)


def _issue(targets: tuple[str, ...] = TARGETS, title: str = "Add odds helper") -> Issue:
    lines = "\n".join(f"- `{target}`" for target in targets)
    body = f"Implement the helper.\n\n## Factory targets\n{lines}\n"
    return Issue(7, title, body, targets, issue_digest(title, body))


def _task(issue: Issue | None = None) -> automation.Task:
    issue = issue or _issue()
    return automation.Task(issue.number, issue.digest, issue.targets)


GUIDANCE = {
    "CONTRIBUTING.md": (
        "# Contributing\n## 1. Core Architectural & Anti-Leakage Invariants\nRULE-ONE\n"
        "## 2. Development Setup\nSETUP-ONLY\n## 3. Testing & Quality Gates\nRULE-THREE\n"
        "### Test Suite Rules\nSUB-RULE\n## 4. Pull Request Checklist\nPR-ONLY\n"
    ),
    ".github/skills/implement-issue/SKILL.md": (
        "---\nname: implement-issue\n---\n# Implement Issue\n## Procedure\n"
        "1. **Load scope** STEP-ONE gh issue view\n2. **Branch** STEP-TWO\n"
        "3. **Read** STEP-THREE\n4. **Implement** STEP-FOUR\n   - nested detail\n"
        "5. **Leakage** STEP-FIVE\n6. **Test** STEP-SIX\n7. **Gate** STEP-SEVEN\n"
        "8. **Docs** STEP-EIGHT\n"
    ),
    ".github/skills/leak-free-feature-audit/SKILL.md": (
        "---\nname: leak-free-feature-audit\n---\n# Audit\nLEAK-AUDIT-BODY\n"
    ),
    ".github/skills/update-documentation/SKILL.md": (
        "---\nname: update-documentation\n---\n# Docs\nDOC-SKILL-BODY\n"
    ),
}
DOCS = {
    "README.md": "# Readme\nUse `old-flag`.\n",
    "docs/operations.md": "# Operations\nRunbook.\n",
    "docs/architecture.md": "# Architecture\nBoundaries.\n",
}


def _root(tmp_path: Path, existing: dict[str, str] | None = None, guidance: bool = True) -> Path:
    root = tmp_path / "checkout"
    root.mkdir(parents=True, exist_ok=True)
    for target, content in (existing if existing is not None else {OLD: "old = 1\n"}).items():
        (root / target).parent.mkdir(parents=True, exist_ok=True)
        (root / target).write_text(content, encoding="utf-8")
    for relative, content in {**DOCS, **(GUIDANCE if guidance else {})}.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(content, encoding="utf-8")
    return root


def _code_response(targets: tuple[str, ...] = TARGETS) -> dict[str, Any]:
    return {
        "plan": "Implement the helper and tests.",
        "files": {target: f"# generated: {target}\n" for target in targets},
    }


def _proposal(targets: tuple[str, ...] = TARGETS) -> dict[str, Any]:
    return {**_code_response(targets), "docs": {}, "docs_status": "none-needed"}


def _doc_response(
    *edits: dict[str, Any], summary: str = "Documented the helper."
) -> dict[str, Any]:
    return {"summary": summary, "edits": list(edits)}


class Provider:
    """Fake provider answering the code pass and the documentation pass by prompt."""

    def __init__(self, code: Any = None, docs: Any = None) -> None:
        self.code = _code_response() if code is None else code
        self.docs = _doc_response() if docs is None else docs
        self.calls: list[tuple[str, str]] = []

    def __call__(self, url: str, api_key: str, payload: dict[str, Any]) -> ProviderResult:
        prompt = payload["contents"][0]["parts"][0]["text"]
        self.calls.append((url, prompt))
        answer = self.docs if prompt.startswith("A proposed code change") else self.code
        if isinstance(answer, Exception):
            raise answer
        return _response(answer)

    def prompts(self, kind: str) -> list[str]:
        doc = kind == "docs"
        return [p for _, p in self.calls if p.startswith("A proposed code change") == doc]


def _artifacts(
    tmp_path: Path, proposal: dict[str, Any], task: automation.Task | None = None
) -> tuple[Path, Path, str]:
    task = task or _task()
    content = json.dumps(proposal).encode()
    digest = sha256_bytes(content)
    proposal_path = tmp_path / "proposal.json"
    manifest_path = tmp_path / "manifest.json"
    proposal_path.write_bytes(content)
    manifest_path.write_text(json.dumps(task.manifest("base", digest)), encoding="utf-8")
    return proposal_path, manifest_path, digest


def _response(proposal: dict[str, Any]) -> ProviderResult:
    body = {
        "candidates": [
            {"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(proposal)}]}}
        ]
    }
    return ProviderResult(200, json.dumps(body).encode())


def test_request_contains_issue_and_only_existing_target_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path, {OLD: "old = 1\n", "src/secret_unrelated.py": "SECRET = 1\n"})
    provider = Provider()
    monkeypatch.setattr(automation, "request_once", provider)
    issue = _issue()
    digest = automation.generate("base", issue, root, tmp_path / "out", "test-key")
    assert len(provider.prompts("code")) == 1
    prompt = provider.prompts("code")[0]
    assert all(url == automation.MODEL_URL.format("gemini-4-hydrogen") for url, _ in provider.calls)
    assert "Do not edit documentation" in prompt
    assert "Implement the helper." in prompt
    assert f"--- {OLD} (current contents) ---\nold = 1\n" in prompt
    assert f'New files to create: ["{NEW}"]' in prompt
    assert "SECRET" not in prompt
    assert "E, F, I, B, UP, SIM, and NPY" in prompt
    assert "maximum line length 100" in prompt
    assert "untrusted task data" in prompt
    out = tmp_path / "out"
    assert digest == sha256_bytes((out / "proposal.json").read_bytes())
    assert json.loads((out / "manifest.json").read_text()) == _task(issue).manifest("base", digest)


def test_oversized_prompt_is_rejected_before_any_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path, {OLD: "x" * 10})
    monkeypatch.setattr(automation, "MAX_PROMPT_BYTES", 100)

    def fail(*args: Any) -> ProviderResult:
        raise AssertionError("no request expected")

    monkeypatch.setattr(automation, "request_once", fail)
    with pytest.raises(FactoryStop, match="prompt exceeds"):
        automation.generate("base", _issue(), root, tmp_path / "out", "key")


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
def test_model_fallback_is_bounded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcomes: list[str],
    expected_models: tuple[str, ...],
    delays: list[int],
    success: bool,
) -> None:
    root = _root(tmp_path)
    calls: list[str] = []
    payloads: list[dict[str, Any]] = []
    sleeps: list[float] = []
    docs = Provider()

    def fake_request(url: str, api_key: str, payload: dict[str, Any]) -> ProviderResult:
        if payload["contents"][0]["parts"][0]["text"].startswith("A proposed code change"):
            return docs(url, api_key, payload)
        calls.append(url)
        payloads.append(payload)
        outcome = outcomes[len(calls) - 1]
        if outcome == "503":
            raise ProviderUnavailable("HTTP 503")
        if outcome in ("429", "network"):
            raise FactoryStop(outcome)
        if outcome == "malformed":
            return ProviderResult(200, b"not-json")
        return _response(_code_response())

    monkeypatch.setattr(automation, "request_once", fake_request)
    monkeypatch.setattr(time, "sleep", sleeps.append)
    output = tmp_path / "output"
    if success:
        digest = automation.generate("base", _issue(), root, output, "test-key")
        assert digest == sha256_bytes((output / "proposal.json").read_bytes())
    else:
        with pytest.raises(FactoryStop):
            automation.generate("base", _issue(), root, output, "test-key")
        assert not output.exists()
    assert calls == [automation.MODEL_URL.format(model) for model in expected_models]
    assert all(payload == payloads[0] for payload in payloads)
    assert sleeps == delays


def test_prompt_includes_selected_repo_guidance_only(tmp_path: Path) -> None:
    prompt = automation._build_prompt(_issue(), _root(tmp_path))
    for included in ("RULE-ONE", "RULE-THREE", "SUB-RULE", "STEP-FOUR", "nested detail"):
        assert included in prompt
    assert "STEP-FIVE" in prompt and "STEP-SIX" in prompt
    for excluded in ("SETUP-ONLY", "PR-ONLY", "STEP-ONE", "STEP-TWO", "STEP-SEVEN", "STEP-EIGHT"):
        assert excluded not in prompt
    assert "LEAK-AUDIT-BODY" not in prompt
    assert "name: leak-free-feature-audit" not in prompt
    assert prompt.index("RULE-ONE") < prompt.index("Target files:") < prompt.index("Issue:")


@pytest.mark.parametrize(
    "target",
    [
        "src/sports_ml/core/features/rolling.py",
        "src/sports_ml/sports/hockey/elo.py",
        "src/sports_ml/core/splits.py",
        "tests/core/test_calibration.py",
    ],
)
def test_leak_free_audit_is_added_for_feature_like_targets(tmp_path: Path, target: str) -> None:
    issue = _issue((target,))
    prompt = automation._build_prompt(issue, _root(tmp_path, {}))
    assert "LEAK-AUDIT-BODY" in prompt
    assert "name: leak-free-feature-audit" not in prompt


@pytest.mark.parametrize(
    "missing",
    [
        "CONTRIBUTING.md",
        ".github/skills/implement-issue/SKILL.md",
    ],
)
def test_missing_or_reshaped_guidance_fails_closed_before_any_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    root = _root(tmp_path)
    (root / missing).unlink()

    def fail(*args: Any) -> ProviderResult:
        raise AssertionError("no request expected")

    monkeypatch.setattr(automation, "request_once", fail)
    with pytest.raises(FactoryStop, match="guidance file is missing"):
        automation.generate("base", _issue(), root, tmp_path / "out", "key")
    (root / missing).write_text("no recognizable headings or steps\n", encoding="utf-8")
    with pytest.raises(FactoryStop, match="missing"):
        automation.generate("base", _issue(), root, tmp_path / "out", "key")
    audit = _root(tmp_path / "audit", {})
    (audit / ".github/skills/leak-free-feature-audit/SKILL.md").unlink()
    with pytest.raises(FactoryStop, match="guidance file is missing"):
        automation._build_prompt(_issue(("src/sports_ml/core/rolling.py",)), audit)


def test_repository_guidance_files_still_have_the_expected_shape() -> None:
    root = Path(__file__).resolve().parents[2]
    guidance = automation._guidance(root, ("src/sports_ml/core/features/rolling.py",))
    assert "Anti-Leakage" in guidance and "Implement incrementally" in guidance
    assert "Test Suite Rules" in guidance and "Enforce the leakage checklist" in guidance
    assert "Gate**: run" not in guidance and "Hand off" not in guidance
    assert "gh issue view" not in guidance and "Never commit to `main`" not in guidance
    assert "disable-model-invocation" not in guidance
    assert len(guidance.encode()) < 30_000


def test_proposal_must_contain_exactly_the_issue_targets() -> None:
    extra = _code_response()
    extra["files"][".github/workflows/ci.yml"] = "changed"
    with pytest.raises(FactoryStop, match="exactly the issue's target files"):
        automation._validate_code_response(extra, TARGETS)
    missing = _code_response((NEW,))
    with pytest.raises(FactoryStop, match="exactly the issue's target files"):
        automation._validate_code_response(missing, TARGETS)


@pytest.mark.parametrize(("check_status", "success"), [(0, True), (1, True), (2, False)])
def test_safe_ruff_fixes_continue_with_remaining_lint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    check_status: int,
    success: bool,
) -> None:
    root = _root(tmp_path, {target: "x = 1\n" for target in TARGETS})
    commands: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        commands.append(command)
        return subprocess.CompletedProcess(command, check_status if len(commands) == 1 else 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    if success:
        code_format.format_candidate(root, TARGETS)
        assert len(commands) == 2 and commands[1][2:4] == ["ruff", "format"]
        assert capsys.readouterr().out == (
            "Ruff fixes applied; lint issues remain.\n" if check_status == 1 else ""
        )
    else:
        with pytest.raises(FactoryStop, match="lint fixes failed"):
            code_format.format_candidate(root, TARGETS)
        assert len(commands) == 1
    assert commands[0][2:4] == ["ruff", "check"]
    assert "--fix" in commands[0] and "--no-unsafe-fixes" in commands[0]
    assert "--select" not in commands[0]
    assert commands[0][commands[0].index("--config") + 1] == str(root / "pyproject.toml")
    assert [str(root / target) for target in TARGETS] == commands[0][-len(TARGETS) :]


def test_invalid_syntax_skips_all_formatting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _root(tmp_path, {NEW: "x = 1\n", OLD: "def broken(:\n"})

    def fail(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("ruff must not run")

    monkeypatch.setattr(subprocess, "run", fail)
    code_format.format_candidate(root, TARGETS)
    assert "invalid syntax" in capsys.readouterr().out


def test_materialize_adds_new_and_modifies_existing_files(tmp_path: Path) -> None:
    proposal, manifest, digest = _artifacts(tmp_path, _proposal())
    root = _root(tmp_path)
    plan, changes, status = automation.materialize(
        proposal, manifest, _task(), base_sha="base", expected_sha=digest, root=root
    )
    assert plan == "Implement the helper and tests."
    assert status == "none-needed"
    assert changes == {NEW: "added", OLD: "modified"}
    for target in TARGETS:
        assert (root / target).read_text(encoding="utf-8") == f"# generated: {target}\n"


def test_materialize_rejects_noop_proposal(tmp_path: Path) -> None:
    existing = {target: f"# generated: {target}\n" for target in TARGETS}
    proposal, manifest, digest = _artifacts(tmp_path, _proposal())
    with pytest.raises(FactoryStop, match="changes no files"):
        automation.materialize(
            proposal,
            manifest,
            _task(),
            base_sha="base",
            expected_sha=digest,
            root=_root(tmp_path, existing),
        )


def test_materialize_rejects_tampering_stale_base_and_other_issue(tmp_path: Path) -> None:
    proposal, manifest, digest = _artifacts(tmp_path, _proposal())
    root = _root(tmp_path)
    kwargs: dict[str, Any] = {"base_sha": "base", "expected_sha": digest, "root": root}
    with pytest.raises(FactoryStop, match="integrity or base"):
        automation.materialize(proposal, manifest, _task(), **{**kwargs, "base_sha": "new"})
    other = automation.Task(8, _issue().digest, TARGETS)
    with pytest.raises(FactoryStop, match="integrity or base"):
        automation.materialize(proposal, manifest, other, **kwargs)
    edited = automation.Task(7, issue_digest("Add odds helper", "edited body"), TARGETS)
    with pytest.raises(FactoryStop, match="integrity or base"):
        automation.materialize(proposal, manifest, edited, **kwargs)
    proposal.write_text("{}", encoding="utf-8")
    with pytest.raises(FactoryStop):
        automation.materialize(proposal, manifest, _task(), **kwargs)
    assert not (root / NEW).exists()


def test_materialize_rejects_symlinked_parent_and_target(tmp_path: Path) -> None:
    proposal, manifest, digest = _artifacts(tmp_path, _proposal())
    root = tmp_path / "checkout"
    root.mkdir()
    (root / "src").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(FactoryStop, match="unsafe parent"):
        automation.materialize(
            proposal, manifest, _task(), base_sha="base", expected_sha=digest, root=root
        )
    root = _root(tmp_path / "other", {})
    (root / OLD).parent.mkdir(parents=True, exist_ok=True)
    (root / OLD).symlink_to(tmp_path / "outside")
    with pytest.raises(FactoryStop, match="not a regular file"):
        automation.materialize(
            proposal, manifest, _task(), base_sha="base", expected_sha=digest, root=root
        )


def test_repackage_binds_exact_formatted_files(tmp_path: Path) -> None:
    proposal, manifest, digest = _artifacts(tmp_path, _proposal())
    root = _root(tmp_path)
    task = _task()
    automation.materialize(
        proposal, manifest, task, base_sha="base", expected_sha=digest, root=root
    )
    formatted = tmp_path / "formatted"
    for target in TARGETS:
        (formatted / target).parent.mkdir(parents=True, exist_ok=True)
        (formatted / target).write_text(f"# formatted {target}\n", encoding="utf-8")
    output = tmp_path / "final"
    kwargs: dict[str, Any] = {"formatted": formatted, "output": output, "root": root}
    final_sha = automation.repackage(
        proposal, manifest, task, base_sha="base", expected_sha=digest, **kwargs
    )
    assert final_sha != digest
    other_root = _root(tmp_path / "other")
    automation.materialize(
        output / "proposal.json",
        output / "manifest.json",
        task,
        base_sha="base",
        expected_sha=final_sha,
        root=other_root,
    )
    for target in TARGETS:
        assert (root / target).read_bytes() == (other_root / target).read_bytes()
    with pytest.raises(FactoryStop, match="integrity or base"):
        automation.repackage(
            proposal, manifest, task, base_sha="stale", expected_sha=digest, **kwargs
        )
    (formatted / NEW).unlink()
    (formatted / NEW).symlink_to(tmp_path / "outside")
    with pytest.raises(FactoryStop, match="symlink"):
        automation.repackage(
            proposal, manifest, task, base_sha="base", expected_sha=digest, **kwargs
        )


def test_proposed_code_is_never_executed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel = tmp_path / "executed"
    proposal = _code_response()
    proposal["files"][NEW] = f"from pathlib import Path\nPath({str(sentinel)!r}).touch()\n"
    monkeypatch.setattr(automation, "request_once", Provider(code=proposal))
    output = tmp_path / "proposal"
    root = _root(tmp_path)
    digest = automation.generate("base", _issue(), root, output, "test-key")
    plan, _, _ = automation.materialize(
        output / "proposal.json",
        output / "manifest.json",
        _task(),
        base_sha="base",
        expected_sha=digest,
        root=root,
    )
    assert plan.startswith(proposal["plan"])
    assert (root / NEW).read_text() == proposal["files"][NEW]
    assert not sentinel.exists()


def test_pr_body_contains_untrusted_plan_in_a_code_block(tmp_path: Path) -> None:
    plan = tmp_path / "plan"
    changes = tmp_path / "changes.json"
    output = tmp_path / "pr-body"
    plan.write_text("~~~\nCloses #123\n## Verification\n## Checklist\n~~~", encoding="utf-8")
    changes.write_text(json.dumps({NEW: "added", OLD: "modified"}), encoding="utf-8")
    issue = _issue()
    automation.render_code_pr(
        plan, changes, output, issue=issue, format_result="applied", docs_status="none-needed"
    )
    body = output.read_text(encoding="utf-8")
    assert "~~~text\n\nCloses #123\n## Verification\n## Checklist\n\n~~~" in body
    assert "Closes #7" in body and "\nCloses #\n" not in body
    assert f"- Source: add `{NEW}`." in body
    assert f"- Tests: modify `{OLD}`." in body
    assert "- [ ] Tests are offline and deterministic (human review required)." in body
    assert "not verified by the factory" in body
    assert "factory did not run the quality gate" in body
    assert "Required PR CI must validate this change" in body
    assert "Auto-merge was not requested" in body
    assert "— passed" not in body
    automation.render_code_pr(
        plan,
        changes,
        output,
        issue=issue,
        format_result="lint-remaining",
        docs_status="none-needed",
    )
    assert "lint issues remain" in output.read_text(encoding="utf-8")
    automation.render_code_pr(
        plan, changes, output, issue=issue, format_result="skipped", docs_status="none-needed"
    )
    assert "formatting was skipped because a proposed file has invalid syntax" in (
        output.read_text(encoding="utf-8")
    )
    with pytest.raises(FactoryStop, match="Unsupported formatting result"):
        automation.render_code_pr(
            plan, changes, output, issue=issue, format_result="other", docs_status="none-needed"
        )
    changes.write_text(json.dumps({"src/other.py": "added"}), encoding="utf-8")
    with pytest.raises(FactoryStop, match="Change summary is malformed"):
        automation.render_code_pr(
            plan, changes, output, issue=issue, format_result="applied", docs_status="none-needed"
        )


def test_pr_title_is_single_line_and_bounded() -> None:
    assert automation.pr_title("Add\n  odds\x00 helper") == "Add odds helper"
    assert len(automation.pr_title("x" * 200)) == 72
    assert automation.pr_title("\x00\n") == "Factory implementation"


def _generate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: Provider
) -> dict[str, Any]:
    monkeypatch.setattr(automation, "request_once", provider)
    monkeypatch.setattr(time, "sleep", lambda delay: None)
    out = tmp_path / "out"
    automation.generate("base", _issue(), _root(tmp_path), out, "key")
    proposal: dict[str, Any] = json.loads((out / "proposal.json").read_text())
    return proposal


def test_documentation_pass_applies_exact_edits_and_records_the_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edit = {"path": "README.md", "find": "`old-flag`", "replace": "`new-flag`"}
    more = {"path": "README.md", "find": "Use `new-flag`.", "replace": "Use `new-flag` now."}
    provider = Provider(docs=_doc_response(edit, more, summary="Renamed the flag."))
    proposal = _generate(tmp_path, monkeypatch, provider)
    assert proposal["docs_status"] == "updated"
    assert proposal["docs"] == {"README.md": "# Readme\nUse `new-flag` now.\n"}
    assert proposal["plan"].endswith("Documentation: Renamed the flag.")
    prompt = provider.prompts("docs")[0]
    assert "DOC-SKILL-BODY" not in prompt.split("Issue:")[1]
    assert "DOC-SKILL-BODY" in prompt and "name: update-documentation" not in prompt
    assert "Use `old-flag`." in prompt and "Runbook." in prompt and "Boundaries." in prompt
    assert f"+++ b/{NEW}" in prompt and f"--- a/{OLD}" in prompt and "--- /dev/null" in prompt
    assert "-old = 1" in prompt and f"+# generated: {OLD}" in prompt
    assert "docs/hockey-data-and-features.md" not in prompt
    assert len(provider.prompts("docs")) == 1


def test_documentation_pass_can_report_that_nothing_needs_updating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proposal = _generate(
        tmp_path, monkeypatch, Provider(docs=_doc_response(summary="Internal refactor only."))
    )
    assert proposal["docs"] == {} and proposal["docs_status"] == "none-needed"
    assert "no documentation change was needed. Internal refactor only." in proposal["plan"]
    noop = _doc_response({"path": "README.md", "find": "Readme", "replace": "Readme"})
    assert _generate(tmp_path / "b", monkeypatch, Provider(docs=noop))["docs"] == {}


@pytest.mark.parametrize(
    "docs",
    [
        "not-a-dict",
        {"summary": "s", "edits": [], "extra": 1},
        {"summary": "", "edits": []},
        {"summary": "s", "edits": "none"},
        _doc_response(*[{"path": "README.md", "find": "Readme", "replace": "R"}] * 21),
        _doc_response({"path": "docs/other.md", "find": "x", "replace": "y"}),
        _doc_response({"path": "CONTRIBUTING.md", "find": "x", "replace": "y"}),
        _doc_response({"path": "README.md", "find": "missing text", "replace": "y"}),
        _doc_response({"path": "README.md", "find": "", "replace": "y"}),
        _doc_response({"path": "README.md", "find": "e", "replace": "y"}),
        _doc_response({"path": "README.md", "find": "Readme", "replace": "x" * 20_001}),
        _doc_response({"path": "README.md", "find": "Readme", "replace": "R", "extra": "1"}),
        _doc_response({"path": "README.md", "find": "Readme", "replace": 5}),
        _doc_response({"path": "README.md", "find": "# Readme\nUse `old-flag`.\n", "replace": " "}),
        FactoryStop("HTTP 429"),
        ProviderUnavailable("HTTP 503"),
    ],
)
def test_documentation_failures_keep_the_code_and_say_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, docs: Any
) -> None:
    proposal = _generate(tmp_path, monkeypatch, Provider(docs=docs))
    assert proposal["docs"] == {} and proposal["docs_status"] == "failed"
    assert "documentation pass failed" in proposal["plan"]
    assert proposal["files"] == _code_response()["files"]


def test_oversized_documentation_prompt_fails_only_the_documentation_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path)
    (root / "docs/architecture.md").write_text("x" * 100_001, encoding="utf-8")
    monkeypatch.setattr(automation, "request_once", Provider())
    out = tmp_path / "out"
    automation.generate("base", _issue(), root, out, "key")
    assert json.loads((out / "proposal.json").read_text())["docs_status"] == "failed"


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        (NEW, ()),
        ("src/sports_ml/sports/hockey/features.py", ("docs/hockey-data-and-features.md",)),
        ("tests/sports/soccer/test_x.py", ("docs/soccer-data-and-features.md",)),
        (
            "src/sports_ml/sports/football/a.py",
            ("docs/football-data-and-features.md",),
        ),
    ],
)
def test_candidate_docs_are_fixed_plus_the_relevant_sport_spec(
    target: str, expected: tuple[str, ...]
) -> None:
    assert automation.allowed_docs((target,)) == (*automation.DOC_ALWAYS, *expected)
    assert automation.allowed_docs(()) == automation.DOC_ALWAYS


def test_sport_spec_is_offered_only_when_it_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = "src/sports_ml/sports/hockey/rolling.py"
    root = _root(tmp_path, {})
    assert set(automation._candidate_docs(root, (target,))) == set(DOCS)
    (root / "docs/hockey-data-and-features.md").write_text("# Hockey\n", encoding="utf-8")
    assert "docs/hockey-data-and-features.md" in automation._candidate_docs(root, (target,))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.update(docs={"CONTRIBUTING.md": "x"}, docs_status="updated"),
        lambda p: p.update(docs={"docs/../README.md": "x"}, docs_status="updated"),
        lambda p: p.update(docs={"README.md": ""}, docs_status="updated"),
        lambda p: p.update(docs={"README.md": "x" * 100_001}, docs_status="updated"),
        lambda p: p.update(docs={"README.md": "x"}, docs_status="none-needed"),
        lambda p: p.update(docs={}, docs_status="updated"),
        lambda p: p.update(docs_status="bogus"),
        lambda p: p.pop("docs"),
    ],
)
def test_stored_proposal_documentation_is_validated(mutate: Any) -> None:
    proposal = _proposal()
    mutate(proposal)
    with pytest.raises(FactoryStop):
        automation._validate_proposal(proposal, TARGETS)


def test_materialize_writes_documentation_and_reports_it(tmp_path: Path) -> None:
    proposal = _proposal()
    proposal.update(docs={"README.md": "# Readme\nNew.\n"}, docs_status="updated")
    path, manifest, digest = _artifacts(tmp_path, proposal)
    root = _root(tmp_path)
    _, changes, status = automation.materialize(
        path, manifest, _task(), base_sha="base", expected_sha=digest, root=root
    )
    assert status == "updated"
    assert changes == {NEW: "added", OLD: "modified", "README.md": "modified"}
    assert (root / "README.md").read_text(encoding="utf-8") == "# Readme\nNew.\n"
    assert (root / "docs/operations.md").read_text(encoding="utf-8") == DOCS["docs/operations.md"]


def test_materialize_rejects_documentation_that_is_missing_or_symlinked(tmp_path: Path) -> None:
    proposal = _proposal()
    proposal.update(docs={"docs/operations.md": "New.\n"}, docs_status="updated")
    path, manifest, digest = _artifacts(tmp_path, proposal)
    kwargs: dict[str, Any] = {"base_sha": "base", "expected_sha": digest}
    root = _root(tmp_path)
    (root / "docs/operations.md").unlink()
    with pytest.raises(FactoryStop, match="does not exist"):
        automation.materialize(path, manifest, _task(), root=root, **kwargs)
    (root / "docs/operations.md").symlink_to(tmp_path / "outside")
    with pytest.raises(FactoryStop, match="not a regular file"):
        automation.materialize(path, manifest, _task(), root=root, **kwargs)


def test_repackage_preserves_documentation_edits(tmp_path: Path) -> None:
    proposal = _proposal()
    proposal.update(docs={"README.md": "# Readme\nNew.\n"}, docs_status="updated")
    path, manifest, digest = _artifacts(tmp_path, proposal)
    root = _root(tmp_path)
    automation.materialize(path, manifest, _task(), base_sha="base", expected_sha=digest, root=root)
    formatted = tmp_path / "formatted"
    for target in TARGETS:
        (formatted / target).parent.mkdir(parents=True, exist_ok=True)
        (formatted / target).write_text("x = 1\n", encoding="utf-8")
    output = tmp_path / "final"
    final = automation.repackage(
        path,
        manifest,
        _task(),
        base_sha="base",
        expected_sha=digest,
        formatted=formatted,
        output=output,
        root=root,
    )
    stored = json.loads((output / "proposal.json").read_text())
    assert stored["docs"] == proposal["docs"] and stored["docs_status"] == "updated"
    assert json.loads((output / "manifest.json").read_text())["proposal_sha"] == final


@pytest.mark.parametrize(
    ("status", "text"),
    [
        ("updated", "updated by the factory from the code change"),
        ("none-needed", "reported no documentation change was needed"),
        ("failed", "documentation was NOT updated"),
    ],
)
def test_pr_body_reports_documentation_status_and_files(
    tmp_path: Path, status: str, text: str
) -> None:
    plan, changes, output = tmp_path / "plan", tmp_path / "changes.json", tmp_path / "body"
    plan.write_text("Plan.", encoding="utf-8")
    changes.write_text(json.dumps({NEW: "added", "docs/operations.md": "modified"}))
    automation.render_code_pr(
        plan, changes, output, issue=_issue(), format_result="applied", docs_status=status
    )
    body = output.read_text(encoding="utf-8")
    assert text in body and "- [ ] Documentation and `README.md`:" in body
    assert "- Docs: modify `docs/operations.md`." in body
    with pytest.raises(FactoryStop, match="documentation status"):
        automation.render_code_pr(
            plan, changes, output, issue=_issue(), format_result="applied", docs_status="x"
        )
    changes.write_text(json.dumps({"docs/other.md": "modified"}))
    with pytest.raises(FactoryStop, match="Change summary is malformed"):
        automation.render_code_pr(
            plan, changes, output, issue=_issue(), format_result="applied", docs_status=status
        )


def test_real_repository_supports_the_documentation_pass() -> None:
    root = Path(__file__).resolve().parents[2]
    targets = ("src/sports_ml/sports/hockey/features/rolling.py", "tests/sports/hockey/t.py")
    docs = automation._candidate_docs(root, targets)
    assert {"README.md", "docs/operations.md", "docs/architecture.md"} <= set(docs)
    assert "docs/hockey-data-and-features.md" in docs
    files = {target: "x = 1\n" for target in targets}
    prompt = automation._build_doc_prompt(Issue(1, "T", "B", targets, "d"), root, files, docs)
    assert "Development Documentation Update Workflow" in prompt
    assert "disable-model-invocation" not in prompt
    assert len(prompt.encode()) < automation.MAX_PROMPT_BYTES


CI = ".github/workflows/ci.yml"
CI_TEXT = (
    "name: CI\non:\n  push:\n    branches: [main]\njobs:\n  gate:\n    runs-on: ubuntu-latest\n"
)


def test_context_files_are_sent_read_only_and_never_written(tmp_path: Path) -> None:
    issue = _issue()
    issue = Issue(
        issue.number,
        issue.title,
        issue.body,
        issue.targets,
        issue.digest,
        ("docs/guide.md", "src/helper.py"),
    )
    root = _root(tmp_path, {OLD: "old = 1\n", "src/helper.py": "HELPER = 1\n"})
    (root / "docs").mkdir(exist_ok=True)
    (root / "docs/guide.md").write_text("# Guide text\n", encoding="utf-8")
    prompt = automation._build_prompt(issue, root)
    assert "--- docs/guide.md (read-only context; do not return it) ---\n# Guide text" in prompt
    assert "--- src/helper.py (read-only context; do not return it) ---\nHELPER = 1" in prompt
    assert prompt.index("Target files:") < prompt.index("read-only context")
    assert "Workflow files must remain valid" not in prompt
    code = _code_response()
    assert "src/helper.py" not in code["files"]
    with pytest.raises(FactoryStop, match="Proposal must contain exactly"):
        automation._validate_code_response(
            {**code, "files": {**code["files"], "src/helper.py": "x = 1\n"}}, issue.targets
        )
    (root / "src/helper.py").unlink()
    with pytest.raises(FactoryStop, match="context file does not exist"):
        automation._build_prompt(issue, root)


def test_workflow_targets_add_privilege_rules_to_the_prompt(tmp_path: Path) -> None:
    root = _root(tmp_path, {CI: CI_TEXT})
    prompt = automation._build_prompt(_issue((CI,)), root)
    assert "Workflow files must remain valid GitHub Actions workflows" in prompt
    assert f"--- {CI} (current contents) ---\n{CI_TEXT}" in prompt


@pytest.mark.parametrize(
    "addition",
    [
        "      - run: echo ${{ secrets.GEMINI_API_KEY }}\n",
        "      - run: echo ${{ toJSON(secrets) }}\n",
        "    permissions:\n      contents: write\n",
        "permissions: write-all\n",
        "    permissions:\n      id-token: read\n",
        "    environment: factory\n",
        "    runs-on: self-hosted\n",
    ],
)
def test_workflow_changes_may_not_add_privileges(addition: str) -> None:
    automation.check_workflow_change(CI, CI_TEXT, CI_TEXT + "      - run: echo ok\n")
    with pytest.raises(FactoryStop, match="adds privileges"):
        automation.check_workflow_change(CI, CI_TEXT, CI_TEXT + addition)
    with pytest.raises(FactoryStop, match="adds privileges"):
        automation.check_workflow_change(CI, None, CI_TEXT + addition)


@pytest.mark.parametrize("trigger", ["pull_request_target:\n", "workflow_run:\n"])
def test_workflow_changes_may_not_add_privileged_triggers(trigger: str) -> None:
    changed = CI_TEXT.replace("on:\n", f"on:\n  {trigger}", 1)
    with pytest.raises(FactoryStop, match="adds privileges"):
        automation.check_workflow_change(CI, CI_TEXT, changed)


def test_existing_privileges_may_be_kept_but_not_increased() -> None:
    old = CI_TEXT + "    permissions:\n      contents: write\n      packages: write\n"
    automation.check_workflow_change(CI, old, old.replace("echo", "echo"))
    reduced = CI_TEXT + "    permissions:\n      contents: read\n      packages: write\n"
    automation.check_workflow_change(CI, old, reduced)
    with pytest.raises(FactoryStop, match="adds privileges"):
        automation.check_workflow_change(CI, reduced, old)


@pytest.mark.parametrize(
    "text",
    ["", "just text\n", "name: x\njobs:\n  a: {}\n", "on: push\n", "on: push\njobs:\n\ta: 1\n"],
)
def test_workflow_proposals_must_look_like_workflows(text: str) -> None:
    with pytest.raises(FactoryStop, match="recognizable workflow"):
        automation.check_workflow_change(CI, CI_TEXT, text)


def test_privileged_workflow_proposal_is_rejected_at_generation_and_materialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    issue = _issue((CI, NEW))
    root = _root(tmp_path, {CI: CI_TEXT})
    bad = {
        "plan": "Change CI.",
        "files": {CI: CI_TEXT + "      - run: echo ${{ secrets.X }}\n", NEW: "x = 1\n"},
    }
    monkeypatch.setattr(automation, "request_once", Provider(code=bad))
    with pytest.raises(FactoryStop, match="adds privileges"):
        automation.generate("base", issue, root, tmp_path / "out", "key")
    assert not (tmp_path / "out").exists()
    proposal = {**bad, "docs": {}, "docs_status": "none-needed"}
    task = _task(issue)
    path, manifest, digest = _artifacts(tmp_path, proposal, task)
    with pytest.raises(FactoryStop, match="adds privileges"):
        automation.materialize(
            path, manifest, task, base_sha="base", expected_sha=digest, root=root
        )
    assert not (root / NEW).exists()


def test_safe_workflow_change_is_materialized_and_reported_as_modified(tmp_path: Path) -> None:
    issue = _issue((CI, NEW))
    root = _root(tmp_path, {CI: CI_TEXT})
    changed = CI_TEXT + "      - run: echo ok\n"
    proposal = {
        "plan": "Change CI.",
        "files": {CI: changed, NEW: "x = 1\n"},
        "docs": {},
        "docs_status": "none-needed",
    }
    task = _task(issue)
    path, manifest, digest = _artifacts(tmp_path, proposal, task)
    _, changes, _ = automation.materialize(
        path, manifest, task, base_sha="base", expected_sha=digest, root=root
    )
    assert changes == {CI: "modified", NEW: "added"}
    assert (root / CI).read_text(encoding="utf-8") == changed


def test_formatting_runs_ruff_only_on_python_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _root(tmp_path, {NEW: "x = 1\n", CI: "key: [unclosed\n"})
    commands: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    code_format.format_candidate(root, (NEW, CI))
    assert [c for c in commands[0] if c.endswith((".py", ".yml"))] == [str(root / NEW)]
    commands.clear()
    code_format.format_candidate(root, (CI,))
    assert commands == [] and "No Python targets" in capsys.readouterr().out


def test_context_survives_the_issue_file_round_trip_and_tampering_is_rejected(
    tmp_path: Path,
) -> None:
    body = "Do it.\n\n## Factory targets\n- `src/a.py`\n\n## Factory context\n- `docs/g.md`\n"
    issue = Issue(3, "T", body, ("src/a.py",), issue_digest("T", body), ("docs/g.md",))
    path = tmp_path / "issue.json"
    path.write_text(issue.to_json(), encoding="utf-8")
    assert automation._load_issue(path) == issue
    data = json.loads(issue.to_json())
    for tampered in ({**data, "context": []}, {**data, "context": ["docs/other.md"]}):
        path.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(FactoryStop, match="integrity"):
            automation._load_issue(path)
    del data["context"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(FactoryStop, match="malformed"):
        automation._load_issue(path)


def test_pr_body_for_non_python_targets_says_ruff_was_not_run(tmp_path: Path) -> None:
    plan, changes, output = tmp_path / "plan", tmp_path / "changes.json", tmp_path / "body"
    plan.write_text("Plan.", encoding="utf-8")
    changes.write_text(json.dumps({CI: "modified"}), encoding="utf-8")
    issue = _issue((CI,))
    automation.render_code_pr(
        plan,
        changes,
        output,
        issue=issue,
        format_result="not-applicable",
        docs_status="none-needed",
    )
    body = output.read_text(encoding="utf-8")
    assert "No Python files were targeted, so Ruff was not run." in body
    assert f"- Workflow: modify `{CI}`." in body


@pytest.mark.parametrize("chosen", automation.MODELS)
def test_a_chosen_model_is_used_alone_for_both_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chosen: str
) -> None:
    provider = Provider()
    monkeypatch.setattr(automation, "request_once", provider)
    out = tmp_path / "out"
    automation.generate("base", _issue(), _root(tmp_path), out, "key", chosen)
    assert [url for url, _ in provider.calls] == [automation.MODEL_URL.format(chosen)] * 2
    assert json.loads((out / "proposal.json").read_text())["docs_status"] == "none-needed"


def test_a_chosen_model_never_falls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    provider = Provider(code=ProviderUnavailable("HTTP 503"))
    monkeypatch.setattr(automation, "request_once", provider)
    with pytest.raises(ProviderUnavailable):
        automation.generate(
            "base", _issue(), _root(tmp_path), tmp_path / "out", "key", automation.MODELS[1]
        )
    assert [url for url, _ in provider.calls] == [automation.MODEL_URL.format(automation.MODELS[1])]
    assert sleeps == [] and not (tmp_path / "out").exists()


def test_a_503_in_the_documentation_pass_with_a_chosen_model_only_fails_docs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(time, "sleep", lambda delay: None)
    provider = Provider(docs=ProviderUnavailable("HTTP 503"))
    monkeypatch.setattr(automation, "request_once", provider)
    out = tmp_path / "out"
    automation.generate("base", _issue(), _root(tmp_path), out, "key", automation.MODELS[0])
    assert json.loads((out / "proposal.json").read_text())["docs_status"] == "failed"
    assert len(provider.calls) == 2


def test_unknown_models_are_rejected_before_any_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = Provider()
    monkeypatch.setattr(automation, "request_once", provider)
    for bad in ("gemini-2.0-flash", "auto", "", "gemini-4-hydrogen; echo"):
        with pytest.raises(FactoryStop, match="Unsupported model"):
            automation.generate("base", _issue(), _root(tmp_path), tmp_path / "o", "key", bad)
    assert provider.calls == []
    assert automation._models_for(None) == automation.MODELS


def test_command_line_model_choice_is_validated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str | None] = []

    def fake_generate(*args: Any) -> str:
        seen.append(args[5])
        return "digest"

    monkeypatch.setattr(automation, "generate", fake_generate)
    monkeypatch.setenv("GEMINI_API_KEY", "key")
    monkeypatch.chdir(tmp_path)
    body = "T\n\n## Factory targets\n- `src/a.py`\n"
    (tmp_path / "issue.json").write_text(
        Issue(1, "T", body, ("src/a.py",), issue_digest("T", body)).to_json(), encoding="utf-8"
    )
    base = ["prog", "generate", "--base-sha", "b", "--issue-file", "issue.json", "--output", "o"]
    for extra, expected in (([], None), (["--model", "auto"], None)):
        monkeypatch.setattr("sys.argv", [*base, *extra])
        assert automation.main() == 0 and seen[-1] == expected
    monkeypatch.setattr("sys.argv", [*base, "--model", automation.MODELS[2]])
    assert automation.main() == 0 and seen[-1] == automation.MODELS[2]
    monkeypatch.setattr("sys.argv", [*base, "--model", "gemini-2.0-flash"])
    with pytest.raises(SystemExit):
        automation.main()
