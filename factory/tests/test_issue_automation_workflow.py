"""Static fail-safe checks for the documentation fixture workflow."""

from __future__ import annotations

import json
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "issue-automation.yml"
FIXTURE_ISSUE = WORKFLOW.parents[2] / "factory" / "fixtures" / "issue.json"


def _job(workflow: str, name: str, next_name: str | None) -> str:
    section = workflow.split(f"  {name}:\n", 1)[1]
    return section.split(f"  {next_name}:\n", 1)[0] if next_name else section


def test_workflow_is_manual_and_serializes_issue_runs() -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    assert "workflow_dispatch:" in workflow
    assert "workflow_run:" not in workflow
    assert "issues:" not in workflow.split("jobs:", 1)[0]
    assert "pull_request:" not in workflow.split("jobs:", 1)[0]
    assert "group: factory-issue-${{ inputs.issue_number }}" in workflow
    assert "cancel-in-progress: false" in workflow
    assert "listWorkflowRuns" in workflow
    assert "['queued', 'in_progress']" in workflow


def test_authorization_requires_maintainer_label_confirmation_and_single_target() -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    authorize = _job(workflow, "authorize", "plan")
    assert "ref: ${{ github.sha }}" in authorize
    assert "context.ref !== 'refs/heads/main'" in authorize
    assert "factory/fixtures/issue.json" in authorize
    assert "issue.data.title !== expectedTitle || normalizedBody !== expectedBody" in authorize
    assert "MAINTAINER_CONFIRMATION" in authorize
    assert "FACTORY_LIVE_ENABLED" in authorize
    assert "permission.data.role_name" in authorize
    assert "['admin', 'maintain']" in authorize
    assert "factory-approved" in authorize
    assert "Only open issues" in authorize
    assert "context.payload.repository.fork" in authorize
    assert "factory/fixtures/documentation-fixture.md" in authorize
    assert "comments.length !== 0" in authorize
    assert "A factory branch already exists" in authorize
    assert "A factory pull request already exists" in authorize
    assert "issues.listComments" in authorize


def test_canonical_fixture_issue_fills_the_feature_template() -> None:
    fixture = json.loads(FIXTURE_ISSUE.read_text(encoding="utf-8"))
    body = fixture["body"]

    assert fixture["title"] == "Factory fixture: append completion sentence"
    assert len(fixture["title"]) < 70
    assert fixture["target"] == "factory/fixtures/documentation-fixture.md"
    assert [line for line in body.splitlines() if line.startswith("## ")] == [
        "## Summary",
        "## Scope",
        "## Leakage & data considerations",
        "## Acceptance criteria",
        "## Out of scope",
    ]
    assert "N/A:" in body
    assert fixture["target"] in body
    assert "Factory fixture implementation complete." in body
    assert "<!--" not in body


def test_provider_gets_only_bounded_issue_and_repository_document_context() -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    plan = _job(workflow, "plan", "validate-and-test")
    assert "GEMINI_API_KEY" in plan
    assert "persist-credentials: false" in plan
    assert ".github/skills/implement-issue/SKILL.md" in plan
    assert ".github/skills/update-documentation/SKILL.md" in plan
    assert ".github/skills/create-pull-request/SKILL.md" in plan
    assert ".github/pull_request_template.md" in plan
    assert "python -m factory.issue_automation generate" in plan
    assert "MAX_SOURCE_BYTES" in plan
    assert "permissions:\n      contents: read" in plan
    assert "FACTORY_APP_PRIVATE_KEY" not in plan


def test_untrusted_validation_has_no_secrets_write_permissions_or_persisted_checkout_token() -> (
    None
):
    workflow = WORKFLOW.read_text(encoding="utf-8")
    validate = _job(workflow, "validate-and-test", "create-pr")
    assert "permissions:\n      contents: read" in validate
    assert "GEMINI_API_KEY" not in validate
    assert "FACTORY_APP_PRIVATE_KEY" not in validate
    assert "persist-credentials: false" in validate
    assert "enable-cache: false" in validate
    assert "uv sync --locked --dev" in validate
    assert "uv run ruff check ." in validate
    assert "uv run ruff format --check ." in validate
    assert "uv run mypy src tests" in validate
    assert "uv run pytest --cov=sports_ml --cov-fail-under=90" in validate
    assert "uv run mypy factory/tests" in validate
    assert "uv run pytest factory/tests" in validate
    assert "EXPECTED_PATCH_SHA" in validate
    assert "EXPECTED_PLAN_SHA" in validate


def test_trusted_job_revalidates_exact_patch_and_does_not_execute_it() -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    pr = _job(workflow, "create-pr", None)
    assert "needs: [authorize, plan, validate-and-test]" in workflow
    assert "permissions: {}" in pr
    assert "EXPECTED_PATCH_SHA" in pr
    assert "EXPECTED_PLAN_SHA" in pr
    assert "python -m factory.issue_automation verify" in pr
    assert "git apply --check proposal/change.diff" in pr
    assert "pytest" not in pr
    assert ".github/pull_request_template.md" in pr
    assert "gh pr create --base main" in pr
    assert "--draft" not in pr
    assert "verify-auto-merge-guardrails" in pr
    assert "enablePullRequestAutoMerge" in pr
    assert "mergeMethod: SQUASH" in pr
    assert "gh pr merge" not in pr
    assert "permission-contents: write" in pr
    assert "permission-pull-requests: write" in pr
