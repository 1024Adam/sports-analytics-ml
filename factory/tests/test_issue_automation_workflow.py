"""Static fail-safe checks for the issue automation workflow."""

from __future__ import annotations

from pathlib import Path

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "issue-automation.yml"


def test_workflow_is_manual_and_serialized_per_issue() -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    assert "workflow_dispatch:" in workflow
    assert "issue_number:" in workflow
    assert "maintainer_confirmation:" in workflow
    assert "group: factory-issue-${{ inputs.issue_number }}" in workflow
    assert "cancel-in-progress: false" in workflow


def test_authorization_requires_live_opt_in_label_and_maintainer_permission() -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    assert "${{ vars.FACTORY_LIVE_ENABLED }}" in workflow
    assert "maintainer_confirmation" in workflow
    assert "factory-approved" in workflow
    assert "['admin', 'maintain', 'write']" in workflow
    assert "issue.data.state !== 'open'" in workflow
    assert "Duplicate or concurrent run found" in workflow


def test_untrusted_job_has_no_provider_or_write_credentials() -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    validate = workflow.split("  validate-and-test:\n", 1)[1].split("  create-draft-pr:\n", 1)[0]
    assert "GEMINI_API_KEY" not in validate
    assert "FACTORY_APP_PRIVATE_KEY" not in validate
    assert "permissions: {}" in validate
    assert "persist-credentials: false" in validate


def test_provider_is_single_request_no_fallback_and_429_stops() -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    plan = workflow.split("  plan:\n", 1)[1].split("  validate-and-test:\n", 1)[0]
    assert plan.count("generativelanguage.googleapis.com") == 1
    assert "gemini-3.5-flash-lite" in plan
    assert '"$status" = "429"' in plan
    assert "no retry or model switch" in plan
    assert "curl " in plan


def test_pr_creation_is_separate_and_patch_is_validated_twice() -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    pr = workflow.split("  create-draft-pr:\n", 1)[1]
    assert "Independent" in pr
    assert "patch_sha" in pr
    assert "git apply --check" in pr
    assert "--draft" in pr
    assert "needs: [authorize, validate-and-test]" in workflow
