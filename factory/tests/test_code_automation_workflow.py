"""Offline safeguards for the source-free issue workflow."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_source_free_workflow_separates_credentials_and_code_execution() -> None:
    workflow = (ROOT / ".github/workflows/issue-code-automation.yml").read_text(encoding="utf-8")
    plan = workflow.split("  plan:\n", 1)[1].split("  validate-and-test:\n", 1)[0]
    validate = workflow.split("  validate-and-test:\n", 1)[1].split("  create-pr:\n", 1)[0]
    privileged = workflow.split("  create-pr:\n", 1)[1]
    assert "GEMINI_API_KEY" in plan
    assert "FACTORY_APP_PRIVATE_KEY" not in plan
    assert "persist-credentials: false" in validate
    assert "GEMINI_API_KEY" not in validate
    assert "FACTORY_APP_PRIVATE_KEY" not in validate
    assert validate.index("run-code-gate.sh prepare") < validate.index("code_automation apply")
    assert "run-code-gate.sh run" in validate
    assert "run-code-gate.sh run" not in privileged
    assert "code_automation apply" in privileged
    assert "verify-auto-merge-guardrails" in privileged
    assert "enablePullRequestAutoMerge" in privileged


def test_factory_pr_ci_uses_network_isolation_without_checkout_credentials() -> None:
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    gate = (ROOT / "factory/run-code-gate.sh").read_text(encoding="utf-8")
    assert "persist-credentials: false" in ci
    assert "github.head_ref == 'factory/issue-66'" in ci
    assert "run-code-gate.sh prepare" in ci and "run-code-gate.sh run" in ci
    isolated = gate.split("  run)", 1)[1]
    assert "--network none" in isolated
    assert "--read-only" in isolated
    assert "--cap-drop ALL" in isolated
    assert "--security-opt no-new-privileges" in isolated
    assert "dst=/workspace,readonly" in isolated
    assert "dst=/opt/factory-venv,readonly" in isolated
    assert "check_odds_conversion.py" in isolated
