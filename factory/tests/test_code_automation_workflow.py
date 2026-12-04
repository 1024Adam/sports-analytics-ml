"""Offline safeguards for the general issue implementation workflow."""

import json
import os
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/issue-code-automation.yml"


def _jobs() -> dict[str, str]:
    text = WORKFLOW.read_text(encoding="utf-8")
    names = ["authorize", "plan", "format-proposal", "create-pr"]
    jobs: dict[str, str] = {}
    for index, name in enumerate(names):
        after = text.split(f"\n  {name}:\n", 1)[1]
        jobs[name] = after.split(f"\n  {names[index + 1]}:\n", 1)[0] if name != names[-1] else after
    return jobs


@pytest.mark.skipif(shutil.which("node") is None, reason="github-script requires Node.js")
@pytest.mark.parametrize(
    ("overrides", "accepted"),
    [
        ({}, True),
        ({"REF": "refs/heads/feature"}, False),
        ({"LIVE_ENABLED": "false"}, False),
        ({"ROLE": "write"}, False),
        ({"FORK": "true"}, False),
        ({"MAIN_SHA": "newer"}, False),
    ],
)
def test_dispatch_requires_maintainer_live_flag_and_current_main(
    overrides: dict[str, str], accepted: bool
) -> None:
    authorize = _jobs()["authorize"]
    script = textwrap.dedent(
        authorize.split("          script: |\n", 1)[1].split("\n      - name:", 1)[0]
    )
    harness = r"""
const github = {rest: {repos: {
  getCollaboratorPermissionLevel: async () => ({data: {role_name: process.env.ROLE}}),
  getBranch: async () => ({data: {commit: {sha: process.env.MAIN_SHA}}}),
}}};
const context = {
  ref: process.env.REF, payload: {repository: {fork: process.env.FORK === 'true'}},
  repo: {owner: 'example', repo: 'example'}, actor: 'maintainer', sha: 'base',
};
let output = null;
const core = {setOutput: (key, value) => { output = [key, value]; }};
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
(async () => {
  try {
    await new AsyncFunction('github', 'context', 'core', process.env.SCRIPT)(github, context, core);
    console.log(JSON.stringify({accepted: true, output}));
  } catch (error) {
    console.log(JSON.stringify({accepted: false}));
  }
})();
"""
    env = {
        **os.environ,
        "SCRIPT": script,
        "REF": "refs/heads/main",
        "LIVE_ENABLED": "true",
        "ROLE": "admin",
        "FORK": "false",
        "MAIN_SHA": "base",
        **overrides,
    }
    result = subprocess.run(
        ["node", "-e", harness], env=env, capture_output=True, text=True, check=True, timeout=10
    )
    outcome = json.loads(result.stdout)
    assert outcome["accepted"] is accepted
    if accepted:
        assert outcome["output"] == ["base_sha", "base"]


def test_workflow_is_manual_without_issue_input_and_selects_oldest_issue() -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    trigger = workflow.split("\npermissions:", 1)[0]
    assert "workflow_dispatch:" in trigger
    assert trigger.count("type:") == 2 and trigger.count("required: false") == 1
    assert "issue_number:" in trigger and "type: string" in trigger
    assert "push:" not in trigger and "pull_request" not in trigger and "schedule:" not in trigger
    authorize = _jobs()["authorize"]
    assert "python -m factory.issue_source select" in authorize
    assert "GEMINI_API_KEY" not in authorize and "FACTORY_APP_PRIVATE_KEY" not in authorize
    assert "persist-credentials: false" in authorize
    for name in ("plan", "format-proposal", "create-pr"):
        assert "if: needs.authorize.outputs.found == 'true'" in _jobs()[name]
    assert "group: factory-issue-implementation" in workflow
    assert "cancel-in-progress: false" in workflow
    assert "No eligible factory-approved issue was found" in authorize


def test_workflow_separates_credentials_and_code_execution() -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    plan, formatting, privileged = (
        _jobs()["plan"],
        _jobs()["format-proposal"],
        _jobs()["create-pr"],
    )
    assert "GEMINI_API_KEY" in plan and "FACTORY_APP_PRIVATE_KEY" not in plan
    assert "persist-credentials: false" in plan
    assert plan.index("issue_source fetch") < plan.index("code_automation generate")
    assert "needs: [authorize, plan]" in formatting
    assert "needs: [authorize, format-proposal]" in privileged
    assert workflow.count("code_automation generate") == 1
    assert "GEMINI_API_KEY" not in formatting and "GH_TOKEN" not in formatting
    assert "FACTORY_APP_PRIVATE_KEY" not in formatting
    assert "persist-credentials: false" in formatting
    assert "issues: read" not in formatting
    assert formatting.index("uv sync --locked --dev") < formatting.index("code_automation apply")
    assert formatting.index("code_automation apply") < formatting.index("factory.code_format")
    assert formatting.index("factory.code_format") < formatting.index("code_automation repackage")
    for step in ("--targets", "--issue-sha", "--issue-number"):
        assert step in formatting and step in privileged
    assert "docker" not in workflow.lower() and "run-code-gate" not in workflow
    assert "pytest" not in workflow and "mypy" not in workflow
    for text in (formatting, privileged):
        assert "--docs-status-output proposal/docs-status.txt" in text
    assert "--docs-status proposal/docs-status.txt" in privileged
    assert "jq -r 'keys[]' proposal/changes.json" in privileged
    assert "jq -r '.[]' <<<\"$TARGETS\"" not in privileged
    assert privileged.index("issue_source fetch") < privileged.index("code_automation apply")
    assert privileged.index("code_automation apply") < privileged.index("git push")
    assert privileged.index("git push") < privileged.index("gh pr create --base main")
    assert "GEMINI_API_KEY" not in privileged
    assert "needs.plan.outputs.proposal_sha" in formatting
    assert "steps.formatted.outputs.proposal_sha" in formatting
    assert "needs.format-proposal.outputs.proposal_sha" in privileged
    assert "needs.format-proposal.outputs.format_result" in privileged
    assert "name: factory-code-proposal-formatted" in privileged
    assert 'gh api "repos/$GITHUB_REPOSITORY/git/ref/heads/main"' in privileged
    assert "enablePullRequestAutoMerge" not in privileged
    assert privileged.count("gh pr create ") == 1 and "--draft" not in privileged
    assert "gh pr create --base main" in privileged
    assert "issue-75" not in workflow


@pytest.mark.parametrize(
    ("formatter_output", "status", "expected"),
    [
        ("", 0, "result=applied\n"),
        ("Ruff fixes applied; lint issues remain.", 0, "result=lint-remaining\n"),
        ("Skipping formatting because the proposal has invalid syntax.", 0, "result=skipped\n"),
        ("No Python targets; nothing to format.", 0, "result=not-applicable\n"),
        ("untrusted ::error:: source", 0, ""),
        ("", 1, ""),
    ],
)
def test_format_result_is_fixed_and_fail_closed(
    tmp_path: Path, formatter_output: str, status: int, expected: str
) -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    step = workflow.split("      - name: Apply safe Ruff lint fixes and formatting\n", 1)[1].split(
        "\n      - name:", 1
    )[0]
    script = textwrap.dedent(step.split("        run: |\n", 1)[1])
    bash_env = tmp_path / "bash-env"
    bash_env.write_text('uv() { printf "%s" "$FORMAT_OUTPUT"; return "$FORMAT_EXIT"; }\n')
    output = tmp_path / "output"
    output.touch()
    result = subprocess.run(
        ["bash", "-c", script],
        env={
            **os.environ,
            "BASH_ENV": str(bash_env),
            "GITHUB_OUTPUT": str(output),
            "FORMAT_OUTPUT": formatter_output,
            "FORMAT_EXIT": str(status),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode == 0) is bool(expected)
    assert output.read_text(encoding="utf-8") == expected
    assert "untrusted ::error:: source" not in result.stdout + result.stderr


def test_pr_ci_uses_one_safe_quality_gate_without_secrets_or_checkout_credentials() -> None:
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "persist-credentials: false" in ci
    assert "secrets." not in ci and "pull_request_target" not in ci and "id-token" not in ci
    assert "docker" not in ci.lower() and "run-code-gate" not in ci
    conditional_steps = [line.strip() for line in ci.splitlines() if line.startswith("        if:")]
    assert conditional_steps in (
        [],
        ["if: steps.select.outputs.run_quality_gate == 'true'"] * 7,
    )
    if conditional_steps:
        assert "- name: Select sports-ML quality gate" in ci
    assert "enable-cache: ${{ !startsWith(github.head_ref, 'factory/issue-') }}" in ci
    for command in ("ruff check .", "ruff format --check .", "mypy src tests", "pytest --cov"):
        assert command in ci
    assert not (ROOT / "factory/run-code-gate.sh").exists()
    assert not (ROOT / "factory/Dockerfile.code-gate").exists()


def test_workflows_permission_is_requested_only_for_workflow_targets() -> None:
    privileged = _jobs()["create-pr"]
    token = privileged.split("Create least-privileged factory App token", 1)[1].split(
        "- uses: actions/checkout", 1
    )[0]
    assert "permission-contents: write" in token and "permission-pull-requests: write" in token
    assert (
        "permission-workflows: ${{ contains(needs.authorize.outputs.targets, "
        "'.github/workflows/') && 'write' || '' }}"
    ) in token
    assert token.count("write") == 3
    for other in ("authorize", "plan", "format-proposal"):
        assert "permission-workflows" not in _jobs()[other]


@pytest.mark.skipif(shutil.which("bash") is None, reason="requires bash")
@pytest.mark.parametrize(
    ("requested", "expected_args", "success"),
    [
        ("", "select --repo r", True),
        ("37", "select --repo r --issue 37", True),
        ("123456789", "select --repo r --issue 123456789", True),
        ("0", "", False),
        ("007", "", False),
        ("-5", "", False),
        ("12a", "", False),
        ("1234567890", "", False),
        ("1; echo pwned", "", False),
        ("$(echo 5)", "", False),
    ],
)
def test_requested_issue_is_validated_and_passed_as_a_single_argument(
    tmp_path: Path, requested: str, expected_args: str, success: bool
) -> None:
    step = _jobs()["authorize"].split("id: select\n", 1)[1].split("\n      - name:", 1)[0]
    script = textwrap.dedent(step.split("        run: |\n", 1)[1])
    assert "${{ inputs.issue_number }}" not in script
    assert "REQUESTED_ISSUE: ${{ inputs.issue_number }}" in step
    bash_env = tmp_path / "bash-env"
    bash_env.write_text('python() { echo "found=true"; echo "args=$*" >&2; }\n')
    output = tmp_path / "output"
    output.touch()
    result = subprocess.run(
        ["bash", "-c", script],
        env={
            **os.environ,
            "BASH_ENV": str(bash_env),
            "GITHUB_OUTPUT": str(output),
            "GITHUB_REPOSITORY": "r",
            "REQUESTED_ISSUE": requested,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode == 0) is success
    if success:
        assert f"args=-m factory.issue_source {expected_args}" in result.stderr
        assert output.read_text(encoding="utf-8") == "found=true\n"
    else:
        assert output.read_text(encoding="utf-8") == "" and "pwned" not in result.stdout


def test_model_dropdown_matches_the_supported_models_and_defaults_to_auto() -> None:
    from factory.code_automation import MODELS

    trigger = WORKFLOW.read_text(encoding="utf-8").split("\npermissions:", 1)[0]
    block = trigger.split("      model:\n", 1)[1]
    assert "type: choice" in block and "default: auto" in block and "required: true" in block
    options = [
        line.strip()[2:] for line in block.split("options:\n", 1)[1].splitlines() if line.strip()
    ]
    assert options == ["auto", *MODELS]


def test_model_choice_reaches_only_the_plan_job_through_the_environment() -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")
    plan = _jobs()["plan"]
    assert "MODEL_CHOICE: ${{ inputs.model }}" in plan
    assert '--model "$MODEL_CHOICE"' in plan
    assert workflow.count("inputs.model") == 1
    run = plan.split("code_automation generate", 1)[0].rsplit("run: |", 1)[1]
    assert "${{" not in run
