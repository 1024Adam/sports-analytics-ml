"""Offline safeguards for the source-free issue workflow."""

import json
import os
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(shutil.which("node") is None, reason="github-script requires Node.js")
@pytest.mark.parametrize(
    ("issue", "duplicate", "accepted"),
    [(75, False, True), (71, False, False), (76, False, False), (75, True, False)],
)
def test_authorization_accepts_only_new_fixture_and_rejects_duplicate(
    issue: int, duplicate: bool, accepted: bool
) -> None:
    workflow = (ROOT / ".github/workflows/issue-code-automation.yml").read_text(encoding="utf-8")
    script = textwrap.dedent(workflow.split("          script: |\n", 1)[1].split("\n  plan:", 1)[0])
    harness = r"""
const fs = require('fs');
const listComments = async () => [];
const listPulls = async () => process.env.DUPLICATE === 'true'
  ? [{head: {ref: 'factory/issue-75'}, state: 'closed'}] : [];
const github = {
  paginate: async method => method(),
  rest: {
    repos: {
      getCollaboratorPermissionLevel: async () => ({data: {role_name: 'admin'}}),
      getBranch: async () => ({data: {commit: {sha: 'base'}}}),
    },
    issues: {
      get: async () => ({data: {
        state: 'open', title: 'Add fractional-to-decimal odds conversion',
        body: fs.readFileSync('factory/fixtures/code-issue.md', 'utf8'),
        labels: ['factory-approved'],
      }}),
      listComments,
    },
    pulls: {list: listPulls},
    git: {getRef: async () => { throw Object.assign(new Error('missing'), {status: 404}); }},
    actions: {listWorkflowRuns: async () => ({data: {workflow_runs: []}})},
  },
};
const context = {
  ref: 'refs/heads/main', payload: {repository: {fork: false}},
  repo: {owner: 'example', repo: 'example'}, actor: 'maintainer', runId: 1, sha: 'base',
};
const core = {setOutput: (key, value) => {
  if (key !== 'base_sha' || value !== 'base') throw Error();
}};
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
(async () => {
  try {
    await new AsyncFunction('github', 'context', 'core', process.env.SCRIPT)(github, context, core);
    console.log(JSON.stringify({accepted: true}));
  } catch (error) {
    console.log(JSON.stringify({accepted: false, error: error.message}));
  }
})();
"""
    result = subprocess.run(
        ["node", "-e", harness],
        cwd=ROOT,
        env={
            **os.environ,
            "SCRIPT": script,
            "ISSUE_NUMBER": str(issue),
            "CONFIRMATION": "approve",
            "LIVE_ENABLED": "true",
            "DUPLICATE": str(duplicate).lower(),
        },
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    outcome = json.loads(result.stdout)
    assert outcome["accepted"] is accepted
    if duplicate:
        assert outcome["error"] == "Factory PR already exists"


def test_source_free_workflow_separates_credentials_and_code_execution() -> None:
    workflow = (ROOT / ".github/workflows/issue-code-automation.yml").read_text(encoding="utf-8")
    plan = workflow.split("  plan:\n", 1)[1].split("  validate-and-test:\n", 1)[0]
    validate = (ROOT / ".github/workflows/issue-code-validation.yml").read_text(encoding="utf-8")
    repair = (ROOT / ".github/workflows/issue-code-regeneration.yml").read_text(encoding="utf-8")
    privileged = workflow.split("  create-pr:\n", 1)[1]
    assert "GEMINI_API_KEY" in plan
    assert "FACTORY_APP_PRIVATE_KEY" not in plan
    assert "persist-credentials: false" in validate
    assert "GEMINI_API_KEY" not in validate
    assert "FACTORY_APP_PRIVATE_KEY" not in validate
    assert validate.index("run-code-gate.sh prepare") < validate.index("code_automation apply")
    assert validate.index("run-code-gate.sh format") < validate.index("code_automation repackage")
    assert validate.index("code_automation repackage") < validate.index("run-code-gate.sh diagnose")
    assert "steps.formatted.outputs.proposal_sha" in validate
    assert "inputs.artifact_name }}-validated" in validate
    assert "run-code-gate.sh diagnose" in validate
    assert "GEMINI_API_KEY" in repair
    assert "code_automation apply" not in repair
    assert "run-code-gate.sh" not in repair
    assert workflow.count("uses: ./.github/workflows/issue-code-regeneration.yml") == 2
    assert workflow.count("uses: ./.github/workflows/issue-code-validation.yml") == 3
    assert "needs.validate-and-test.outputs.proposal_sha" in workflow
    assert "needs.validate-one.outputs.proposal_sha" in workflow
    assert "needs.validate-two.outputs.proposal_sha" in workflow
    assert "run-code-gate.sh run" not in privileged
    assert "code_automation apply" in privileged
    assert "verify-auto-merge-guardrails" in privileged
    assert "enablePullRequestAutoMerge" in privileged
    assert "needs.select-final.outputs.proposal_sha" in privileged
    assert "needs.select-final.outputs.artifact_name" in privileged
    assert "if: needs.select-final.outputs.result == 'failed'" in privileged
    assert "if: needs.select-final.outputs.result == 'passed'" in privileged
    assert "gh pr create --draft" in privileged


def test_factory_pr_ci_uses_network_isolation_without_checkout_credentials() -> None:
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    gate = (ROOT / "factory/run-code-gate.sh").read_text(encoding="utf-8")
    assert "persist-credentials: false" in ci
    assert "github.head_ref == 'factory/issue-66'" in ci
    assert "github.head_ref == 'factory/issue-71'" in ci
    assert "github.head_ref == 'factory/issue-75'" in ci
    untrusted_exclusion = (
        "github.head_ref != 'factory/issue-66' && github.head_ref != 'factory/issue-71'"
        " && github.head_ref != 'factory/issue-75'"
    )
    assert ci.count(untrusted_exclusion) == 7
    isolated_condition = (
        "github.head_ref == 'factory/issue-66' || github.head_ref == 'factory/issue-71'"
        " || github.head_ref == 'factory/issue-75'"
    )
    assert ci.count(isolated_condition) == 2
    assert "github.head_ref == 'factory/issue-71' && 'issue-71' || 'issue-75'" in ci
    assert "FACTORY_GATE_FIXTURE:" in ci
    assert "FACTORY_GATE_FIXTURE: issue-75" in (
        ROOT / ".github/workflows/issue-code-validation.yml"
    ).read_text(encoding="utf-8")
    assert "run-code-gate.sh prepare" in ci and "run-code-gate.sh run" in ci
    isolated = gate.split("run_gate() {", 1)[1].split("\ncase ", 1)[0]
    assert "--network none" in isolated
    assert "--read-only" in isolated
    assert "--cap-drop ALL" in isolated
    assert "--security-opt no-new-privileges" in isolated
    assert "dst=/workspace,readonly" in isolated
    assert "dst=/opt/factory-venv,readonly" in isolated
    assert "check_odds_conversion.py" in isolated
    assert "check_fractional_odds.py" in isolated


@pytest.mark.parametrize(
    ("fixture", "expected_status"),
    [("issue-66", 0), ("issue-71", 0), ("issue-75", 0), ("unknown", 1)],
)
def test_gate_rejects_unapproved_fixture(
    tmp_path: Path, fixture: str, expected_status: int
) -> None:
    bash_env = tmp_path / "bash-env"
    bash_env.write_text("docker() { return 0; }\n", encoding="utf-8")
    env = {
        **os.environ,
        "BASH_ENV": str(bash_env),
        "RUNNER_TEMP": str(tmp_path),
        "FACTORY_GATE_FIXTURE": fixture,
    }
    result = subprocess.run(
        ["bash", str(ROOT / "factory/run-code-gate.sh"), "run"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == expected_status


def test_diagnostics_reject_legacy_fixture(tmp_path: Path) -> None:
    env = {**os.environ, "RUNNER_TEMP": str(tmp_path), "FACTORY_GATE_FIXTURE": "issue-66"}
    result = subprocess.run(
        ["bash", str(ROOT / "factory/run-code-gate.sh"), "diagnose"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "Diagnostics require a fractional-odds fixture" in result.stderr


@pytest.mark.parametrize(
    ("failure", "exit_code", "expected", "success"),
    [
        ("none", 0, "result=passed\nfeedback=\n", True),
        ("lint", 1, 'result=failed\nfeedback={"category":"lint","diagnostics":[]}\n', True),
        ("types", 1, 'result=failed\nfeedback={"category":"types","diagnostics":[]}\n', True),
        ("tests", 1, "result=failed\nfeedback=tests\n", True),
        ("tests", 2, "result=failed\nfeedback=tests\n", True),
        ("preflight", 1, "", False),
        ("types", 2, "", False),
        ("types", 125, "", False),
        ("factory-tests", 1, "", False),
    ],
)
@pytest.mark.parametrize("fixture", ["issue-71", "issue-75"])
def test_diagnostics_emit_only_fixed_categories(
    tmp_path: Path, failure: str, exit_code: int, expected: str, success: bool, fixture: str
) -> None:
    bash_env = tmp_path / "bash-env"
    bash_env.write_text(
        "docker() {\n"
        "for arg do last=$arg; done\n"
        """if [ "$last" = "lint-feedback" ]; then\n"""
        """echo '{"category":"lint","diagnostics":[]}'; return 0; fi\n"""
        """if [ "$last" = "types-feedback" ]; then\n"""
        """echo '{"category":"types","diagnostics":[]}'; return 0; fi\n"""
        "echo 'untrusted test output ::error:: secret' >&2\n"
        'if [ "$last" = "$FAILURE" ]; then return "$EXIT_CODE"; fi\n'
        "return 0\n"
        "}\n",
        encoding="utf-8",
    )
    output = tmp_path / "output"
    output.touch()
    env = {
        **os.environ,
        "BASH_ENV": str(bash_env),
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_WORKSPACE": str(ROOT),
        "GITHUB_OUTPUT": str(output),
        "FACTORY_GATE_FIXTURE": fixture,
        "FAILURE": failure,
        "EXIT_CODE": str(exit_code),
    }
    result = subprocess.run(
        ["bash", str(ROOT / "factory/run-code-gate.sh"), "diagnose"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode == 0) is success
    assert output.read_text(encoding="utf-8") == expected
    assert "untrusted test output" not in result.stdout + result.stderr


@pytest.mark.parametrize(
    ("first", "second", "third", "repair_one", "repair_two", "artifact", "result"),
    [
        ("passed", "", "", "skipped", "skipped", "issue-75-code-proposal-validated", "passed"),
        (
            "failed",
            "passed",
            "",
            "success",
            "skipped",
            "issue-75-code-repair-1-validated",
            "passed",
        ),
        (
            "failed",
            "failed",
            "passed",
            "success",
            "success",
            "issue-75-code-repair-2-validated",
            "passed",
        ),
        (
            "failed",
            "failed",
            "failed",
            "success",
            "success",
            "issue-75-code-repair-2-validated",
            "failed",
        ),
        ("failed", "", "", "failure", "skipped", "", ""),
    ],
)
def test_final_selection_binds_the_validated_candidate(
    tmp_path: Path,
    first: str,
    second: str,
    third: str,
    repair_one: str,
    repair_two: str,
    artifact: str,
    result: str,
) -> None:
    workflow = (ROOT / ".github/workflows/issue-code-automation.yml").read_text(encoding="utf-8")
    select = workflow.split("  select-final:\n", 1)[1].split("\n  create-pr:", 1)[0]
    script = textwrap.dedent(select.split("        run: |\n", 1)[1])
    output = tmp_path / "output"
    output.touch()
    env = {
        **os.environ,
        "GITHUB_OUTPUT": str(output),
        "AUTH_JOB": "success",
        "PLAN_JOB": "success",
        "FIRST_JOB": "success",
        "FIRST_RESULT": first,
        "FIRST_SHA": "a" * 64,
        "REPAIR_ONE_JOB": repair_one,
        "SECOND_JOB": "success" if second else "skipped",
        "SECOND_RESULT": second,
        "SECOND_SHA": "b" * 64,
        "REPAIR_TWO_JOB": repair_two,
        "THIRD_JOB": "success" if third else "skipped",
        "THIRD_RESULT": third,
        "THIRD_SHA": "c" * 64,
    }
    run = subprocess.run(["bash", "-c", script], env=env, capture_output=True, check=False)
    if not artifact:
        assert run.returncode != 0
        assert not output.read_text(encoding="utf-8")
    else:
        sha = {
            "issue-75-code-proposal-validated": "a",
            "issue-75-code-repair-1-validated": "b",
        }.get(artifact, "c")
        assert run.returncode == 0
        assert output.read_text(encoding="utf-8") == (
            f"proposal_sha={sha * 64}\nartifact_name={artifact}\nresult={result}\n"
        )


@pytest.mark.parametrize("failed_job", ["AUTH_JOB", "PLAN_JOB", "FIRST_JOB"])
def test_final_selection_rejects_failed_prerequisites(tmp_path: Path, failed_job: str) -> None:
    workflow = (ROOT / ".github/workflows/issue-code-automation.yml").read_text(encoding="utf-8")
    select = workflow.split("  select-final:\n", 1)[1].split("\n  create-pr:", 1)[0]
    script = textwrap.dedent(select.split("        run: |\n", 1)[1])
    output = tmp_path / "output"
    output.touch()
    env = {
        **os.environ,
        "GITHUB_OUTPUT": str(output),
        "AUTH_JOB": "success",
        "PLAN_JOB": "success",
        "FIRST_JOB": "success",
        "FIRST_RESULT": "passed",
        "FIRST_SHA": "a" * 64,
        failed_job: "failure",
    }
    run = subprocess.run(["bash", "-c", script], env=env, capture_output=True, check=False)
    assert run.returncode != 0
    assert not output.read_text(encoding="utf-8")
