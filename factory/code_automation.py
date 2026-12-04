"""Source-free, narrowly scoped source-code proposal for issue #75."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from factory.provider import (
    MAX_PROVIDER_RESPONSE_BYTES,
    FactoryStop,
    ProviderUnavailable,
    request_once,
    sha256_bytes,
)

ISSUE_NUMBER = 75
ISSUE_TITLE = "Add fractional-to-decimal odds conversion"
ISSUE_BODY = Path("factory/fixtures/code-issue.md")
PR_TEMPLATE = Path(".github/pull_request_template.md")
TARGETS = (
    "src/sports_ml/core/market/fractional_odds.py",
    "tests/core/market/test_fractional_odds.py",
)
MAX_FILE_BYTES = 50_000
MODELS = ("gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite")
MODEL_URL = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"


def _validate_proposal(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {"plan", "files"}:
        raise FactoryStop("Proposal must contain only plan and files")
    plan, files = value["plan"], value["files"]
    if not isinstance(plan, str) or not plan.strip() or len(plan.encode()) > MAX_FILE_BYTES:
        raise FactoryStop("Proposal plan is empty or too large")
    if not isinstance(files, dict) or set(files) != set(TARGETS):
        raise FactoryStop("Proposal must contain exactly the two approved new files")
    for content in files.values():
        if (
            not isinstance(content, str)
            or not content.strip()
            or len(content.encode()) > MAX_FILE_BYTES
            or "\x00" in content
        ):
            raise FactoryStop("Proposed file is empty, invalid, or too large")
    return value


def generate(base_sha: str, output_dir: Path, api_key: str) -> str:
    if not base_sha:
        raise FactoryStop("Proposal base revision is missing")
    issue = ISSUE_BODY.read_text(encoding="utf-8")
    prompt = (
        "Implement the following approved issue by creating exactly the two specified new Python "
        "files. No repository source is provided. Do not access files, the network, or secrets. "
        "Do not claim to have run tests. Return a JSON object with exactly two properties: "
        '"plan" (a nonempty string) and "files" (an object mapping each exact target path to '
        "its complete UTF-8 file contents). Include complete offline tests. "
        "Target Python 3.11 and comply with Ruff's E, F, I, B, UP, SIM, and NPY "
        "rule sets and Ruff formatting: maximum line length 100, including docstrings; "
        "sort imports and separate standard-library, third-party, and first-party imports. "
        "Annotate all functions, including tests, for strict type checking. "
        "Return no Markdown fences or extra text.\n\n"
        f"Issue: {ISSUE_TITLE}\n{issue}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"maxOutputTokens": 8192, "responseMimeType": "application/json"},
    }
    for index, model in enumerate(MODELS):
        try:
            result = request_once(MODEL_URL.format(model), api_key, payload)
            print(f"Provider proposal received from {model}.", file=sys.stderr)
            break
        except ProviderUnavailable:
            if index == len(MODELS) - 1:
                raise
            print(f"{model} returned HTTP 503; trying the next model.", file=sys.stderr)
            time.sleep(12 * (2**index))
    else:
        raise FactoryStop("Provider model selection failed")
    try:
        response = json.loads(result.body)
        candidates = response["candidates"]
        if len(candidates) != 1 or candidates[0]["finishReason"] != "STOP":
            raise FactoryStop("Provider proposal is incomplete or ambiguous")
        parts = [
            part["text"]
            for part in candidates[0]["content"]["parts"]
            if part.get("thought") is not True and isinstance(part.get("text"), str)
        ]
        if len(parts) != 1:
            raise FactoryStop("Provider response must contain exactly one text part")
        proposal = _validate_proposal(json.loads(parts[0]))
    except (KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise FactoryStop("Provider response is malformed; refusing proposal") from error
    content = json.dumps(proposal, ensure_ascii=False).encode("utf-8")
    if len(content) > MAX_PROVIDER_RESPONSE_BYTES:
        raise FactoryStop("Proposal exceeds the configured size limit")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "proposal.json").write_bytes(content)
    digest = sha256_bytes(content)
    manifest = {"base_sha": base_sha, "issue_number": ISSUE_NUMBER, "proposal_sha": digest}
    (output_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return digest


def materialize(
    proposal_path: Path, manifest_path: Path, *, base_sha: str, expected_sha: str, root: Path
) -> str:
    try:
        if proposal_path.stat().st_size > MAX_PROVIDER_RESPONSE_BYTES:
            raise FactoryStop("Proposal exceeds the configured size limit")
        content = proposal_path.read_bytes()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        proposal = _validate_proposal(json.loads(content))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise FactoryStop("Proposal or manifest is missing or malformed") from error
    if len(content) > MAX_PROVIDER_RESPONSE_BYTES:
        raise FactoryStop("Proposal exceeds the configured size limit")
    if (
        manifest
        != {
            "base_sha": base_sha,
            "issue_number": ISSUE_NUMBER,
            "proposal_sha": expected_sha,
        }
        or sha256_bytes(content) != expected_sha
    ):
        raise FactoryStop("Proposal failed integrity or base revision validation")
    root = root.resolve()
    paths = [root / target for target in TARGETS]
    for path in paths:
        if path.parent.resolve() != path.parent or path.exists() or path.is_symlink():
            raise FactoryStop("Approved target is not a new regular file in the checkout")
    for target, path in zip(TARGETS, paths, strict=True):
        with path.open("x", encoding="utf-8") as file:
            file.write(proposal["files"][target])
    return str(proposal["plan"])


def repackage(
    proposal_path: Path,
    manifest_path: Path,
    *,
    base_sha: str,
    expected_sha: str,
    formatted: Path,
    output: Path,
    root: Path,
) -> str:
    try:
        if proposal_path.stat().st_size > MAX_PROVIDER_RESPONSE_BYTES:
            raise FactoryStop("Proposal exceeds the configured size limit")
        content = proposal_path.read_bytes()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        proposal = _validate_proposal(json.loads(content))
        if manifest != {
            "base_sha": base_sha,
            "issue_number": ISSUE_NUMBER,
            "proposal_sha": expected_sha,
        }:
            raise FactoryStop("Proposal failed integrity or base revision validation")
        if sha256_bytes(content) != expected_sha:
            raise FactoryStop("Proposal failed integrity or base revision validation")
        for target in TARGETS:
            path = formatted / target
            checkout_path = root / target
            if (
                path.is_symlink()
                or path.parent.resolve() != path.parent
                or checkout_path.is_symlink()
                or checkout_path.parent.resolve() != checkout_path.parent
            ):
                raise FactoryStop("Formatted proposal contains a symlink")
            if path.stat().st_size > MAX_FILE_BYTES:
                raise FactoryStop("Formatted file is too large")
            proposal["files"][target] = path.read_text(encoding="utf-8")
        _validate_proposal(proposal)
        content = json.dumps(proposal, ensure_ascii=False).encode("utf-8")
        if len(content) > MAX_PROVIDER_RESPONSE_BYTES:
            raise FactoryStop("Proposal exceeds the configured size limit")
        digest = sha256_bytes(content)
        output.mkdir(parents=True, exist_ok=True)
        (output / "proposal.json").write_bytes(content)
        (output / "manifest.json").write_text(
            json.dumps(
                {"base_sha": base_sha, "issue_number": ISSUE_NUMBER, "proposal_sha": digest}
            ),
            encoding="utf-8",
        )
        for target in TARGETS:
            (root / target).write_text(proposal["files"][target], encoding="utf-8")
        return digest
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise FactoryStop("Formatted proposal is missing or malformed") from error


def render_code_pr(plan_path: Path, output_path: Path, *, format_result: str) -> None:
    format_messages = {
        "applied": "Safe Ruff lint fixes and formatting were applied in isolation.",
        "lint-remaining": (
            "Safe Ruff lint fixes and formatting were applied in isolation; lint issues remain."
        ),
        "skipped": "Ruff formatting was skipped because a proposed file has invalid syntax.",
    }
    if format_result not in format_messages:
        raise FactoryStop("Unsupported formatting result")
    text = plan_path.read_text(encoding="utf-8").replace("~", "")
    plan = f"~~~text\n{text}\n~~~"
    placeholder = "FACTORY_UNTRUSTED_PLAN_PLACEHOLDER"
    body = PR_TEMPLATE.read_text(encoding="utf-8")
    changes_comment = (
        "<!-- Key files or modules touched, grouped by layer "
        "(`core/`, `sports/<sport>/`, `cli/`, docs). -->"
    )
    leakage_item = (
        "- [ ] **Leakage:** temporal boundaries (`.shift(1)` / walk-forward splits) "
        "are preserved; a future-mutation invariance test covers any new rolling, "
        "rating, prior, or feature module (or N/A: reason)"
    )
    docs_item = (
        "- [ ] Documentation and `README.md` are updated for changed behavior, "
        "schemas, or CLI flags (or N/A: reason)"
    )
    replacements = {
        "<!-- What changed and why. -->\n\nCloses #": (
            f"Updates `{TARGETS[0]}` for opted-in source-free issue #{ISSUE_NUMBER}.\n\n"
            f"**Plan:**\n{placeholder}\n\nCloses #{ISSUE_NUMBER}"
        ),
        f"{changes_comment}\n-": (
            f"{changes_comment}\n- Core: add `{TARGETS[0]}`.\n- Tests: add `{TARGETS[1]}`."
        ),
        leakage_item: (
            "- [ ] **Leakage:** N/A: odds conversion only; "
            "no model inputs or temporal logic change."
        ),
        "- [ ] Tests are offline and deterministic": (
            "- [ ] Tests are offline and deterministic (human review required)."
        ),
        docs_item: (
            "- [ ] Documentation and `README.md`: Docstring requires human review; "
            "no README behavior changes."
        ),
        "- [ ] No `data/`, `artifacts/`, model binaries, or secrets are staged": (
            "- [x] No `data/`, `artifacts/`, model binaries, or secrets are staged"
        ),
    }
    for old, new in replacements.items():
        if old not in body:
            raise FactoryStop("Repository PR template no longer matches the expected shape")
        body = body.replace(old, new, 1)
    if "## Verification" not in body or "## Checklist" not in body:
        raise FactoryStop("Repository PR template no longer matches the expected shape")
    verification = body.index("## Verification")
    checklist = body.index("## Checklist", verification)
    body = (
        body[:verification]
        + "## Verification\n\n"
        + f"{format_messages[format_result]} "
        + "The factory did not run the quality gate. Required PR CI must validate this draft; "
        + "human review is required. Auto-merge was not requested.\n\n"
        + body[checklist:]
    )
    body = body.replace(placeholder, plan, 1)
    output_path.write_text(body, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run source-free issue #75 helpers")
    commands = parser.add_subparsers(dest="command", required=True)
    generate_parser = commands.add_parser("generate")
    generate_parser.add_argument("--base-sha", required=True)
    generate_parser.add_argument("--output", type=Path, required=True)
    apply_parser = commands.add_parser("apply")
    apply_parser.add_argument("--base-sha", required=True)
    apply_parser.add_argument("--expected-sha", required=True)
    apply_parser.add_argument("--proposal", type=Path, required=True)
    apply_parser.add_argument("--manifest", type=Path, required=True)
    apply_parser.add_argument("--plan-output", type=Path, required=True)
    repack_parser = commands.add_parser("repackage")
    repack_parser.add_argument("--base-sha", required=True)
    repack_parser.add_argument("--expected-sha", required=True)
    repack_parser.add_argument("--proposal", type=Path, required=True)
    repack_parser.add_argument("--manifest", type=Path, required=True)
    repack_parser.add_argument("--formatted", type=Path, required=True)
    repack_parser.add_argument("--output", type=Path, required=True)
    render_parser = commands.add_parser("render-pr")
    render_parser.add_argument("--plan", type=Path, required=True)
    render_parser.add_argument("--output", type=Path, required=True)
    render_parser.add_argument(
        "--format-result", choices=("applied", "lint-remaining", "skipped"), required=True
    )
    args = parser.parse_args()
    try:
        if args.command == "generate":
            digest = generate(args.base_sha, args.output, os.environ["GEMINI_API_KEY"])
            print(f"proposal_sha={digest}")
        elif args.command == "apply":
            plan = materialize(
                args.proposal,
                args.manifest,
                base_sha=args.base_sha,
                expected_sha=args.expected_sha,
                root=Path.cwd(),
            )
            args.plan_output.write_text(plan, encoding="utf-8")
        elif args.command == "repackage":
            digest = repackage(
                args.proposal,
                args.manifest,
                base_sha=args.base_sha,
                expected_sha=args.expected_sha,
                formatted=args.formatted,
                output=args.output,
                root=Path.cwd(),
            )
            print(f"proposal_sha={digest}")
        else:
            render_code_pr(args.plan, args.output, format_result=args.format_result)
    except (FactoryStop, KeyError, OSError) as error:
        print(f"Factory stopped: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
