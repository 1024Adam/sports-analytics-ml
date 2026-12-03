"""Constrain diagnostics before they cross the source-free provider boundary."""

from __future__ import annotations

import ast
import json
import re
import subprocess
from pathlib import Path
from typing import Any

from factory.issue_automation import FactoryStop

TARGETS = (
    "src/sports_ml/core/market/fractional_odds.py",
    "tests/core/market/test_fractional_odds.py",
)
RULES = {
    "E501": "Keep the line at most 100 characters, including docstrings.",
    "I001": "Sort and group imports.",
    "F401": "Remove unused imports.",
    "invalid-syntax": "Fix the Python syntax.",
    "future-import": "Use `from __future__ import annotations` for the future import.",
}
TYPE_RULES = {
    "unused-ignore": "Remove the unused type: ignore suppression; retain any needed suppressions.",
}
MAX_DIAGNOSTICS = 12


def sanitize_lint(raw: object, root: Path) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        raise FactoryStop("Ruff diagnostics are malformed")
    diagnostics: list[dict[str, Any]] = []
    root = root.resolve()
    for item in raw:
        if not isinstance(item, dict):
            raise FactoryStop("Ruff diagnostic is malformed")
        filename, code, location = item.get("filename"), item.get("code"), item.get("location")
        if not isinstance(filename, str) or not isinstance(location, dict):
            raise FactoryStop("Ruff diagnostic location is malformed")
        target = next((name for name in TARGETS if filename == str(root / name)), None)
        line = location.get("row")
        if target is None or code not in RULES or type(line) is not int or not 1 <= line <= 50_000:
            continue
        if code in ("invalid-syntax", "E501"):
            lines = (root / target).read_text(encoding="utf-8").splitlines()
            if (
                code == "invalid-syntax"
                and line <= len(lines)
                and re.fullmatch(r"\s*from\s+__future__\s+annotations\s*", lines[line - 1])
            ):
                code = "future-import"
        diagnostic = {"path": target, "line": line, "code": code}
        if code == "E501" and line <= len(lines):
            diagnostic["length"] = len(lines[line - 1])
        if diagnostic not in diagnostics:
            diagnostics.append(diagnostic)
        if len(diagnostics) == MAX_DIAGNOSTICS:
            break
    return diagnostics


def lint_feedback(root: Path) -> str:
    result = subprocess.run(
        ["uv", "run", "ruff", "check", ".", "--output-format", "json"],
        cwd=root,
        capture_output=True,
        check=False,
    )
    if result.returncode not in (0, 1) or len(result.stdout) > 1_048_576:
        raise FactoryStop("Cannot collect bounded Ruff diagnostics")
    try:
        diagnostics = sanitize_lint(json.loads(result.stdout), root)
    except (UnicodeDecodeError, json.JSONDecodeError, OSError) as error:
        raise FactoryStop("Cannot parse Ruff diagnostics") from error
    return json.dumps({"category": "lint", "diagnostics": diagnostics}, separators=(",", ":"))


def types_feedback(root: Path) -> str:
    result = subprocess.run(
        ["uv", "run", "mypy", "src", "tests", "--output", "json"],
        cwd=root,
        capture_output=True,
        check=False,
    )
    if result.returncode != 1 or not result.stdout or len(result.stdout) > 1_048_576:
        raise FactoryStop("Cannot collect bounded mypy diagnostics")
    diagnostics: list[dict[str, Any]] = []
    try:
        for line in result.stdout.splitlines():
            item = json.loads(line)
            if not isinstance(item, dict):
                raise FactoryStop("Mypy diagnostic is malformed")
            path, row, code = item.get("file"), item.get("line"), item.get("code")
            if (
                path not in TARGETS
                or type(row) is not int
                or not 1 <= row <= 50_000
                or not isinstance(code, str)
                or code not in TYPE_RULES
                or item.get("severity") != "error"
            ):
                continue
            diagnostic = {"path": path, "line": row, "code": code}
            if diagnostic not in diagnostics:
                diagnostics.append(diagnostic)
            if len(diagnostics) == MAX_DIAGNOSTICS:
                break
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise FactoryStop("Cannot parse mypy diagnostics") from error
    return json.dumps({"category": "types", "diagnostics": diagnostics}, separators=(",", ":"))


def format_feedback(value: str, categories: dict[str, str]) -> str:
    if value in categories:
        return categories[value]
    if len(value) > 4_096:
        raise FactoryStop("Validation feedback is too large")
    try:
        data = json.loads(value)
    except json.JSONDecodeError as error:
        raise FactoryStop("Unsupported validation feedback") from error
    if not isinstance(data, dict) or set(data) != {"category", "diagnostics"}:
        raise FactoryStop("Unsupported validation feedback")
    category = data["category"]
    if category not in ("lint", "types") or not isinstance(data["diagnostics"], list):
        raise FactoryStop("Unsupported validation feedback")
    if len(data["diagnostics"]) > MAX_DIAGNOSTICS:
        raise FactoryStop("Too many validation diagnostics")
    rules = RULES if category == "lint" else TYPE_RULES
    lines = [categories[category]]
    for item in data["diagnostics"]:
        if not isinstance(item, dict) or set(item) not in (
            {"path", "line", "code"},
            {"path", "line", "code", "length"},
        ):
            raise FactoryStop("Invalid validation diagnostic")
        path, line, code = item["path"], item["line"], item["code"]
        if (
            path not in TARGETS
            or type(line) is not int
            or not 1 <= line <= 50_000
            or not isinstance(code, str)
            or code not in rules
        ):
            raise FactoryStop("Invalid validation diagnostic")
        length = item.get("length")
        if "length" in item and (
            category != "lint"
            or code != "E501"
            or type(length) is not int
            or not 1 <= length <= 50_000
        ):
            raise FactoryStop("Invalid validation diagnostic")
        detail = f" ({length} characters)" if length is not None else ""
        lines.append(f"{path}, line {line}{detail}: {rules[code]}")
    return " ".join(lines)


def format_candidate(root: Path) -> None:
    paths = [root / target for target in TARGETS]
    try:
        for path in paths:
            ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        print("Skipping formatting because the proposal has invalid syntax.")
        return
    check = subprocess.run(
        [
            "uv",
            "run",
            "ruff",
            "check",
            "--config",
            "/workspace/pyproject.toml",
            "--fix",
            "--no-unsafe-fixes",
            *(str(path) for path in paths),
        ],
        capture_output=True,
        check=False,
    )
    if check.returncode not in (0, 1):
        raise FactoryStop("Safe proposal lint fixes failed")
    result = subprocess.run(
        [
            "uv",
            "run",
            "ruff",
            "format",
            "--config",
            "/workspace/pyproject.toml",
            *(str(path) for path in paths),
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise FactoryStop("Safe proposal formatting failed")
    if check.returncode == 1:
        print("Ruff fixes applied; lint issues remain.")


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["format"]:
        format_candidate(Path("/output"))
    elif sys.argv[1:] == ["types"]:
        print(types_feedback(Path.cwd()))
    elif not sys.argv[1:]:
        print(lint_feedback(Path.cwd()))
    else:
        raise SystemExit("Unsupported diagnostic operation")
