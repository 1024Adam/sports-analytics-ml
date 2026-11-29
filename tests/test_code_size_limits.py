"""Size ratchet: no function over 120 lines and no non-constant module over 700 lines.

Constants modules/packages (pure data) are exempt from the module cap. Do not add exceptions:
split the function or module instead.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "sports_ml"
MAX_FUNCTION_LINES = 120
MAX_MODULE_LINES = 700


def _source_files() -> list[Path]:
    return sorted(SRC_ROOT.rglob("*.py"))


def _is_constants_module(path: Path) -> bool:
    relative = path.relative_to(SRC_ROOT)
    return "constants" in relative.parts[:-1] or path.stem == "constants"


def test_no_function_exceeds_the_line_limit() -> None:
    offenders: list[str] = []
    for path in _source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                length = (node.end_lineno or node.lineno) - node.lineno + 1
                if length > MAX_FUNCTION_LINES:
                    offenders.append(f"{path.relative_to(SRC_ROOT)}:{node.name} ({length} lines)")
    assert offenders == [], f"functions over {MAX_FUNCTION_LINES} lines: {offenders}"


def test_no_non_constant_module_exceeds_the_line_limit() -> None:
    offenders = [
        f"{path.relative_to(SRC_ROOT)} ({length} lines)"
        for path in _source_files()
        if not _is_constants_module(path)
        and (length := len(path.read_text(encoding="utf-8").splitlines())) > MAX_MODULE_LINES
    ]
    assert offenders == [], f"modules over {MAX_MODULE_LINES} lines: {offenders}"
