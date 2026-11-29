"""Shared CLI state (`cli/context.py`).

`console` is resolved through this module at call time so tests can substitute a wider console.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import typer
from rich.console import Console

from sports_ml.core.errors import UserInputError

console = Console()


@contextmanager
def usage_errors(*types: type[BaseException]) -> Iterator[None]:
    """Map domain errors (default: `UserInputError`) to Typer usage errors."""
    caught = types or (UserInputError,)
    try:
        yield
    except caught as exc:
        raise typer.BadParameter(str(exc)) from exc
