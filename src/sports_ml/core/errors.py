"""Domain errors surfaced to users as CLI usage errors (`core/errors.py`)."""

from __future__ import annotations


class UserInputError(ValueError):
    """Invalid user-supplied option or an unmet precondition the user can fix.

    Services and plugins raise this instead of any CLI-framework exception; the CLI layer maps it
    to a usage error.
    """
