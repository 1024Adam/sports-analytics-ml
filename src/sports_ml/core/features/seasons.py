"""Sport-agnostic season and date selection parsing (`core/features/seasons.py`)."""

from __future__ import annotations

from datetime import date

from sports_ml.core.errors import UserInputError


def parse_iso_date(raw: str | None, option: str) -> date | None:
    """Parse a `YYYY-MM-DD` CLI option value; `None` passes through."""
    if raw is None:
        return None
    try:
        return date.fromisoformat(raw)
    except ValueError as exc:
        raise UserInputError(f"{option} must be YYYY-MM-DD, got '{raw}'.") from exc


def parse_start_year_token(token: str) -> int:
    """Parse a 4-digit start year (`2022`) or 8-digit season ID (`20222023`) into start year."""
    cleaned = token.strip()
    if len(cleaned) == 4 and cleaned.isdigit():
        return int(cleaned)
    if len(cleaned) == 8 and cleaned.isdigit():
        start_yr = int(cleaned[:4])
        end_yr = int(cleaned[4:])
        if end_yr != start_yr + 1:
            raise ValueError(
                f"Invalid 8-digit season '{token}': expected consecutive years "
                f"{start_yr}{start_yr + 1}."
            )
        return start_yr
    raise ValueError(
        f"Invalid season or year '{token}'. Expected 4-digit start year (e.g., 2022) "
        "or 8-digit season ID (e.g., 20222023)."
    )


def expand_target_seasons(
    *,
    active_season: int,
    seasons: str | None = None,
    from_year: int | str | None = None,
) -> list[int]:
    """Expand `--seasons` and/or `--from-year` into sorted 8-digit season IDs.

    Supports:
    - `from_year=2022` (or `20222023`): all seasons from `20222023` through `active_season`.
    - `seasons="20232024,20242025"` or `"2023,2024"`: explicit list of seasons.
    - Range syntax in `seasons` such as `"2022-2025"`, `"20222023-20252026"`, or `"2022+"`:
      all seasons in the range (open-ended ranges expand through `active_season`).
    """
    active_start_yr = int(str(active_season)[:4])
    expanded: set[int] = set()

    if from_year is not None:
        start_yr = parse_start_year_token(str(from_year))
        if start_yr > active_start_yr:
            raise ValueError(
                f"--from-year ({start_yr}) cannot be after active season start year "
                f"({active_start_yr})."
            )
        for yr in range(start_yr, active_start_yr + 1):
            expanded.add(int(f"{yr}{yr + 1}"))

    if seasons:
        for raw_token in seasons.split(","):
            token = raw_token.strip()
            if not token:
                continue
            if token.endswith("+"):
                s_yr = parse_start_year_token(token[:-1])
                if s_yr > active_start_yr:
                    raise ValueError(
                        f"Season range '{token}' starts after active season ({active_start_yr})."
                    )
                for yr in range(s_yr, active_start_yr + 1):
                    expanded.add(int(f"{yr}{yr + 1}"))
            elif ".." in token or "-" in token:
                sep = ".." if ".." in token else "-"
                left_str, right_str = token.split(sep, maxsplit=1)
                s_yr = parse_start_year_token(left_str)
                e_yr = parse_start_year_token(right_str) if right_str.strip() else active_start_yr
                if e_yr < s_yr:
                    raise ValueError(
                        f"Invalid season range '{token}': end year ({e_yr}) < start year ({s_yr})."
                    )
                for yr in range(s_yr, e_yr + 1):
                    expanded.add(int(f"{yr}{yr + 1}"))
            else:
                yr = parse_start_year_token(token)
                expanded.add(int(f"{yr}{yr + 1}"))

    return sorted(expanded)
