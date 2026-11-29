"""Innings-pitched notation helpers for baseball boxscores (`sports/baseball/innings.py`)."""

from __future__ import annotations

import math


def parse_baseball_ip_to_outs(ip_value: str | int | float) -> int:
    """Convert traditional baseball innings-pitched notation (`6.1`, `'6.2'`) to exact outs.

    In baseball boxscores, `.1` denotes 1/3 of an inning (1 out) and `.2` denotes
    2/3 of an inning (2 outs). True floating-point thirds (`6.333...`, `6.666...`)
    are also supported. Any invalid fractional digit (e.g., `.4` or `.5`) raises
    `ValueError`.
    """
    if isinstance(ip_value, int):
        if ip_value < 0:
            raise ValueError(f"Innings pitched cannot be negative, got {ip_value}.")
        return ip_value * 3

    if isinstance(ip_value, str):
        cleaned = ip_value.strip()
        if not cleaned:
            raise ValueError("Empty innings pitched string.")
        if "." not in cleaned:
            whole = int(cleaned)
            if whole < 0:
                raise ValueError(f"Innings pitched cannot be negative, got '{ip_value}'.")
            return whole * 3
        whole_str, frac_str = cleaned.split(".", maxsplit=1)
        whole = int(whole_str) if whole_str else 0
        if whole < 0:
            raise ValueError(f"Innings pitched cannot be negative, got '{ip_value}'.")
        if frac_str in {"0", "00"}:
            return whole * 3
        if frac_str == "1":
            return whole * 3 + 1
        if frac_str == "2":
            return whole * 3 + 2
        # Check if string is a decimal representation of 1/3 or 2/3
        val = float(cleaned)
        return _float_ip_to_outs(val)

    if isinstance(ip_value, float):
        return _float_ip_to_outs(ip_value)

    raise TypeError(f"Unsupported innings pitched type: {type(ip_value)!r}")


def _float_ip_to_outs(val: float) -> int:
    if math.isnan(val) or math.isinf(val) or val < 0.0:
        raise ValueError(f"Invalid innings pitched float: {val}")
    whole = int(math.floor(val + 1e-9))
    rem = val - whole
    if abs(rem) < 1e-4:
        return whole * 3
    if abs(rem - 0.1) < 1e-4 or abs(rem - (1.0 / 3.0)) < 1e-2:
        return whole * 3 + 1
    if abs(rem - 0.2) < 1e-4 or abs(rem - (2.0 / 3.0)) < 1e-2:
        return whole * 3 + 2
    raise ValueError(
        f"Invalid baseball innings-pitched value {val}: fractional part must be "
        ".0, .1 (1 out), .2 (2 outs), 1/3, or 2/3."
    )


def outs_to_true_innings(outs_pitched: int | float) -> float:
    """Convert integer `outs_pitched` to true mathematical innings (`outs / 3.0`)."""
    if outs_pitched < 0:
        raise ValueError(f"outs_pitched cannot be negative, got {outs_pitched}.")
    return float(outs_pitched) / 3.0
