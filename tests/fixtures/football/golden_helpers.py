"""Shared helpers for the football golden-digest tests (predictor setup, ledgers, digests)."""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
from pydantic import BaseModel

from sports_ml.config import get_settings
from sports_ml.sports.football.models import FootballMatchupPredictor


def plain(value: Any) -> Any:
    """Expand pydantic models / dataclasses so `digest` rounds every float they hold."""
    if isinstance(value, BaseModel):
        return plain(value.model_dump())
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [plain(v) for v in value]
    return value


def build_predictor(root: Path) -> FootballMatchupPredictor:
    settings = get_settings(root_dir=root)
    as_of = datetime(2030, 1, 1, tzinfo=UTC)
    return FootballMatchupPredictor.from_artifacts(
        settings.paths.artifacts_dir / "football" / "latest",
        settings=settings,
        as_of_time_utc=as_of,
    )


def read_ledgers(root: Path) -> list[pl.DataFrame | None]:
    pred_dir = get_settings(root_dir=root).paths.predictions_dir
    out: list[pl.DataFrame | None] = []
    for name in ("football_predictions.parquet", "football_player_predictions.parquet"):
        path = pred_dir / name
        out.append(pl.read_parquet(path).drop("predicted_at_utc") if path.exists() else None)
    return out


def clear_ledgers(root: Path) -> None:
    pred_dir = get_settings(root_dir=root).paths.predictions_dir
    for name in ("football_predictions.parquet", "football_player_predictions.parquet"):
        (pred_dir / name).unlink(missing_ok=True)
