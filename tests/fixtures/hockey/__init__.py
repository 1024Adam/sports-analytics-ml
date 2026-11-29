"""Shared synthetic hockey test data builders (moved out of the hockey test modules)."""

from __future__ import annotations

from tests.fixtures.hockey.features import sample_hockey_datasets
from tests.fixtures.hockey.ingestion import (
    populate_raw_fixture_lakehouse,
    sample_boxscore_payload,
    sample_schedule_payload,
)
from tests.fixtures.hockey.models import (
    synthetic_directional_stage1_df,
    synthetic_stage2_skater_df,
)

__all__ = [
    "populate_raw_fixture_lakehouse",
    "sample_boxscore_payload",
    "sample_hockey_datasets",
    "sample_schedule_payload",
    "synthetic_directional_stage1_df",
    "synthetic_stage2_skater_df",
]
