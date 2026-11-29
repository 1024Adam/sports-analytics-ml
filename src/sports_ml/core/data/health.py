"""Sport-agnostic upstream data source health check result (`core/data/health.py`)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class DataSourceHealthResult(BaseModel):
    """Health check result for a single upstream data source."""

    model_config = ConfigDict(frozen=True)

    source: str
    endpoint: str
    healthy: bool
    latency_ms: float
    details: str
