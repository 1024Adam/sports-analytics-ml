"""Sport-agnostic orchestration for `sports-ml refresh` (ingest -> rebuild features -> retrain).

The sport-specific ingestion and training callables live in each sport plugin
(`sports/<sport>/service.py`); this module only
owns the outcome contract: what counts as a required failure versus a warning, how a failure in
one sport is isolated from the next, and how results are summarized.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

from sports_ml.core.data.concurrency import ExecutionBudget, map_ordered, use_budget
from sports_ml.core.data.locks import FileLockTimeoutError, file_lock
from sports_ml.core.modeling.registry import ModelMetadata

BACKFILL_HINT = (
    "Run an initial historical backfill first, e.g. "
    "`uv run sports-ml ingest --sport {sport} --from-year <YYYY>`, then re-run refresh."
)


def backfill_hint(sport: str) -> str:
    """Actionable guidance for a sport that lacks enough history to train both stages."""
    if sport == "baseball":
        return (
            "Baseball Stage 2 needs MLB boxscores, which `refresh` downloads for the active "
            "season; check the ingestion warnings above, re-run refresh, or run "
            "`uv run sports-ml ingest --sport baseball --from-year <YYYY>` for earlier seasons."
        )
    return BACKFILL_HINT.format(sport=sport)


class InsufficientTrainingDataError(ValueError):
    """Raised when completed history (Stage 1) or player rows (Stage 2) are too thin to train."""


@dataclass
class IngestionReport:
    """Explicit outcome of one sport's refresh ingestion.

    `required_failures` mean the sport's active-season data cannot be trusted as complete, so the
    sport must not be retrained. `warnings` cover optional feeds and delayed upstream data.
    """

    sport: str
    required_failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    causes: list[BaseException] = field(default_factory=list)

    @staticmethod
    def _describe(message: str, exc: BaseException | None) -> str:
        return message if exc is None else f"{message}: {type(exc).__name__}: {exc}"

    def fail(self, message: str, exc: BaseException | None = None) -> None:
        """Record a required-source failure or known-incomplete catch-up."""
        self.required_failures.append(self._describe(message, exc))
        if exc is not None:
            self.causes.append(exc)

    def warn(self, message: str, exc: BaseException | None = None) -> None:
        """Record an optional-feed failure or delayed source data."""
        self.warnings.append(self._describe(message, exc))

    def note(self, message: str) -> None:
        """Record an informational coverage line for the summary."""
        self.notes.append(message)

    @property
    def complete(self) -> bool:
        return not self.required_failures

    @property
    def outcome(self) -> str:
        if self.required_failures:
            return "failed"
        return "ok with warnings" if self.warnings else "ok"


@dataclass(frozen=True)
class TrainingSummary:
    """What a successful training run published."""

    bundle_dir: Path
    version: str
    min_event_date: str
    max_event_date: str
    stage1_events: int
    stage2_rows: int
    stage2_trained: bool
    message: str = ""


def bundle_summary(
    bundle_dir: Path,
    version: str,
    *,
    stage2_rows: int,
    stage2_trained: bool,
    message: str,
) -> TrainingSummary:
    """Summarize a published model bundle from its `metadata.json`."""
    metadata = ModelMetadata.model_validate_json(
        (bundle_dir / "metadata.json").read_text(encoding="utf-8")
    )
    return TrainingSummary(
        bundle_dir=bundle_dir,
        version=version,
        min_event_date=metadata.min_event_date,
        max_event_date=metadata.max_event_date,
        stage1_events=metadata.total_events,
        stage2_rows=stage2_rows,
        stage2_trained=stage2_trained,
        message=message,
    )


@dataclass
class SportRefreshResult:
    """Per-sport outcome of a refresh run."""

    sport: str
    ingestion: IngestionReport
    training: TrainingSummary | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.training is not None and self.ingestion.complete


IngestFn = Callable[[str, IngestionReport], None]
TrainFn = Callable[[str], TrainingSummary]


def refresh_sport(
    sport: str, ingest: IngestFn, train: TrainFn, *, lock_target: Path | None = None
) -> SportRefreshResult:
    """Ingest then train one sport; any failure is captured on the result, never raised.

    With `lock_target`, the whole ingest -> check -> train -> publish run holds a non-blocking
    lock on it, so a second refresh of the same sport (another terminal, another worker) is
    rejected visibly instead of interleaving its ingestion or publication with this one.
    """
    report = IngestionReport(sport=sport)
    result = SportRefreshResult(sport=sport, ingestion=report)
    try:
        with file_lock(lock_target, timeout=0) if lock_target is not None else nullcontext():
            _refresh_locked(sport, ingest, train, report, result)
    except FileLockTimeoutError:
        report.fail(f"Another refresh of {sport} is already running")
        result.error = (
            f"Another refresh of {sport} is already running; nothing was ingested or published. "
            "Wait for it to finish and run refresh again."
        )
    return result


def _refresh_locked(
    sport: str,
    ingest: IngestFn,
    train: TrainFn,
    report: IngestionReport,
    result: SportRefreshResult,
) -> None:
    try:
        ingest(sport, report)
    except Exception as exc:
        report.fail("Ingestion raised an unhandled error", exc)

    if not report.complete:
        result.error = "Ingestion incomplete; training skipped to avoid publishing stale models."
        return

    try:
        result.training = train(sport)
    except InsufficientTrainingDataError as exc:
        result.error = f"{exc} {backfill_hint(sport)}"
    except Exception as exc:
        result.error = f"Training failed: {type(exc).__name__}: {exc}"


def run_refresh(
    sports: Sequence[str],
    ingest: IngestFn,
    train: TrainFn,
    *,
    budget: ExecutionBudget | None = None,
    lock_dir: Path | None = None,
) -> list[SportRefreshResult]:
    """Refresh `sports`, continuing past per-sport failures; results keep the input order.

    Sequential by default. With an opt-in `budget` (sport workers > 1) the sports run at the same
    time, each through its own complete ingest -> check -> train -> publish pipeline; a failure in
    one never stops or alters another. Sports touch disjoint Silver, Gold and artifact paths, and
    training is single-threaded per model (`n_jobs=1`), so the sport-worker cap is also the CPU
    budget; nested request pools draw from the same `budget`. `lock_dir` holds one refresh lock
    per sport.
    """

    def one(sport: str) -> SportRefreshResult:
        slot = budget.sport_slot() if budget is not None else nullcontext()
        with slot, use_budget(budget):
            return refresh_sport(
                sport,
                ingest,
                train,
                lock_target=lock_dir / f"{sport}.refresh" if lock_dir is not None else None,
            )

    workers = budget.limits.sport_workers if budget is not None else 1
    results: list[SportRefreshResult] = []
    for outcome in map_ordered(one, list(sports), workers=workers):
        if outcome.error is not None:
            raise outcome.error  # refresh_sport captures failures, so this is a programming error
        assert outcome.value is not None
        results.append(outcome.value)
    return results
