"""`PredictionContext`: one shared build per run, rebuilt only when an input file changes."""

from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest

from sports_ml.core.modeling.context import (
    PredictionContext,
    input_signature,
    silver_parquet_inputs,
)


class _Builder:
    def __init__(self, files: list[Path]) -> None:
        self.files = files
        self.calls = 0

    def build(self) -> str:
        self.calls += 1
        return f"v{self.calls}"

    def context(self) -> PredictionContext[str]:
        return PredictionContext(self.build, lambda: self.files)


def _touch(path: Path, content: str) -> None:
    path.write_text(content)
    # Guarantee a distinct mtime even on coarse-resolution filesystems.
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))


def test_builds_once_while_inputs_are_unchanged(tmp_path: Path) -> None:
    src = tmp_path / "games.parquet"
    src.write_text("a")
    builder = _Builder([src])
    ctx = builder.context()

    assert [ctx.get() for _ in range(5)] == ["v1"] * 5
    assert builder.calls == ctx.builds == 1


def test_rebuilds_when_an_input_changes_or_appears(tmp_path: Path) -> None:
    src = tmp_path / "games.parquet"
    extra = tmp_path / "logs.parquet"
    src.write_text("a")
    builder = _Builder([src, extra])
    ctx = builder.context()
    assert ctx.get() == "v1"

    _touch(src, "bb")
    assert ctx.get() == "v2"
    assert ctx.get() == "v2"

    extra.write_text("new table")
    assert ctx.get() == "v3"

    extra.unlink()
    assert ctx.get() == "v4"


def test_invalidate_forces_a_rebuild(tmp_path: Path) -> None:
    builder = _Builder([tmp_path / "missing.parquet"])
    ctx = builder.context()
    assert ctx.get() == "v1"
    ctx.invalidate()
    assert ctx.get() == "v2"


def test_failed_build_is_not_cached(tmp_path: Path) -> None:
    attempts = 0

    def build() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise FileNotFoundError("Silver missing")
        return "ok"

    ctx = PredictionContext(build, lambda: [tmp_path / "x.parquet"])
    with pytest.raises(FileNotFoundError):
        ctx.get()
    assert ctx.get() == "ok"
    assert ctx.builds == 1


def test_concurrent_callers_share_a_single_build(tmp_path: Path) -> None:
    started = threading.Barrier(4)
    builder = _Builder([tmp_path / "x.parquet"])
    ctx = builder.context()
    results: list[str] = []

    def worker() -> None:
        started.wait()
        results.append(ctx.get())

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert results == ["v1"] * 4
    assert builder.calls == 1


def test_signature_is_order_independent_and_marks_missing_files(tmp_path: Path) -> None:
    present = tmp_path / "a.parquet"
    present.write_text("x")
    missing = tmp_path / "b.parquet"

    forward = input_signature([present, missing])
    assert forward == input_signature([missing, present, present])
    assert (str(missing), None, None, None) in forward


def test_silver_parquet_inputs_lists_only_parquet_tables(tmp_path: Path) -> None:
    (tmp_path / "games.parquet").write_text("x")
    (tmp_path / "games.parquet.bak").write_text("x")
    (tmp_path / "notes.txt").write_text("x")

    assert silver_parquet_inputs(tmp_path) == [tmp_path / "games.parquet"]
    assert silver_parquet_inputs(tmp_path / "absent") == []


def test_signature_detects_same_size_content_correction(tmp_path: Path) -> None:
    src = tmp_path / "games.parquet"
    src.write_text("aaa")
    before = input_signature([src])
    stat = src.stat()
    src.write_text("bbb")
    os.utime(src, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    after = input_signature([src])

    assert before != after


def test_mutation_during_build_is_not_cached(tmp_path: Path) -> None:
    src = tmp_path / "games.parquet"
    src.write_text("a")
    attempts = 0

    def build() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            src.write_text("bb")
        return f"v{attempts}"

    ctx = PredictionContext(build, lambda: [src])

    assert ctx.get() == "v2"
    assert ctx.get() == "v2"
    assert attempts == 2
