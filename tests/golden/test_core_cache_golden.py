"""Golden regression digests for `compact_raw_cache_directory` (Phase 5 split)."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from sports_ml.core.data.cache import compact_raw_cache_directory
from tests.golden.digest import digest


def _csv(rows: int, seed: int) -> bytes:
    lines = ["gameId,season,team,xGoalsFor"]
    lines += [
        f"{seed}{i:03d},{2020 + seed},BOS,{1.0 + (i * seed) % 7 / 3:.3f}" for i in range(rows)
    ]
    return ("\n".join(lines) + "\n").encode()


def _snapshot(root: Path) -> dict[str, str]:
    tree: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        data = p.read_bytes()
        if p.suffix == ".gz":
            data = gzip.decompress(data)
        tree[str(p.relative_to(root))] = hashlib.sha256(data).hexdigest()[:12]
    return tree


def _touch(path: Path, mtime: int) -> None:
    os.utime(path, (mtime, mtime))


def _build_mixed(raw: Path) -> None:
    mp = raw / "moneypuck"
    nested = raw / "archive" / "moneypuck"
    for d in (mp, nested, raw / "nhl_api"):
        d.mkdir(parents=True)
    for i, yr in enumerate((2022, 2023, 2024)):
        (mp / f"teams_{yr}.csv").write_bytes(_csv(10 + 5 * i, i + 1))
        _touch(mp / f"teams_{yr}.csv", 1_700_000_000 + i)
        (mp / f"teams_{yr}.meta.json").write_text(json.dumps({"etag": str(yr)}), encoding="utf-8")
    (mp / "teams_2021.csv.gz").write_bytes(gzip.compress(_csv(8, 9)))
    (mp / "skaters_2024.csv").write_bytes(_csv(12, 4))
    (mp / "skaters_2024.meta.json").write_text('{"etag": "sk"}', encoding="utf-8")
    (nested / "teams_2024.csv").write_bytes(_csv(6, 5))
    (nested / "teams_2024.meta.json").write_text('{"etag": "nested"}', encoding="utf-8")
    (raw / "nhl_api" / "a.json").write_text(json.dumps({"k": list(range(40))}), encoding="utf-8")
    (raw / "nhl_api" / "b.json").write_text(json.dumps({"k": [1]}), encoding="utf-8")
    (raw / "nhl_api" / "b.json.gz").write_bytes(gzip.compress(b'{"k": [1]}'))
    (raw / "nhl_api" / ".hidden.json").write_text("{}", encoding="utf-8")
    (raw / "nhl_api" / "notes.txt").write_text("keep", encoding="utf-8")


def _build_existing_all(raw: Path) -> None:
    mp = raw / "moneypuck"
    mp.mkdir(parents=True)
    (mp / "teams_all.csv.gz").write_bytes(gzip.compress(_csv(40, 3)))
    (mp / "teams_all.meta.json").write_text('{"etag": "all"}', encoding="utf-8")
    (mp / "teams_2023.csv").write_bytes(_csv(5, 2))
    (mp / "teams_2023.meta.json").write_text('{"etag": "2023"}', encoding="utf-8")
    (mp / "teams_2024.csv.gz").write_bytes(gzip.compress(_csv(9, 6)))


_ZLIB_DEPENDENT = ("bytes_after", "bytes_saved")


def _stable(report: dict[str, Any]) -> dict[str, Any]:
    """Drop compressed-size fields (they vary with the zlib build) after checking consistency."""
    assert report["bytes_saved"] == report["bytes_before"] - report["bytes_after"]
    return {k: v for k, v in report.items() if k not in _ZLIB_DEPENDENT}


def _run(builder: Any, tmp_path: Path, *, dry_run: bool) -> dict[str, Any]:
    raw = tmp_path / "raw"
    raw.mkdir()
    builder(raw)
    report = compact_raw_cache_directory(raw, dry_run=dry_run)
    return {"report": _stable(report.model_dump()), "tree": _snapshot(raw)}


def test_compact_mixed_live_golden(tmp_path: Path) -> None:
    assert digest(_run(_build_mixed, tmp_path, dry_run=False)) == "c4eed0f7e650c5f1"


def test_compact_mixed_dry_run_golden(tmp_path: Path) -> None:
    result = _run(_build_mixed, tmp_path, dry_run=True)
    assert digest(result) == "14e61e5a1991af62"


def test_compact_existing_all_live_golden(tmp_path: Path) -> None:
    assert digest(_run(_build_existing_all, tmp_path, dry_run=False)) == "d132b93f383fe1c6"


def test_compact_existing_all_dry_run_golden(tmp_path: Path) -> None:
    assert digest(_run(_build_existing_all, tmp_path, dry_run=True)) == "3f6f742b80a6b452"


def test_compact_missing_and_moneypuck_root_golden(tmp_path: Path) -> None:
    missing = _stable(compact_raw_cache_directory(tmp_path / "nope").model_dump())
    root = tmp_path / "moneypuck"
    root.mkdir()
    (root / "teams_2024.csv").write_bytes(_csv(10, 7))
    (root / "teams_2023.csv").write_bytes(_csv(10, 7))
    report = _stable(compact_raw_cache_directory(root).model_dump())
    assert digest([missing, report, _snapshot(root)]) == "232afb09778a2498"
