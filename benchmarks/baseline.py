"""Reproducible local baseline for ingestion, prediction and refresh timings.

Every run starts from a fresh copy of the lakehouse (`data/{raw,silver,gold,bronze}` and
`artifacts/`, timestamps preserved) under a temporary root, so production ledgers and models are
never touched and mutating commands (`ingest`, `refresh`) start from identical inputs. Each
command runs in its own process; elapsed time, the process's peak RSS (`wait4`), exit code and
raw-cache files changed (a cache-file count, not an HTTP request count) are recorded with the
environment and written as JSON with per-scenario medians.

    uv run python benchmarks/baseline.py --runs 3 --output /tmp/baseline.json
    uv run python benchmarks/baseline.py --scenarios watched_nhl_next --runs 5

Scenarios without a suffix run with the CLI defaults and `*_seq` scenarios force one worker.
Compare against an older checkout with `--code-root <worktree> --legacy` (it strips the
`--max-concurrent-*` options that checkout predates) and a `*_seq` scenario.

Offline scenarios are replayable from the copied snapshot. `*_replay` scenarios run online
ingestion against `replay_hook.py`, which answers every provider request from the source raw
cache (captured earlier live responses) with fixed latency (`--latency-ms`, default 150) and logs
each request, giving cold-cache runs (`cold` removes the provider's cache from the run's copy),
request counts per host, unmapped requests, peak in-flight requests and a Silver fingerprint for
comparing sequential and parallel runs. `refresh` (`--include-live`) contacts external services
and is observational only. Page-cache coldness is not controlled.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from datetime import time as dtime
from pathlib import Path
from typing import Any

import polars as pl
from replay_hook import summarize

REPO_ROOT = Path(__file__).resolve().parents[1]
LAKE_DIRS = ("data/raw", "data/silver", "data/gold", "data/bronze", "artifacts")
NHL_WATCH = (("hockey", "COL"), ("hockey", "BOS"), ("hockey", "TOR"))
TODAY_WATCH = (("hockey", "COL"), ("soccer", "ARS"))
MULTI_WATCH = (
    *NHL_WATCH,
    ("soccer", "ARS"),
    ("soccer", "MCI"),
    ("baseball", "LAD"),
    ("football", "KC"),
    ("football", "BUF"),
)
CLI = "from sports_ml.cli import app; app()"
REPLAY_CLI = "import replay_hook; replay_hook.install_from_env(); " + CLI


@dataclass(frozen=True)
class Scenario:
    name: str
    args: tuple[str, ...]
    watch: tuple[tuple[str, str], ...] = ()
    live: bool = False
    # Replay scenarios answer provider requests from the source raw cache (see replay_hook.py);
    # `cold` lists raw-cache subdirectories removed from the run's copy first.
    replay: bool = False
    cold: tuple[str, ...] = ()


def _next_hockey_game(silver: Path) -> tuple[str, str, str]:
    """`(date, away, home)` of the first not-yet-final NHL game in the snapshot."""
    games = pl.read_parquet(silver / "hockey" / "games.parquet")
    upcoming = games.filter(pl.col("game_state") != "FINAL").sort("game_date", "start_time_utc")
    row = (upcoming if not upcoming.is_empty() else games.tail(1)).row(0, named=True)
    day: date = row["game_date"]
    return day.isoformat(), str(row["away_team"]), str(row["home_team"])


def _busiest_day(silver: Path, sport: str, table: str, date_col: str) -> str:
    """The date with the most not-yet-final games (else, off-season, the latest busiest date)."""
    games = pl.read_parquet(silver / sport / table)
    upcoming = games.filter(pl.col("game_state") != "FINAL")
    pool = upcoming if not upcoming.is_empty() else games
    counts = pool.group_by(date_col).len().sort(["len", date_col], descending=[True, True])
    return str(counts[date_col][0])


def _hockey_team_playing_today(silver: Path) -> str | None:
    """Home team of the first NHL game kicking off later in the machine's local day, if any."""
    now = datetime.now(tz=UTC)
    start = datetime.combine(now.astimezone().date(), dtime.min).astimezone(UTC)
    games = pl.read_parquet(silver / "hockey" / "games.parquet")
    today = games.filter(
        (pl.col("start_time_utc") > now)
        & (pl.col("start_time_utc") < start + timedelta(days=1))
        & (pl.col("game_state") != "FINAL")
    ).sort("start_time_utc")
    return None if today.is_empty() else str(today["home_team"][0])


NHL_ALL = tuple(
    ("hockey", team)
    for team in [
        "ANA",
        "BOS",
        "BUF",
        "CAR",
        "CBJ",
        "CGY",
        "CHI",
        "COL",
        "DAL",
        "DET",
        "EDM",
        "FLA",
        "LAK",
        "MIN",
        "MTL",
        "NJD",
        "NSH",
        "NYI",
        "NYR",
        "OTT",
        "PHI",
        "PIT",
        "SEA",
        "SJS",
        "STL",
        "TBL",
        "TOR",
        "UTA",
        "VAN",
        "VGK",
        "WPG",
        "WSH",
    ]
)


SEQUENTIAL_MATCHUPS = ("--max-concurrent-matchups", "1")
SEQUENTIAL_WATCHED = (*SEQUENTIAL_MATCHUPS, "--max-concurrent-sports", "1")


def _paired(name: str, args: tuple[str, ...], watch: tuple[tuple[str, str], ...]) -> list[Scenario]:
    """`name` runs with the CLI defaults; `name_seq` forces matchups (and sports) to one."""
    forced = SEQUENTIAL_WATCHED if "--watched" in args else SEQUENTIAL_MATCHUPS
    return [Scenario(name, args, watch), Scenario(f"{name}_seq", (*args, *forced), watch)]


def _legacy_args(args: tuple[str, ...]) -> tuple[str, ...]:
    """Drop `--max-concurrent-*` options so a pre-concurrency checkout accepts the command."""
    kept: list[str] = []
    skip = False
    for arg in args:
        if skip:
            skip = False
        elif arg.startswith("--max-concurrent-"):
            skip = "=" not in arg
        else:
            kept.append(arg)
    return tuple(kept)


def _matchup_scenarios(silver: Path) -> list[Scenario]:
    """Slates and watched runs with players: defaults, sequential, and 2 or 4 matchups."""
    slates = {
        "hockey": ("games.parquet", "game_date"),
        "soccer": ("matches.parquet", "match_date"),
        "baseball": ("games.parquet", "game_date"),
    }
    base: list[Scenario] = []
    for sport, (table, col) in slates.items():
        day = _busiest_day(silver, sport, table, col)
        base.append(
            Scenario(
                f"{sport}_busiest_slate_players",
                ("predict", "--offline", "--sport", sport, "--date", day, "--include-players"),
            )
        )
    base.append(
        Scenario(
            "watched_nhl32_next2_players",
            ("predict", "--offline", "--watched", "--games", "2", "--include-players"),
            NHL_ALL,
        )
    )
    scenarios: list[Scenario] = []
    for b in base:
        scenarios.extend(_paired(b.name, b.args, b.watch))
        forced = SEQUENTIAL_WATCHED if "--watched" in b.args else ()
        scenarios.extend(
            Scenario(
                f"{b.name}_m{n}",
                (*b.args, "--max-concurrent-matchups", str(n), *forced[2:]),
                b.watch,
            )
            for n in (2, 4)
        )
    return scenarios


def _upcoming_today_scenarios(silver: Path, today: tuple[str, ...]) -> list[Scenario]:
    """Hockey (plays later today) plus idle soccer: the active sport must still fully sync."""
    team = _hockey_team_playing_today(silver)
    if team is None:
        return []
    watch = (("hockey", team), ("soccer", "ARS"))
    return [Scenario("watched_today_upcoming_replay", today, watch, replay=True)]


def build_scenarios(silver: Path) -> list[Scenario]:
    day, away, home = _next_hockey_game(silver)
    nhl = ("predict", "--offline", "--sport", "hockey", "--date", day)
    watched = ("predict", "--offline", "--watched")
    today = ("predict", "--watched", "--today")
    hockey_ingest = ("ingest", "--sport", "hockey", "--current-season")
    soccer_ingest = ("ingest", "--sport", "soccer", "--current-season")
    replayed = [
        Scenario("ingest_hockey_cold_replay", hockey_ingest, replay=True, cold=("nhl_api",)),
        Scenario("ingest_hockey_warm_replay", hockey_ingest, replay=True),
        Scenario(
            "ingest_soccer_cold_replay",
            soccer_ingest,
            replay=True,
            cold=("fpl_api", "football_data", "understat"),
        ),
        Scenario("ingest_soccer_warm_replay", soccer_ingest, replay=True),
    ]
    return [
        *_paired("nhl_one_game", (*nhl, "--matchup", f"{away}@{home}"), ()),
        *_paired("nhl_slate", nhl, ()),
        *_paired("nhl_slate_players", (*nhl, "--include-players"), ()),
        *_paired("watched_nhl_next", watched, NHL_WATCH),
        *_paired("watched_nhl_next_players", (*watched, "--include-players"), NHL_WATCH),
        *_paired("watched_multi_sport", watched, MULTI_WATCH),
        # `--today` over replayed NHL and FPL feeds; compare against a pre-change checkout with
        # `--code-root <worktree of origin/main>` (the replay log gives per-host request counts).
        Scenario("watched_today_hockey_soccer_replay", today, TODAY_WATCH, replay=True),
        Scenario(
            "watched_today_hockey_soccer_replay_seq",
            (*today, *SEQUENTIAL_WATCHED),
            TODAY_WATCH,
            replay=True,
        ),
        *_upcoming_today_scenarios(silver, today),
        Scenario("ingest_hockey_offline", ("ingest", "--sport", "hockey", "--offline")),
        Scenario("ingest_soccer_offline", ("ingest", "--sport", "soccer", "--offline")),
        *replayed,
        # The same replays with opt-in bounded concurrency.
        *[
            Scenario(
                f"{base.name}_c{n}",
                (*base.args, "--max-concurrent-requests", str(n)),
                replay=True,
                cold=base.cold,
            )
            for base in replayed
            for n in (2, 4)
        ],
        *_matchup_scenarios(silver),
        Scenario("refresh_all", ("refresh",), live=True),
        Scenario("refresh_all_seq", ("refresh", "--max-concurrent-sports", "1"), live=True),
        Scenario("refresh_all_s2", ("refresh", "--max-concurrent-sports", "2"), live=True),
        Scenario("refresh_all_s4", ("refresh", "--max-concurrent-sports", "4"), live=True),
    ]


def copy_lake(source: Path, target: Path) -> None:
    for rel in LAKE_DIRS:
        src = source / rel
        if src.exists():
            shutil.copytree(src, target / rel, copy_function=shutil.copy2, dirs_exist_ok=True)
    (target / "data" / "predictions").mkdir(parents=True, exist_ok=True)


def _files(path: Path) -> list[Path]:
    return [p for p in path.rglob("*") if p.is_file()] if path.exists() else []


def silver_fingerprint(silver: Path) -> dict[str, str]:
    """Order-independent content fingerprint per Silver table, to compare runs for equivalence."""
    out: dict[str, str] = {}
    for path in sorted(silver.rglob("*.parquet")):
        frame = pl.read_parquet(path)
        total = int(frame.hash_rows().sum()) if frame.height else 0
        out[str(path.relative_to(silver))] = f"{frame.height}x{frame.width}:{total:x}"
    return out


def ledger_fingerprint(predictions: Path) -> dict[str, str]:
    """Row-order-sensitive fingerprint per prediction ledger, ignoring the run timestamp."""
    out: dict[str, str] = {}
    for path in sorted(predictions.glob("*.parquet")):
        frame = pl.read_parquet(path)
        frame = frame.drop([c for c in ("predicted_at_utc",) if c in frame.columns])
        parts = [f"{frame.height}x{frame.width}"]
        parts += [repr(row) for row in frame.iter_rows()]
        out[path.name] = hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]
    return out


def _mtimes(path: Path) -> dict[str, int]:
    return {str(p): p.stat().st_mtime_ns for p in _files(path)}


def _read_text(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def environment(source: Path) -> dict[str, Any]:
    import lightgbm  # noqa: PLC0415

    rev = subprocess.run(
        ["git", "describe", "--always", "--dirty"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    snapshot = {
        rel: {"files": len(files), "bytes": sum(p.stat().st_size for p in files)}
        for rel in LAKE_DIRS
        for files in [_files(source / rel)]
    }
    return {
        "git_revision": rev,
        "python": platform.python_version(),
        "polars": pl.__version__,
        "lightgbm": lightgbm.__version__,
        "cpu_count": os.cpu_count(),
        "cgroup_cpu_max": _read_text("/sys/fs/cgroup/cpu.max"),
        "cgroup_memory_max": _read_text("/sys/fs/cgroup/memory.max"),
        "replay_note": "replay scenarios serve captured raw-cache responses with fixed latency",
        "worker_settings": "sequential defaults (no worker options exist yet)",
        "snapshot": snapshot,
    }


def run_once(
    scenario: Scenario, source: Path, latency_ms: float, code_root: Path, legacy: bool
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="sports-ml-bench-") as tmp:
        root = Path(tmp)
        copy_lake(source, root)
        for sub in scenario.cold:
            shutil.rmtree(root / "data" / "raw" / sub, ignore_errors=True)
        watchlist = root / "config" / "watchlist.toml"
        watchlist.parent.mkdir(parents=True, exist_ok=True)
        watchlist.write_text(
            "".join(f'[[watched]]\nsport = "{s}"\nteam = "{t}"\n\n' for s, t in scenario.watch)
        )
        env = {k: v for k, v in os.environ.items() if k != "THE_ODDS_API_KEY"}
        env["SPORTS_ML_ROOT_DIR"] = str(root)
        env["SPORTS_ML_WATCHLIST_FILE"] = str(watchlist)
        log_path = root / "run.log"
        request_log = root / "requests.jsonl"
        if scenario.replay:
            env["SPORTS_ML_REPLAY_SOURCE"] = str(source / "data" / "raw")
            env["SPORTS_ML_REPLAY_LATENCY_MS"] = str(latency_ms)
            env["SPORTS_ML_REPLAY_LOG"] = str(request_log)
        paths = [str(Path(__file__).parent)] if scenario.replay else []
        if code_root != REPO_ROOT:
            paths.insert(0, str(code_root / "src"))
        if paths:
            env["PYTHONPATH"] = os.pathsep.join([*paths, *filter(None, [env.get("PYTHONPATH")])])
        args = _legacy_args(scenario.args) if legacy else scenario.args
        before = _mtimes(root / "data" / "raw")
        started = time.perf_counter()
        with log_path.open("w") as log:
            proc = subprocess.Popen(
                [sys.executable, "-c", REPLAY_CLI if scenario.replay else CLI, *args],
                env=env,
                cwd=code_root,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            # wait4 (unlike Popen.wait) returns this process tree's peak RSS.
            _, status, usage = os.wait4(proc.pid, 0)
        elapsed = time.perf_counter() - started
        after = _mtimes(root / "data" / "raw")
        result: dict[str, Any] = {
            "elapsed_s": round(elapsed, 2),
            "exit_code": os.waitstatus_to_exitcode(status),
            "peak_rss_kib": usage.ru_maxrss,
            "raw_cache_files_changed": sum(1 for k, v in after.items() if before.get(k) != v),
            "silver_fingerprint": silver_fingerprint(root / "data" / "silver"),
            "ledger_fingerprint": ledger_fingerprint(root / "data" / "predictions"),
            "output_sha": hashlib.sha256(
                "\n".join(
                    ln for ln in log_path.read_text().splitlines() if not ln.startswith("Warning")
                ).encode()
            ).hexdigest()[:16],
            "output_tail": log_path.read_text().strip().splitlines()[-3:],
        }
        if scenario.replay:
            result["requests"] = summarize(request_log)
        return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--scenarios", nargs="*", help="Scenario names (default: all offline)")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--latency-ms", type=float, default=150.0, help="Simulated per-request latency (replay)"
    )
    parser.add_argument(
        "--code-root",
        type=Path,
        default=REPO_ROOT,
        help="Checkout whose sources run the commands (for example a baseline git worktree)",
    )
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Strip --max-concurrent-* options (for a checkout from before they existed)",
    )
    parser.add_argument("--include-live", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be >= 1")

    scenarios = build_scenarios(args.source_root / "data" / "silver")
    unknown = set(args.scenarios or ()) - {s.name for s in scenarios}
    if unknown:
        parser.error(f"unknown scenarios {sorted(unknown)}")
    selected = [
        s
        for s in scenarios
        if (s.name in args.scenarios if args.scenarios else (args.include_live or not s.live))
    ]

    report: dict[str, Any] = {"environment": environment(args.source_root), "scenarios": {}}
    failed = False
    for scenario in selected:
        runs = [
            run_once(
                scenario, args.source_root, args.latency_ms, args.code_root.resolve(), args.legacy
            )
            for _ in range(args.runs)
        ]
        elapsed = [r["elapsed_s"] for r in runs]
        failed = failed or any(r["exit_code"] != 0 for r in runs)
        report["scenarios"][scenario.name] = {
            "args": list(scenario.args),
            "watchlist": [list(w) for w in scenario.watch],
            "live": scenario.live,
            "median_elapsed_s": round(statistics.median(elapsed), 2),
            "runs": runs,
        }
        print(f"{scenario.name}: median {statistics.median(elapsed):.2f}s over {elapsed}")
    text = json.dumps(report, indent=2, default=str)
    if args.output:
        args.output.write_text(text)
    else:
        print(text)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
