# Sports Analytics ML (`sports-analytics-ml`)

A modular, leak-free, multi-sport machine learning platform built in **Python 3.11+** using **Polars**, **PyArrow**, **Pydantic**, **LightGBM**, **scikit-learn**, and **Typer/Rich**.

## Two-Stage Prediction Architecture

Every sport plugin executes a unified **Two-Stage Prediction Pipeline** built on strictly pre-game temporal features:

1. **Stage 1 — Mandatory Calibrated Matchup Outcome Model**:
   - Predicts calibrated pre-game win/outcome probabilities. The default CLI table shows `Date / Time (local)`, `Matchup`, `Prediction`, `P(Away)`, and `P(Home)`; sports/leagues that can draw also show `P(Draw)`. It also estimates the underlying scoring environment $(\hat{\lambda}_{\text{home}}, \hat{\lambda}_{\text{away}})$.
   - Evaluated via walk-forward cross-validation against Elo and de-vigged market benchmarks using Log Loss, Brier Score, Expected Calibration Error (ECE), and Ranked Probability Score (RPS).
2. **Stage 2 — Optional Player Matchup Stat Projections (`--include-players`)**:
   - Conditioned on Stage 1's projected scoring pace and opponent defensive/goaltending strength, projects individual playing time/usage, counting stats, milestone probabilities, and goalie/goalkeeper metrics.
   - Reconciles bottom-up individual projections with Stage 1 team totals via damped proportional scaling ($\gamma = 0.50$).

## Supported Sports & League Models

- **NHL Hockey (`--sport hockey`)**: Ingests schedule, roster, boxscore, and advanced shot-quality ($xG$, Corsi, Fenwick, high-danger chances, Goalie GSAx) data from the **Official NHL Web API** (`https://api-web.nhle.com/v1/`), **MoneyPuck**, and pre-game starting goalie/lineup feeds.
- **English Premier League (EPL) Soccer (`--sport soccer`)**: Ingests fixtures, squad availability, set-piece order, and match stats from the **Official FPL / Premier League API**, **Understat** ($npxG$, $xG$, $xA$, $xGChain$, $PPDA$, deep completions), and **Football-Data.co.uk**.
- **MLB & NPB Baseball (`--sport baseball --league mlb|npb|all`)**: Unified dual-league baseball plugin covering **Major League Baseball (30 MLB clubs, 2-way binary outcome)** and **Nippon Professional Baseball (12 Central & Pacific League clubs, 3-way 12-inning tie-aware `1X2` outcome)** with starting pitcher `xFIP`/`K-BB%`/velocity delta (`sp_velo_delta_mph`), 3-day bullpen workload, handedness platoon lineups, ballpark factors, and cross-league (`NPB ↔ MLB`) player translation priors.
- **NFL Football (`--sport football --league nfl`)**: Weekly-cadence NFL plugin (nflverse data) with a 32-team/stadium registry, margin-of-victory tie-aware Elo, starting-QB and venue (altitude/dome/rest) Elo hooks, and kickoff-exact rest/bye/short-week features. Foundation (Milestone 22), nflverse ingestion with a 2-tier starting-QB resolver (Milestone 23), leak-free Gold features with a hard odds firewall (Milestone 24), and the calibrated Stage 1 win-probability/expected-score model with a walk-forward backtest (Milestone 25) are shipped; Stage 2 QB/RB/WR/TE projections (opportunity-conserving, with `P(Anytime TD)`), the unified `FootballMatchupPredictor`, and the full `train`/`backtest`/`predict`/`score-predictions` CLI shipped in Milestone 26. Milestone 27 adds forecast weather (Open-Meteo, with a flagged observed-proxy fallback), wind/cold/precipitation environment penalties, and as-of position-group availability indices. Milestone 28 adds play-by-play and Next Gen Stats micro logs (neutral-situation pace and PROE, CPOE, a pressure proxy, red-zone EPA) with five rolling matchup features in Stage 1 and `yprr` / rush-yards-over-expected in Stage 2. Milestone 29 adds an evaluation-only closing-odds benchmark: power de-vigged moneylines, ATS / over-under evaluation with push, `-110` break-even and key-number handling, and closing-line value, shown by `backtest` and `score-predictions` when odds exist.

---

## Documentation

- [Agent Guidance](./AGENTS.md)
- [System Architecture Blueprint](./docs/architecture.md)
- [NHL Data Contracts & Feature Specification](./docs/hockey-data-and-features.md)
- [EPL Soccer Data Contracts & Feature Specification](./docs/soccer-data-and-features.md)
- [MLB & NPB Baseball Data Contracts & Feature Specification](./docs/baseball-data-and-features.md)
- [NFL Football Data Contracts & Feature Specification](./docs/football-data-and-features.md)
- [Operations Guide (ingest, train, predict, evaluate)](./docs/operations.md)
- [Software Factory](./factory/README.md)
- [Contributing & Anti-Leakage Guidelines](./CONTRIBUTING.md)
- [Security Policy](./SECURITY.md)
- [MIT License](./LICENSE)

---

## Quickstart

### 1. Install Dependencies
```bash
uv sync --dev
# Optional: install CLI globally in editable mode so you can run `sports-ml` without `uv run`
uv tool install --editable .
```

### CLI Shorthand Aliases

- Use `-h` for help at the root or on any command/subcommand.
- Supported sport-bearing commands accept `-s` for `--sport`.
- Prediction supports `-d` for `--date`, `-g` for `--games`, `-m` for `--matchup`, `-w` for `--watchlist`, and `-t` for `--team`. `-n` remains a backward-compatible alias for `--games`.
- `-D` enables predict debug output with `--debug`. Lowercase `-d` is reserved for the date option.
- `--watchlist` retains `--watched` as a long alias.

### 2. Streamlined Daily & Setup CLI Workflow (`sports-ml`)
```bash
# 1. Backfill all seasons from a starting year through the current season to date
uv run sports-ml ingest --sport hockey --from-year 2023

# 2. Auto-build Gold features & fit Stage 1 (Win Prob) + Stage 2 (Player Stats) models
uv run sports-ml train --sport hockey --include-stage2

# 3. Predict tonight's slate (connects live by default; use --offline for local cache only)
uv run sports-ml predict --sport hockey --date 2026-10-25

# 4. Predict a specific matchup with Stage 2 Player Stat Projections (broken down by team & F/D/G)
uv run sports-ml predict --sport hockey --date 2026-10-25 --matchup TOR@BOS --include-players

# 5. Predict a team's next scheduled game, or their next N scheduled games
uv run sports-ml predict --sport hockey --team COL
uv run sports-ml predict --sport hockey --team COL --games 5
uv run sports-ml predict --sport hockey --verbose --show-warnings

# --- EPL Soccer (--sport soccer) ---
# 1. Backfill all EPL seasons from a starting year through the active season (FPL + Understat + Football-Data)
uv run sports-ml ingest --sport soccer --from-year 2023

# Optional: up to 4 simultaneous requests per provider (default 1, sequential); same Silver output
uv run sports-ml ingest --sport soccer --current-season --max-concurrent-requests 4

# 2. Train Stage 1 (3-Way 1X2 + Goals) and Stage 2 (Outfield & GK Projections)
uv run sports-ml train --sport soccer --include-stage2

# 3. Predict an EPL matchweek or specific matchup with Stage 2 Outfield & GK Projections
uv run sports-ml predict --sport soccer --date 2026-10-25 --matchup MCI@ARS --include-players

# --- NFL Football (--sport football --league nfl) ---
uv run sports-ml check-sources --sport football --league nfl
uv run sports-ml ingest --sport football --league nfl --from-year 2018
uv run sports-ml features build --sport football --league nfl
uv run sports-ml train --sport football --include-stage2
uv run sports-ml backtest --sport football --stage all --splits 2

# Predict the upcoming week, one matchup with QB/RB/WR/TE projections, or a team's next games
uv run sports-ml predict --sport football
uv run sports-ml predict --sport football --season 2026 --week 9 --matchup KC@BUF --include-players
uv run sports-ml predict --sport football --team KC --games 3
uv run sports-ml score-predictions --sport football
```

### Refresh Current-Season Data & Retrain (all sports or one)
```bash
# Catch up the active season for hockey, soccer, baseball (MLB + NPB) and football (NFL),
# rebuild Gold features, and retrain Stage 1 + Stage 2 for each sport (up to four sports at once by default)
uv run sports-ml refresh

# One sport (baseball also accepts --league mlb|npb|all; --version sets the artifact tag, default v1)
uv run sports-ml refresh --sport hockey
uv run sports-ml refresh --sport baseball --league npb

# Sports refresh up to four at once by default (each still ingests, checks, trains and publishes in order); force sequential:
uv run sports-ml refresh --max-concurrent-sports 1
```
- **Training scope**: retraining uses *all* eligible completed history already in Silver (not just the current season) and always includes Stage 2. A bundle is published only if both stages train; the previous `artifacts/<sport>/latest` stays intact otherwise. Bundles are staged, validated, then swapped in, so a failed write never leaves a mixed old/new bundle (a Stage 1-only save also no longer leaves an old `stage2_model.pkl` behind).
- **Catch-up scope**: only the active season is refreshed, and active-season feeds are force-revalidated instead of trusting short TTLs. Hockey re-fetches every club schedule and fetches *every* completed game without a cached boxscore (no 14-day or 120-game limit; future fixtures are ignored). Soccer refreshes the FPL and Football-Data season feeds (the CLI date options are not used). Baseball refreshes MLB and NPB through their own sources and reports each league separately, and also downloads every missing completed MLB boxscore for the active season (cached permanently; the first run is ~2,400 requests) so Stage 2 has player logs. The NPB source provides no boxscore feed, so NPB gets Stage 1 data only (reported as a warning). Football re-syncs the nflverse active-season assets. Completeness is judged per game ID / asset, never by the newest date.
- **Failures vs. warnings**: a required source failing (NHL schedule or boxscores, Football-Data, FPL, MLB/NPB schedule, nflverse schedule/play-by-play/player stats, or a stale-cache fallback for them) fails that sport and it is *not* retrained. Optional feeds (MoneyPuck, Understat, FPL player summaries, odds, weather, snap counts, injuries, Next Gen Stats) and delayed upstream data only produce visible warnings. Not every upstream offers date-granular incremental downloads; the summary never claims more than was verified.
- **Concurrent sports (default `min(4, CPU count)`)**: `--max-concurrent-sports N` (1-4) refreshes that many sports at the same time (live: 283 s sequential, 193 s with 2, 168 s with 4, at roughly 2.3 GiB vs 3.2 GiB peak memory; `1` forces sequential); `--max-concurrent-requests N` (1-4) bounds simultaneous requests per provider. Each sport runs its own full pipeline and publishes only its own bundle, a failing sport never affects another, the summary keeps the requested sport order, and a refresh of a sport that is already being refreshed (for example from another terminal) is rejected instead of interleaved. `--max-concurrent-requests` stays at 1 by default.
- **Summary & exit code**: a per-sport table (ingestion outcome, warnings, training date coverage and bundle path, or the failure) is printed, remaining sports still run after a failure, and the exit code is non-zero if any requested sport failed. A run with no new games still retrains.
- **First run**: refresh never guesses a historical start year. With no usable history it syncs the active season and stops with guidance such as `uv run sports-ml ingest --sport hockey --from-year 2023`; run that backfill once, then `refresh`.

### Watchlist (cross-sport)
```bash
# Keep a personal watchlist, keyed by (sport, league, team): PHI in hockey and PHI in baseball coexist
uv run sports-ml watchlist add --sport hockey --team COL
uv run sports-ml watchlist add --sport baseball --team OAK      # stored as ATH; league (MLB/NPB) auto-resolved
uv run sports-ml watchlist add --sport soccer --team ARS
uv run sports-ml watchlist add --sport football --team KC
uv run sports-ml watchlist list
uv run sports-ml watchlist remove --sport hockey --team COL

# One command: the next game of every watchlist team, merged chronologically (local time)
uv run sports-ml predict --watchlist                  # alias: uv run sports-ml predict watchlist
uv run sports-ml predict --watchlist --games 3 --include-players --offline
uv run sports-ml predict --watchlist --verbose --show-warnings
uv run sports-ml predict --watchlist --debug          # also stream sync/timing progress (-D works on any predict)
uv run sports-ml predict --watchlist --include-players --max-concurrent-matchups 1   # matchups run up to 4 at once by default; 1 forces sequential
uv run sports-ml predict --watchlist --max-concurrent-sports 1                       # sports sync/predict up to 4 at once by default; 1 forces sequential
uv run sports-ml predict --watchlist --today          # alias: predict watchlist --today
uv run sports-ml predict --watchlist --today --include-players --offline
cp .env.example .env  # edit .env with your SMTP settings and app password
uv run sports-ml predict --watchlist --today --email
```
`predict --watchlist` (with or without `--today`) prints a single chronological table across sports with Date / Time (local), Sport, League, Matchup, Prediction, P(Away) and P(Home); a P(Draw) column is added only when a soccer or NPB row has draw probabilities, and `--verbose` adds an expected-score column. `--include-players` Stage 2 tables and `--show-warnings` output follow it. Prediction tables are compact by default. `--verbose` adds sport-specific context columns, while `--show-warnings` opts into prediction and watchlist-run warnings.

For existing scripts, `--watched` and `predict watched` remain supported aliases.

The CLI automatically loads `.env` from the current working directory when present, preserving
exported environment variables. Run from the workspace root after copying `.env.example` to `.env`;
no `--env-file` argument is needed. Parent directories are not searched, and `${...}` interpolation
is disabled so passwords remain literal.

All prediction tables and both email alternatives show game dates and kickoff times in the
timezone of the machine running the command, with daylight-saving-aware abbreviations.
Missing or ambiguous kickoff times are shown as `Unknown`. The `--today` timezone setting
still selects the slate's calendar day independently of displayed game times.

`predict --watchlist --today --email` optionally sends the same report as multipart HTML/plain-text email over Gmail-compatible SMTP. Configure `SPORTS_ML_SMTP_HOST`, `SPORTS_ML_SMTP_PORT` (`587` STARTTLS or `465` SSL), `SPORTS_ML_SMTP_USER`, `SPORTS_ML_SMTP_PASSWORD`, `SPORTS_ML_EMAIL_FROM`, and comma-separated `SPORTS_ML_EMAIL_TO`. Set `SPORTS_ML_TIMEZONE` or pass `--timezone America/New_York` for a UTC host to select the user's local day. Gmail requires an app password rather than the normal account password. Empty slates are skipped by default; use `--email-on-empty` to send a no-games email. Duplicate delivery is prevented with a sent marker, while `--force-email` overrides it.
The list lives in `config/watchlist.toml` (git-ignored; see `config/watchlist.example.toml`; override with `SPORTS_ML_WATCHLIST_FILE`). Each sport is synced once, a team that cannot be predicted prints a `SKIPPED` line (`NO_UPCOMING_GAME`, `NO_TRAINED_ARTIFACTS`, `SOURCE_UNAVAILABLE`) without stopping the others, and the exit code is non-zero only if every team failed. `--watchlist` cannot be combined with `--sport`, `--team`, `--matchup`, or `--date`.

**`--watchlist --today` (full local-day slate).** Lists *every* game today involving a watchlist team across all sports, including games already underway or finished (valid only with `--watchlist`/`predict watchlist`; incompatible with `--games`, which would truncate doubleheaders).
- *Today* is the machine's local calendar day, applied to each game's actual UTC kickoff (DST-aware, half-open `[local midnight, next local midnight)`), not to `game_date`. A game with no kickoff time is reported as `UNRELIABLE_KICKOFF` instead of being assigned to a day. Doubleheader games stay separate (baseball `event_seq`); a game between two watchlist teams appears once with both labels. Rows are chronological in local time.
- **Not yet started** (kickoff in the future and state not final/postponed/cancelled): a normal pregame prediction for that exact game (honoring `--include-players`, `--verbose`, `--show-warnings`), recorded in the ledger once. Kickoff and state are re-read right before inference and again before the ledger write, so a game that starts mid-run is discarded and never recorded as a pregame prediction.
- **Started, finished, postponed, cancelled or ambiguous**: status only, never a new prediction. The latest ledger row recorded strictly before kickoff is shown, labelled `saved <timestamp> (historical)`, but only if it can be verified (matched by real event ID, plus league/`event_seq` for baseball; placeholder `-1` IDs are never treated as IDs, and a date/teams match is used only when unambiguous). Otherwise it prints `no verified pregame prediction`. Soccer's ledger de-duplicates per match, so an earlier pregame row may already have been overwritten.
- **Player projections** for started games are shown only if actually stored and verifiably tied to the saved row (football's player ledger); otherwise the output says they are unavailable.
- **Outcomes**: a day with no watchlist-team games is a successful empty result. Status-only games are not failures. A missing model or schedule for a game that needs a prediction is shown as `SKIPPED` and the exit code is non-zero only if errors occurred and no prediction could be produced. A failed live sync always prints a warning that cached schedules may be incomplete (also when no games are found); `--offline` uses cached Silver schedules, which can be stale.
- **Sync is skipped for settled slates**: before a sport's full live sync (feeds, reconciliation, Silver writes), `--today` makes one cheap live read of the sport's schedule that bypasses cache freshness (hockey and baseball write no cache; soccer and football refresh their raw schedule file, which the next full sync reuses) (hockey: NHL schedule week; soccer: FPL fixtures; baseball: MLB StatsAPI days; football: nflverse `games.csv`). The full sync is skipped only when that live read **and** the cached Silver schedule both show no watchlist game in the local-day window that is still open (an empty slate, or only started/final/postponed/cancelled games the cache already knows). Anything else runs the full sync exactly as before: a failed or unsupported live read (NPB has no cheap per-day feed, so a watchlist NPB club always syncs), an upcoming/unknown/kickoff-less game, a rescheduled game the cache still lists, or a live game missing from the cache. Absence is never inferred from the cache alone, `--offline` never discovers, and a skipped sync leaves Silver/Gold untouched (use `refresh` or `ingest` to refresh data explicitly). `--debug` shows `slate confirmed ... skipping full sync` or `full sync needed (<reason>)` per sport.

### Concurrency Controls & Returning to Sequential

| Command | Option | Range | Default |
| --- | --- | --- | --- |
| `predict` | `--max-concurrent-matchups N` | 1-4 | `min(4, CPU count)` |
| `predict --watchlist` | `--max-concurrent-sports N` | 1-4 | `min(4, CPU count)` |
| `refresh` | `--max-concurrent-sports N` | 1-4 | `min(4, CPU count)` |
| `refresh`, `ingest` | `--max-concurrent-requests N` | 1-4 | 1 (provider requests are serial unless raised) |

Output, Silver tables, prediction-ledger rows and published bundles are identical at any setting (football matchups always run sequentially); only timing and memory change. Set the sport and matchup options to `1` to return to the original sequential behaviour, for example `uv run sports-ml refresh --max-concurrent-sports 1` or `uv run sports-ml predict --watchlist --max-concurrent-matchups 1 --max-concurrent-sports 1`. Invalid values are rejected before any work starts. Measured on this repository's 20-CPU snapshot (medians; the live refresh is two runs): `predict --watchlist` for three NHL teams 40 s originally and 12 s now, the multi-sport `--watchlist` run 117 s and 24 s, and the all-sport `refresh` 266 s sequentially and 169 s by default, which raises peak memory from about 2.4 to 3.0 GiB. Reproduce with `uv run python benchmarks/baseline.py --help`; details are in `docs/features/parallel-workflows.md` (a local, git-ignored plan).

### 3. Developer & Audit Commands
```bash
# Verify live connectivity and schema contracts across NHL API, MoneyPuck & DailyFaceoff
uv run sports-ml check-sources --sport hockey

# Recompute Gold pre-game feature matrices locally without network calls
uv run sports-ml features build --sport hockey

# Run walk-forward chronological backtesting against baselines
uv run sports-ml backtest --sport hockey --stage all

# Score the append-only live prediction ledger (data/predictions/) against completed games
uv run sports-ml score-predictions --sport hockey

# Compact and deduplicate existing local raw caches in place (.csv.gz / .json.gz)
uv run sports-ml compact-cache
```

### 4. Python Package API
```python
from datetime import date
from sports_ml.sports.hockey.models.predictor import HockeyMatchupPredictor

predictor = HockeyMatchupPredictor.from_artifacts("artifacts/hockey/latest")

# Stage 1 only (Mandatory Calibrated Win Probability)
game_pred = predictor.predict_matchup(
    home_team="BOS",
    away_team="TOR",
    game_date=date(2026, 10, 25),
    include_players=False,
)

# Stage 1 + Stage 2 (With Skater & Goalie Projections)
full_pred = predictor.predict_matchup(
    home_team="BOS",
    away_team="TOR",
    game_date=date(2026, 10, 25),
    include_players=True,
)

# Predict a team's next N scheduled games in chronological order
next_games = predictor.predict_team_next_games("COL", n_games=3, include_players=False)
```

---

## Copilot Skills (`.github/skills/`)

The skills follow the issue-to-PR development workflow (see [CONTRIBUTING.md](./CONTRIBUTING.md#5-development-workflow-issue---pr)). CLI usage (ingest, train, predict, backtest, score) is documented in the [Operations Guide](./docs/operations.md).

### SDLC Skills
- `/create-issue` ([SKILL.md](./.github/skills/create-issue/SKILL.md)): Draft and file a feature or bug issue from the [issue templates](./.github/ISSUE_TEMPLATE/).
- `/implement-issue` ([SKILL.md](./.github/skills/implement-issue/SKILL.md)): Implement an issue on a branch with offline and anti-leakage tests, the quality gate, and documentation sync.
- `/create-pull-request` ([SKILL.md](./.github/skills/create-pull-request/SKILL.md)): Open a pull request using the [PR template](./.github/pull_request_template.md).
- `/review-pull-request` ([SKILL.md](./.github/skills/review-pull-request/SKILL.md)): Review a pull request for correctness, leakage, architecture boundaries, tests, and docs.
- `/address-pr-comments` ([SKILL.md](./.github/skills/address-pr-comments/SKILL.md)): Fix or answer review feedback and resolve threads.
- `/update-documentation` ([SKILL.md](./.github/skills/update-documentation/SKILL.md)): Review development changes and update directly affected documentation.

### Domain Skills
- `/leak-free-feature-audit` ([SKILL.md](./.github/skills/leak-free-feature-audit/SKILL.md)): Audit temporal window functions and run future-mutation invariance tests.
- `/onboard-sport-plugin` ([SKILL.md](./.github/skills/onboard-sport-plugin/SKILL.md)): Playbook for adding MLB Baseball or PGA Golf plugins.

---

## Quality Gate & Anti-Leakage Verification
The ruff, mypy, and pytest gate commands are listed once in [CONTRIBUTING.md](./CONTRIBUTING.md#quality-gate); every pull request must pass them offline.

New CLI options go in `src/sports_ml/cli/commands/`, per-sport behavior in `src/sports_ml/sports/<sport>/service.py` behind the `SportPlugin` protocol, and a new sport is a `sports/<sport>/` package plus one entry in `sports/registry.py` (see [Architecture §4.3](./docs/architecture.md)). Trained model bundles under `artifacts/` are pickles: only load bundles you trained yourself (see the [artifact trust model](./docs/architecture.md)).
