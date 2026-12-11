# Operations Guide

Runbook for the `sports-ml` CLI: ingest data, build features, train models, predict, and evaluate. It is the single home for operational CLI usage. Quality-gate commands live in [CONTRIBUTING.md](../CONTRIBUTING.md#quality-gate); architecture and table contracts are in [architecture.md](./architecture.md).

Typical order: [ingest](#1-ingest-data) -> [train](#2-build-features--train-models) -> [predict](#3-predict-matchups) -> [evaluate](#4-evaluate--score). `sports-ml refresh` chains ingest + train for the active season.

---

## 1. Ingest Data

Pulls schedules, boxscores, rosters, and advanced stats into `data/raw/` caches and reconciles them into Silver Parquet tables under `data/silver/<sport>/`. Use it to backfill history before first training, keep the active season current, or reconcile caches offline.

### 1.1 Choose a scope

| Mode | Flag | Behavior |
| --- | --- | --- |
| Source health check | `sports-ml check-sources` | Probes HTTP reachability and Polars/JSON schema contracts of upstream feeds: NHL Web API (`/v1/schedule/now`, `/v1/roster/{TEAM}/current`), MoneyPuck CSVs and DailyFaceoff `__NEXT_DATA__` (FPL/Understat/Football-Data for soccer). |
| All seasons from a year | `--from-year YYYY` (or `--since YYYY`) | Expands every season from the start year (`2023` or `20232024`) through the active season, caches them, and includes the `--current-season` incremental sync. |
| Current season | `--current-season` | Pulls recent schedules and newly completed `FINAL` boxscores, refreshes current-season advanced-stat feeds, and upserts Silver tables. |
| Date window | `--start-date YYYY-MM-DD --end-date YYYY-MM-DD` | Fetches NHL schedule weeks and completed boxscores in `[start_date, end_date]` and upserts `data/silver/hockey/`. |
| Explicit seasons | `--seasons 20232024,20242025`, `2023-2026`, or `2023+` | Downloads/caches the listed seasons or range and reconciles them. |
| Offline reconcile | `--offline` | Re-parses existing raw JSON/CSV into Silver Parquet with no network requests. |
| Bounded concurrency | `--max-concurrent-requests N` (opt-in, 1-4) | Up to `N` simultaneous requests per provider; default `1` is sequential. Hockey downloads club schedules and boxscores concurrently; soccer overlaps Football-Data/Understat/FPL and downloads FPL player summaries concurrently. Results, Silver tables and failure reporting match a sequential run, and `Retry-After` is honored. It also caps the football weather and MLB boxscore pools. Values outside 1-4 are rejected before any work starts. `refresh` stays sequential per provider. |

### 1.2 Commands

```bash
# Verify live connectivity and schema contracts (NHL Hockey or EPL Soccer)
uv run sports-ml check-sources --sport hockey
uv run sports-ml check-sources --sport soccer

# Ingest all seasons from a starting year through the current active season
uv run sports-ml ingest --sport hockey --from-year 2023
uv run sports-ml ingest --sport soccer --from-year 2023

# Sync active season to date only
uv run sports-ml ingest --sport hockey --current-season
uv run sports-ml ingest --sport soccer --current-season

# Sync a specific date window (Hockey)
uv run sports-ml ingest --sport hockey --start-date 2024-10-10 --end-date 2024-10-24

# Backfill explicit seasons or a season range
uv run sports-ml ingest --sport hockey --seasons 2023-2026 --current-season
uv run sports-ml ingest --sport soccer --seasons 20232024,20242025 --current-season

# Reconcile local raw cache into Silver tables offline
uv run sports-ml ingest --sport hockey --offline
uv run sports-ml ingest --sport soccer --offline

# Opt in to bounded concurrent provider requests (1-4 per provider; default 1 = sequential)
uv run sports-ml ingest --sport soccer --current-season --max-concurrent-requests 4
```

### 1.3 Refresh shortcut (ingest current season + retrain)

`uv run sports-ml refresh [--sport hockey|soccer|baseball|football] [--league mlb|npb|all]` ingests the *active season only* (hockey fetches every completed game lacking a cached boxscore; other sports refresh their season-level feeds, ignoring date options) and then retrains Stage 1 + Stage 2 on all completed Silver history. It does not accept `--from-year`; run `ingest --from-year` once first. Required-source failures fail the sport (no retraining); optional-feed failures only warn; the exit code is non-zero if any sport failed. `--max-concurrent-sports N` (1-4, default 4 capped at the CPU count; 1 forces sequential) refreshes up to N sports at once with the same per-sport outcomes, and `--max-concurrent-requests N` bounds requests per provider. A refresh of a sport that is already being refreshed is rejected. The [README](../README.md) documents the full refresh behavior and concurrency table.

### 1.4 Verify Silver tables

After ingestion, the four canonical hockey tables under `data/silver/hockey/` should exist:
- `games.parquet` (unique on `game_id`)
- `team_game_logs.parquet` (unique on `(game_id, team)`)
- `skater_game_logs.parquet` (unique on `(game_id, player_id)`)
- `goalie_game_logs.parquet` (unique on `(game_id, player_id)`)

Report row counts and the `min(game_date)` to `max(game_date)` range, then proceed to training or prediction.

### 1.5 NFL football (`--sport football --league nfl`)

- `uv run sports-ml check-sources --sport football --league nfl` probes the nflverse release assets and schema contracts.
- `uv run sports-ml ingest --sport football --league nfl --from-year 2018` (or `--current-season`, or `--start-date/--end-date`) fetches nflverse schedules, play-by-play, player stats, snap counts, injuries, depth charts and rosters into `data/raw/football/nflverse/`, then reconciles Silver tables under `data/silver/football/` (`games`, `team_game_logs`, `player_game_logs`, `qb_game_logs`, `team_week_availability`).
- Ingestion merges closing odds into the evaluation-only `market_*` columns of `games.parquet`: nflverse schedule lines first, then an optional `data/raw/odds/nfl_historical_odds.csv.gz`, then an optional `THE_ODDS_API_KEY` pre-game snapshot for unfinished games.
- Ingestion also writes `team_pbp_micro_logs.parquet` and `player_pbp_micro_logs.parquet` (neutral-situation pace/PROE, CPOE, pressure proxy, red-zone EPA, plus Next Gen Stats from 2016; earlier seasons carry `has_ngs = 0`).
- After the nflverse sync, ingestion caches Open-Meteo forecast weather for outdoor venues under `data/raw/football/weather/` (non-fatal on failure) and writes `snap_game_logs.parquet` (all-position snap shares used for position-group availability). Re-run ingestion after upgrading to populate both.
- `--offline` serves only already-cached nflverse assets and skips the forecast sync (seasons with no cached schedule are skipped); `--seasons` is not supported for football.
- `player_game_logs.parquet` carries Stage 2 usage columns (`completions`, `pass_air_yards`, `rec_air_yards`, `rz_targets`, `rz_carries`, `gl_carries`); re-run ingestion after upgrading so older Silver files gain them.

---

## 2. Build Features & Train Models

Builds leak-free pre-game Gold feature tables and fits the production Stage 1 (calibrated win / 1X2 probability) and Stage 2 (player stat projection) bundles under `artifacts/<sport>/`. Run it after feature changes, to resolve a `SchemaMismatchError`, or to refresh `metadata.json` schema fingerprints.

### 2.1 Prerequisite

`data/silver/hockey/games.parquet` and `team_game_logs.parquet` must exist and contain completed (`FINAL`) games. If missing, run `uv run sports-ml ingest --sport hockey --current-season` first ([section 1](#1-ingest-data)).

### 2.2 Gold features (optional standalone)

```bash
uv run sports-ml features build --sport hockey
```

Recomputes `data/gold/hockey/stage1_game_features.parquet` and `stage2_player_features.parquet` without network calls or training. `sports-ml train` otherwise builds/updates Gold tables automatically before fitting.

### 2.3 Train

`--include-stage2` is recommended so both stages are ready for inference.

```bash
# Train both Stage 1 and Stage 2 models (Hockey or Soccer)
uv run sports-ml train --sport hockey --include-stage2 --version v1
uv run sports-ml train --sport soccer --include-stage2 --version v1

# Train Stage 1 only
uv run sports-ml train --sport hockey --no-include-stage2 --version v1
uv run sports-ml train --sport soccer --no-include-stage2 --version v1
```

`uv run sports-ml refresh [--sport hockey|soccer|baseball|football]` ingests the active season and then runs the equivalent of `train --include-stage2` on all completed Silver history for each sport. Stage 2 is mandatory there: if it cannot be trained, nothing is published and the previous `latest` bundle stays loadable. Bundles (versioned and `latest`) are staged, validated, and swapped in together, so a Stage 1-only `train` never leaves a stale `stage2_model.pkl`.

### 2.4 Inspect the bundle

Read `artifacts/hockey/latest/metadata.json` and report:
1. **Model version & commit:** `model_version`, `git_commit_sha`.
2. **Training coverage:** `min_event_date`, `max_event_date`, `total_events`.
3. **Schema fingerprints:** `schema_sha256` (Stage 1) and `stage2_schema_sha256` (Stage 2, if enabled).
4. **Validation metrics:** `log_loss`, `brier_score`, `ece`, `accuracy`.

### 2.5 NFL football (`--sport football`)

```bash
uv run sports-ml features build --sport football --league nfl      # Stage 1 + Stage 2 Gold parquet
uv run sports-ml train --sport football --include-stage2 --version v1
```

- `features build` writes `data/gold/football/stage1_features.parquet` and `stage2_features.parquet` (player rows: actual participants for completed games, recent contributors for upcoming games).
- Stage 1 Gold also carries Milestone 27 environment columns (forecast or flagged observed-proxy weather, wind/cold/precipitation penalties) and position-group availability indices (OL, pass rush, secondary, skill, `qb_p_starts`); rebuild features after re-ingesting to pick them up.
- Stage 1 also gets five micro matchup diffs (`diff_proe`, `diff_pressure_rate_edge`, `diff_neutral_pace`, `diff_red_zone_epa`, `diff_cpoe_vs_coverage`) and Stage 2 gets `yprr` / `rush_yards_over_expected_per_att`; re-ingest before rebuilding features so the micro logs exist (without them the columns are league priors flagged `*_is_imputed`).
- `train` fits `Stage1FootballGameModel` on all completed games and, with `--include-stage2`, `Stage2FootballPlayerModel` (conditioned on in-sample Stage 1 scores) and saves a fingerprinted bundle to `artifacts/football/<version>/` and `latest/` (Stage 2 gets its own `stage2_schema_sha256`). Without `--include-stage2` the bundle is Stage 1 only.

---

## 3. Predict Matchups

`sports-ml predict` generates Stage 1 calibrated win probabilities (hockey/football) or 3-way 1X2 probabilities (soccer), and optionally Stage 2 player projections.

### 3.1 Options

1. **Sport (`--sport` / `-s`)**: defaults to `hockey`.
2. **Team schedule mode (`--team` / `-t`, `--games` / `-g` / `-n`)**: `--team <TEAM>` (for example `COL`, `BOS`, `ARS`, `MCI`) predicts that team's next scheduled game; `--games <N>` predicts the next N in chronological order (default `1`). `-n` remains supported for backward compatibility. With `--date YYYY-MM-DD` the date is the starting reference (`from_date`).
3. **Date (`--date YYYY-MM-DD` / `-d YYYY-MM-DD`)**: defaults to today's slate when `--team` is omitted.
4. **Matchup filter (`--matchup AWAY@HOME` / `-m AWAY@HOME`)**: for example `TOR@BOS` or `BOS vs TOR`, when not using `--team`. If omitted, all scheduled games on the date are predicted.
5. **Stage 2 (`--include-players` / `--no-include-players`)**: omit for Stage 1 only. `--include-players` adds skater (`E[TOI]`, `E[G]`, `E[A]`, `E[PTS]`, `E[SOG]`, `P(1+ PT)`) and goalie (`E[SA]`, `E[SV]`, `E[GA]`, `E[SV%]`) projections.
6. **Network mode (`--offline`)**: by default `predict` syncs current-season completed games and schedules live first. `--offline` predicts strictly from cached local Silver tables.
7. **Concurrent matchups (`--max-concurrent-matchups N`, default 4 capped at the CPU count)**: predicts up to `N` (1-4) matchups at once for slates, `--team --games N` and `--watchlist` (including `--today`); `1` forces sequential. Predictions, output order and ledger rows are identical to a sequential run (ledger writes are replayed in order); with `--today` every game is still re-checked against the live clock right before its own ledger write. Football always runs sequentially. Live lookups still obey a one-request-per-provider limit. Values outside 1-4 are rejected before any work starts.

Every command and subcommand accepts `-h` or `--help`. The root and sport-bearing commands also accept `-s` / `--sport` where applicable. Predict mode accepts `--watchlist` / `--watched` / `-w`, and debug output uses `--debug` / `-D`. The lowercase `-d` flag is reserved for `--date`; there is no `predict -d` debug behavior.

### 3.2 Prerequisite

A trained bundle must exist at `artifacts/<sport>/latest/metadata.json` (and `stage2_model.pkl` when `--include-players` is used). Otherwise run `uv run sports-ml train --sport hockey --include-stage2` ([section 2](#2-build-features--train-models)).

### 3.3 Commands

```bash
# Predict a team's next game or next N scheduled games
uv run sports-ml predict --sport hockey --team COL
uv run sports-ml predict --sport hockey --team COL --games 5
uv run sports-ml predict --sport soccer --team ARS --games 3

# Predict full slate for a date (Stage 1 Probabilities only)
uv run sports-ml predict --sport hockey --date 2026-10-25
uv run sports-ml predict --sport soccer --date 2026-10-25

# Predict a specific matchup with Stage 2 Player Stat Projections
uv run sports-ml predict --sport hockey --date 2026-10-25 --matchup TOR@BOS --include-players
uv run sports-ml predict --sport soccer --date 2026-10-25 --matchup MCI@ARS --include-players

# With --watchlist, up to 4 sports also sync and predict at once by default (--max-concurrent-sports 1 forces sequential)
# Matchups run up to 4 at once by default; force sequential with 1
uv run sports-ml predict --sport hockey --date 2026-10-25 --include-players --max-concurrent-matchups 1

# Predict offline using local cached Silver tables only
uv run sports-ml predict --sport hockey --date 2026-10-25 --matchup TOR@BOS --include-players --offline
uv run sports-ml predict --sport soccer --date 2026-10-25 --matchup MCI@ARS --include-players --offline
```

Hockey's cross-invocation prediction cache is experimental and disabled by default; see
[hockey data and features](./hockey-data-and-features.md#cli-prediction-output) for opt-in,
invalidation, and locking details.

### 3.4 Interpreting output

1. **Stage 1 table:** `Date / Time (local)`, `Matchup`, `P(Away)`, `P(Home)` (and `P(Draw)` for soccer).
   Game dates and kickoff times use the timezone of the machine running the command, including
   daylight-saving changes and a timezone abbreviation (for example `7:30 PM EST`, `8:30 PM EDT`,
   or `12:30 AM UTC`), separated by a space (for example `2026-07-14 8:30 PM EDT`).
   An absent, ambiguous, or timezone-naive kickoff is shown as `Unknown`;
   no kickoff is inferred from a date or a synthesized feature row.
2. **Confidence & lineup warnings:**
   - *Starting goalie status:* `CONFIRMED` (`CONFIRMED_NHL_OFFICIAL` / `CONFIRMED_MORNING_SKATE`) or `PROJECTED_HEURISTIC`.
   - *Data freshness:* MoneyPuck xG current, or NHL API boxscore fallback (`has_moneypuck_xg = False`).
   - *Prior shrinkage flags:* early-season teams (n < 8 games) or low-sample goalies (n < 15 starts) where Bayesian prior shrinkage carries more than 50% weight.
3. **Stage 2 projections (with `--include-players`):** per-team breakdown (away, then home) across Forwards, Defencemen, and Goalies (`E[PTS]`, `E[G]`, `E[A]`, `E[SOG]`, `E[TOI]`, `P(1+ G)`, `P(1+ PT)` for skaters; `Status`, `E[SA]`, `E[GA]`, `E[SV]`, `E[SV%]` for starting goalies).
4. **Audit ledger:** each prediction is appended to `data/predictions/<sport>_predictions.parquet` for later scoring ([section 4](#4-evaluate--score)).

### 3.5 NFL football (`--sport football`)

NFL slates are weekly, so football adds `--season` and `--week` (both default to the earliest not-yet-final game):

```bash
uv run sports-ml predict --sport football --offline                                  # upcoming week, Stage 1
uv run sports-ml predict --sport football --season 2026 --week 9 --matchup KC@BUF --include-players
uv run sports-ml predict --sport football --team KC --games 3                        # next 3 scheduled games
uv run sports-ml predict --sport football --date 2026-11-08                          # all games on a date
```

- Output: `P(Away)` / `P(Home)`, projected score and margin/total, a QB matchup card (starter, `P(starts)`, status) and, with `--include-players`, QB / RB / WR / TE projection tables with `P(Anytime TD)` (reconciled to the Stage 1 expected score, opportunity-conserving).
- Warnings to relay: `CONFIRMED_QB`, `PROBABLE_QB`, `QB_UNCERTAIN`, `BACKUP_QB`, `EARLY_SEASON_SHRINKAGE`, `DEBUT_OR_NEW_QB_PRIOR`, `NEUTRAL_OR_INTERNATIONAL_SITE`, `KEY_OFFENSIVE_PLAYER_OUT`, `STAGE1_ONLY_NO_PLAYER_DATA`.
- Starters come from the 2-tier resolver (confirmed / depth chart minus inactives, else depth chart + injury report); predictions append to `data/predictions/football_predictions.parquet` (and `football_player_predictions.parquet` with `--include-players`).

### 3.6 Watchlist (`predict --watchlist`)

Use this for "my teams" across sports instead of naming a sport:

```bash
uv run sports-ml watchlist add --sport hockey --team COL        # also: soccer ARS, baseball LAD/OAK (-> ATH), football KC
uv run sports-ml watchlist list
uv run sports-ml predict --watchlist                           # alias: predict watchlist
uv run sports-ml predict --watchlist --games 3 --include-players --offline
uv run sports-ml predict --watchlist --debug                   # stream sync/timing progress (-D)
uv run sports-ml predict --watchlist --today                   # every watchlist-team game on the local calendar day
```

Existing scripts may continue to use the aliases `--watched` and `predict watched`.

To email the same watchlist-team report after it is printed to the console, copy the example
environment file and replace the placeholder values locally:

```bash
cp .env.example .env
# Edit .env with your SMTP account, app password, recipients, and timezone.

uv run sports-ml predict --watchlist --today --email
```

- `.env.example` is a safe template; `.env` is ignored by Git. All CLI commands automatically
  load `.env` from the current working directory if it exists, before validation or dispatch.
  Run from the workspace root; parent directories are not searched. Exported environment
  variables take precedence over file values. Values are parsed as dotenv data, not executed
  as shell commands, and `${...}` interpolation is disabled to preserve literal passwords.
  A missing file is fine; an unreadable file fails with a usage error.
- `--email` requires `--watchlist --today`. Use `--timezone America/New_York` to override `SPORTS_ML_TIMEZONE` for one run.
- Set `SPORTS_ML_EMAIL_TO=one@example.com,two@example.com` in `.env` for multiple recipients;
  a single address also works. All recipients receive the same message.
- The message contains plain-text and HTML versions of the console slate, live/data-source warnings, and status notes for started, final, postponed, cancelled, or skipped games.
- Both email alternatives show the same `Date / Time (local)` column as the console,
  using the sender machine's timezone, not the recipient's. `SPORTS_ML_TIMEZONE`/`--timezone`
  still controls which calendar day `--today` selects; it does not override displayed game times.
- The HTML report uses inline email-friendly styling: a dated header, a striped probability
  table, historical game notes, and a highlighted warnings panel. On narrow screens, the
  table can scroll horizontally while the rest of the report stays within the viewport.
  The plain-text alternative remains available for clients that do not display HTML.
- An empty slate is skipped successfully by default. Use `--email-on-empty` to send a no-games
  email instead; `--no-email-on-empty` explicitly skips it. `--force-email` sends again when
  the dated recipient/slate fingerprint is already marked sent, but does not enable empty emails.
- Sent markers are stored under `data/predictions/email_sent/`. A failed SMTP send does not create a marker.
- Gmail uses a 16-character app password (not the normal account password), and SMTP must use port `587` with STARTTLS or `465` with SSL.
- Missing or invalid SMTP settings and invalid timezone names are rejected before prediction or network work. Passwords are never printed or included in email content.

- `--today` (only with `--watchlist`; rejects `--games`) shows all of today's watchlist-team games, including started/finished ones. Games not yet started get a normal pregame prediction (recorded once); started/final/postponed/cancelled games show status plus the latest *verified* pregame ledger row (labelled historical), else `no verified pregame prediction`. It never generates a prediction for a started game, treats a missing kickoff as `UNRELIABLE_KICKOFF`, and warns visibly when a live sync failed (cached schedules may be incomplete). No watchlist-team games today is a successful empty result.
- `--today` skips a sport's full live sync when a cheap live schedule read that bypasses cache freshness and the cached Silver schedule both show no still-open watchlist game in the local-day window (empty or status-only slate); any doubt (failed/unsupported read, e.g. a watchlist NPB club, an upcoming/unknown/kickoff-less game, a game the cache has not seen or lists differently) runs the full sync as before. `--debug` prints the per-sport decision and timing. Request counts and timings for the no-game and one-upcoming-game cases can be replayed with the `watched_today_*` scenarios of `benchmarks/baseline.py` (see [Benchmark](#benchmark-watched-today)).
- Entries are keyed by `(sport, league, team)` and stored in `config/watchlist.toml` (git-ignored; `SPORTS_ML_WATCHLIST_FILE` overrides the path). An empty list prints a hint and exits 0.
- `--watchlist` cannot be combined with `--sport`, `--team`, `--matchup`, or `--date`; `--games N` (default 1), `--include-players`, and `--offline` apply to every sport.
- Output: one chronological table across all sports (Date / Time (local), Sport, League, Matchup, Prediction, P(Away), P(Home); a P(Draw) column appears only when a soccer/NPB row has draws; `--verbose` adds expected score). Per-sport extras (`--include-players` Stage 2 tables, `--show-warnings`, football QB cards) print after it. Predictions come from the same `predict_team_next_games` calls and ledger appends as `predict --sport X --team Y --games N`.
- Relay `SKIPPED` rows to the user: `NO_UPCOMING_GAME`, `NO_TRAINED_ARTIFACTS` (train that sport, [section 2](#2-build-features--train-models)), or `SOURCE_UNAVAILABLE` (re-run ingestion, [section 1](#1-ingest-data)). The exit code is non-zero only when every watchlist team failed.

See the [README](../README.md) for full watchlist and concurrency-control details.

### 3.7 Player impact report

Use the current-season player-impact ledger to rank eligible players by model sensitivity:

```bash
uv run sports-ml player-report --sport hockey --position F
uv run sports-ml player-report --sport hockey --position D --team BOS
uv run sports-ml player-report --sport soccer --position FWD --team ARS
uv run sports-ml player-report --sport baseball --position P --team LAD
uv run sports-ml player-report --sport football --position QB --team BUF
```

`--sport` and `--position` are required. `--team` is optional. Position values are
sport-specific: hockey `F`, `D`, `G`; soccer `GKP`, `DEF`, `MID`, `FWD`; baseball `P`,
`C`, `INF`, `OF`, `DH`; and football `QB`, `RB`, `WR`, `TE`.

The command reads only a saved pregame snapshot at
`data/predictions/<sport>_player_report_snapshots.parquet`. Eligible rows require both the
saved Stage 1 team win probability and the same model input with the player replaced by the
sport/position replacement baseline. Missing snapshots or replacement probabilities are
excluded and counted in the output; they are never filled from post-game box scores.
Historical replacement baselines must be built only from prior eligible pregame data and
preserve each sport's season-boundary/cold-start shrinkage. Confirmed versus projected
pregame availability is shown where it is stored.

Output ranks players by average percentage-point change (`pregame probability minus
replacement probability`) and includes team and eligible appearance count. This is **model
sensitivity**, not a causal estimate of player value, and it is not a replacement for existing
player-stat projections or metrics.

<a id="benchmark-watched-today"></a>
**Benchmark (`--today` sync avoidance).** Per sport, the old path always ran the full current-season sync (hockey: schedule week + 15 days of schedules + reconciliation; soccer: FPL/Football-Data/Understat feeds + reconciliation; baseball: MLB season + NPB calendar + reconciliation; football: nflverse assets, odds, weather, forecasts). The new path costs one fresh schedule request per sport (cache freshness bypassed) (hockey 1 request, soccer 2 FPL requests with the 1-hour bootstrap cache, baseball 1 MLB request, football 1 `games.csv` download) and then either skips the sync (empty/status-only slate: no predictor load, no Silver/Gold writes, so ~1 request instead of a full sync) or runs the unchanged full sync (one-upcoming-game sport: the same work plus the one schedule request). The offline regression tests (`tests/core/watchlist/test_watchlist_discovery.py`) assert exactly that: an inactive sport records 0 sync calls and 0 predictor loads, an active sport records 1 sync, and outputs/ledger writes match the no-discovery baseline. Wall-clock numbers depend on cache state, data size, providers and parallelism, so measure them on your lakehouse with the isolated-copy harness (each run starts from a fresh copy, with provider replay):

```bash
uv run python benchmarks/baseline.py --scenarios watched_today_hockey_soccer_replay watched_today_hockey_soccer_replay_seq --runs 5 --output /tmp/after.json
uv run python benchmarks/baseline.py --code-root <worktree of origin/main> --scenarios watched_today_hockey_soccer_replay_seq --runs 5 --output /tmp/before.json
```

Compare `median_elapsed_s` and the per-host request counts for a day with no watched games and a day with one.

Measured result (2026-12-04, hockey + soccer ARS, lakehouse from `ingest --from-year 2000` and trained with `refresh`, 150 ms replayed latency, 3 runs each, fresh lakehouse copy per run). Output hash, Silver fingerprint and (for the active case) the hockey prediction ledger fingerprint are identical before and after:

| Scenario | `origin/main` | This change |
| --- | --- | --- |
| No watched game today (hockey COL + soccer ARS) | 44.5 s, 5 requests | 2.5 s, 2 requests |
| Hockey NYI plays later today + idle soccer ARS (full prediction, ledger write) | 61.7 s, 7 requests | 58.9 s, 6 requests |

In the active case the hockey sync, feature build and prediction still run unchanged (about 55 s of the total, dominated by hockey); only the idle soccer sync (Understat requests, reconciliation) disappears, and one extra schedule request is made per sport, so the gain is modest because soccer runs concurrently with hockey. (`origin/main` also requested 3 unreplayable Understat URLs.) Baseball and football are not covered by the replay scenarios; an on-demand run with a real watchlist (hockey COL/TOR, football BUF/DEN, MLB TOR, no games today, live providers) took 4.1 s on this change, with every sport reporting `slate confirmed ... skipping full sync`. Live providers (no replay), real watchlist (hockey COL/TOR/SJS, football BUF/DEN, MLB TOR) with SJS @ NYI later the same day, one run each on identical fresh lakehouse copies, `--debug`: `origin/main` 65.6 s (hockey sync 51 s, baseball 44 s, football 11 s, concurrent), this change 43.2 s (hockey schedule check 0.2 s then the unchanged 31 s hockey sync; football and baseball `slate confirmed ... skipping full sync` in about 1 s). The printed table and the ledger row (apart from its timestamp) are identical; peak memory 2.1 GB to 1.4 GB. Single runs with live provider variance, so treat the seconds as indicative. Target derived from the baseline: an idle or status-only sport costs at most one schedule request and a few seconds (met: 0.6-1.4 s per sport), and an active sport costs its previous full sync plus that one request (met). Replay latency is simulated, so absolute times will differ on live providers.

---

## 4. Evaluate & Score

Two complementary views of model quality: a walk-forward historical backtest and an audit of live recorded predictions.

### 4.1 Walk-forward backtest (`sports-ml backtest`)

Simulates training and out-of-sample prediction across chronological folds (`gbdt_train_max_time < calibrator_min_time <= calibrator_max_time < val_min_time`) without touching live network APIs.

- `--stage 1`: Stage 1 calibrated win probabilities against Home Win-Rate, Coin-Flip (`0.50`), and Elo baselines.
- `--stage all` (or `--stage 2`): Stage 1 benchmarks plus Stage 2 skater point projection MAE.
- `--splits N`: number of walk-forward folds.

```bash
# Backtest Stage 1 and Stage 2 across walk-forward splits (Hockey or Soccer)
uv run sports-ml backtest --sport hockey --stage all --splits 3
uv run sports-ml backtest --sport soccer --stage all --splits 3
```

### 4.2 Live ledger audit (`sports-ml score-predictions`)

Joins the append-only ledger (`data/predictions/hockey_predictions.parquet` or `soccer_predictions.parquet`) against subsequently completed `FINAL` games in Silver tables. Sync completed games first if needed:

```bash
uv run sports-ml ingest --sport hockey --current-season
uv run sports-ml ingest --sport soccer --current-season

uv run sports-ml score-predictions --sport hockey
uv run sports-ml score-predictions --sport soccer
```

### 4.3 Metrics to report

- **Log Loss** and **Brier Score** (lower is better; state whether the model beats the Home Win-Rate and Coin-Flip baselines); soccer also reports Ranked Probability Score (RPS).
- **Expected Calibration Error (ECE):** how closely predicted probabilities match empirical frequencies.
- **Accuracy** and, with `--stage all`, **Stage 2 skater points MAE**.

### 4.4 NFL football (`--sport football`)

```bash
uv run sports-ml backtest --sport football --stage all --splits 2   # Stage 1 walk-forward + Stage 2 holdout MAE
uv run sports-ml score-predictions --sport football
```

To filter the live ledger audit, pass a team code or name supported by the selected sport:

```bash
uv run sports-ml score-predictions --sport hockey --team TOR
uv run sports-ml score-predictions --sport baseball --team NYY --last-games 10
uv run sports-ml score-predictions --sport soccer --team Arsenal --last-games 5
uv run sports-ml score-predictions --sport football --team KC
```

The short forms `-t` and `-n` are also available:

```bash
uv run sports-ml score-predictions --sport hockey -t TOR -n 5
```

`--last-games` requires `--team` and must be a positive integer. Team filtering includes both
home and away games. Selection is limited to completed final games that have both a prediction
ledger row and a final result; games without a prediction or final result are not eligible.
Doubleheaders and other repeated event IDs remain distinct games. Selected games are shown
chronologically, and the aggregate metrics are computed only over the same selected rows. If
there are fewer than the requested count, the actual eligible count is used; if no eligible games
exist, a no-data message is shown. With neither `--team` nor `--last-games`, the existing
unfiltered scoring output is unchanged.

The filtered game table follows the prediction output columns (`Date / Time (local)`, `Matchup`,
`Prediction`, `P(Away)`, `P(Home)`, and `Actual`); prediction and actual results use team codes.
For competitions with draws, the outcome is shown as `DRAW`.

- When closing odds exist, both commands also print the *De-Vigged Market Closing Line* comparison, *Fundamental vs. Market Disagreement*, *Against the Spread* (hit rate vs. the 52.38% `-110` break-even, pushes, key numbers 3/6/7/10, ROI) and *Over / Under* tables; the live ledger adds closing-line value. Report whether Stage 1 beats the market; the market never enters training.
- `--splits N` holds out the newest `N` seasons: Stage 1 uses expanding, week-aligned season folds (ties excluded from probability metrics); Stage 2 reports position-level MAE (QB attempts/yards, RB carries/yards, WR/TE targets/yards) against a position-mean baseline.
- `score-predictions` joins `football_predictions.parquet` to completed Silver games (log loss, Brier, accuracy vs. home-rate/coin-flip baselines, market-edge report when odds exist) and the player ledger to `player_game_logs` for projection MAE.

---

## 5. Developer & Audit Commands

```bash
uv run sports-ml check-sources --sport hockey   # live connectivity + schema contracts
uv run sports-ml features build --sport hockey  # recompute Gold features locally, no network
uv run sports-ml compact-cache                  # compact/deduplicate raw caches in place (.csv.gz / .json.gz)
```
