---
name: implement-milestone
description: "Use when: executing a numbered milestone defined in an existing docs/roadmap.md or fully specified by the user, building its deliverables, and running the required verification gates."
argument-hint: "Milestone number from an existing roadmap, or a user-provided milestone specification"
user-invocable: true
disable-model-invocation: false
---

# Milestone Implementation Workflow

## When to Use
- When the user invokes `/implement-milestone <N>` and a current roadmap exists, or provides a self-contained milestone specification.

---

## Step-by-Step Execution Procedure

### Step 1: Load Blueprint & Target Milestone Context
1. Check whether `./docs/roadmap.md` exists. If it does, read it to identify the requested milestone (or the first milestone marked `[ ] Not Started` / `[~] In Progress`). If it does not, proceed only when the user has provided a self-contained milestone specification; otherwise stop and ask for the scope. Never infer milestone deliverables from historical versions or stale links.
2. Read the corresponding sections of `./docs/architecture.md` and `./docs/hockey-data-and-features.md` to confirm exact file paths, function signatures, Polars schemas, and mathematical formulas.
3. Register the milestone's deliverables and test tasks in `#tool:todo`.

### Step 2: Implement Deliverables Incrementally
1. Respect the strict boundary between `src/sports_ml/core/` (sport-agnostic primitives supporting NHL, MLB, and PGA) and `src/sports_ml/sports/<sport>/` (sport-specific logic). Sport-agnostic code lives in the matching `core/` subpackage (`features/`, `modeling/`, `market/`, `data/`, `watchlist/`). Any CLI change goes in `cli/commands/*.py` (parse options, dispatch via `get_plugin(sport)`), with per-sport behavior in `sports/<sport>/service.py` behind the `SportPlugin` protocol (`sports/plugin.py`); new sports register in `sports/registry.py`.
2. Add complete Python 3.11+ type annotations to all functions, methods, and classes.
3. Ensure all random seeds reference `RANDOM_SEED = 42` from `src/sports_ml/config.py`.
4. Never commit or generate untracked data files outside git-ignored paths or temporary `pytest` `tmp_path` fixtures.

### Step 3: Write Offline Unit & Anti-Leakage Tests
1. Create or update the `pytest` test modules listed under the milestone's **Verification & Acceptance Criteria** in the roadmap or user-provided specification.
2. All tests MUST run 100% offline using deterministic synthetic Polars DataFrames or local JSON/CSV fixtures.
3. For any rating, rolling, or feature module, include the **Future-Mutation Invariance Test** (see `.github/skills/leak-free-feature-audit/SKILL.md`).

### Step 4: Run the Mandatory Quality Gate
Run all four verification commands and fix any errors before proceeding:
```bash
ruff check .
ruff format --check .
mypy src tests
pytest --cov=sports_ml --cov-fail-under=90
```

### Step 5: Update the Milestone Source & Summarize
1. Use `/update-documentation` to review and update directly affected documentation, or explain why no documentation change is needed.
2. If a roadmap exists and all four checks in Step 4 exit with code `0`, edit `./docs/roadmap.md` to:
   - Mark the milestone's **Status** as `` `[x] Completed` ``.
   - Check off `- [x]` every completed deliverable and verification item in that milestone.
   If the milestone came from a user-provided specification and no roadmap exists, do not create or update a roadmap unless requested.
3. Report a concise summary of created/updated files, test coverage results, and which milestone is next. Report failed or unrun checks rather than claiming completion.
