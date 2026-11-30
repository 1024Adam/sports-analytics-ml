---
name: update-documentation
description: "Use when: completing a development task or updating documentation to identify and synchronize documentation affected by implemented behavior, interfaces, schemas, features, tests, or operational workflows."
argument-hint: "Describe the development changes or documentation to review and update..."
user-invocable: true
disable-model-invocation: false
---

# Development Documentation Update Workflow

## When to Use

- When completing a feature, bug fix, refactor, or other development task (called from
  `implement-issue` and `address-pr-comments`), review
  the changes for documentation impact before the final handoff.
- When explicitly asked to update, reconcile, or review documentation.
- A documentation change is not required when no documented behavior, contract, or workflow
  is affected; report that conclusion rather than making an unrelated edit.

## Procedure

### 1. Establish What Changed

1. Review the user's request, implementation diff, relevant call sites, tests, and existing
   documentation. Preserve unrelated work and keep documentation changes within task scope.
2. Identify changes to public behavior, CLI flags and defaults, configuration, data sources,
   schemas, feature definitions, model or evaluation behavior, operational workflows, and
   failure or fallback behavior. Distinguish implemented behavior from plans and proposals.
3. If implementation, tests, and documentation conflict, inspect the authoritative code and
   tests. Surface unresolved conflicts or unverified behavior; do not invent guarantees,
   examples, performance results, or completion status.

### 2. Update the Relevant Documents

Update existing documents where appropriate rather than creating duplicate descriptions:

- `README.md`: installation, user-facing commands and options, workflows, supported sports,
  configuration, and links to documentation or skills.
- `docs/operations.md`: the runbook for ingest, train, predict, backtest, and score commands;
  update it when CLI flags, defaults, outputs, or prerequisites of those commands change.
- `docs/architecture.md`: component boundaries, data flow, plugin interfaces, persistence,
  and cross-cutting operational behavior.
- `docs/hockey-data-and-features.md`, `docs/soccer-data-and-features.md`,
  `docs/baseball-data-and-features.md`, and `docs/football-data-and-features.md`: affected
  source contracts, schemas, transformations, and sport-specific feature definitions.
- `docs/stage1-model-training.md` and `docs/stage2-model-training.md`: affected model
  training, artifacts, inputs, and evaluation workflows.
- Relevant existing feature plans, `CONTRIBUTING.md` (gate commands live only there), or skill files:
  update only when the change directly affects their contents. Check that a file exists before
  relying on it; if it is ignored by Git, make its tracking status clear in the handoff.

For affected pregame features and predictions, describe the actual temporal boundary,
available lineup or starter information, and cold-start or season-boundary behavior where
relevant. Do not describe post-event data as available before the event.

Document actual names, defaults, output shapes, prerequisites, examples, compatibility
considerations, and errors or warnings when they change. Use relative links between Markdown
files and follow the existing document's style. Avoid unnecessary rewrites.

### 3. Verify and Hand Off

1. Check that edited commands, paths, links, defaults, and examples match the implementation.
   Run existing documentation checks if available; otherwise use focused checks appropriate to
   the edits. Do not perform live ingestion, training, or prediction just to validate prose.
2. Preserve any development verification requirements. Report failed or unrun checks and
   partial implementation accurately; call an issue's work complete only when its acceptance
   criteria and verification have actually passed.
3. Summarize the documentation updated and verification performed. If no documentation needed
   updating, say so briefly and explain why.
