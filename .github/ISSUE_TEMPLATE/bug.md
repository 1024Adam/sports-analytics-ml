---
name: Bug report
about: Report incorrect behavior, a crash, a failing check, or a suspected data leak
title: ""
labels: bug
---

## Summary
<!-- What is wrong, in one or two sentences. -->

## Reproduction
<!-- Exact command(s), sport/league, season or date window, and whether `--offline` was used.
     Prefer a failing test or a minimal synthetic fixture over live network data. -->
```bash

```

## Expected vs. actual behavior
- **Expected:**
- **Actual:** <!-- Include the error message or traceback. -->

## Environment
<!-- Commit SHA or model version (`artifacts/<sport>/latest/metadata.json`), Python version, OS. -->

## Leakage impact
<!-- Could this bug let future or post-event information into pre-game features, ratings,
     splits, or calibration? Answer yes/no/unknown and explain. -->

## Acceptance criteria
- [ ] A regression test fails before the fix and passes after it.
