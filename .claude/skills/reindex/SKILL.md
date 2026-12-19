---
name: reindex
description: Full re-verification of the mdwater documentation - re-read the code, verify every curated statement, re-run all repro scripts, bump verified-against lines.
disable-model-invocation: true
---

# Reindex (full documentation re-verification)

Expensive: this is the one workflow that reads the whole package.

1. `python docs/tools/gen_index.py` and `cd refactor && python -m pytest -q`; record both results.
2. Read every module in `refactor/mdwater/` fully, plus `results/run_full_analysis.py` and
   `results/decompose_ion_msd.py`; other drivers via docstring + the parts the docs cite.
3. Verify every statement in `docs/ARCHITECTURE.md`, `docs/MODULES.md`, `docs/FINDINGS.md`,
   `docs/STATUS.md` against the code:
   - shapes, units, index conventions, on-disk keys (check one real output file per contract
     where available, read-only)
   - every `file:line` reference (fix the line numbers)
   - every MODULES entry point still exists and is still used (CALL_GRAPH)
4. Re-run every `docs/repro/*.py` (with `--real` where it exists and data is reachable);
   overwrite its `.out`. A finding whose repro no longer shows the defect is marked fixed
   only if a regression test covers it; otherwise mark it "not reproduced — investigate".
5. Fix wrong statements with targeted edits; mark anything you could not verify as
   "unverified" rather than deleting or guessing it.
6. Bump the first line of each curated file to `verified against <git rev-parse --short HEAD>, <today>`.
7. Append a ≤ 15-line entry to `docs/SESSION_LOG.md`; show `git diff --stat -- docs/`.
   Do not commit.
