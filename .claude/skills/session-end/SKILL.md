---
name: session-end
description: Close a work session on mdwater - run tests, rebuild the index, update STATUS/MODULES/FINDINGS, append SESSION_LOG, show the doc diff. Does not commit.
disable-model-invocation: true
---

# Session end

1. Tests: `cd refactor && python -m pytest -q`. Report pass/fail counts verbatim; if anything
   fails, show the failure and stop before touching docs.
2. Rebuild the index: `python docs/tools/gen_index.py`. Note changed generated files.
3. From `git diff --stat` and `git status --short`, list what changed this session.
4. Update curated docs with targeted edits only (never rewrite whole files):
   - `docs/FINDINGS.md`: for each fixed finding set status to **fixed in <short commit or
     "working tree">**, name the covering regression test (`tests/<file>::<test>`), and re-run
     its `docs/repro/` script; record the new output. New findings get the next free ID with
     severity, reproduced/suspected status, fix spec and regression test.
   - `docs/MODULES.md`: pitfalls / entry points of modules that changed.
   - `docs/ARCHITECTURE.md`: only if a data contract, on-disk key or pipeline stage changed.
   - `docs/STATUS.md`: move done items, re-order open items, update the stale-results table
     (which outputs must be regenerated because of this session's changes).
   - Bump the "verified against" line only on files whose statements you re-verified.
5. Append to `docs/SESSION_LOG.md` (append-only, ≤ 15 lines): date, goal, what changed,
   tests result, findings opened/fixed, what is next.
6. Show `git diff -- docs/ CLAUDE.md` (docs only) and a short summary.
7. Do NOT commit or push. Say what is uncommitted.
