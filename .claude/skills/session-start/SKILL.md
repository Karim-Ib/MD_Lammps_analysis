---
name: session-start
description: Orient at the start of a work session on mdwater from docs/ only (no repo scan), report index drift and stale results, and propose a plan for the session goal. Use when starting work, resuming after a break, or when asked "where were we".
argument-hint: "[session goal]"
---

# Session start

Goal for this session: $ARGUMENTS

1. Run `python docs/tools/gen_index.py --check`. Note every changed file it lists.
2. Read, in this order, and nothing else yet:
   - `docs/STATUS.md` (open items, stale results)
   - the last entry of `docs/SESSION_LOG.md`
   - the sections of `docs/FINDINGS.md` / `docs/MODULES.md` that concern the goal
   - `docs/ARCHITECTURE.md` only if the goal touches data flow, I/O or a driver
3. Do NOT scan or grep the repository. Use `docs/generated/API_INDEX.md` /
   `CALL_GRAPH.md` / `IMPORTS.md` to locate symbols and impact. Open a source file only
   to verify a specific claim the plan depends on.
4. Drift: for each changed file from step 1, say which curated statements (MODULES row,
   FINDINGS entry, ARCHITECTURE contract) may now be stale. Check `git log --oneline -5`
   against the "verified against" commit at the top of the curated docs.
5. Report, briefly:
   - drift (or "none")
   - open findings relevant to the goal, with severity and status
   - a numbered plan: audit/reproduce → fix spec → implement → regression test → re-run
     stale outputs, naming files and tests
   - decisions that only the user can make (ask before acting on them)
6. Wait for the user's go-ahead before editing source code.
