---
name: audit
description: Deep correctness review of one mdwater module or physics topic (e.g. ion tracking, MSD decomposition, NPT handling, wires) producing reproduced findings and fix specs, without fixing anything. Use when asked to audit, review or check the correctness of a part of the analysis.
argument-hint: "<module or topic>"
---

# Audit: $ARGUMENTS

No source edits in this workflow. Output goes to `docs/FINDINGS.md` and `docs/repro/`.

1. Scope: from `docs/MODULES.md`, `docs/ARCHITECTURE.md` and `docs/generated/CALL_GRAPH.md`,
   list the functions in scope, their callers (drivers whose numbers they feed) and the
   existing FINDINGS entries for them. Skip what FINDINGS already covers unless re-checking.
2. Read the in-scope code fully. For each function ask: what physical quantity must be
   conserved or what limiting case must hold (displacement conservation, D_total
   invariance, unit conversions, per-frame box under NPT, chunk/gap boundaries, index
   spaces, -1 handling, censoring)? Write down the check before running it.
3. Reproduce: for every suspected defect write `docs/repro/F<next>_<slug>.py` (runs from the
   repo root, `sys.path` to `refactor/`): a minimal hand-checkable case first, then the
   effect size on realistic or real data (read-only). Save output to the matching `.out`.
   Label each item **reproduced** (script shows it), **static** (inspection only) or
   **latent** (real but no effect on existing results). Never overstate: give magnitudes
   with the case they apply to.
4. For each finding add to `docs/FINDINGS.md`: ID, severity (A changes a thesis number /
   B wrong in a realistic case / C hygiene), location, defect, evidence, what it changes,
   fix spec, physics-grounded regression test. Add things checked and found correct to the
   "Checked and found correct" list.
5. Update `docs/STATUS.md` (open items, stale results) and the MODULES pitfall column.
6. Report a ranked summary (result-changing vs cosmetic) and stop. Do not implement fixes.
