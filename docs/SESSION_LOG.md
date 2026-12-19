verified against f7e76dd, 2026-12-19

# Session log (append-only, ≤ 15 lines per session)

## 2026-12-19 — documentation bootstrap + audit (phases 1–2)
- Added `docs/tools/gen_index.py` (stdlib/ast, deterministic) → `docs/generated/` (API_INDEX, CALL_GRAPH, IMPORTS, manifest).
- Fixed generator mis-resolutions: `np.load`/`.ndim`/`args.species` heuristic false edges; properties now tracked.
- Full read of refactor/mdwater + run_full_analysis + decompose_ion_msd; targeted read of other drivers.
- Tests: 167 passed. Wrote ARCHITECTURE, MODULES, FINDINGS (F1–F19, P1), STATUS, README; repro scripts in docs/repro/.
- Key results: F1 (A) ion-MSD split leaks displacement for mr>1 (real data: D_tot +0.8 % at mr=20, published
  D_cross −0.086 is labelling-dependent, ≈ −0.06 conserving); F2 (A) undirected wire (mid-lifetime pooled 17.3 % → 13.4 %, runs 1–3 mostly not relay paths).
- .gitignore: stopped ignoring docs/ and .claude/ (settings.local.json still ignored).
- No source code changed.
- Phase 3: user decided F1 = retro labelling, F2 = directed wire (recorded in FINDINGS/STATUS/CLAUDE.md).
- Added CLAUDE.md, hooks in .claude/settings.json (SessionStart --check, Stop --quiet; tested with a touched source),
  skills session-start / session-end / reindex / audit. Next: implement F1 + F2 fixes with regression tests.
- Implemented F1 (retro `hop_step_labels` + conserving `_cumulative_split`) and F2 (`connecting_wire` directed default)
  + provenance keys; 10 new/rewritten regression tests (fail on f7e76dd); suite 177 passed. Outputs not regenerated.
- Committed 3c69ae5 (docs/workflow) + 45ebe7e (F1/F2); regenerated decomposition outputs: H3O+ D_cross −0.0863 → −0.0585 ± 0.0792.
