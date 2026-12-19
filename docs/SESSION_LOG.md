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

## 2026-12-19 (cont.) — F3/F4 fixes + F2–F4 output regeneration
- F3 (retro attribution in `proton_jump_analysis` via `hop_step_labels`) and F4 (per-frame box ion distance) in a819e85; 181 tests pass.
- Full re-analysis of runs 0–4 + all ensemble stages; backups in results/outputs/pre_F2_F4_fix_45ebe7e/.
- Directed wires: present 0.077→0.047 ± 0.011, length 7.9→6.4 O; compression headline −0.083 ± 0.038 Å unchanged (terminal wires identical).
- Found: old runs 1–4 ion traces predated f7e76dd; re-tracking shifts H3O+ D_tot 0.8275→0.8281 (≪ ±0.21).
- Run 0 oxygen D 0.311→0.327: old summary predated the NPT unwrap fix; runs 1–4 bit-identical. Next: F14, F5, F13.

## 2026-12-19 (cont.) — F14, F5, F13
- F14: `jackknife_diffusion` adds hop/vehicular/cross_fraction (D_x/D_total, joint leave-one-out); jump_contribution demoted
  to diagnostic, no longer pooled/reported as mechanism. Pooled hop fraction H3O+ 0.819 ± 0.069, OH- 0.557 ± 0.112.
- F5: `hbond_window_stats` (lifetime window, absent ion ≠ 0) + frame-aware `wire_lifetimes`; real effect only run_2 (85→86 events).
- F13: ion_trace.npz written without the H-bond stage (end-to-end synthetic test).
- 6 new tests (fail on pre-fix code); suite 187 passed. Re-ran per-run decomposition + ensemble aggregation.
- Next: C-level hygiene (F6–F11, F15–F19) or physics follow-ups (STATUS 7–9).

## 2026-12-19 (cont.) — user-facing docs and notebooks
- Root README: banner pointing to refactor/mdwater (legacy text kept below). REPORT.md marked historical (2026-08-01).
- refactor/README: track_continuous, §6.9.6 hbond_network, §6.9.7 ion_msd, §10 production pipeline (commands, traps,
  reading outputs), §11 audit fixes F1–F14; test table regenerated (187); notebook tour incl. 03/04.
- New notebooks/_build_mechanism_notebook.py → 04_mechanism_and_pipeline.ipynb (synthetic hand-checkable cases,
  tiny end-to-end pipeline run, real outputs if present). 03 shows hop_fraction + min_residence scan.
- 02 walkthrough asserted the pre-f7e76dd "pure water recombines at t=0" — corrected. All 4 notebooks executed clean.
- ProtonJumpResult docstring no longer calls jump_contribution a mechanism measure (F14).
