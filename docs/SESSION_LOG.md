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

## 2026-12-19 (cont.) — README neutral rewrite, water-box start question
- refactor/README + notebooks 01–04 rewritten to describe current behaviour (fc11f98): §9 "Physics
  conventions", audit table §11 and legacy/F-tag notes removed (history stays in docs/). Index regen 472422a.
- Q&A only, no code: `generate_water_box` gives a perturbed simple-cubic O grid (σ ≈ 0.16 Å) with random
  orientations; not ice-like, late-time RDF/D liquid. Ions are seeded into it at t = 0 at 0 K → start-up
  bias on recombination times suspected, not measured. Recorded under FINDINGS P1 / STATUS 9 with checks.
- Tests: 187 passed. gen_index: no changes. Findings opened/fixed: none (P1 extended).
- Branch now feature/visuals with user's docs/VIZ_SPEC.md staged (not touched).
- Next: P1 early-time checks on runs 0–4, or VIZ_SPEC implementation, or C-level hygiene.

## 2026-12-19 (cont.) — VIZ_SPEC phase 0
- Spec checked against code: F20 numbers match exactly; F22 confirmed from code (lowest-index ion); F21 matches
  (no repro script in repo → recorded as static). No contradiction.
- F20 reproduced (`docs/repro/F20_hma_startup_bias.py`, pre-fix `.472422a.out`) and fixed: `hull_moving_average`
  masks the first (window−1)+(root−1) outputs. Tests `test_hma_constant_input_is_exact`, `test_hma_linear_input_has_fixed_lag`
  (8 of 9 cases fail on 472422a). F21/F22 entered in FINDINGS, not patched.
- STATUS item 5 links VIZ_SPEC with phases 0–5; HMA-smoothed H-bond figures of runs 0–4 listed as stale (figures only).
- Tests: 196 passed. Next: VIZ_SPEC phase 1 (open points §12 first: D11–D14, \textwidth, smoothing default).

## 2026-12-19 (cont.) — VIZ_SPEC phase 1
- Decisions (Leon): defaults D11–D14 confirmed; \textwidth unknown (A4 article) -> keep 6.5 in, scale in LaTeX; HMA stays default.
- New `mdwater/viz/style.py` (THESIS/SLIDES PlotStyle, rc_context only, reserved Okabe-Ito colours validated, mathtext
  labels, save_figure: thesis = PDF + PNG) and `viz/plots.py` (15 restyled + 13 moved driver figures, common **opts,
  legend_loc incl. outside/below/none). `plotting.py` = re-export + 3D helpers. `--plot-style` on every 2D driver.
- Wire-compression run figure: twin y-axis split into separate panels (no dual axis).
- Data identity: all 10 drivers re-run before/after with savefig patched to record every plotted array (scratch
  harness); 25/25 figures preserve all arrays; extras = empty legend proxies + one t=0 marker. Figures reviewed by eye.
- Tests: 260 passed (new tests/test_viz_plots.py: glyphs in both presets, rcParams restored, options, save formats,
  import mdwater stays matplotlib-free). All 4 notebooks execute clean.
- New results/replot_run.py (2D figures from a run folder's files; test). Regenerated all ensemble + run 0-4 figures;
  20/20 result JSONs identical before/after. Next: user reviews figures; phase 2 (scene.py).

## 2026-12-19 (cont.) — VIZ_SPEC phase 2 (scene)
- Leon approved the 6 open points (re-seed per cut, nearest-placed fallback, all ion oxygens, bonds among
  displayed only, `shell` array, chunked stride-1 lookback, wrapped whole box).
- New `viz/scene.py` (Scene, save/load, load_ion_trace, display set, PBC placement, clip windows) and
  `results/build_scene.py` (clip / snapshot); `observables.hbond_network.wire_episodes` (last_wire_episode wraps it).
- Tests: 278 passed (17 new in test_viz_scene.py; geometry tests fail when wrapped positions are drawn).
- Real run 0 clip: 888 frames, drawn H-bonds = minimum-image O-O (6849/6849), wires identical to
  per_link_series on 788/788 frames. ARCHITECTURE §5.5 documents the scene file. F21/F22 regression tests named.
- Next: phase 3 (PyVista snapshot + N=1 clip, reviewed by eye). Note: at 2.85 A shells are sparse (snapshot
  around one bulk oxygen: 2 O) -- consider shells=2 or the faint 3.5 A option in the render config.

## 2026-12-19 (cont.) — VIZ_SPEC phase 3 (PyVista), awaiting review
- Installed pyvista 0.46.5 / vtk 9.5.2 / imageio / imageio-ffmpeg (extra `viz3d`); Leon approved gold = wire-bond H,
  shells 2 for the first look, vdW scale 0.3, auto camera perpendicular to the wire.
- New viz/render_config.py, viz/render_geometry.py (numpy-only conventions), viz/backends/pyvista.py, results/render_scene.py;
  constants.VDW_RADIUS_{O,H} (Bondi 1964). Tests: 289 passed (11 new incl. off-screen smoke test).
- Run 0 (scene --shells 2: 31 O, 62 H): snapshots at -50/-0.5 fs and the N=1 clip (888 frames, 29.6 s, 11 min render)
  in the scratchpad. Post-recombination frames show no ions/wire as required.
- Next: Leon reviews the look; then phase 4 (delete old 3D code, drop 3D output from run_full_analysis).
- Review round 1 (Leon): one shell, stride 2, legend under the time label. Legend = 2D dots + black labels
  (VTK's legend box colours the text). Found while checking frames: wire links at the criterion edge faded to
  invisible (run 0, -294 fs: 2.827 A / 150.6 deg -> opacity 0.02); fixed, wire links never fade
  (test_wire_links_are_never_faded). Clip re-rendered (445 frames, 14.8 s). Tests 291 passed.
- VIZ_SPEC phase 4 (Leon approved all 5 points): old 3D code removed (plotting.py 3D functions + helpers,
  results/visualize_recombination.py, 6 smoke tests); run_full_analysis writes no 3D output (anim_frames
  sampling, extra transition_state_structure calls, --hbond-anim-stride also in run_ensemble, summary key
  anim_frames removed). Slice check (3000 frames, run 2): CSVs, ion_trace.npz, all summary.json values
  identical; 9/9 2D figures identical data. Tutorial 11c/12a/12c now build/render scenes (executed, no
  errors). 20 old 3D files deleted from the five current run folders. F21/F22 closed. Tests 285 passed.
- Phase 5 (Blender) dropped by Leon: no external programs; PyVista only. PyVista polish: mesh resolution
  scales with image height, trimmed stills re-rendered to the exact width (3900 px at 600 dpi), legend
  dot/line marks + mathtext labels (DejaVu Sans), overlay font scales with height, orthographic option,
  quiet VTK, transparent-background test; SSAO default off (crescent artefact inside halos). Shadows and
  depth peeling tested, rejected. Tests 290 passed.
- Usage docs: README 10.2 build/render commands with real run-folder paths ("scenes after analysis; no
  default output location"), render-config JSON example; tutorial 11c gains a render-config cell
  (orthographic + key, saved JSON); notebook 04 pipeline diagram gains the build_scene/render_scene step.
  render_scene now errors on a missing --config file (was: silent fallback to defaults). Notebooks 01/02/04 executed, no errors.

## 2026-12-19 (cont.) — session end: phase 4, Blender dropped, PyVista polish
- Goal: finish VIZ_SPEC. Phase 4 done (old 3D code/outputs removed, F21/F22 closed); phase 5 (Blender)
  dropped by Leon (no external programs); PyVista polish instead (details in the bullets above).
- Usage documented: README 10.2 commands with run-folder paths, tutorial 11c render-config cell,
  notebook 04 pipeline step; render_scene rejects a missing --config. All 4 notebooks run without errors.
- Tests: 290 passed. F20 repro re-run: identical to recorded post-fix output. No new findings
  (render bugs found this session were in uncommitted new code: wire-link fading, config fallback).
- Uncommitted: everything since 472422a (viz package, drivers, notebooks, docs).
- Next: commit; tonight's full re-run WITHOUT --hbond-anim-stride; then scenes per run and the hero-figure
  choice; afterwards STATUS items 6-9.

## 2026-12-20 — full re-run at 04a85df and per-run scenes
- Re-ran per-run stages for runs 0–4 (HDF5 mirrors reused; 24–37 min each) and every ensemble stage
  (README 10.2). Old outputs archived in results/outputs/pre_rerun_04a85df/.
- Compared every JSON value, CSV and npz with the archive: identical except the F5 change (run 2 wire
  events 85→86, lifetime 43.41→42.91 frames; ensemble lifetime 37.18±3.81→37.05±3.74) and the
  anim_frames → sampled_frames_after_end key swap. (A first comparison pass skipped keys containing
  "time"; caught and redone with exact-key skips.)
- Scenes in each run's scenes/: last-wire clips runs 0–3 (286–888 frames, 1 shell), MP4 stride 2 and
  600 dpi stills at −50 fs (run 1 also −30 fs: wire gap −69..−43 fs); run 4 snapshot at the closest
  ion approach (frame 101981, 4.27 Å). No code changed; tests not re-run.
- Next: hero-figure choice; STATUS items 6–9.

## 2026-12-20 — recombination direction and proton flip order (Figures 1–4)
- Goal: quantify who closes the gap at recombination (H3O+ vs OH-), then the order of the final flips.
- New: observables/recombination_approach.py (Shapley split of Δd into hop/vehicular per ion, hop
  events vs isotropic null), observables/proton_transfer.py (link δ, committed flips, charge ladder,
  order class, clean reference wire, first-flip null); drivers recombination_direction,
  final_transfer_order, transient_transfer_order; plots for all four figures. Outputs in ensemble/.
- Results (suspected, n small): H3O+ share of Δd 0.43–0.70 (5 ps); final transfers backward (OH- end
  first) 3/3, concerted (<3 fs), p = 0.25. Transient episodes (697): interior link never first;
  attempts start at the H3O+ end 0.81±0.07 but commit 0.15±0.07 vs 0.46±0.10 at the OH- end.
- Phase A JSON byte-identical after the reference-wire refactor. Tests: 323 passed. No findings opened/fixed.
- Notebook 04: all figures now via mdwater.viz.plots; new §8 gallery covers the 24 plot functions no
  notebook showed (real outputs; 3 HDF5-only ones on stamped synthetic input). Executes without errors.
- Uncommitted: all of the above. Next: commit; more runs would test the OH--end commit result.

## 2026-12-20 — ion presolvation and capture radius (Figures 5–9); F23 opened
- Goal: what decides a transfer (presolvation of both sides, proton sharing) and where recombination
  becomes irreversible (committor over wire episodes). Docs: dev-data note, production setup to-dos
  (2048 molecules, Yeh–Hummer, viscosity, seeding spread), results/ layout polish (STATUS 8, 11).
- New: observables/solvation.py (literature sources in the docstring and README), stats.jackknife_ratio,
  recombination_approach.committor_by_minimum, drivers ion_solvation (runs + ensemble) and capture_radius,
  5 plot functions, notebook 04 §9; Phase B JSON gains first_cross_frame/ref_oxygens/ref_protons.
- Results: presolvation reproduced for hops (H3O+ water 0.876±0.013 vs 0.633±0.009; OH- non-hyper
  0.632±0.033 vs 0.179±0.024); not supported as the cause of the OH--end commit result (0/6 vs 4/7);
  capture suspected between 2 links (0.33–0.57) and contact (0.8–1.0), ~4–4.5 Å.
- F23 opened (A, reproduced): H-bond angle 150° stricter than Luzar–Chandler (−19 % bonds); decision pending.
- Tests: 365 passed. Notebook 04 executes without errors (53 cells).
- Uncommitted: all of the above. Next: decide F23; commit; cutoff sensitivity of the capture radius.

## 2026-12-21 — ion rotational dynamics (entry added 2026-12-23 from STATUS 6c)
- New: `observables/ion_rotation.py`, `results/ion_rotation.py`, Figures 10–11, notebook 04 §10; F24 opened and fixed
  for the ions (D_r from correlation times). Results and later corrections in STATUS 6c.

## 2026-12-23 — independent review, F23 + F25–F31, rendering, full re-run
- Goal: check the physics of the earlier work, fix what was found, check citations, rendering and box generator, re-run.
- Fixed: F23 (exact Luzar–Chandler, Leon), F18, F25–F30; F31 (inputs now 0.90 g/cm³, ions 8–15 Å apart; Leon). Repros in `docs/repro/`.
- Results: compression −0.110 ± 0.075 Å, no longer significant (3-oxygen baseline = 4 wire events); OH--end commit
  result weaker (p 0.020 → 0.11); presolvation of new hops confirmed; jump model fails τ_1 of H3O+ at 500 fs.
- Citations corrected (Calio JACS 2021, Liu JCP 157, Hassanali, masses). Not verifiable (paywall): Carpenter ± 0.5 ps,
  Wilkins eqs. 2/S12. Not looked up: Kämmerer, Laage & Hynes, Ivanov, Bondi, Hull, von Bülow, arXiv:2308.15319.
- Rendering: tubes end on atom surfaces, depth peeling, back-face culling. Box generator: tilted cells rejected.
- Water D depends on the fit window (0.313 → 0.305 for later windows); ± 0.0006 is run-to-run scatter only (F30).
- Old outputs: `results/outputs_archive_20261223_dha150/`. Tests: 408 passed. Notebooks 01–04 run without errors.
- Uncommitted: all of the above. Next: commit; hero figure is Leon's open choice.
