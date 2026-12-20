verified against a819e85, 2026-12-19

# Status

## Done (in code at f7e76dd)
- Modular `mdwater` package replacing `src/` legacy; 323 tests pass (py3.9 venv).
- Streaming dump → HDF5 and chunked production driver (`run_full_analysis.py`) that fits in RAM.
- NPT-correct unwrap and RDF bin grid (fixed 2026-07-25 per memory).
- Continuity-preserving ion tracking with chunk seeding (`track_continuous`), recombination
  that requires a prior ion, tail-commit rule, multi-origin rotational MSD, blocking curve,
  hop-ready cutoff constant, wire-cutoff scan, water-box violation count (all f7e76dd).
- Ensemble pipeline over n=608 runs 1–4 (+ pilot run_0) with jackknife errors and
  Kaplan–Meier recombination survival; wire-compression and link-resolved analyses.

## Open — suggested order
1. **F1 done** (retro, commit 45ebe7e; decomposition outputs regenerated 2026-12-19, see table below).
2. **F2, F3, F4 fixed (45ebe7e, a819e85); all outputs regenerated 2026-12-19** at a819e85
   (runs 0–4 full re-analysis + every ensemble stage). Results in the table below.
4. **F14, F5, F13 fixed** (2026-12-19). Hop fraction D_hop/D_total (runs 1–4):
   H3O+ 0.819 ± 0.069, OH- 0.557 ± 0.112. F5 changes only run_2 (wire events 85→86, lifetime 43.4→42.9
   frames); confirmed by the full re-run of 2026-12-20 (ensemble wire lifetime 37.18 ± 3.81 →
   37.05 ± 3.74 frames). F13 no output effect.
5. **Visualisation sub-package `mdwater.viz`** — spec `docs/VIZ_SPEC.md` (requirements agreed
   2026-12-19; phases and acceptance in its §10, open points in §12):
   - [x] Phase 0: F20 fix (`hull_moving_average`), FINDINGS F20–F22 — done in working tree.
   - [x] Phase 1 (working tree): `viz/style.py`, `viz/plots.py`, `plotting` shim, 13 inline driver
     figures moved, `--plot-style` on every 2D driver. Verified: all 10 drivers re-run (run 2 slice
     for `run_full_analysis`/`scan_hbond_cutoff`, real outputs for the rest); every plotted array
     of all 25 figures is unchanged; additions are legend-only proxies and one t = 0 marker.
   - [x] Phase 2 (working tree): `viz/scene.py`, `results/build_scene.py`, `wire_episodes`; 17 §11 tests.
     Decisions (Leon, 2026-12-19): re-seed placement per segment; late-joining oxygens placed next to the
     nearest placed oxygen; "ions" = every ion oxygen of the clip; H-bonds only among displayed atoms;
     new `shell` array (default 1 shell, faded); lookback grows in 2000-frame chunks at stride 1,
     an episode counts only if >= gap_merge+1 computed frames precede it; whole-box snapshot stays wrapped.
     Real run: run 0 N=1 clip (frames 46258-47146, 888 frames, 13 O, 26 H, 164 s): all 6849 drawn
     H-bonds = minimum-image O-O; wire length and per-link O-O identical to `per_link_series` on all
     788 pre-recombination frames; 100 post-recombination frames without ions or wire.
   - [x] Phase 3 (working tree; reviewed by Leon): `viz/render_config.py`, `viz/render_geometry.py`,
     `viz/backends/pyvista.py`, `results/render_scene.py`; extra `viz3d` (pyvista 0.46.5, vtk 9.5.2, imageio,
     imageio-ffmpeg installed in the venv); 13 tests incl. an off-screen smoke test. Decisions (Leon): gold =
     H of wire H-bonds; one shell, stride 2 for the clip; vdW scale 0.3; auto camera perpendicular to the
     wire; legend under the time label. Wire links never fade.
   - [x] Phase 4 (working tree): old 3D code removed from `plotting.py`, `results/visualize_recombination.py`
     deleted, `run_full_analysis` writes no 3D output (no `anim_frames` sampling, no `--hbond-anim-stride`,
     also removed from `run_ensemble`), 6 3D smoke tests removed, tutorial §11c/§12a/§12c use scenes.
     F21/F22 closed. Check on the 3000-frame run 2 slice: all CSVs, ion_trace.npz and every summary.json
     value identical, only key `anim_frames` gone; all 9 2D figures carry identical plotted data.
     The 20 old 3D files in outputs/neutral_run_0 and outputs_ensemble/neutral_run_1-4 deleted
     (smoke_5k_hbond/ and pre_* archives untouched).
   - [-] Phase 5 (Blender) dropped (Leon, 2026-12-19): no external programs in the toolchain; PyVista is the
     only 3D renderer (changes D1 of VIZ_SPEC, which is left as written).
   - [x] PyVista polish (working tree): mesh resolution from image height (round outlines at
     600 dpi); stills trimmed to the drawing and re-rendered at the exact requested width;
     legend marks by type (dot/line), mathtext labels as in the 2D figures; overlay font scales
     with image height; optional orthographic stills; VTK console warnings silenced in the driver;
     transparent background tested. SSAO now off by default (darkened atoms inside ion halos).
     Shadows and depth peeling tested and rejected (shadows recolour ions; peeling no visible gain).
   - Left from VIZ_SPEC (optional, not built): faint 3.5 A background H-bonds (§6.4), continuous
     window instead of hard cuts (§7.2). Open choices (§12): run/frame of the hero figure (after the
     re-run); 3D label font (DejaVu) vs thesis Computer Modern -- suggested: thesis stills without
     overlay, key in the LaTeX caption. Scenes built 2026-12-20 in each run's `scenes/`: last-wire
     clip (runs 0–3; MP4 stride 2 + 600 dpi still at −50 fs, run 1 also −30 fs because its wire
     is broken from −69 to −43 fs) and run 4 `snap_closest` (frame 101981, closest approach 4.27 Å).
     Hero-figure choice open.
6. **Recombination direction (working tree, 2026-12-20).** `results/recombination_direction.py`:
   Figure 1 gap-closing split per recombining run, Figure 2 hop rate / direction vs ion distance
   (outputs in ensemble/). Final transfer: `results/final_transfer_order.py` (Figure 3, frozen
   wire, per-link delta flips). Runs 0, 1, 3 (2 links): backward (OH- end first), spreads
   0.7 / 2.5 / 0.6 fs, all concerted (< 10 fs), same order at delta0 0.15/0.25/0.35 A; run 2:
   1 link, one failed excursion (~13 fs, not held) before the final flip.
   Phase B (`results/transient_transfer_order.py`, Figure 4; 697 transient episodes, 51 without
   a clean reference, 157 with a proton leaving the set): an interior link never starts (0/14
   committed, 0/68 zero crossings; uniform null 0.66). First committed flip H3O+ end 8 / OH-
   end 6 (0.57 / 0.43 +/- 0.21). Attempts (first zero crossing) start at the H3O+ end
   0.81 +/- 0.07 but commit 0.15 +/- 0.07 of the time vs 0.46 +/- 0.10 at the OH- end
   (~2.4 sigma; 8 of 13 OH-end attempts from run 4). Suspected, not established: OH--end
   attempts are rarer but more decisive, consistent with 3/3 final transfers starting there.
6b. **Ion solvation / presolvation and capture radius (working tree, 2026-12-20).**
   `results/ion_solvation.py` (Figures 5–8, every frame of runs 0–4 at D–H···A ≥ 150° and 135°)
   and `results/capture_radius.py` (Figure 9). Values at 150° [135°], jackknife over runs:
   - Reproduced: H3O+ hops: receiving water accepts nothing else 0.876 ± 0.013 vs all frames
     0.633 ± 0.009 [0.785 vs 0.478]; OH- hops: OH- not hypercoordinated (≤ 3 accepted)
     0.632 ± 0.033 vs 0.179 ± 0.024 [0.457 vs 0.085]; donating water 0.40 ± 0.03 vs 0.31 ± 0.01.
     The partner state holds over the whole 100 fs before the hop (selection, not a last-fs switch).
   - Not supported (suspected opposite, n = 6/7): "OH--end attempts commit because the OH- is
     presolvated" — committed OH--end attempts 0/6 non-hypercoordinated vs failed 4/7.
     Suspected: committed H3O+-end attempts 8/8 with a presolvated water vs 0.745 ± 0.022 (47).
   - Proton sharing |δ| < 0.1 Å: H3O+ 0.126 ± 0.005, OH- 0.016 ± 0.001 (sweep 0.05/0.1/0.2 Å; no
     literature threshold); H3O+ 0.3–0.56 below 3.5 Å ion distance.
   - Capture (suspected, 4 recombinations, 2.85 Å wires): P(recombine | ≤ 1 link) 4/5 = 0.80 ± 0.19
     (4/4 merging gaps ≤ 12.5–30 fs); ≤ 2 links 0.33 ± 0.13 (0.57 merged); ≤ 3 links ≤ 0.10;
     ion O–O ≤ 4 Å 0.8–1.0, ≤ 4.5 Å 0.44–0.67. Point of no return between one bridging water and
     direct contact. No cutoff sensitivity (needs a wire re-run from HDF5); no Eigen reference
     drawn (reaction distance not verified in the literature).
7. C-level hygiene: F6, F7, F8, F9, F10, F11, F15–F19.
7b. **Open decision F23 (A):** H-bond angle D–H···A ≥ 150° is stricter than the cited
   Luzar–Chandler criterion (−19 % H-bonds per molecule on run 1). Implement the exact LC angle
   (re-run every H-bond stage) or keep it and correct the naming. Affects wires, cluster sizes,
   shell counts; effect on wire/compression results not measured.
8. Physics follow-ups not started: Yeh–Hummer finite-size correction for D; continuous charge
   coordinate (mCEC) for the decomposition.
   Data note (Leon, 2026-12-20): runs 0–4 are test/development data. Production = a few hundred
   new runs from scratch once cluster access returns; Leon raises small-n limits at write-up time.
   **Production-run setup — postponed until cluster access (discussed 2026-12-20, no code):**
   - System size: plan is ~2048 H2O (L ~ 40.8 A at 0.90 g/cm3 vs 27.2 A for 608). The hydrodynamic
     Yeh–Hummer error scales as 1/L, so it only drops to 0.67x (rough estimate ~7-10 % of D_water
     vs ~10-15 %, assuming T ~ 300 K and experimental eta; not computed). D still needs correcting.
     2048 mainly helps ion-image isolation, dilution (~0.024 vs ~0.08 M) and max ion separation
     (20.4 vs 13.6 A). Cost ~3.4x per step, plus longer runs if the ions are seeded further apart.
   - Viscosity for Yeh–Hummer (D_inf = D_PBC + 2.837297 kT / (6 pi eta L)): eta must be the NNP's own.
     Write `pxy pxz pyz` in thermo every few fs (Green–Kubo); cheap, and impossible to recover later.
     Check whether runs 0–4 already write them.
   - Optional second box size (matching 608 batch, same protocol): 1/L extrapolation
     D_inf = 3 D_2048 - 2 D_608 (errors amplified ~3.6x); a cross-check against eta-based correction.
   - Decide: second size yes/no; run length at 2048 (depends on initial ion separation).
   - Reporting plan: correct water D and D_veh; for ion D_total report raw and veh-only-corrected
     (Grotthuss hops are not hydrodynamic). Recombination finite-size effects: limitation, no formula.
   - Seeding: spread the initial ion separations deliberately over a range (already planned by
     Leon) instead of one value, so recombination time vs initial separation (mean first-passage
     time, Debye–Smoluchowski comparison with measured D+ and D-) can be tested.
   - Ties to item 9 (density) and item 10 (P1 start-up protocol): settle all three together.
9. Open decision: `generate_ion_inputs_n608.py` defaults to 0.997 g/cm³ while production runs
   equilibrate at ~0.90 (NNP property; memory "production-state-point"). New inputs at 0.997
   are a different state point and must not be pooled with runs 0–4 unless decided.
10. Protocol note P1: runs start at 0 K from an unrelaxed perturbed-simple-cubic box with the ions
   already seeded; start-up bias on recombination times is suspected, not measured. Next: density
   and windowed RDF/S(k) over the first ~10 ps of runs 0–4; for new runs pre-equilibrate pure
   water 50–100 ps and seed into snapshots (FINDINGS P1).
11. Final polish (after the analysis work is done; user dislikes the current layout, 2026-12-20):
   `refactor/results/` mixes driver code (`results.X` modules) with the gitignored outputs
   (`outputs/`, `outputs_ensemble/`). Planned split: drivers → `refactor/drivers/` (or `scripts/`),
   outputs → `refactor/outputs/`. Touches every `import results.…` (notebooks + `_build_*.py`,
   tests), the drivers' default output paths, the commands in CLAUDE.md/README/ARCHITECTURE and
   the index. Move existing outputs on disk too, otherwise stages re-run (incl. the 12 GB HDF5).

## Stale results
None from code changes. `transient_transfer_order.json` re-run 2026-12-20 (working tree) to add
`first_cross_frame`, `ref_oxygens`, `ref_protons`: summary and all 697 episodes otherwise identical.
New outputs (working tree): runs 0–4 `solvation.npz`, ensemble `ion_solvation.*`, `capture_radius.*`.
If F23 is resolved by changing the angle, every H-bond stage, wire, compression, Phase A/B,
ion_solvation and capture_radius output becomes stale.
Full re-run 2026-12-20 at 04a85df (runs 0–4 per-run stages + every ensemble stage; previous
outputs in `results/outputs/pre_rerun_04a85df/`). Every JSON value, CSV and npz compared with that
archive: identical except the expected F5 change (run 2 wire events 85→86, lifetime 43.41→42.91
frames; ensemble lifetime 37.18±3.81→37.05±3.74) and the summary key `anim_frames` → removed,
`sampled_frames_after_end` added. summary.md no longer lists 3D HTML files.
Earlier history (all regenerated 2026-12-19 at a819e85; pre-fix copies in
`results/outputs/pre_F2_F4_fix_45ebe7e/` and `pre_F1_fix_f7e76dd/`, kept outside `outputs_ensemble/`
because the aggregator globs recursively). The old run 0 `recomb_window.json` (archive only) came from the removed `visualize_recombination`; scenes replace it.
Figures regenerated 2026-12-19 in the phase-1 style (thesis: PNG + PDF): ensemble/ and runs 0–4
(per-run 2D figures via `results.replot_run`, msd_decomp_* and compression/ re-run). All 20 result
JSONs compared before/after: identical. The F20 startup dip is gone from the HMA curves. Only the
3D output was removed from the per-run driver (VIZ_SPEC phase 4); the existing runs' `summary.md`
listed the deleted HTML files until the 2026-12-20 re-run.

## Regenerated results (2026-12-19, a819e85; ensemble = runs 1–4, jackknife)
| quantity | before | after |
|---|---|---|
| wire_present_fraction | 0.077 ± 0.011 | 0.047 ± 0.011 (F2) |
| mean wire length (O) | 7.9 ± 0.8 | 6.4 ± 0.5 |
| mean wire lifetime (frames) | 28 ± 3 | 37 ± 4 |
| ensemble compression deepest residual | −0.083 ± 0.038 Å at −50 fs | unchanged (terminal wire identical in every run) |
| link-resolved frac_compressed last bin | 0.85 ± 0.05 | unchanged |
| proton position windows | d_OH/d_HO/d_OO | ≤ 0.002 Å change; `oriented` = 1 by construction |
| h3o_hop_contribution (diagnostic, no longer pooled, F14) | 0.94 ± 0.13 | 0.93 ± 0.11 (F3; run_2 0.960→0.992, run_4 1.296→1.202) |
| hop_fraction D_hop/D_tot (new, F14) | — | H3O+ 0.819 ± 0.069, OH- 0.557 ± 0.112 |
| ion-pair max distance per run | | −0.12 … 0 Å (F4) |
| H3O+ D_tot / veh / hop / cross (Å²/ps) | 0.8275 / 0.2082 / 0.6777 / −0.0585 | 0.8281 ± 0.2112 / 0.2083 ± 0.0174 / 0.6783 ± 0.1524 / −0.0585 ± 0.0793 |
| OH- decomposition | 0.3068 / 0.1636 / 0.1710 / −0.0278 | unchanged |

The small H3O+ shift is from the ion traces: the old runs 1–4 `ion_trace.npz` predated f7e76dd
(reused by the 45ebe7e decomposition regen); the re-analysis changes 2 (run_2) and 10 (run_3) startup frames.
Min-residence scan re-run: D_total invariant (spread 1e-15).

Oxygen D: runs 1–4 bit-identical (0.3181 ± 0.0091 Å²/ps). Run 0 moved 0.311 → 0.327 because its old
summary (2026-07-20) predated the NPT unwrap fix (2026-07-25); not a new defect. RDFs, recombination
times / KM survival unchanged.
