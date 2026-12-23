verified against fc5fc8a + working tree, 2026-12-23

# Status

## Current results (full re-run 2026-12-23, F23 + F25–F30 fixed; these replace older numbers below)
Ensemble = runs 1–4, jackknife over runs, unless stated. "before" = `outputs_archive_20261223_dha150/`.
| quantity | before (D–H···A ≥ 150°) | now (Luzar–Chandler, `hoo30`) |
|---|---|---|
| water D (Å²/ps) | 0.3181 ± 0.0091 (20–80 % of run) | 0.3134 ± 0.0006 (1–5 ps; other windows 0.305–0.308, F30) |
| OH- / H3O+ cluster (H-bonds) | 8.83 ± 0.21 / 7.80 ± 0.13 | 10.05 ± 0.23 / 9.10 ± 0.12 |
| wire present (fraction) | 0.047 ± 0.011 | 0.067 ± 0.013 |
| wire length (O) / lifetime (frames) | 6.4 ± 0.5 / 37 ± 4 | 6.9 ± 0.5 / 52 ± 6 |
| compression, last 100 fs (4 events) | −0.083 ± 0.038 Å | −0.110 ± 0.075 Å, **not significant** (F25) |
| fraction of compressed links, last bin | 0.845 ± 0.052 | 0.91 ± 0.21 (null 0.5) |
| terminal wire, rank / comparable episodes, runs 0–3 | p 0.008–0.035 (biased, F26) | 1/1, 1/51, 1/6, 1/10 |
| capture, gaps ≤ 5 missed samples merged | ≤ 1 link 4/4 (circular, F27) | ≤ 1 link 2/2; ≤ 2 links 4/8 = 0.50 ± 0.29; ≤ 3 links 4/52 |
| attempts that commit, OH- end vs H3O+ end | 6/13 vs 8/55 (Fisher p 0.020) | 5/11 vs 10/56 (p 0.11; stratified by run, one-sided 0.047) |
| receiving water presolvated, H3O+ **new** hops | 0.802 ± 0.011 vs background 0.633 ± 0.009 | 0.693 ± 0.026 vs 0.500 ± 0.008 |
| OH- not hypercoordinated, **new** hops | 0.640 ± 0.117 vs 0.179 ± 0.024 | 0.453 ± 0.088 vs 0.090 ± 0.023 |

Unchanged, identical to the archive: recombination times, ion D and hop/vehicular split, min-residence scan,
gap-closing split, order of the final transfers. The `dha150` rows of the solvation re-run reproduce the old values.
Wires depend strongly on the O–O cutoff (run 0, `hoo30`): present in 0.7 / 7.8 / 80 % of frames at 2.70 / 2.85 / 3.00 Å.

**Decided 2026-12-23 (Leon):** new inputs at 0.90 g/cm³, ions seeded 8–15 Å apart (`TARGET_OO`, cycled over runs).
**Do not use** the input batch of 2026-07-20 on `Z:` (`ion_inputs_n608_codefix`): 0.997 g/cm³, ions 2.6–2.9 Å apart.
**Waiting for Leon:** hero figure, commit. **Waiting for data:** compression and OH--end result, both need more recombination events.

## Done (in code at f7e76dd)
- Modular `mdwater` package replacing `src/` legacy; 408 tests pass (py3.9 venv).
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
     Shadows tested and rejected (they recolour ions). Depth peeling is on since 2026-12-23: with tubes that
     end on the atom surfaces and back-face culling it removes the crossed sticks inside translucent atoms.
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
6c. **Ion rotational dynamics (done in the working tree 2026-12-21; decisions Leon 2026-12-21:
   ions only, H3O+ threefold axis, D_r preferred, correlation times acceptable).**
   Method (`observables/ion_rotation.py`, `results/ion_rotation.py`, Figures 10–11, notebook 04 §10;
   citations in the module docstring and README §6 `ion_rotation`):
   - Body axis on O*: OH- = O→H; H3O+ = normalised sum of the three O→H units (Liu et al. 2022).
     Committed-pivot axis; during an excursion the committed O* keeps its last clean H set.
   - C_1, C_2 of the axis following the charge, and restricted to one committed O* (frame).
     **D_r from correlation times** (F24: the rotational MSD of a jittering axis depends on the
     stride; kept as a diagnostic only): D_r^frame = 1/(τ_1 + 3τ_2) (Wilkins et al. 2017),
     D_r^(l) = 1/(l(l+1)τ_l) for the charge-following axis.
   - Extended jump model (Laage & Hynes 2006; Ivanov 1964): 1/τ_l = k(1 − ⟨P_l(cos α)⟩) +
     l(l+1) D_r^frame, with the jump defined by a residence threshold scanned 10–500 fs.
   Results, runs 0–4, jackknife over runs (fit windows: follow 0.5–3 ps, frame 0.5–2 ps, lags with
   ≥ 10⁴ origin pairs):
   - Direct τ_2 (charge-following): H3O+ 1.69 ± 0.60 ps, OH- 2.94 ± 0.49 ps, flat across thresholds
     (as it must be). Literature, other models/T: H3O+ 2.2–2.5 ps, OH- 2.9–3.1 ps.
   - At 10 fs, 81 ± 1 % (H3O+) / 73 ± 2 % (OH-) of committed hops go straight back; the jump model
     then gives τ_2 0.12 / 0.64 ps (factor 14 / 5 too fast). Back-hops fall to 9 ± 5 % / 14 ± 6 % at
     500 fs, where the model gives 1.49 ± 0.27 / 2.43 ± 0.23 ps vs direct 1.84 ± 0.74 / 2.82 ± 0.51:
     consistent within errors. The ion reorients by hops that stay, not by every proton transfer.
   - D_r^frame: H3O+ 0.079 ± 0.017, OH- 0.039 ± 0.004 rad²/ps (500 fs). Sensitive to the frame
     window: 0.15 / 0.079 / 0.062 (H3O+) for 0.1–0.5 / 0.5–2 / 1–4 ps. The 0.1–0.5 ps window
     fits the cage/libration drop and is excluded (EJM frame time = long-time decay); with either
     later window the model agrees with the direct τ_2.
   - H3O+ τ_1 ≈ τ_2 (1.57 vs 1.69 ps), OH- τ_1 > τ_2 (4.6 vs 2.9 ps). Corrected 2026-12-23: jumps of ≈ 90° would
     give ⟨P_2⟩ = −0.5, not 0; ⟨P_2⟩ ≈ 0 needs a broad angle distribution.
   - Corrected 2026-12-23 (F28), ln(τ_model/τ_direct) for l = 1 / 2: H3O+ 250 fs +0.04 ± 0.23 / −0.39 ± 0.23, 500 fs
     +0.61 ± 0.20 / −0.21 ± 0.20; OH- 250 fs −0.25 ± 0.08 / −0.26 ± 0.09, 500 fs −0.06 ± 0.06 / −0.15 ± 0.09.
     The model holds for OH- at 500 fs. For H3O+ it fails τ_1 at 500 fs (3σ); 250 fs is the best compromise.
   Open: the jump-angle histograms have 124 / 53 hops (500 fs: 57 / 42); production runs will
   tighten them. Rotational MSD of water (`rotational.rotational_msd`) suspected affected by F24,
   not measured (out of scope).
7. C-level hygiene: F6, F7, F8, F9, F10, F11, F15–F19.
7b. **F23 decided and done** (Leon, 2026-12-23): exact Luzar–Chandler angle is the default; `--hbond-criterion dha150`
   keeps the old one as a sensitivity check.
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
     Checked 2026-12-23: `in.lmp` of runs 0–4 does not log them, so their viscosity cannot be recovered.
   - Optional second box size (matching 608 batch, same protocol): 1/L extrapolation
     D_inf = 3 D_2048 - 2 D_608 (errors amplified ~3.6x); a cross-check against eta-based correction.
   - Decide: second size yes/no; run length at 2048 (depends on initial ion separation).
   - Reporting plan: correct water D and D_veh; for ion D_total report raw and veh-only-corrected
     (Grotthuss hops are not hydrodynamic). Recombination finite-size effects: limitation, no formula.
   - Seeding: spread the initial ion separations deliberately over a range (already planned by
     Leon) instead of one value, so recombination time vs initial separation (mean first-passage
     time, Debye–Smoluchowski comparison with measured D+ and D-) can be tested.
   - Ties to item 9 (density) and item 10 (P1 start-up protocol): settle all three together.
9. **Decided and done** (Leon, 2026-12-23): `generate_ion_inputs_n608.py` defaults to 0.90 g/cm³, the NNP's own NPT
   density. The literature constant stays 0.997. Input files generated earlier are at 0.997 with a contact pair.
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
None. Everything (runs 0–4, all ensemble stages, scenes, notebooks 01–04) was re-run 2026-12-23 from the
working tree. Numbers in items 1–6c above and in the table below are from before that run; use the top table.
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
