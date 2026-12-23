verified against f7e76dd, 2026-12-19

# Audit findings

Severity: **A** = can change a thesis number · **B** = wrong in a realistic case ·
**C** = robustness / hygiene. Status words: **reproduced** = a script in
`docs/repro/` demonstrates it (output saved next to it as `.out`); **static** = found
by reading, not executed; **latent** = real defect, measured to have no effect on
existing results. "Real data" = the production `ion_trace.npz` files in
`refactor/results/outputs*/` and, where stated, the production HDF5 on `Z:`.

Run any repro from the repo root: `python docs/repro/<file>.py`.

| ID | sev | one line | status | effect on existing results |
|---|---|---|---|---|
| F1 | A | ion-MSD hop/veh split drops excursion steps → D_total depends on min_residence | **fixed 45ebe7e** (retro), tests below; outputs regenerated | f7e76dd code: H3O+ D_tot +0.8 % at mr=20, ±10–15 % at mr 80–320; published (old-code) D_cross −0.086 → −0.059 under a correct split |
| F2 | A | Grotthuss wire is an *undirected* path; a proton-relay path needs donor→acceptor links H3O+→OH- (code's own stated definition) | **fixed 45ebe7e** (directed default), tests below; outputs regenerated 2026-12-19 (wire fraction 0.077→0.047 ± 0.011, compression headline unchanged; STATUS) | mid-lifetime wire frequency 17.3 % → 13.4 % pooled (runs 1–3: 10.0→4.8, 1.8→0.0, 3.5→0.2 %); final 2 ps 73–100 % of wires survive |
| F3 | B | hop through an uncommitted intermediate: first step booked vehicular, counted as one hop | **fixed a819e85** (retro); regenerated: run_2 0.960→0.992, run_4 1.296→1.202 (full pipeline, current ion traces) | mr=20: 0–2 of 255–750 commits per run; hop contribution run_2 0.960→1.013, run_4 1.296→1.202 |
| F4 | B | ion-pair distance uses one box for all frames under NPT | **fixed a819e85**; regenerated (max distance −0.12…0 Å per run) | ~17 % of frames at 3.3 Å separation wrong by ~0.24 Å (mean bias 0.04 Å); feeds ensemble_compression approach curve |
| F5 | B | wire/cluster stats not windowed to ion lifetime; wire lifetimes ignore sample gaps | **fixed** (`hbond_window_stats`, frame-aware `wire_lifetimes`) | measured from CSVs: run_2 wire events 85→86, mean lifetime 43.4→42.9 frames; runs 0,1,3,4 unchanged; 0 post-end / absent-ion samples |
| F6 | C | scaled→Å conversion drops box origin `lo` (NPT rescales about centre) | reproduced (synthetic + real lo drift) | constant ~0.01 Å² added to MSD, <0.1 % on D |
| F7 | C | `_RangeView` negative / out-of-window indexing | reproduced · latent | none (no caller) |
| F8 | C | LAMMPS data reader: blank line in Atoms block → zero row, last atom lost | reproduced | none known |
| F9 | C | `Trajectory.ion_trajectory/recombination` cache ignores later config | reproduced | notebooks only |
| F10 | C | after a -1 gap the first frame is committed without residence check | reproduced | traces have ≤2 segments; negligible |
| F11 | C | block accumulators re-derive committed identity per block (not a partition) | reproduced (real) | hop counts equal at mr=20; 45 vs 47 at mr=320; errors only |
| F12 | C | `polarization_vector` built in fractional coords | reproduced · latent | none (cubic boxes) |
| F13 | C | `ion_trace.npz` only written when the H-bond stage runs | **fixed** (written unconditionally; end-to-end test) | none |
| F14 | C | `jump_contribution` (projection on one run's net displacement) is ill-conditioned | **fixed**: `hop_fraction` = D_hop/D_total jackknifed; projection no longer pooled | pooled hop fraction H3O+ 0.819 ± 0.069, OH- 0.557 ± 0.112 (runs 1–4) |
| F15 | C | `.lammpstrj` reader hardcodes header layout; no timesteps stored or checked | static | none: production = one `run`, dump every step (in.lmp verified) |
| F16 | C | `Trajectory.rdf("OH_ion"/"H3O_ion")` uses lowest-index ion (diagnostic reducer) | static | none: production uses track_continuous |
| F17 | C | `track_continuous` re-seeds after a gap/rejection by lowest index, no continuity | static · latent | ≥2 same-species ions in ≤0.005 % of frames |
| F18 | C | water-box writer emits a tilt line for positions generated orthogonal | reproduced (`F18_triclinic_overlaps.py`) · **fixed in working tree** (tilted cells raise `ValueError`) | none (all production boxes are orthorhombic); 7 of 20 tilted test boxes had unreported O–O contacts, down to 1.81 Å |
| F19 | C | constants: `M_H = 1.00784` labelled "IUPAC-2021 conventional" (that is 1.008); LAMMPS runs use 1.00794 | static | ~1e-4 relative in density conversions |
| F20 | C | `hull_moving_average` leaves the first root−1 finite outputs as zero-padded partial averages (constant 1.0 → min 0.13 at window 201) | **fixed in working tree**; reproduced, tests below | plots only (H-bond count/ratio/cluster HMA curves): start of the smoothed curve dips; no reported number uses it |
| F21 | C | 3D plot centring averages ion/anchor positions without minimum image | static (VIZ_SPEC §9 reports a reproduction; no script in `docs/repro/`) · **closed: code removed** (VIZ_SPEC phase 4, working tree) | 3D figures only; avoided in `viz/scene.py` (regression tests) |
| F22 | C | `visualize_recombination.py` highlights the lowest-index ion per frame, not the tracked ion | static (confirmed from code) · **closed: code removed** (VIZ_SPEC phase 4, working tree) | effect on run 0's old HTML not measured (HTML deleted); avoided in `viz/scene.py` (D4) |
| F23 | A | H-bond angle D–H···A ≥ 150° is called Luzar–Chandler but is stricter than LC's H–O_d···O_a ≤ 30° (≈ D–H···A ≥ 136° at O–O 2.8 Å) | reproduced (synthetic + real, `F23_hbond_angle_criterion.py`) · **fixed in working tree** (Leon, 2026-12-23: exact Luzar–Chandler default) | run 1: 2.76 ± 0.01 vs 3.42 ± 0.01 H-bonds per molecule (−19 %); every H-bond count, ratio, cluster size and wire statistic uses the stricter angle; outputs re-run 2026-12-23, new values in STATUS |
| F24 | B | Rotational MSD from vector increments (`delta_phi` → φ) grows for a bounded, jittering axis: D_r depends on the sampling stride and does not converge | reproduced (synthetic + real, `F24_rotational_msd_jitter.py`) · **fixed in working tree** for ion_rotation (D_r from correlation times); water `rotational_msd` suspected, open | synthetic 10° cone: D_r 0.41 → 0.012 rad²/ps for stride 0.5 → 40 fs; H3O+ axis run 1: D_r^frame 3.6 → 0.26; affects `ion_rotation` D_r and (suspected, not measured) `rotational.rotational_msd` for water |
| F25 | A | "Length-controlled" wire residual silently uses the nearest other wire length when a length has no baseline | reproduced (`F25_compression_missing_baseline.py --real`) · **fixed in working tree** | last 100 fs: 7 / 59 / 29 / 97 % of samples (runs 0–3) without their own baseline; residual −0.083 ± 0.038 Å (own) vs −0.109 ± 0.012 Å (pooled reference; −0.07 … −0.12 depending on how it is pooled); `frac_compressed` 0.845 has the same defect. After F23 + F25: −0.110 ± 0.075 Å, **not significant**, because the 3-oxygen reference is 60 samples from 4 separate wire events (runs 2 and 4) |
| F26 | B | Terminal wire episode ranked by its minimum residual against much shorter episodes (extreme-value bias) | reproduced (same script) · **fixed in working tree** | per-run p 0.008–0.035 overstated; among episodes at least half as long the terminal one ranks 1/5, 1/23, 3/7, 1/5 (dha150), 1/1, 1/51, 1/6, 1/10 after the re-run (run 0 has nothing to compare with) |
| F27 | B | Capture radius: "reached ≤ 1 link" includes the final transfer itself | reproduced (`F27_capture_radius_circular.py`) · **fixed in working tree** | ≤ 1 link 4/5 → 1/2 (merged 4/4 → 2/2); ≤ 2 links merged 4/7, 4/8 after the F23 re-run |
| F28 | B | Jump model accepted on τ_2 only; τ_1 disagrees | reproduced (`F28_jump_model_tau1.py`) · **fixed in working tree** | H3O+ 500 fs: model/direct τ_1 = 1.83 (+3.1σ), τ_2 = 0.81; no scanned threshold fits both |
| F29 | B | Presolvation "before a hop" pooled over back-hops, whose receiving water was the ion moments before | reproduced (`F29_backhop_presolvation.py`) · **fixed in working tree** | 150°: H3O+ 0.876 → 0.802 ± 0.011 for new hops (background 0.633); OH- 0.36 ± 0.10 vs 0.31, not significant |
| F30 | C | Water D fitted over 20–80 % of the run (config default) instead of a short-lag window | reproduced (`F30_water_D_fit_window.py`) · **fixed in working tree** | runs 1–4: 0.3181 ± 0.0091 (20–80 ps) vs 0.3134 ± 0.0006 Å²/ps (1–5 ps), confirmed by the re-run |
| F31 | B | Ion-input driver seeds the pair in contact (O–O 2.8 Å), unlike runs 0–4 | reproduced (`F31_ion_seed_distance.py`) · **fixed in working tree** (default 8–15 Å spread, `--target-oo`) | none on runs 0–4 (seeded 10.3–15.2 Å apart); inputs from the old default start at the reaction distance and would give recombination times that cannot be pooled with them |
| P1 | info | production runs start at 0 K from an unequilibrated generated box | evidence: log.lammps | T reaches ~300 K within 0.5 ps; ≤0.5 ps offset on 23–57 ps recombination times |

---

## F1 — ion-MSD decomposition does not conserve the total displacement (A, reproduced → fixed)

**Status 2026-12-19: fixed in 45ebe7e.**
`hbond_network.hop_step_labels` (retro labelling) + `ion_msd._cumulative_split` now book
every step in place; provenance `hop_labelling="retro"` in `msd_decomposition_summary.json`
and `min_residence_scan.json`. Covered by `tests/test_ion_msd.py::
test_total_displacement_and_msd_invariant_under_min_residence[1,5,20,80]`,
`::test_hop_through_intermediate_is_all_hop`, `::test_rattle_telescopes_and_never_reaches_hop_channel`,
`tests/test_hbond_network.py::test_hop_step_labels_retro` (all fail on f7e76dd: r_tot off by
up to 24 Å; intermediate hop 2.5 Å instead of 5.0). Repro re-run: package output now equals
the "retro" column (H3O+ D_tot 0.8275 at mr 1/20/80/320; mr=20: D_veh 0.2082, D_hop 0.6777,
D_cross −0.0585). Pre-fix output kept as `F1_ion_msd_displacement_leak.f7e76dd.out`.
Replaced test: `test_rattle_does_not_leak_into_vehicular_msd` encoded the dropped-step design.
Outputs regenerated 2026-12-19 (H3O+ pooled D_cross −0.0863 → −0.0585 ± 0.0792; only runs 2 and 4
changed, the runs with intermediate hops at mr=20; OH- unchanged; s_tot bit-identical in every run).

**Where:** `refactor/mdwater/observables/ion_msd.py:219` `_cumulative_split`, "filtered rattle" branch
(added in f7e76dd as P0-2).

**Defect.** Steps where the raw pivot differs from the committed (de-rattled) pivot are
dropped from *both* channels. That loses (a) the committed pivot's drift during every
excursion and (b) the whole first step of a hop through a short-lived intermediate
(A → B for < min_residence → C): the A→B ~2.5 Å relocation vanishes. `r_tot` is then not
the ion's displacement, so `D_total` — a property of the trajectory, not of the labels —
depends on `min_residence`. The pre-f7e76dd code ("old") conserved D_total but booked
excursion steps as vehicular; for intermediate hops that is an unbounded misattribution
(veh +AB, hop +BC), which inflated D_veh and drove D_cross negative with growing
min_residence.

**Evidence** (`docs/repro/F1_ion_msd_displacement_leak.py --real`, `.out`):
- minimal A A A B C C C C, mr=3: true |R| = 5.00 Å, current R_tot = 2.50 Å.
- synthetic hop/rattle walk: D_tot 9.83 (mr=1) → 12.42 / 8.96 / 7.17 (mr=5/20/80) under current code.
- production runs 1–4 pooled, fit 1–5 ps:

| H3O+ | D_tot | D_veh | D_hop | D_cross |
|---|---|---|---|---|
| mr=1 (all variants agree) | 0.8275 | 0.2077 | 0.6817 | −0.0619 |
| mr=20 old (= published numbers) | 0.8275 | 0.2173 | 0.6965 | −0.0863 |
| mr=20 current | 0.8344 | 0.1983 | 0.6965 | −0.0605 |
| mr=20 retro (fix candidate) | 0.8275 | 0.2082 | 0.6777 | −0.0585 |
| mr=320 current | 0.7061 | 0.1514 | 0.6271 | −0.0724 |
| mr=320 old | 0.8275 | 0.9608 | 0.6271 | −0.7605 |

OH- moves less (mr=20: D_cross −0.0278 old/retro, −0.0272 current; mr=320 current D_tot −8.9 %).
Per-segment endpoint error with current code on real traces: median 0.66 Å (max 2.6) at
mr=20, up to 23 Å at mr=1200.

**What it changes.** (i) Any decomposition produced with the current code at mr>1
(nothing published yet: the existing `msd_decomp_*`, `min_residence_scan.json` predate
f7e76dd). (ii) The *published* D_cross (old code) is itself labelling-dependent: −0.086
(old) vs −0.059 (retro) vs −0.062 (raw) for H3O+. Its sign survives, its magnitude does
not; it was already only ~1.1σ. (iii) The `min_residence_scan` "plateau" argument is
built on the old labelling (D_veh 0.20 → 0.96 with mr is the misattribution, not physics).
`scan_min_residence.py`'s docstring claim "D_total is invariant by construction" is false
for the current code.

**Fix spec.** Book every step's displacement *in place* (so `r_hop + r_veh` equals the raw
cumulative path at every frame), only choose its label. Candidates, both conserving
(`labelled_split` in the repro): **retro** — excursion steps are hop if the excursion ends in
a commit, vehicular if it returns to the committed pivot (rattle; telescopes to ~0);
**raw** — hop iff the raw pivot changed in that step (min_residence then only affects
hop counting). Deferring excursion steps to the excursion's end conserves endpoints but
time-shifts displacement and still breaks D_total — do not do that. **Decision (user, 2026-12-19): retro.**
Then re-run decompose_ion_msd / aggregate / scan_min_residence.

**Regression tests.** (1) For a synthetic hop/rattle walk and for several min_residence,
`acc.s_tot` is identical to `msd_sum_fft(raw unwrapped path)` and `r_tot[-1]` equals the
unwrapped displacement (physics: D_total is a property of the trajectory). (2) A→B(short)→C
with mr=3 puts 5.0 Å in the hop channel. (3) A pure rattle A→B→A puts ≈0 net in both channels.

## F2 — Grotthuss wire ignores H-bond direction (A, reproduced → fixed)

**Status 2026-12-19: fixed in 45ebe7e.** `connecting_wire(..., directed=True)`
is the default (BFS on donor→acceptor edges, H3O+ → OH-); `directed=False` keeps the old
definition. All callers pass (H3O+, OH-) in that order (checked). Provenance
`wire_definition` written to summary.json (`hbond_network`), compression_stats.json,
hbond_cutoff_scan.json, proton_position.json. Covered by `tests/test_hbond_network.py::
test_wire_against_proton_flow_is_not_a_wire`, `::test_wire_along_proton_flow`,
`::test_reversing_every_bond_kills_directed_wire`, `::test_directed_wire_skips_misoriented_shortcut`.
`F2_undirected_wire.out` was captured before the fix: its "connecting_wire (current)" column
is the undirected definition (re-running it now prints the directed one in both columns).

**Where:** `observables/hbond_network.py:49` `build_adjacency` (undirected) used by
`connecting_wire:130`; consumers: run_full_analysis (wire_present_fraction,
mean_wire_n_oxygens, wire lifetimes), analyze_wire_compression, link_resolved_compression,
ensemble_compression, proton_position, scan_hbond_cutoff (and visualize_recombination, since removed).

**Defect.** A path H3O+ – W – OH- counts as a wire even when a link is donated against
the proton-flow direction (e.g. OH- donates to W). Such a chain cannot relay a proton
H3O+ → OH-; `constants.py` itself defines the hop-ready wire as "a connected path of
bonds a proton could actually traverse". Whether the undirected definition was a
deliberate choice is undocumented — this is a *definition* finding: decide, then make it
explicit.

**Evidence** (`docs/repro/F2_undirected_wire.py --hdf5 neutral_run_1 … _4`, `.out`): synthetic
H3O+→W←OH- gives `[0, 1, 2]` (current) vs `None` (directed). Production HDF5 (Z:), 2.85 Å / 150°,
every 10th ion-pair frame in a 2 ps window (400 frames each):

| run | mid-lifetime undirected → directed | final 2 ps undirected → directed |
|---|---|---|
| 1 | 10.0 % → 4.8 % | 17.5 % → 12.8 % |
| 2 | 1.8 % → 0.0 % | 46.9 % → 42.3 % |
| 3 | 3.5 % → 0.2 % | 19.0 % → 19.0 % |
| 4 (never recombined; "final" = trajectory end) | 54.0 % → 48.5 % | 32.2 % → 28.0 % |

Where both exist the paths are identical in 612/621 frames. Away from the event, most
undirected-only "wires" in runs 1–3 are not relay paths; near recombination the two
definitions mostly agree. These are 2 ps windows, not full-lifetime fractions.

**What it changes.** wire_present_fraction (published 7.7 ± 1.1 %) and mean wire length /
lifetime are lower under the directed definition by a run-dependent amount (largest away
from the event). The compression analyses use episodes near recombination, where 73–100 %
of wire frames survive, so the compression result is likely less affected — but the
length-controlled *reference* residuals are built from all wire episodes of a run, so it
must be re-run to know.

**Fix spec.** **Decision (user, 2026-12-19): directed.** Add `directed: bool = True` to `connecting_wire`
(adjacency donor→acceptor, BFS from H3O+ to OH-), record `wire_definition` in summary.json;
keep undirected available for comparison. Re-run wire statistics and the
compression pipeline with both.

**Regression test.** Hand-built bonds H3O+→W←OH- : directed returns None, undirected the
path; H3O+→W→OH- : both return it; reversing every bond kills the directed wire.

## F3 — hop through an uncommitted intermediate is mis-split in `proton_jump_analysis` (B, reproduced → fixed)

**Status: fixed in a819e85.** `proton_jump_analysis` labels steps with `hop_step_labels`
(retro) per ion-present segment; `jump_displacements` is now the length of each committed
hop's summed hop-labelled steps (5.0 Å for A→B→C, one step for a direct hop). Tests:
`tests/test_hbond_network.py::test_jump_through_intermediate_is_one_full_hop`,
`::test_jump_vector_matches_ion_msd_hop_channel` (R_jump equals the ion-MSD hop channel for
mr 1/20/80). The `committed_identity` "known limitation" docstring now points to the fix.

**Where:** `observables/hbond_network.py:461`. Same root cause as F1, but here the total is
conserved and only the split is biased (documented in `committed_identity` as a "known
limitation" for the *count*; the displacement attribution is not mentioned).

**Evidence** (`F3_intermediate_hop_attribution.py --real`): A A B C C C C, mr=3: R_jump =
2.5 Å, R_veh = 2.5 Å, jump_contribution 0.50 (should be 1.00). Real, mr=20: 0, 0, 2, 0, 2
of 520/366/255/750 H3O+ commits go via an intermediate; h3o_hop_contribution changes
only in run_2 (0.960 → 1.013) and run_4 (1.296 → 1.202). Grows with min_residence.

**Fix spec.** Use the F1 "retro" labelling for R_jump; optionally report
`n_commits_via_intermediate`. **Test:** the minimal case gives jump_contribution 1.0 and
R_jump + R_veh = R_total for random walks.

## F4 — ion-pair distance uses a constant box under NPT (B, reproduced → fixed)

**Status: fixed in a819e85.** `run_full_analysis.paired_ion_separation` passes each sampled
frame's box. Tests: `tests/test_ion_distance.py` (face-straddling pair with a shrunk box:
1.0 Å per-frame vs 1.82 Å with the reference box; driver helper checked directly).

**Where:** `results/run_full_analysis.py:315` (`box_ref = ion_oxy[paired[0]][1]`), although
`ion_oxy[t]` stores each frame's box.

**Defect/evidence** (`F4_ion_distance_constant_box.py`): whenever a pair straddles a box face
the wrong L is subtracted, error up to |L_t − L_ref| per axis — for close pairs too.
With the production box range (26.75–27.57 Å): at 3.3 Å true separation 17 % of frames
wrong, mean error among them 0.24 Å (mean bias 0.04 Å); at 9.5 Å 45 % of frames.
Feeds `ion_pair_distance.csv` → `ensemble_compression.py` approach curve
("separation 9.5 → 3.3 Å") and summary `min_dist/max_dist`.

**Fix.** Pass `np.stack([ion_oxy[t][1] for t in paired])`. **Test:** pair straddling a face
in a box that differs from frame 0 → distance equals the per-frame minimum image.

## F5 — wire/cluster statistics window and lifetime sampling (B, reproduced, latent → fixed)

**Where:** `run_full_analysis.py` hb_* lists (filled for all frames with a tracked ion, never
cut at `end`), `wire_lifetimes(wnoxy > 0)` on the sampled series.
**Evidence:** `F5_wire_stats_window.py`: two episodes 985 frames apart merge into one.
Real runs 0–4: 0 samples at/after `end`; one sample gap > stride (run_2). No effect today;
would bite for runs with post-recombination transient ions.
**Fix.** Restrict hb arrays to `hbf < end`; compute lifetimes on frame indices (split runs
where the frame gap > hbond_stride). Note lifetimes are quantised to 5 frames (2.5 fs) by
sampling. **Test:** synthetic series with a gap → two events.
**Fixed:** `run_full_analysis.hbond_window_stats` windows to `[0, end)`, lifetimes via
`wire_lifetimes(frames=, stride=)`; cluster means also skip samples where that ion is absent
(previously clipped −1 → 0; 0 such samples in runs 0–4). Tests: `test_hbond_window.py`,
`test_wire_lifetimes_split_at_sample_gap`. Existing summaries not regenerated (run_2 effect above).

## F6 — scaled coordinates converted without the box origin (C, reproduced)

**Where:** `trajectory.py:146`, `io/lammpstrj.py:267` `_apply_scale` (both directions).
LAMMPS NPT rescales about the centre, so `lo` moves (verified: n_608 expanded run lo 0 →
2.69 Å; production L 26.75–27.57 Å). Every atom gets the same spurious shift −Δlo.
**Effect** (`F6_scaled_coords_drop_lo.py`): relative quantities unaffected; single-particle
MSD gains a nearly constant 3⟨Δlo²⟩ ≈ 0.010–0.015 Å² (vs ~1.9 Å² at 1 ps): <0.1 % on D.
Positions written back with the original box would be offset.
**Fix.** `x = lo + xs*L` (and `(x - lo)/L`); document the origin convention. **Test:**
atoms at rest while the box rescales about its centre → zero displacement.

## F7–F12 (C, reproduced)
- **F7** `io/hdf5_backend.py:156` `_RangeView.__getitem__`: `view[-1]` returns the frame
  *before* the window; `view[0:10]` reads past it; tuple keys raise. Fix: normalise with
  `slice.indices(len)`, support tuples by delegating `(start+i, ...)`. Test: window (4,7) → [-1]==6, [0:10]==[4,5,6].
- **F8** `io/lammps_data.py:186` `i -= 1` inside `for` does nothing: zero row + lost atom.
  Fix: iterate lines, count parsed atoms. Test: blank line inside Atoms → 3 atoms with ids 1..3.
- **F9** `trajectory.py:238/248` caches ignore config. Fix: key the cache by config (or drop
  the cache when config is given). Test: dwell 2 then 3 → different frames.
- **F10** `hbond_network.py:406` first frame after a gap is committed without the residence
  check → spurious hop if a segment starts mid-excursion. Fix: apply the residence test
  (forward window) at segment start too. Test: `[5,5,-1,7,5,5,5]`, mr=3 → no commit to 7.
- **F11** `ion_msd.py:303` block accumulators re-derive identity per block (real run_1
  H3O+: hops 520 vs 520 at mr=20, 45 vs 47 at mr=320). Fix: compute committed identity
  once on the full series, slice afterwards. Test: Σ block n_hops == full n_hops.
- **F12** `geometry/com.py:123` direction built in fractional space: for a 20×40×20 box a
  (0, .707, .707) dipole comes out (0, .447, .894). Fix: convert to Å before normalising.

## F13–F19, P1 (static)
- **F13** `run_full_analysis.py`: `np.savez("ion_trace.npz")` sits inside `if do_hbond_network`; with
  `--no-hbond-network` the decomposition stage has no input. Move it out of that block.
- **F14** `jump_contribution = R_jump·R_tot/|R_tot|²` divides by a single trajectory's small net
  displacement: per-run H3O+/OH- values 0.71–1.30 / −0.04–1.30. Report D_hop/D_total (F1-fixed)
  as the mechanism fraction; keep jump_contribution as a per-run diagnostic.
- **F15** `io/lammpstrj.py:222` `_consume_snapshot` assumes TIMESTEP / NUMBER / BOX(3) / ATOMS order
  (breaks with `dump_modify time yes` / `units yes`); timesteps are discarded, so restart seams
  (duplicated frames) or a different dump stride would go unnoticed. Production verified
  unaffected (single `run 200000`, `dump ... 1`, `timestep 0.0005`). Fix: parse ITEM headers
  generically, store timesteps in HDF5, assert uniform spacing.
- **F16** `trajectory.py:272` ion RDF via `first_oh/first_h3o`; switch to `track_continuous`.
- **F17** `ions/tracker.py:136` re-seed `pick = 0`; prefer the candidate nearest the last known
  position (bounded by a looser radius) and record re-seeds.
- **F18** (fixed in working tree) `water_box/generator.py` wrote `xy xz yz` with unsheared positions; `_resolve_box` now raises for tilted cells. Tests in `test_water_box.py`.
- **F19** `constants.py:18` comment/value mismatch; LAMMPS inputs use 1.00794 / 15.9994. Align or document.
- **P1** (protocol, not code) `in.lmp`: `velocity create` commented out, `ion.data` has no
  Velocities section → runs start at 0 K; T ≈ 300 K after 0.5 ps (log.lammps). Recombination
  times (23–57 ps) carry ≤0.5 ps of heating transient; consider discarding the first ps or
  stating it.
  Start structure (read from `water_box/generator.py`, 2026-12-19): O on a perturbed
  simple-cubic grid (n=608 at 0.90 g/cm³: 9³ sites, 3.03 Å, σ ≈ 0.16 Å), random orientations,
  no H-bond network; the ion pair is seeded into this box at t = 0. Not ice-like (no barrier,
  late-time RDF/D are liquid), but structural/H-bond relaxation (~ps) overlaps the start of
  the recombination clock. **Suspected, not measured.** Checks from existing data: box/density
  time series over the first ~10 ps; windowed O–O RDF and S(k≈2.07 Å⁻¹) in 1–2 ps windows.
  Protocol for new runs: pure-water NPT at 300 K with `velocity create` for 50–100 ps, seed
  ions into snapshots ≥10 ps apart.


## F23 — H-bond angle criterion stricter than the cited Luzar–Chandler (A, reproduced, fixed 2026-12-23)

Found 2026-12-20 while building the ion-solvation analysis. `HBondConfig` /
`constants.HBOND_MIN_ANGLE_DEG = 150` test the angle D–H···A at the hydrogen and the
docstring cites Luzar & Chandler (Nature 379, 55 (1996)). LC's criterion is the angle
H–O_d···O_a at the donor oxygen ≤ 30° (with O–O ≤ 3.5 Å). The two are not equivalent:
at O–O 2.80 Å, O–H 0.97 Å the LC limit corresponds to D–H···A ≈ 136° (138° at 3.2 Å).
Repro `docs/repro/F23_hbond_angle_criterion.py` (`.out`): a bond with H–O_d···O_a = 25°
(D–H···A = 143°) is accepted by LC and was rejected by mdwater; on 20 frames of run 1,
H-bonds per molecule 2.759 ± 0.010 (D–H···A ≥ 150°), 3.505 ± 0.008 (≥ 135°),
3.415 ± 0.009 (exact LC). Effect: every H-bond-based observable (counts, OH-/H3O+ ratio,
cluster size, wire existence and length at both cutoffs) uses a ~19 % sparser network.
Not measured on wire / compression results. **Fix (Leon, 2026-12-23): the first option, tag `hoo30`; `dha150` stays as a sensitivity setting.** Options were:
either implement the exact LC angle as the default (new `HBondConfig.angle_definition`
with a provenance key, re-run all H-bond stages) or keep D–H···A ≥ 150° and correct the
citation / naming. Regression test for either: the part-1 geometry above. Meanwhile the
ion-solvation analysis reports both 150° and 135°
(`constants.HBOND_MIN_ANGLE_LC_EQUIV_DEG`).

---

## F20–F22 (C; from VIZ_SPEC §9, 2026-12-19)

- **F20** (reproduced → **fixed in working tree**; the function now lives in `viz/plots.py`, re-exported
  by `plotting`; repro re-run at session end 2026-12-19: output identical to the recorded `.out`)
  `hull_moving_average`: the final
  WMA(root) pass ran on `2·WMA(half) − WMA(window)` with its leading NaNs replaced by 0, but only
  the first `half + root − 2` outputs were masked. Outputs `window−1 … window+root−3` mixed real
  values with zeros. Repro `docs/repro/F20_hma_startup_bias.py`, pre-fix output
  `F20_hma_startup_bias.472422a.out`: constant 1.0 → min 0.400 / 0.250 / 0.133 at windows
  20 / 51 / 201 (3 / 6 / 13 wrong values). Fix: mask the first `(window−1) + (root−1)` outputs.
  Re-run (`.out`): first finite index 22 / 56 / 213, 0 wrong values. Tests
  `tests/test_plotting.py::test_hma_constant_input_is_exact[2,5,20,51,201]` (exact constant,
  first valid index) and `::test_hma_linear_input_has_fixed_lag[5,20,51,201]` (a line comes out
  shifted by lag `(2·half−window−1)/3 + (root−1)/3`); all but window 2 fail on 472422a (there
  the old and new masks coincide). Callers: `plot_hbond_count_timeseries`, `plot_hbond_ratio`,
  `plot_wire_length_timeseries`, inline figure in `run_full_analysis.py` (H-bond cluster size).
- **F21** (static; closed, code removed in VIZ_SPEC phase 4) `plotting.py` 3D helpers (`centre = positions[anchors].mean(axis=0)`,
  lines ~667/712/842) average positions without minimum image, so a pair split across a boundary
  is centred half a box away. VIZ_SPEC §9 states it was reproduced (2 Å pair drawn 24 Å apart in
  a 26 Å box); no repro script is in this repo. The code was deleted (VIZ_SPEC §8, phase 4). The new
  scene placement avoids it: `tests/test_viz_scene.py::test_f21_two_ions_close_across_boundary_are_drawn_close`,
  `::test_cluster_across_boundary_keeps_minimum_image_bond_lengths` (both fail if wrapped positions are drawn).
- **F22** (static, confirmed from code; closed, script removed in VIZ_SPEC phase 4) `results/visualize_recombination.py` `build()`
  calls `identify_ions` per frame and takes `oh_indices[0]` / `h3o_indices[0]`: the lowest-index
  ion, not the tracked identity from `ion_trace.npz`. With two same-species ions in a frame the
  wrong one is highlighted and used for the wire. Not measured on run 0's existing HTML. Resolved
  by VIZ_SPEC D4: `viz/scene.py` takes ions only from `ion_trace.npz` and `load_ion_trace` rejects
  traces without `tracking="continuous"`; tests
  `tests/test_viz_scene.py::test_f22_spurious_lower_index_h3o_does_not_change_highlight`,
  `::test_trace_without_continuous_tracking_is_rejected`.

---

## Checked and found correct (2026-12-19)

- `pbc.minimum_image` (round-based, any |x|), `wrap_into_box`, `clip_for_ckdtree`.
- `pbc.unwrap_trajectory` under NPT: jumps converted with each step's own box before
  accumulation (no retroactive rescaling). Uses L_t rather than L_{t+1} (von Bülow et al.
  2020); the difference is |ΔL| per crossing, non-accumulating — negligible.
- `observables/msd._msd_sums`: prefix/suffix square sums + zero-padded FFT autocorrelation
  match the windowed definition; lag-0 forced to 0. D unit conversion Å²/ps → cm²/s (×1e-4) correct.
- Ion identification (nearest-O coordination) and `track_continuous` seeding across chunk
  boundaries (`seed_position` = last finite position of the previous chunk).
- Chunk boundaries in run_full_analysis: global frame index used for every stride test; MSD
  strided buffer filled with local indices correctly; recombination run once on
  full-resolution counts over the whole trajectory (no per-chunk streak reset).
- `detect_recombination`: requires a prior ion frame; censored runs return frame = T; dwell
  window start reported. 200 frames = 100 fs at the verified 0.5 fs/frame.
- RDF: single bin grid from the smallest selected box, per-frame density, like-pair ×2
  normalisation, ion RDF density (N−1)/V.
- H-bond geometry: both vectors from H, angle ≥ 150° accepts linear bonds; global/local index fixed.
- `IonMSDAccumulator`: additive across runs; `s_cross` identity; jackknife fit window fixed once in ps.
- `ensemble_aggregate.survival_curve` (Kaplan–Meier risk set with censoring).
- Box per frame is used everywhere except F4 and 3D-plot centring (cosmetic).
- Oxygen D error: within-run molecule-block jackknife (0.016) is consistent with the
  between-run spread (per-run D 0.341/0.321/0.314/0.297, sd ≈ 0.018).
- Production frame spacing and continuity: `timestep 0.0005`, `dump 1 all atom 1`, single run.
- Ion-identity contamination of existing traces (lowest-index reducer): 4 anomalous steps in
  ~500k (measured 2026-08-01, memory) — consistent with ≤1 ion per species per frame in
  summary.json (`max_simultaneous_* = 1` in run_1).
- Test suite: 167 passed, 0 failed (2026-12-19, py3.9 venv); warnings are water-box
  non-convergence in small test boxes.

## F24 — Rotational MSD of a jittering axis depends on the sampling interval (B, reproduced, fixed for ions in working tree)
Found 2026-12-21 while building `observables/ion_rotation.py`. φ(t) is the sum of the per-step
rotation vectors `delta_phi(u(s), u(s+1))`. For small deviations around a mean direction z,
δφ ≈ (−dy, dx, x dy − y dx): the x, y parts telescope, but the component along the mean axis is
twice the signed area swept by the jitter, a random walk. A vector confined to a cone therefore
has a linearly growing ⟨φ²⟩ although C_l never decays (Kämmerer, Kob & Schilling 1997 integrate
the angular velocity; the same term is present there, but their diatomics have no fast intramolecular
jitter). Repro `docs/repro/F24_rotational_msd_jitter.py` (`.out`): synthetic OU jitter in a 10° cone,
C_1(2 ps) = 0.94, fitted D_r 0.41 / 0.25 / 0.045 / 0.012 rad²/ps at stride 0.5 / 2 / 10 / 40 fs;
run 1 (15 ps) H3O+ threefold axis D_r^frame 3.59 / 2.02 / 0.33 / 0.26 rad²/ps at 0.5 / 5 / 20 / 40 fs,
OH- 0.58 / 0.52 / 0.23 / 0.06. The frame-only C_1 of H3O+ is still 0.84 at 1 ps. Effect: a D_r from
the rotational MSD is not a property of the system at 0.5 fs sampling; the jump/frame comparison
of STATUS 6c fails by two orders of magnitude with it. Water `rotational.rotational_msd` uses the
same increments (suspected affected; water is out of scope, not measured).
**Fix spec (decision pending, Leon):** take D_r from correlation times instead —
D_r^frame = 1/(τ_1 + 3τ_2) on intact (one-O*) intervals (Wilkins et al. 2017, eq. S12) and the
effective D_r^(l) = 1/(l(l+1)τ_l) of the charge-following C_l — and keep the rotational MSD only as
a documented diagnostic, or coarse-grain the axis before φ (no plateau found up to 40 fs).
Regression test: the synthetic cone (bounded axis ⇒ D_r from C_l = 0, independent of stride).
**Fixed (working tree, 2026-12-21; Leon delegated the call):** ion D_r is taken from correlation
times (`d_r_from_times`), the rotational MSD stays in `ion_rotation` as a diagnostic only and is not
used by `results/ion_rotation.py`. Regression test
`tests/test_ion_rotation.py::test_bounded_jitter_has_no_rotational_diffusion_from_times_at_any_stride`
(cone: MSD "D_r" changes with stride, D_r from times ≈ 0 at every stride). Repro re-run on run 1's own
`rotation.npz` (float32 storage): output unchanged. Water `rotational.rotational_msd`: still suspected.

## F25–F30 — review of the interpretation layer (2026-12-23)
Found in an independent review; scripts in `docs/repro/`, each `.out` holds the result before and after the fixes
(`--new` = outputs of the 2026-12-23 re-run). Decisions (Leon, 2026-12-23):
pooled compression reference, water D on 1–5 ps, exact Luzar–Chandler angle (F23).
- **F25** `analyze_wire_compression.length_controlled_residuals` replaced a missing length by the nearest
  one seen. Shorter wires differ in mean O–O, so this reintroduces the confound the residual removes.
  **Fix:** reference pooled over runs, non-terminal episodes only; a length without a baseline gives NaN and is
  counted, never substituted. **Test:** O–O a function of length only ⇒ residual 0 or NaN.
- **F26** **Fix:** rank the terminal episode only among episodes of comparable duration, and report the rank
  and the pool size. **Test:** i.i.d. residuals with a long terminal episode ⇒ no spurious significance.
- **F27** **Fix:** cut a final episode at the clean pre-transfer reference frame of Phase A. **Test:** a wire that
  reaches one link only after that frame does not count as ≤ 1 link.
- **F28** **Fix:** report ln(τ_model/τ_direct) for l = 1 and 2 with a paired jackknife. Note P_2(cos 90°) = −0.5:
  ⟨P_2⟩ ≈ 0 needs a broad angle distribution, not jumps of ≈ 90°.
- **F29** **Fix:** split hop events into new hops and back-hops. **Test:** A→B→A→C gives new, back, new.
- **F30** **Fix:** explicit lag window in ps (1–5 ps, as for the ions), written to summary.json. The per-run ion
  fits also used a window that varied with run length (0.24–1.2 ps in run 0 to 1–5 ps in run 4); now fixed too.
- **F30, what remains (measured 2026-12-23).** D depends on the lag window: runs 1–4 0.3134 ± 0.0006 (1–5 ps),
  0.3079 ± 0.0015 (2–10 ps), 0.3046 ± 0.0044 Å²/ps (5–20 ps). The jackknife error is run-to-run scatter only; quote
  a window uncertainty of about 0.01 Å²/ps with it.
- **Regression tests** (`refactor/tests/`): F18 `test_water_box.py::test_triclinic_cell_is_refused`; F23
  `test_hbond.py::test_luzar_chandler_angle_is_measured_at_the_donor`; F25
  `test_compression_reference.py::test_length_dependence_alone_never_looks_like_compression`, `::test_jackknife_error_contains_the_reference`;
  F26 `::test_long_terminal_episode_of_noise_is_not_significant`; F27
  `test_capture_radius.py::test_final_episode_is_cut_at_the_clean_pre_transfer_frame`; F28
  `test_ion_rotation_driver.py::test_summary_of_a_pure_jump_process_matches_the_jump_model_with_jackknife_errors`; F29
  `test_ion_solvation_driver.py::test_back_hops_are_split_from_new_hops`; F30
  `test_msd.py::test_fit_window_in_ps_does_not_depend_on_the_run_length`; F31
  `test_water_box.py::test_ion_input_defaults_spread_the_separation`.
- **F25, what remains (measured 2026-12-23, `hoo30`).** The last 100 fs are mostly 2-link wires, and only runs 2
  (10 samples, 1 event) and 4 (50 samples, 3 events) have non-reactive ones. Mean residual per event −0.142 / −0.093 /
  −0.114 / −0.092 Å; without run 4 the 3-oxygen reference falls from 2.685 to 2.540 Å and the residuals to
  +0.003 / −0.010 / −0.044 / −0.028 Å. The four events agree, the baseline is what is missing. The 3-link wires alone
  (4 oxygens, 1208 reference samples) give −0.033 / −0.072 / −0.069 Å in runs 1–3. More runs fix this, code does not.

## F31 — ion pair seeded in contact by default (B, reproduced)
`results/generate_ion_inputs_n608.py` passed 2.8 Å as target O–O distance; frame 0 of runs 0–4 has 12.88, 11.89,
10.32, 15.23, 11.99 Å. `--target-oo` now takes one or more distances (cycled over runs) and warns below 5 Å.
**Default (Leon, 2026-12-23):** 8, 9.75, 11.5, 13.25, 15 Å. Test: distances and density re-measured from the written files.
