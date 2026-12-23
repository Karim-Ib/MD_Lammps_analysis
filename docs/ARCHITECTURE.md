verified against f7e76dd, 2026-12-19

# Architecture

What this answers: how the code is laid out, what every array means, how the
production pipeline flows, and which files pass data between stages. Signatures and
call edges are in `docs/generated/` (regenerate, don't copy them here).

## 1. Layout

```
refactor/                    the live code (installable package "mdwater", py>=3.9)
  mdwater/                   library: array-in / dataclass-out physics + I/O
    constants.py config.py errors.py logging_utils.py   leaves (no internal deps)
    pbc.py                   the ONLY minimum-image / wrap / unwrap implementation
    species.py stats.py
    geometry/                distances, KD-tree wrappers, PBC centre of mass, rotation increments
    io/                      .lammpstrj eager reader, streaming .lammpstrj->HDF5, HDF5 loader, writers, data files
    ions/                    per-frame ion identification, continuous tracking, recombination, ion-pair seeding
    observables/             rdf, msd, rotational, hbond, hbond_network (wires, hops), ion_msd (decomposition), ion_distance
    water_box/               random rigid-water box generator (input preparation)
    trajectory.py            Trajectory facade: holds arrays, feeds observables (small/in-RAM use)
    viz/                     style.py (presets, colours, save_figure), plots.py (every 2D figure),
                             scene.py (3D scene file: display set, PBC placement, save/load),
                             render_config.py + render_geometry.py (what to draw; numpy only),
                             backends/pyvista.py (scene -> PNG/MP4; lazy import, extra viz3d); docs/VIZ_SPEC.md
    plotting.py              re-exports viz.plots 2D functions (compatibility shim; no 3D code)
  results/                   drivers (scripts, imported as `results.<name>`), outputs*/ are gitignored data
  tests/                     pytest suite (323 tests), synthetic fixtures in conftest.py
  notebooks/                 01 tutorial, 02 test-suite walkthrough, 03 ensemble evaluation, 04 mechanism + pipeline; _build_*.py generate them
src/ hist/ testing/          LEGACY pre-refactor code. Frozen, superseded. Do not edit or import.
docs/                        this documentation; docs/generated/ is machine-written by docs/tools/gen_index.py
```

## 2. Layering (enforced by convention, verified in generated/IMPORTS.md)

```
constants, errors, logging_utils          (leaves)
config            -> constants, errors
pbc               (numpy only)
species, stats, geometry/*                -> pbc, config, constants
io/*              -> errors, logging_utils          (io never imports physics)
ions/*            -> config, pbc, geometry.neighbors
observables/*     -> pbc, config, geometry, observables.hbond (network), observables.msd (ion_msd)
trajectory        -> io, ions, observables, species  (facade; imports everything below it)
viz/*             -> observables dataclasses, pbc, config, constants  (never trajectory or io; no file reading)
plotting          -> viz, observables dataclasses, pbc     (never trajectory)
results/*         -> any mdwater module; results modules import each other as `results.X`
```

Physics functions take plain numpy arrays and return dataclasses, so they work inside
the chunked driver loop without a `Trajectory`. `Trajectory` is for small, in-RAM
trajectories and the notebooks; the production driver bypasses most of it.

## 3. Data contracts

| quantity | shape | units / meaning |
|---|---|---|
| atoms (parsed) | (T, N, 5) float64 | columns `id, type, x, y, z`; rows sorted by atom id **per frame** (io sorts) |
| box_dim | (T, 3, 2) | per-frame `(lo, hi)` per axis, Å |
| box / box_size | (T, 3) or (3,) | per-frame edge lengths `hi - lo`, Å. Functions accept either; NPT runs **must** pass (T, 3) |
| positions | (T, n, 3) | Å, unscaled. **Origin convention: `x = xs * L`, i.e. relative to `lo`, not absolute** (see F6). Wrapped into the box in the dump sense |
| hydrogen / oxygen index | int | index into the per-species arrays (`species.split_species`), *not* the LAMMPS atom id |
| hydrogen_to_oxygen | (T, nH) or (nH,) int64 | nearest-O (PBC) owner of each H |
| ion indices | (T,) int64 | oxygen index of the tracked ion, **-1 = absent / track broken**; positions are NaN there |
| coordination | (nO,) int | H per O: 1 = OH-, 2 = H2O, 3 = H3O+ (`RecombinationConfig.ho_coord_*`) |
| time | ps | frame spacing `timestep_ps` is supplied by the caller (HDF5 stores no timesteps). Production: 0.0005 ps/frame = every MD step |
| MSD | Å^2 vs lag ps | windowed (all time origins) FFT estimator; D in Å^2/ps (x1e-4 -> cm^2/s) |
| min_residence, dwell | frames | thresholds are in frames, not time — rescale if the dump stride changes |

PBC: orthorhombic only (`TriclinicNotSupportedError` for non-zero tilts). Minimum image
= `vec - L*round(vec/L)` (`pbc.minimum_image`); unwrapping = cumulative per-step minimum
image using each step's starting box (`pbc.unwrap_trajectory`, NPT-safe).

## 4. Production pipeline (n=608 water + one OH-/H3O+ pair, NPT, 200 001 frames)

```
LAMMPS dump  trjwater.lammpstrj  (dump atom => id type xs ys zs, every step, ~12 GB)
  │  io.lammpstrj_stream.stream_lammpstrj_to_hdf5      (batched, once; skipped if .h5 exists)
  ▼
trjwater.h5                                             (HDF5 schema §5.1)
  │  results/run_full_analysis.py::analyze   — chunk loop, --chunk 5000 frames:
  │     Trajectory.from_hdf5(mode="full", snapshot_range=(a,b))  -> xs*L conversion
  │     track_ions (nearest-O coordination per frame)
  │     IonTrajectory.track_continuous(seed=last position of previous chunk)  -> first_oh/first_h3o
  │     every --hbond-stride 5 frames with a tracked ion: find_hydrogen_bonds (2.85 Å, hoo30 = Luzar–Chandler),
  │        ion_hbond_network (depth 3), connecting_wire (directed H3O+→OH- BFS since the F2 fix)
  │     every --msd-stride 10 frames: store oxygen positions + box
  │     every T//max_ion_frames frames with an ion: store O snapshot + box (ion RDF, ion distance)
  │  after loop: compute_msd + translational_diffusion (+ molecule-block jackknife),
  │     detect_recombination on full-resolution ion counts (dwell 200 frames = 100 fs),
  │     ion_pair_distance (per-frame box since the F4 fix), compute_ion_rdf, compute_rdf(OO),
  │     proton_jump_analysis (min_residence 20 = 10 fs), wire_lifetimes
  ▼
per-run dir: summary.json, ion_trace.npz, *.csv, *.png + *.pdf (2D only)   (§5.2, §5.3)
  │  results/decompose_ion_msd.py  (ion_trace.npz -> ion_msd_decomposition + block jackknife)
  │  results/replot_run.py         (run folder CSVs + summary.json + ion_trace.npz -> 2D figures only)
  │  results/build_scene.py        (HDF5 + ion_trace.npz + summary.json -> scene .npz/.json, §5.5; no rendering)
  │  results/render_scene.py       (scene + render config -> PNG / MP4 + <out>.render.json with caption notes)
  ▼
msd_decomp_{H3O,OH}.npz/.csv/.png, msd_decomposition_summary.json
  │  results/analyze_wire_compression.py (re-reads HDF5 around recombination; per-link wire geometry)
  │     length reference pooled over all runs (--reference-runs), so it runs after every run is analysed
  │  results/run_ensemble.py orchestrates all of the above per run (each stage skipped if output exists)
  ▼
results/ensemble_aggregate.py        -> ensemble_overview.json, ensemble_*.csv  (delete-one-run jackknife,
                                        Kaplan-Meier survival with censoring)
results/aggregate_msd_decomposition.py -> ensemble_msd_decomp_*.csv/png        (sums accumulators)
results/ensemble_compression.py, link_resolved_compression.py, proton_position.py,
results/scan_min_residence.py, scan_hbond_cutoff.py     -> ensemble/*.json/png  (sensitivity + mechanism)
results/recombination_direction.py  (ion_trace.npz + summary.json only) -> ensemble/recombination_direction.*,
                                        hop_activity_vs_distance.*  (who closes the gap; hop activity vs distance)
results/final_transfer_order.py   (HDF5 + ion_trace.npz) -> ensemble/final_transfer_order.*  (proton flip order)
results/transient_transfer_order.py (HDF5 + ion_trace.npz + wire timeseries) -> ensemble/transient_transfer_order.*
results/ion_solvation.py  (HDF5 + ion_trace.npz + Phase A/B JSON) -> <run>/solvation.npz, ensemble/ion_solvation.*
results/capture_radius.py (wire timeseries + ion_trace.npz + summary.json + final_transfer_order.json) -> ensemble/capture_radius.*
results/ion_rotation.py   (HDF5 + ion_trace.npz) -> <run>/rotation.npz, ensemble/ion_rotation.*
notebooks/03_ensemble_evaluation.ipynb presents the ensemble outputs
```

Input side: `results/generate_ion_inputs_n608.py` (water_box + displace_hydrogen_to_neighbour)
writes LAMMPS `.data` files with one seeded pair. Defaults: 0.90 g/cm³ (the
density this NNP settles at under NPT; `constants` keeps the literature 0.997) and initial ion
separations of 8–15 Å cycled over the runs.

## 5. On-disk contracts between stages

### 5.1 HDF5 mirror (`stream_lammpstrj_to_hdf5`, format_version 1)
- datasets `atoms` (T, N, 5) float64 — `id, type, x|xs, y|ys, z|zs` *as in the dump*, sorted by id per frame;
  `box` (T, 3, 2) float64 `(lo, hi)`. gzip-4 + shuffle, chunks `(min(100, batch/10, T), N, 5)`.
- attrs: `n_atoms`, `n_snapshots`, `columns` (str array), `scaled_in_file` (bool), `source_file`, `format_version`.
- No timesteps are stored. Readers (`load_hdf5_trajectory`, `Trajectory.from_hdf5`) multiply by L when
  `scaled_in_file` (dropping `lo`, F6).

### 5.2 `ion_trace.npz` (written by run_full_analysis; read by decompose_ion_msd, scan_min_residence,
aggregate_msd_decomposition, proton_position, analyze_wire_compression, recombination_direction,
final_transfer_order, transient_transfer_order, ion_solvation, capture_radius, ion_rotation)
| key | shape | meaning |
|---|---|---|
| first_h3o, first_oh | (end,) int64 | tracked ion oxygen index, -1 absent. Despite the name: continuity-tracked (`track_continuous`) since f7e76dd; lowest-index in older traces |
| h3o_pos, oh_pos | (end, 3) float64 | ion oxygen position, Å (xs*L convention), NaN where -1 |
| box | (end, 3) float64 | per-frame box lengths |
| timestep_ps | scalar | ps per frame |
| min_residence | scalar int | de-rattle threshold used by the driver (default for decompose_ion_msd) |
| tracking, max_hop_ang | scalar | provenance ("continuous", 3.5). Present in all traces since the 2026-12-20 re-run; absent in archived pre-f7e76dd traces |
`end` = recombination frame if recombined else T. Written with or without the H-bond stage (F13).

### 5.3 `summary.json` (per run; pooled by ensemble_aggregate via its SCALAR_KEYS)
Top level: `hdf5, n_frames, n_oxygen, timestep_ps, total_time_ps, msd_stride,
diffusion_coefficient_ang2_per_ps(_sem), diffusion_coefficient_cm2_per_s, msd_final_ang2,
diffusion_fit_lag_ps` (F30; absent = fit over 20–80 % of the run).
`recombination`: `recombined, frame, time_ps, dwell_frames, dwell_threshold_frames, ion_ever_present`
(the last key is absent in all existing outputs). `ions`: `frames_with_any_ion,
fraction_frames_with_ion, total_OH_detections, total_H3O_detections, max_simultaneous_OH/H3O,
coordination_histogram`. `ion_pair_distance`: `n_pair_frames, min_dist, max_dist`.
`rdf_pair_types`. `hbond_network`: cutoff/stride/depth, `hbond_criterion`, `wire_definition` (new with F2 fix), `frames_in_ion_lifetime,
sampled_frames (in lifetime since F5), sampled_frames_after_end (F5; absent = pre-fix), mean_{oh,h3o}_cluster_bonds(_sem), wire_present_fraction(_sem),
mean_wire_n_oxygens(_sem), mean_wire_lifetime_frames, n_wire_events,
jump_min_residence_frames, h3o_committed_hops, h3o_hop_rate_per_ps, h3o_mean_hop_distance_ang,
h3o_net_displacement_ang, h3o_hop_contribution, oh_committed_hops, oh_net_displacement_ang,
oh_hop_contribution` (`anim_frames`, the count of frames sampled for the removed 3D output, is
in summaries written before VIZ_SPEC phase 4 only; nothing reads it). `*_hop_contribution` is a diagnostic projection (F14), not
pooled by ensemble_aggregate; the mechanism fraction is `hop_fraction` below.

### 5.4 Other per-run files
`msd_oxygen.csv (t_ps,msd_ang2)`, `ion_counts.csv (frame,t_ps,n_OH,n_H3O)`,
`ion_pair_distance.csv (frame,t_ps,oh_h3o_distance_ang)` — read by ensemble_compression,
`rdf_{OH_ion,H3O_ion,OO}.csv (r_ang,g_r,g_r_sem)`,
`hbond_network_timeseries.csv (frame,t_ps,oh_cluster_bonds,h3o_cluster_bonds,wire_n_oxy,wire_oo_ang)`,
`wire_links.csv (frame,n_oxy,link,oo_ang)` — every link of every sampled wire in the ion lifetime,
link 1 = H3O+ end; read by link_resolved_compression as per-link reference.
**H-bond criterion tag** (`hbond_criterion`, all H-bond outputs since 2026-12-23): `hoo30` = H–O_d…O_a ≤ 30°
(default), `dha150` = D–H…A ≥ 150°. Files with `hbond_min_angle_deg` instead predate it
(`config.stored_hbond_criterion` reads both). Do not mix criteria.
`proton_jumps_h3o.csv (frame,t_ps,jump_distance_ang)`.
`msd_decomp_<sp>.npz` (save_decomposition): `dt, dimension, species, n_runs, n_hops,
n_frames_total, full_{n,s_tot,s_hop,s_veh}` (L,), `block_{n,s_tot,s_hop,s_veh}` (n_blocks, Lb) zero-padded.
Accumulators are unnormalised sums + origin counts, additive across runs (`IonMSDAccumulator.__add__`).
`msd_decomposition_summary.json` and `min_residence_scan.json` carry `hop_labelling` ("retro"; absent = pre-fix).
`msd_decomposition_summary.json` and `ensemble_summary.json` carry per species
`{hop,vehicular,cross}_fraction` = D_x/D_total `{value,error}`, jackknifed jointly (F14; sum to 1).
`ion_trace.npz` is written whether or not the H-bond stage runs (F13).

`ensemble/transient_transfer_order.json` episodes carry `first_cross_frame` (global frame, first δ > 0),
`ref_oxygens`, `ref_protons` (frozen wire, H3O+ end first) since 2026-12-20; `ion_solvation` refuses older files.

`<run>/solvation.npz` (results/ion_solvation.py): `provenance` (JSON string: code, hdf5, criteria,
hbond_cutoff_ang, before/after_fs, dt_fs, min_residence, identity), `criteria` (nA,) tags, `tau` (frames);
per frame of the trace (nA, T) int16, -1 = ion absent: `h3o_acc/don`, `oh_acc/don`,
`h3o_nbr_n/ready`, `oh_nbr_n/ready`; (T,) `h3o_delta`, `oh_delta` (float32), `h3o_partner`, `oh_partner`,
`ion_distance`; per event `ev_type` (index into EVENT_TYPES), `ev_frame0`, `ev_donor`, `ev_acceptor`,
`ev_committed`, `ev_back` (hop returns to the oxygen left by the previous hop, F29), `ev_d_before`, `ev_in_range`, and `ev_shells` (nA, n_ev, n_tau, 5) =
(donor A, donor D, acceptor A, acceptor D, bond present), transferring bond left out, -1 = not computed.

`<run>/rotation.npz` (results/ion_rotation.py): `provenance` (JSON string: code, hdf5, timestep_ps,
trace_min_residence, residences_frames, axes, identity, frames_wrong_h_count), `residences` (frames);
(T, 3) float32 unit axes, NaN = undefined: `h3o_raw`, `oh_raw` (raw pivot, owned H) and
`h3o_com_<m>`, `oh_com_<m>` per residence threshold m (committed pivot; H set of its last clean frame
during an excursion). Axes: OH- O→H, H3O+ normalised sum of the three O→H unit vectors.
`ensemble/ion_rotation.json`: `provenance` (code, runs, method, fit windows, min_pairs, residences),
`species.{h3o,oh}[]` one entry per residence threshold, each value `[value, jackknife error]`
(hop rate, back-hop fraction, ⟨P_l(cos α)⟩, τ_l follow / frame / jump model / jump only, D_r^frame,
D_r^(l) follow, `ln_tau{1,2}_model_over_direct` with paired jackknife, F28), `curves.{h3o,oh}` (C_l on a log lag grid, NaN below min_pairs; jump-angle histogram).

### 5.5 Scene file (`viz.scene.save_scene`, format_version 1; written by results/build_scene.py)
`<name>.npz` (no pickles) + `<name>.json`. F frames, nO / nH displayed atoms. Indices in `h3o`, `oh`,
`hbonds`, `wire` are display indices; `o_src` / `h_src` map them to per-species source indices.

| array | shape | meaning |
|---|---|---|
| o_pos, h_pos | (F,nO,3), (F,nH,3) | drawing positions, Å; drawn − stored = integer × that frame's box per axis |
| o_src, h_src | (nO,), (nH,) | per-species source index |
| box, frame, segment | (F,3), (F,), (F,) | per-frame box; global frame; segment number (hard cut between segments) |
| h3o, oh | (F,) | tracked ion oxygen (from ion_trace.npz, never re-identified), −1 = absent |
| hbonds, hbond_offsets, hbond_geom | (B,3), (F+1,), (B,3) | (donor O, H, acceptor O) among displayed atoms; O–O Å (minimum image), D–H…A deg, H–O_d…O_a deg (last column absent before 2026-12-23) |
| wire, wire_offsets | (W,), (F+1,) | directed H3O+ → OH- oxygens per frame (empty: none, incl. merged-gap frames) |
| shell | (nO,) | 0 = ion or wire oxygen in any frame, k = k-th H-bond shell (renderer fades k > 0) |

JSON: format_version, units, mode (clip/snapshot), timestep_ps, recombination_frame, hbond_cutoff_ang (2.85),
hbond_criterion, wire_definition, display_set_rule, shells, episodes, segments, gap_merge, pad,
frames_after, frame_stride, lookback_start, sources, git_commit, created. Readers: the phase-3 renderers.
Style, camera and resolution are not in the scene (render config).

## 6. Where each key algorithm lives

| algorithm | location | notes |
|---|---|---|
| minimum image, wrap, unwrap (NPT) | `mdwater/pbc.py` | only implementation; everything routes here |
| H -> O ownership, ion identification | `ions/tracker.py::assign_hydrogen_to_oxygen, identify_ions` | nearest O under PBC; coordination 1/3 |
| continuous ion tracking across frames/chunks/gaps | `ions/tracker.py::IonTrajectory.track_continuous` | nearest-to-previous, reject > 3.5 Å, re-seed after gap by lowest index |
| recombination | `ions/recombination.py::detect_recombination` | first `min_dwell` consecutive ion-free frames after an ion was seen |
| de-rattling (committed identity) | `observables/hbond_network.py::committed_identity(_flags)` | residence window, tail-commit rule |
| hop vs vehicular (vectors) | `observables/hbond_network.py::proton_jump_analysis` | retro labels, consistent with the ion-MSD split (F3 fix) |
| hop/veh/cross MSD decomposition | `observables/ion_msd.py::_cumulative_split` + `hbond_network.hop_step_labels` | retro labelling, displacement-conserving (F1 fix) |
| windowed FFT MSD | `observables/msd.py::_msd_sums, msd_sum_fft` | shared by MSD, ion MSD, rotational MSD |
| block / jackknife errors | `stats.py`; `ion_msd.py::block_decomposition, jackknife_diffusion` | fit window fixed once in ps |
| H-bond criterion | `observables/hbond.py::find_hydrogen_bonds` | O-O cutoff + H-O_d...O_a <= 30° (Luzar–Chandler; `HBondConfig.accepts_angles`) |
| Grotthuss wire | `observables/hbond_network.py::connecting_wire` | directed donor→acceptor shortest path (F2 fix); `directed=False` for comparison |
| RDF (NPT) | `observables/rdf.py` | one bin grid from the smallest selected box; per-frame density |
| Kaplan-Meier recombination survival | `results/ensemble_aggregate.py::survival_curve` | right-censoring |
| wire compression / per-link residuals | `results/analyze_wire_compression.py`, `link_resolved_compression.py` | length-controlled residuals |
| ion-pair seeding (inputs) | `ions/displacement.py::displace_hydrogen_to_neighbour` | pyramidal H3O+ placement |
| water box generation | `water_box/generator.py::generate_water_box` | grid + overlap relaxation + orientation search |
