verified against f7e76dd, 2026-12-19

# Modules

Per module: purpose, the entry points that are actually used, pitfalls (→ finding IDs in
FINDINGS.md). Signatures, line numbers, callers/callees: `docs/generated/API_INDEX.md`,
`CALL_GRAPH.md`, `IMPORTS.md`. Paths are under `refactor/`.

## mdwater core

| module | purpose | real entry points | pitfalls |
|---|---|---|---|
| `constants.py` | CODATA constants, masses, rigid-water geometry, H-bond cutoffs (3.5 Å structural vs 2.85 Å hop-ready), RDF defaults | `HBOND_OO_HOPREADY_ANGSTROM`, `water_density_to_number_density` | F19 mass label; `WATER_DENSITY_G_PER_CM3` = 0.997 ≠ NNP equilibrium 0.90 |
| `config.py` | frozen config dataclasses; all defaults live here | `AtomTypes`, `HBondConfig`, `RDFConfig`, `MSDConfig`, `RecombinationConfig` | `MSDConfig.timestep_ps` is the *frame* spacing; `RecombinationConfig` has no validation; thresholds in frames |
| `errors.py` | exception hierarchy (`MDWaterError` base) | `TriclinicNotSupportedError`, `ConfigError` | — |
| `logging_utils.py` | package logger with NullHandler | `get_logger` | — |
| `pbc.py` | the only minimum-image / wrap / unwrap / circular-mean code | `minimum_image`, `unwrap_trajectory`, `clip_for_ckdtree`, `circular_mean` | orthorhombic only; `unwrap_trajectory` warns if a step > 0.25 L |
| `species.py` | split (T,N,5) into H/O slices by type | `split_species` | checks index stability on 3 frames only |
| `stats.py` | block average, blocking curve, jackknife, `format_pm` | `block_average`, `jackknife` | `n_blocks=8` is a convention — check `blocking_curve` |
| `trajectory.py` | facade for in-RAM use: constructors + cached species/ions + observable shortcuts | `Trajectory.from_hdf5(mode="full", snapshot_range=…)`, `.oxygen_positions`, `.box_size`, `.ion_trajectory()`, `.hydrogen_to_oxygen` | F6 lo dropped; F9 cache ignores config; F16 ion RDF via lowest index; `mode="lazy"` still materialises (use snapshot_range) |
| `plotting.py` | compatibility shim: re-exports the 2D API of `viz.plots` | `plot_rdf_grid_from_directory` | no 3D code since VIZ_SPEC phase 4 (3D = `viz.scene` + `viz.backends.pyvista`); new code imports `viz.plots` |
| `viz/style.py` | presets (thesis/slides), reserved colours, mathtext labels, save helper | `THESIS`, `SLIDES`, `style_context`, `save_figure`, `COLORS` | apply only via `style_context` (rcParams restored); `save_figure` re-enters it (tick formatting is read at draw time); thesis writes PDF + PNG |
| `viz/scene.py` | scene file for 3D renderers: display set, PBC drawing positions, ion highlights from the trace, save/load | `build_scene`, `place_atoms`, `select_display_set`, `load_ion_trace`, `clip_segments`, `save_scene`/`load_scene` | arrays in, never opens a trajectory; rejects traces without `tracking="continuous"`; placement re-seeds at every segment (hard cut); bonded drawn distances = minimum image, non-bonded drawn distances may exceed it; H-bonds stored only between displayed atoms |
| `viz/render_config.py` | look, camera, output size (JSON), separate from the scene | `RenderConfig`, `Look`, `Camera`, `Output` | colours default to `style.COLORS`; unknown keys rejected; atom radii = `vdw_scale` × Bondi radii (`constants.VDW_RADIUS_*`); `ssao` off by default (darkens atoms inside halos); `font_size` is px at 1080 p |
| `viz/render_geometry.py` | what each frame shows, numpy only | `oh_sticks`, `stick_strength`, `transfer_protons`, `hbond_opacity`, `camera_centres`, `default_view`, `overlay_lines`, `legend_entries`, `crop_box`, `mesh_resolution`, `parallel_scale` | sticks by drawn O-H distance (full < 1.10 Å, 0 > 1.45 Å), not by assignment; gold = H of wire H-bonds; camera smoothed per segment, atoms never; sticks and H-bond tubes end on the atom surfaces (`surface_segments`) |
| `viz/backends/pyvista.py` | PyVista renderer: snapshot PNG, resumable PNG frames -> MP4, interactive camera pick | `render_snapshot`, `render_clip`, `pick_camera`, `quiet_vtk` | draws only what `render_geometry` returns; depth peeling + front faces only, so a translucent atom is one layer (`shell_opacity` is that layer's opacity); existing frame PNGs are reused (delete the frames dir after changing the look); trimmed stills are re-rendered larger (window capped at 8192 px), never resampled; mathtext needs matplotlib (ASCII fallback); `pick_camera` stores a perspective camera (orthographic scale is derived from it) |
| `viz/plots.py` | every 2D figure, `(fig, ax)` out, common `**opts` | `plot_msd_decomposition`, `plot_compression_ensemble`, `hull_moving_average` | titles only in slides, so numbers go in legend/text box; labels must stay ASCII + mathtext (cmr10 lacks Unicode Å, ⁺, −); `hull_moving_average` NaN for the first `(window−1)+(round(√window)−1)` points (F20 fixed) and lags the data |

## mdwater.geometry
| module | purpose | entry points | pitfalls |
|---|---|---|---|
| `distances.py` | dense min-image distance matrices | `cross_pairwise_distances` (no internal callers) | O(N²) memory |
| `neighbors.py` | periodic cKDTree with clipping | `build_kdtree`, `nearest_species` | — |
| `com.py` | PBC circular-mean CoM, dipole vector, rotation increment | `com_water`, `com_dynamic`, `delta_phi` | F12 fractional-space dipole (non-cubic only) |

## mdwater.io
| module | purpose | entry points | pitfalls |
|---|---|---|---|
| `lammpstrj.py` | eager dump reader, header meta, snapshot counter, id sort | `read_lammpstrj`, `count_snapshots`, `sort_atoms_by_id` | F6 `_apply_scale`; F15 fixed header layout, timesteps discarded; prefers `xs` over `x` when both present |
| `lammpstrj_stream.py` | batched dump → HDF5 (schema: ARCHITECTURE §5.1) | `stream_lammpstrj_to_hdf5` | idempotent: existing output is returned untouched (even if stale) |
| `hdf5_backend.py` | open HDF5, optional frame window | `load_hdf5_trajectory` | F7 `_RangeView` indexing (lazy + range) |
| `lammps_data.py` | LAMMPS data reader (atomic/charge/full) | `read_lammps_data` | F8 blank line; rows not sorted by id |
| `writers.py` | dump / data writers | `write_lammpstrj`, `write_lammps_data_snapshot` | fake timesteps |

## mdwater.ions
| module | purpose | entry points | pitfalls |
|---|---|---|---|
| `tracker.py` | per-frame ion identification; continuous single-ion track | `track_ions`, `identify_ions`, `IonTrajectory.track_continuous`, `assign_hydrogen_to_oxygen` | `first_oh/first_h3o` are diagnostic (lowest index) — never difference them; F17 re-seed by lowest index after a gap |
| `recombination.py` | first sustained ion-free window after an ion existed | `detect_recombination` | must be run on the whole trajectory (driver does), not per chunk |
| `displacement.py` | seed an OH-/H3O+ pair by moving one H (pyramidal placement) | `displace_hydrogen_to_neighbour` | always moves the donor's first H; `target_oo_distance` is the initial ion separation: the input driver's default 2.8 Å is a contact pair, runs 0–4 started at 10–15 Å (F31, `--target-oo`) |

## mdwater.observables
| module | purpose | entry points | pitfalls |
|---|---|---|---|
| `hbond.py` | per-frame Luzar-Chandler-style H-bonds | `find_hydrogen_bonds` (~150 ms/frame at n=608) | criterion = O-O + H-O_D…O_A ≤ 30° (exact LC, tag `hoo30`); the pre-2026-12-23 default D-H…A ≥ 150° (`dha150`) gives ~19 % fewer bonds (F23) and is kept for sensitivity only; `build_hbond_wire` is an unused BFS |
| `hbond_network.py` | ion network, connecting wire, wire geometry, de-rattling, hop/vehicular vectors, transition structures | `connecting_wire`, `wire_bond_distances`, `committed_identity(_flags)`, `proton_jump_analysis`, `wire_episodes`, `last_wire_episode`, `wire_lifetimes` | F2 fixed: `connecting_wire` directed by default, pass (H3O+, OH-) in that order; `hop_step_labels` = retro hop/veh step labels; F3 fixed (`proton_jump_analysis` uses retro labels); F10 commit after gap; `jump_contribution` is a diagnostic only (F14) — use `hop_fraction`; `wire_lifetimes(frames=, stride=)` splits at sample gaps (F5) |
| `ion_msd.py` | hop/veh/cross MSD decomposition with additive accumulators, block jackknife | `ion_msd_decomposition`, `block_decomposition`, `jackknife_diffusion`, `save/load_decomposition`, `IonMSDAccumulator` | F1 fixed (retro, conserving; `HOP_LABELLING` provenance); F11 blocks re-derive identity |
| `msd.py` | windowed FFT MSD + Einstein fit | `compute_msd`, `translational_diffusion`, `msd_sum_fft` | default `fit_range` (0.2, 0.8) is long-lag; drivers fit 1–5 % / explicit ps |
| `rdf.py` | species and ion-centred RDFs under NPT | `compute_rdf`, `compute_ion_rdf`, `RDFResult.coordination_number` | — |
| `rotational.py` | rotational MSD (4 D_r t), P1/P2 correlations | `rotational_msd`, `rotational_diffusion` | not run in production |
| `ion_distance.py` | per-frame min-image ion separation | `ion_pair_distance` | pass a (T,3) box under NPT (F4 fixed in the driver) |
| `proton_transfer.py` | flip order in a frozen wire: per-link δ, committed flips with hysteresis, charge ladder, order class | `link_delta`, `flip_times`, `charge_ladder`, `classify_order`, `clean_reference_wire`, `first_flip`, `first_link_position`, `uniform_first_link_null` | pass `initial_state=-1` when the reference has every proton on its donor (else the start side is inferred from the first frame beyond ±delta0); leaks before the reference are expected (wire not assembled yet) |
| `recombination_approach.py` | gap-closing split (Shapley per step, retro labels), committed hops with distance to the partner, committor over approach segments | `closure_split`, `hop_events`, `isotropic_toward_probability`, `step_hop_labels`, `committor_by_minimum` | labels must be computed on the whole series, then sliced (retro context); tail-committed hops at a recombination cut are the final transfer, not approach hops; isotropic null exact only for d + l < L/2; committor: caller removes censored segments |
| `ion_rotation.py` | ion body axes (OH- bond, H3O+ threefold axis), C_1/C_2 of the charge-following and one-O* axis, D_r from correlation times, back-hop fraction, extended-jump-model prediction; frame/hop rotational MSD (diagnostic only) | `ion_axis`, `orientation_tcf`, `tcf_time`, `d_r_from_times`, `jump_angles`, `back_hop_fraction`, `jump_frame_tau`, `ion_rotational_msd` | **no D_r from the rotational MSD** (F24: a jittering axis makes ⟨φ²⟩ grow, D_r depends on the stride); C_l on the *committed*-pivot axis (raw follows rattles); at short residence most committed hops are back-hops, so the jump model needs the residence scan; jump factor uses the measured vector jump angle, 1 − ⟨P_l(cos α)⟩; report both τ_1 and τ_2 of model vs direct (F28); ⟨P_2⟩ ≈ 0 needs a broad jump-angle distribution (P_2(90°) = −0.5) |
| `solvation.py` | ion H-bond shells, proton sharing δ, presolvation flags of one transfer, event-aligned windows | `hydrogen_bonds_of` (H-bonds of a few oxygens, ~9 ms/frame for both ions + shells), `shell_counts`, `most_shared_proton`, `transfer_shells`, `presolvated`, `event_aligned` | read shells at the last frame with the proton on its donor (after the crossing the transferring bond reverses and is counted); δ never changes sign for a nearest-O ion (plot |δ|); no Zundel threshold default (sweep); counts depend on the H-bond angle (F23) |

## mdwater.water_box
| `generator.py` | random rigid-water box: perturbed grid, O-O overlap relaxation, orientation search for H | `generate_water_box`, `WaterBoxSpec`, `write_lammps_data`, `intermolecular_contacts` | check `n_min_OO_violations == 0`; orthorhombic only (raises for tilted cells, F18); output keeps simple-cubic O order (σ ≈ 0.16 Å at 0.90 g/cm³) and has no H-bond network: equilibrate as pure water before seeding ions (FINDINGS P1) |

## results/ (drivers)
| script | role | reads → writes | pitfalls |
|---|---|---|---|
| `run_full_analysis.py` | production per-run analysis (chunked) | HDF5 → summary.json, ion_trace.npz, CSVs, 2D figures (no 3D since VIZ_SPEC phase 4) | F4 fixed (`paired_ion_separation`); F5 fixed (`hbond_window_stats`); F13 fixed (trace always written) |
| `decompose_ion_msd.py` | ion-MSD decomposition + block jackknife per run | ion_trace.npz → msd_decomp_*.{npz,csv,png}, msd_decomposition_summary.json | per-run default fit window is 1–5 % of the run (differs per run); the ensemble uses 1–5 ps |
| `run_ensemble.py` | orchestrates convert → analyze → decompose → wire compression per run; stages skipped if output exists | Z:/…/trjwater.lammpstrj → outputs_ensemble/<run>/ | skip-if-exists means code fixes do **not** propagate; `--force` also re-converts the HDF5 — delete the stage outputs instead |
| `ensemble_aggregate.py` | across-run jackknife pooling, Kaplan-Meier survival | per-run summary/CSVs → ensemble_overview.json, ensemble_*.csv | pools wire_present_fraction (F2); does not pool hop_contribution (F14) — mechanism fraction is in aggregate_msd_decomposition's ensemble_summary.json |
| `aggregate_msd_decomposition.py` | sums per-run accumulators | msd_decomp_*.npz → ensemble_msd_decomp_* | `rglob`s `--root`: any copy of msd_decomp_*.npz below it is pooled (keep backups elsewhere) |
| `scan_min_residence.py` | sensitivity of the split to min_residence | ion_trace.npz → min_residence_scan.json | D_total invariant by construction (true since the F1 fix; was false at f7e76dd) |
| `scan_hbond_cutoff.py` | wire statistics vs O-O cutoff | HDF5 + ion re-tracking | inherits F2 |
| `analyze_wire_compression.py`, `link_resolved_compression.py`, `ensemble_compression.py`, `proton_position.py` | pre-recombination wire geometry, per link, event-aligned | HDF5 + ion_trace.npz (+ ion_pair_distance.csv) | residual reference pooled over **all** runs incl. the non-recombining one (F25): pass every run; lengths without ≥ 10 reference samples give NaN; terminal rank only among episodes of comparable length (F26) |
| `recombination_direction.py` | Figure 1 (gap closing per recombining run) + Figure 2 (hop rate / direction vs ion distance, jackknife over runs) | ion_trace.npz + summary.json → ensemble/recombination_direction.{json,png,pdf}, per-run CSV, hop_activity_vs_distance.{csv,png,pdf} | window ends ≥ min_residence frames before recombination (final transfer unresolved, its start distance reported); Figure 2 drops tail-committed hops; bins stop at 12 Å by default |
| `transient_transfer_order.py` | Figure 4: which link flips first over all transient wire episodes; commit probability of an attempt by end | HDF5 + ion_trace.npz + hbond_network_timeseries.csv → ensemble/transient_transfer_order.{json,png,pdf} | episodes = n_wire_events definition; the episode running into recombination is excluded (Phase A); first events after a proton left the set are excluded; few committed flips (15 of 697 episodes) |
| `ion_solvation.py` | Figures 5–8: ion shells, proton sharing, presolvation around hops / wire attempts / final transfers, at two H-bond criteria (`hoo30`, `dha150`), hops split into new hops and back-hops (F29) | HDF5 + ion_trace.npz + ensemble/{transient,final}_transfer_order.json → `<run>/solvation.npz` (every frame), ensemble/ion_solvation.json, solvation_shells_*, presolvation_{aligned,attempts}_*, proton_sharing.{png,pdf} | needs Phase B JSON with `first_cross_frame` (re-run older ones); ~14 ms CPU/frame per run (runs in parallel, ~40 min for run 4); identity = raw first_h3o/first_oh per frame; attempts read at tau = −1 frame, hops at tau = 0 |
| `ion_rotation.py` | Figures 10–11: ion reorientation C_l, D_r from times, jump-model prediction vs the jump residence threshold | HDF5 + ion_trace.npz → `<run>/rotation.npz`, ensemble/ion_rotation.json, rotation_tcf.{png,pdf}, rotation_jump_scan_l{1,2}.{png,pdf} | ~1.8 ms/frame (≈30 min for run 4, runs in parallel); thresholds fixed at the runs stage (re-run with --force to change); fit windows `--tcf-window` 0.5–3 ps, `--frame-window` 0.5–2 ps (after the cage drop; 0.1–0.5 fits libration and halves the model τ_2), `--min-pairs` 10⁴ (short one-O* intervals at small thresholds) |
| `capture_radius.py` | Figure 9: committor over wire episodes vs fewest links / closest ion distance | hbond_network_timeseries.csv + ion_trace.npz + summary.json → ensemble/capture_radius.{json,png,pdf}, capture_radius_episodes.csv | wire series = production cutoff (2.85 Å hop-ready); gap-merge sensitivity in missed samples; censored = non-recombining run's episode at the trajectory end; final episodes cut at the pre-transfer reference frame (F27), so run `final_transfer_order` first; 4 successes only |
| `final_transfer_order.py` | Figure 3: order of the proton flips in each final transfer | HDF5 + ion_trace.npz + summary.json → ensemble/final_transfer_order.{json,png,pdf}, per-event CSV | reference = latest clean directed wire ≥ min_residence before recombination; flips only after it; validity: completion, leaks after reference, max proton step, δ0 robustness |
| `generate_ion_inputs_n608.py` | net-neutral input generation with SeedSequence scheme | → .data + manifest.json | defaults 0.90 g/cm³ and 8–15 Å ion separation, cycled over runs; use a multiple of 5 runs |
| `make_subset.py` | first N frames of a dump | — | — |

## notebooks/
`_build_notebooks.py` (01, 02), `_build_ensemble_notebook.py` (03), `_build_mechanism_notebook.py` (04
mechanism + pipeline) generate the notebooks (code lives in strings, so the call graph does not see it; the
`.ipynb` imports are indexed in IMPORTS.md). After editing a builder: run it, then
`jupyter nbconvert --to notebook --execute --inplace <nb>.ipynb` (all four executed clean 2026-12-19;
02 = 64 PASS). 03 and 04 §7 read `results/outputs_ensemble/` and degrade gracefully if absent.

## tests/
187 tests; synthetic fixtures (`conftest.py` builds water boxes). Import-based coverage map in
`generated/IMPORTS.md`: no direct tests for `geometry.distances`, `geometry.neighbors`,
`observables.ion_distance`, `logging_utils`. D_total invariance (F1), directed wires (F2), intermediate-hop jumps (F3) and NPT ion
distance (F4) are tested since 2026-12-19.
