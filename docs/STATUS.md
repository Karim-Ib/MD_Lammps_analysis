verified against f7e76dd, 2026-12-19

# Status

## Done (in code at f7e76dd)
- Modular `mdwater` package replacing `src/` legacy; 167 tests pass (py3.9 venv).
- Streaming dump → HDF5 and chunked production driver (`run_full_analysis.py`) that fits in RAM.
- NPT-correct unwrap and RDF bin grid (fixed 2026-07-25 per memory).
- Continuity-preserving ion tracking with chunk seeding (`track_continuous`), recombination
  that requires a prior ion, tail-commit rule, multi-origin rotational MSD, blocking curve,
  hop-ready cutoff constant, wire-cutoff scan, water-box violation count (all f7e76dd).
- Ensemble pipeline over n=608 runs 1–4 (+ pilot run_0) with jackknife errors and
  Kaplan–Meier recombination survival; wire-compression and link-resolved analyses.

## Open — suggested order
1. **F1 done** (retro, commit 45ebe7e; decomposition outputs regenerated 2026-12-19, see table below).
2. **F2 fixed in code (directed, commit 45ebe7e)** — regenerate wire statistics
   (run_full_analysis H-bond stage; hours per run, reads HDF5 on Z:) and the compression
   pipeline (analyze_wire_compression, link_resolved_compression, ensemble_compression, proton_position).
3. F4 per-frame box for ion-pair distance; re-run `ensemble_compression` approach curve.
4. F3 attribution (one-line change: use `hop_step_labels` in `proton_jump_analysis`) and F14: report D_hop/D_total as the mechanism fraction.
5. F5 window/lifetime fix, F13 trace outside the H-bond block (cheap, latent).
6. C-level hygiene: F6, F7, F8, F9, F10, F11, F15–F19.
7. Physics follow-ups not started: Yeh–Hummer finite-size correction for D; continuous charge
   coordinate (mCEC) for the decomposition; more runs (n=4 jackknife errors are ~50 % uncertain).
8. Open decision: `generate_ion_inputs_n608.py` defaults to 0.997 g/cm³ while production runs
   equilibrate at ~0.90 (NNP property; memory "production-state-point"). New inputs at 0.997
   are a different state point and must not be pooled with runs 0–4 unless decided.
9. Protocol note P1: runs start at 0 K; decide whether to discard the first ps.

## Stale results (regenerate after the fixes above)
| output | produced | why stale |
|---|---|---|
| `results/outputs*/neutral_run_*/summary.json` | 2026-07-25/26 | pre-f7e76dd: no `ion_ever_present`; OH- commits differ by the tail rule (run_1 97 vs 98); wire stats undirected (F2); ion distance constant box (F4) |
| `results/outputs*/neutral_run_*/ion_trace.npz` | 2026-07-25/26 | lowest-index reducer (no `tracking` key); contamination measured ~1e-5 → usable as is |
| `ensemble/ensemble_overview.json` wire/hop scalars | 2026-07-26 | F2, F3, F14 |
| `ensemble/ensemble_compression*`, `link_resolved_*`, `proton_position*` | 2026-07-26 | F2 (wire set), F4 (approach distance) |
| Memory notes `n608-ensemble-results`, `wire-compression-result` | 2026-07-26 | quote the numbers above; treat as provisional |

Regenerated 2026-12-19 at 45ebe7e (retro, `hop_labelling` key): per-run `msd_decomp_*` (runs 0–4),
`ensemble/ensemble_msd_decomp_*`, `ensemble_summary.json`, `min_residence_scan.*`. H3O+ pooled: D_tot 0.8275 ± 0.2110 =
veh 0.2082 ± 0.0175 + hop 0.6777 ± 0.1522 + cross −0.0585 ± 0.0792 Å²/ps; OH- unchanged (0.3068 / 0.1636 / 0.1710 / −0.0278).
Pre-fix copies: `results/outputs/pre_F1_fix_f7e76dd/` (kept outside `outputs_ensemble/`: the aggregator globs recursively).

Not stale: oxygen D (0.3181 ± 0.0091 Å²/ps), RDFs, recombination times / KM survival
(F4–F5 do not touch them; P1 adds ≤ 0.5 ps).
