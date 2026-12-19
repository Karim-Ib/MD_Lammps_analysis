verified against a819e85, 2026-12-19

# Status

## Done (in code at f7e76dd)
- Modular `mdwater` package replacing `src/` legacy; 187 tests pass (py3.9 venv).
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
   frames, measured from CSV); its summary.json was not re-run for that. F13 no output effect.
6. C-level hygiene: F6, F7, F8, F9, F10, F11, F15–F19.
7. Physics follow-ups not started: Yeh–Hummer finite-size correction for D; continuous charge
   coordinate (mCEC) for the decomposition; more runs (n=4 jackknife errors are ~50 % uncertain).
8. Open decision: `generate_ion_inputs_n608.py` defaults to 0.997 g/cm³ while production runs
   equilibrate at ~0.90 (NNP property; memory "production-state-point"). New inputs at 0.997
   are a different state point and must not be pooled with runs 0–4 unless decided.
9. Protocol note P1: runs start at 0 K; decide whether to discard the first ps.

## Stale results
None known for runs 0–4 (all regenerated 2026-12-19 at a819e85; pre-fix copies in
`results/outputs/pre_F2_F4_fix_45ebe7e/` and `pre_F1_fix_f7e76dd/`, kept outside `outputs_ensemble/`
because the aggregator globs recursively). Run 0 `recomb_window.json`/HTML visualisation not regenerated.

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
