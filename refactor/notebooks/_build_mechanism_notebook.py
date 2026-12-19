"""Build ``04_mechanism_and_pipeline.ipynb``.

Same convention as ``_build_notebooks.py``: edit this script and re-run rather
than hand-editing notebook JSON.

    python _build_mechanism_notebook.py
    jupyter nbconvert --to notebook --execute --inplace 04_mechanism_and_pipeline.ipynb

The notebook teaches the thesis analysis (ion tracking, de-rattling, retro
hop/vehicular labelling, the MSD decomposition with errors, directed Grotthuss
wires) on small synthetic cases whose answers can be checked by hand, then
runs the production pipeline end-to-end on a tiny synthetic trajectory and
finally reads real n=608 outputs if they exist on this machine.
"""
from __future__ import annotations

import json
from pathlib import Path


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": [ln + "\n" for ln in text.strip("\n").split("\n")]}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": [ln + "\n" for ln in text.strip("\n").split("\n")]}


def notebook(cells: list[dict], title: str) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python", "version": "3.9"},
            "title": title,
        },
        "nbformat": 4, "nbformat_minor": 5,
    }


CELLS = [
    md(r"""
# Ion transport mechanism and the production pipeline

This notebook explains, with code you can run, how `mdwater` answers the thesis
question: **how do the seeded H₃O⁺ / OH⁻ ions move — by carrying their own
molecule (vehicular) or by passing a proton along H-bonds (Grotthuss) — and what
happens right before they recombine?**

| § | topic | key functions |
|---|---|---|
| 1 | following *one* ion through time | `IonTrajectory.track_continuous` |
| 2 | rattling vs real hops; booking every step | `committed_identity`, `hop_step_labels` |
| 3 | hop statistics of one run | `proton_jump_analysis` |
| 4 | MSD decomposition D = D_veh + D_hop + D_cross, errors, hop fraction | `ion_msd_decomposition`, `jackknife_diffusion` |
| 5 | Grotthuss wires: directed paths, lifetimes | `connecting_wire`, `wire_lifetimes` |
| 6 | the production pipeline, end to end on a tiny trajectory | `results.run_full_analysis`, `results.decompose_ion_msd` |
| 7 | reading the real n=608 outputs (if present) | `summary.json`, `ion_trace.npz`, `ensemble_summary.json` |

Sections 1–6 use synthetic data only and run anywhere in a few seconds.
Prerequisite: `01_tutorial.ipynb` (PBC, H-bonds, ion identification).
Units throughout: Å, ps, frames; D in Å²/ps.
"""),
    code(r"""
import sys, json, tempfile
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Make `mdwater` and the `results` drivers importable when run from notebooks/.
REFACTOR = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
sys.path.insert(0, str(REFACTOR))
import mdwater
from mdwater.ions.tracker import IonFrame, IonTrajectory
from mdwater.observables.hbond import HBond
from mdwater.observables.hbond_network import (
    committed_identity, hop_step_labels, proton_jump_analysis,
    connecting_wire, wire_lifetimes, wire_bond_distances)
from mdwater.observables.ion_msd import (
    ion_msd_decomposition, block_decomposition, jackknife_diffusion, HOP_LABELLING)
np.set_printoptions(precision=3, suppress=True)
print("refactor dir:", REFACTOR)
"""),

    # ------------------------------------------------------------------ 1
    md(r"""
## 1. Following one ion through time

Each frame, every hydrogen is assigned to its nearest oxygen; an oxygen with 3 H
is H₃O⁺, with 1 H is OH⁻ (`identify_ions`). But a frame can contain **more than
one** candidate: during a proton transfer a second, short-lived H₃O⁺/OH⁻ pair can
appear somewhere else. Picking "the first one in the array" (`first_h3o`) then
makes the ion jump across the box — a fake displacement of ~10 Å in one 0.5 fs
step that would dominate any MSD.

`track_continuous` instead follows the ion: it takes the candidate closest to
where the ion was in the previous frame, and refuses moves larger than one O–O
shell (`max_hop_ang = 3.5 Å`) — a frame it cannot match becomes a gap (`-1`),
never a teleport.

Toy system: oxygens 0–4 on a line 2.5 Å apart, plus a far oxygen 5. The real ion
hops 2 → 3; at frames 3–4 a transient extra H₃O⁺ appears on oxygen 0 (lower index).
"""),
    code(r"""
O = np.array([[2.5*i, 0, 0] for i in range(5)] + [[10.0, 10.0, 10.0]], dtype=float)
T = 8
O_t = np.repeat(O[None], T, axis=0)            # static oxygens, (T, nO, 3)
box = np.array([30.0, 30.0, 30.0])
true_ion  = [2, 2, 2, 2, 3, 3, 3, 3]           # real H3O+ pivot oxygen
transient = {3: 0, 4: 0}                       # extra H3O+ on O0 at frames 3, 4

frames = []
for t in range(T):
    h3o = sorted({true_ion[t], transient.get(t, true_ion[t])})
    frames.append(IonFrame(oh_indices=np.array([5]), h3o_indices=np.array(h3o),
                           coordination=np.full(len(O), 2)))
traj = IonTrajectory(per_frame=frames)

idx_cont, pos_cont = traj.track_continuous(O_t, box, species="h3o")
print("true pivot      ", true_ion)
print("first_h3o()     ", traj.first_h3o().tolist(), " <- teleports to O0 (5 Å) and back")
print("track_continuous", idx_cont.tolist())
"""),
    md(r"""
In the pipeline `run_full_analysis` calls `track_continuous` chunk by chunk and
passes the last tracked position as `seed_position`, so chunk boundaries cannot
break the track. Everything time-differenced (MSD, hops, ion distance) uses this
series; `first_*` is kept only as a diagnostic.
"""),

    # ------------------------------------------------------------------ 2
    md(r"""
## 2. Rattling vs hops, and booking every step

A proton shuttles back and forth between two oxygens many times (each 0.5 fs
frame) before it really moves on. The raw identity series therefore flickers.
**De-rattling** (`committed_identity(idx, min_residence)`) accepts a new pivot only
after it has held the ion for `min_residence` consecutive frames (the pipeline
uses 20 frames = 10 fs).

That alone does not say how to book the *steps* during a flicker. The package
uses **retro labelling** (`hop_step_labels`): every step i−1 → i is booked
exactly once, as hop or vehicular —

* an excursion away from the committed pivot that **ends in a commit** elsewhere
  is a hop (all its steps, including via a short-lived intermediate);
* an excursion that **returns to the pivot** is vehicular (it was a rattle; its
  steps cancel);
* an excursion still open when an ion-present segment ends is vehicular —
  except that the **last** pivot of the data is committed even if it was held
  for fewer than `min_residence` frames (tail rule), so a final hop is not lost.

So `r_hop + r_veh` is exactly the raw path, and the total displacement can never
depend on the threshold.
"""),
    code(r"""
def show(raw, mr):
    raw = np.asarray(raw)
    com = committed_identity(raw, mr)
    lab = hop_step_labels(com, raw)
    print(f"raw        {raw.tolist()}")
    print(f"committed  {com.tolist()}   (min_residence={mr})")
    print(f"step label {['hop' if x else 'veh' for x in lab[1:]]}  (step i-1 -> i)\n")

print("rattle A->B->A: both steps vehicular, cancel")
show([0, 0, 1, 1, 0, 0, 0], mr=3)
print("hop A -> B (brief) -> C: both steps hop, one committed hop")
show([0, 0, 0, 1, 2, 2, 2, 2], mr=3)
print("new pivot reached in the last frames: committed by the tail rule -> hop")
show([0, 0, 0, 0, 1, 1], mr=3)
"""),

    # ------------------------------------------------------------------ 3
    md(r"""
## 3. Hop statistics of one run: `proton_jump_analysis`

Using the same labels, `proton_jump_analysis` counts committed hops and sums the
hop displacement vectors. For A → B → C with oxygens 2.5 Å apart, the single
committed hop carries the full **5.0 Å**, none of it vehicular.

`jump_contribution` (projection of the summed hop vector on the net
displacement) is printed in `summary.json` as a diagnostic, but it is **not a
mechanism measure**: it is divided by the length² of one run's net displacement and
swings from −0.04 to 1.30 across real runs. The mechanism
fraction is D_hop / D_total from §4.
"""),
    code(r"""
idx = np.array([0, 0, 0, 1, 2, 2, 2, 2])
pos = np.zeros((8, 3)); pos[3] = [2.5, 0, 0]; pos[4:] = [5.0, 0, 0]
res = proton_jump_analysis(idx, pos, np.array([100.0]*3), min_residence=3)
print("committed hops:", res.n_jumps, " at frames", res.jump_frames.tolist())
print("hop distance(s):", res.jump_displacements, "Å")
print("R_jump =", res.R_jump, " R_vehicular =", res.R_vehicular)
"""),

    # ------------------------------------------------------------------ 4
    md(r"""
## 4. MSD decomposition: D = D_veh + D_hop + D_cross

Split the ion's unwrapped path into its hop and vehicular parts,
r(t) = r_veh(t) + r_hop(t). Then

$$\mathrm{MSD}_{tot} = \mathrm{MSD}_{veh} + \mathrm{MSD}_{hop} + 2\,C_{cross},\qquad
D_{tot} = D_{veh} + D_{hop} + D_{cross}$$

(Einstein slopes / 6, from the fit window). The cross term is *physics*, not noise: in water a hop
is often followed by the molecule drifting back (anti-correlation), giving
D_cross < 0.

Synthetic test system (the same generator the regression tests use): a pivot
oxygen drifts slowly (vehicular), occasionally hops one 2.5 Å shell, sometimes
via a short-lived intermediate, and rattles; positions are wrapped into a 12 Å
periodic box.
"""),
    code(r"""
def shell_walk(T, mr_max, box, seed, p_rattle=0.002, p_hop=0.0005, drift=0.014):
    rng = np.random.default_rng(seed)
    idx = np.zeros(T, dtype=int); unwrapped = np.zeros((T, 3))
    site, site_pos, next_id, t = 0, np.zeros(3), 1, 1
    shell = lambda: (lambda v: 2.5 * v / np.linalg.norm(v))(rng.standard_normal(3))
    while t < T:
        site_pos = site_pos + rng.standard_normal(3) * drift         # vehicular drift
        r = rng.random()
        if r < p_rattle:                                             # rattle
            nb = site_pos + shell()
            for _ in range(int(rng.integers(1, mr_max))):
                if t >= T: break
                idx[t], unwrapped[t] = next_id, nb; t += 1
            next_id += 1; continue
        if r < p_rattle + p_hop:                                     # hop (maybe via B)
            if rng.random() < 0.5:
                mid = site_pos + shell()
                for _ in range(int(rng.integers(1, mr_max))):
                    if t >= T: break
                    idx[t], unwrapped[t] = next_id, mid; t += 1
                next_id += 1; site_pos = mid
            site, site_pos = next_id, site_pos + shell(); next_id += 1
        if t < T:
            idx[t], unwrapped[t] = site, site_pos; t += 1
    return idx, np.mod(unwrapped, box), unwrapped

box = np.array([12.0, 12.0, 12.0])
dt = 0.0005                                   # ps per frame, as in production
# 200 001 frames = 100 ps, like one production run. Rates are only order-of-
# magnitude H3O+-like: small drift (D_veh ~ 0.1 Å²/ps) and ~1 committed relocation
# per ps of one or two 2.5 Å shells (D_hop ~ 1-2 Å²/ps). The toy hops are
# uncorrelated, so D_cross ≈ 0 within error here; real hops are anti-correlated,
# which makes the real D_cross negative.
idx, pos, unwrapped = shell_walk(200001, 30, box, seed=1)
print(f"{len(np.unique(idx))} distinct pivot oxygens visited in {idx.size} frames")

acc = ion_msd_decomposition(idx, pos, box, dt, min_residence=20, species="H3O")
fit = (1.0, 5.0)                               # ps, as in the ensemble analysis
D = acc.fit_diffusion(fit_lag_ps=fit)
KEYS = ("D_total", "D_vehicular", "D_hop", "D_cross")
print({k: round(D[k], 3) for k in KEYS}, "Å²/ps")
print("sum veh+hop+cross =", round(D["D_vehicular"] + D["D_hop"] + D["D_cross"], 6))
"""),
    code(r"""
L = np.searchsorted(acc.lag_times, 10.0)
fig, ax = plt.subplots(figsize=(7, 4))
for name, y in [("total", acc.msd_tot), ("vehicular", acc.msd_veh),
                ("hop", acc.msd_hop), ("2·cross", 2 * acc.msd_cross)]:
    ax.plot(acc.lag_times[1:L], y[1:L], label=name)
ax.axvspan(*fit, color="grey", alpha=0.15, label="fit window")
ax.set(xlabel="lag (ps)", ylabel="MSD (Å²)", title="Synthetic ion: MSD decomposition")
ax.legend(); plt.show()
"""),
    md(r"""
### Error bars and the hop fraction

A single trajectory is one correlated sample, so the error comes from
resampling: split the run into blocks (`block_decomposition`), or — better —
use independent runs, and jackknife (`jackknife_diffusion`). The fit window is
fixed once in ps and reused for every leave-one-out sample.

`jackknife_diffusion` also returns the **mechanism fractions**
`hop_fraction = D_hop/D_total`, `vehicular_fraction`, `cross_fraction` (they sum
to 1), each jackknifed as a ratio so the correlation between numerator and
denominator is kept. In the pipeline, the per-run error uses 8 blocks and the
ensemble error uses leave-one-run-out.
"""),
    code(r"""
blocks = block_decomposition(idx, pos, box, dt, n_blocks=8, min_residence=20, species="H3O")
jk = jackknife_diffusion(blocks, fit_lag_ps=fit, point=acc)
for k in ("D_total", "D_vehicular", "D_hop", "D_cross",
          "hop_fraction", "vehicular_fraction", "cross_fraction"):
    v, e = jk[k]
    print(f"{k:<20}{v:8.3f} ± {e:.3f}")
"""),
    md(r"""
### D_total does not depend on the de-rattling threshold

`min_residence` decides *which* steps count as hops, so it moves weight between
the channels — but the total path is the same for every threshold, so **D_total
must not change at all**. This is the conserved quantity the test suite pins; the same scan on real data is `results/scan_min_residence.py`.
"""),
    code(r"""
mrs = [1, 5, 10, 20, 40, 80]
rows = []
for mr in mrs:
    d = ion_msd_decomposition(idx, pos, box, dt, min_residence=mr).fit_diffusion(fit_lag_ps=fit)
    rows.append([d["D_total"], d["D_vehicular"], d["D_hop"], d["D_cross"]])
rows = np.array(rows)
for mr, r in zip(mrs, rows):
    print(f"min_residence {mr:3d}: D_tot {r[0]:.6f}  veh {r[1]:.3f}  hop {r[2]:.3f}  cross {r[3]:+.3f}")
print("spread of D_total over thresholds:", np.ptp(rows[:, 0]))
"""),

    # ------------------------------------------------------------------ 5
    md(r"""
## 5. Grotthuss wires

A **wire** is a chain of H-bonds along which the excess proton could be relayed
from H₃O⁺ to OH⁻ in a concerted way. Each H-bond has a direction: donor O–H ⋯
acceptor O. A proton can only be passed *forward* along a bond — from the
donor's H to the acceptor — so a relay path must have every link pointing from
H₃O⁺ towards OH⁻. `connecting_wire(bonds, h3o, oh)` finds the shortest such
**directed** path. `directed=False` gives the undirected shortest path, shown
here for comparison only.

Toy: oxygens 0 (H₃O⁺) … 3 (OH⁻). The short route 0–1–3 has its second bond
pointing the wrong way (3 donates to 1); the longer route 0–2–4–3 is correctly
oriented.
"""),
    code(r"""
def bond(d, a):   # donor oxygen d, acceptor oxygen a
    return HBond(donor_o_idx=d, hydrogen_idx=0, acceptor_o_idx=a, oo_distance=2.8, dha_angle_deg=170.0)

bonds = [bond(0, 1), bond(3, 1),              # 0->1 ok, but 1<-3 points backwards
         bond(0, 2), bond(2, 4), bond(4, 3)]  # 0->2->4->3 all forward
print("undirected path:", connecting_wire(bonds, 0, 3, directed=False), "(not a relay path)")
print("directed wire  :", connecting_wire(bonds, 0, 3))
print("reverse query OH- -> H3O+:", connecting_wire(bonds, 3, 0), "(protons don't flow that way here)")
"""),
    md(r"""
On the real runs a directed wire exists for 4.7 ± 1.1 % of the ion lifetime
(mean 6.4 oxygens); counting undirected paths would give 7.7 %, i.e. many
H-bond paths between the ions cannot relay a proton. The final wire before
recombination is a directed relay path in every run (`docs/STATUS.md`). Note that all wire statistics depend strongly
on the H-bond cutoff (`results/scan_hbond_cutoff.py`).

### Wire lifetimes

The H-bond search is expensive, so the pipeline samples every 5th frame.
`wire_lifetimes` turns the sampled yes/no series into episode lengths; pass the
sampled frame numbers so that a stretch without samples (e.g. ion not tracked)
ends an episode instead of gluing two together.
"""),
    code(r"""
frames = np.array([0, 5, 10, 1000, 1005])     # nothing sampled between 10 and 1000
has_wire = np.ones(5, dtype=bool)
print("ignoring frame numbers:", wire_lifetimes(has_wire)[1], "samples (one merged episode)")
print("frame-aware           :", wire_lifetimes(has_wire, frames=frames, stride=5)[1], "frames (two episodes)")
"""),

    # ------------------------------------------------------------------ 6
    md(r"""
## 6. The production pipeline, end to end

For real data the steps above are chained by the drivers in `refactor/results/`
(full reference: `refactor/README.md` §10):

```
trjwater.lammpstrj ─► HDF5 (once) ─► run_full_analysis ─► summary.json, ion_trace.npz, CSVs, figures
ion_trace.npz ─► decompose_ion_msd ─► msd_decomp_*.npz, msd_decomposition_summary.json
all runs ─► ensemble_aggregate / aggregate_msd_decomposition / scan_min_residence / compression scripts
run folder (+ HDF5) ─► build_scene ─► scene .npz/.json ─► render_scene ─► PNG / MP4   (separate step)
```

3D pictures are not made by the analysis drivers: `build_scene` turns an analysed run into a
scene file (tracked ions, wire, H-bonds, PBC-consistent positions) and `render_scene` draws it
with PyVista; both take explicit output paths (tutorial §11c, README §6.12 and §10.2).

`run_ensemble` runs the per-run stages for many runs and **skips any stage whose
output already exists** — after a code change delete the affected outputs (not
`--force`, which also redoes the 12 GB HDF5 conversion).

Below, the same functions run on a tiny synthetic trajectory (8 waters, one
H₃O⁺/OH⁻ pair, 30 frames) written to a temporary folder, so you can see exactly
which files appear. On real data the only difference is the path and the run time
(~50 min per 200 001-frame run).
"""),
    code(r"""
from mdwater.config import AtomTypes
from mdwater.io.lammpstrj_stream import stream_lammpstrj_to_hdf5
from mdwater.io.writers import write_lammpstrj
from results import run_full_analysis, decompose_ion_msd
%matplotlib inline

def ion_pair_trajectory(path, n_frames=30, L=12.0):
    # 8 O on a 6 Å grid; O0 has 3 H (H3O+), O7 has 1 H (OH-), others 2 H.
    rng = np.random.default_rng(1)
    grid = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float) * 6 + 3
    offs = np.array([[0.97, 0, 0], [-0.3, 0.92, 0], [-0.3, -0.4, 0.85]])
    rows = [r for o in range(8) for r in [(2, o, None)] + [(1, o, h) for h in range({0: 3, 7: 1}.get(o, 2))]]
    atoms = np.zeros((n_frames, len(rows), 5)); bx = np.zeros((n_frames, 3, 2)); bx[:, :, 1] = L
    for t in range(n_frames):
        sh = 0.02 * rng.standard_normal((8, 3))
        for a, (typ, o, h) in enumerate(rows):
            p = grid[o] + sh[o] + (offs[h] if h is not None else 0.0)
            atoms[t, a] = (a + 1, typ, *np.mod(p, L))
    write_lammpstrj(path, atoms, bx, scaled=False)

work = Path(tempfile.mkdtemp(prefix="mdwater_demo_"))
ion_pair_trajectory(work / "demo.lammpstrj")
stream_lammpstrj_to_hdf5(work / "demo.lammpstrj", work / "demo.h5")        # stage 1
out = work / "run"
summary = run_full_analysis.analyze(                                        # stage 2
    work / "demo.h5", out, timestep_ps=5e-4, msd_stride=1, chunk=10,
    rdf_max_frames=30, dwell_frames=5, max_ion_frames=30, atom_types=AtomTypes(),
    hbond_stride=5, jump_min_residence=3)
print(sorted(p.name for p in out.iterdir()))
"""),
    code(r"""
s = json.loads((out / "summary.json").read_text())
print("recombination:", s["recombination"])
print("ion pair distance:", s["ion_pair_distance"])
hb = s.get("hbond_network", {})
print("wire definition:", hb.get("wire_definition"))
print("wire present fraction:", hb.get("wire_present_fraction"), "±", hb.get("wire_present_fraction_sem"))

z = np.load(out / "ion_trace.npz")
print("\nion_trace keys:", z.files)
print("tracked H3O+ pivot per frame:", z["first_h3o"][:10], "...  tracking =", z["tracking"])
"""),
    md(r"""
`ion_trace.npz` is everything the decomposition needs, so stage 3 never touches
the trajectory again. (This toy ion pair never hops, so its hop channel is empty;
the output format is what matters here.)
"""),
    code(r"""
dec = decompose_ion_msd.run(out / "ion_trace.npz", out, n_blocks=4, min_residence=None,
                            fit_range=(0.1, 0.5), fit_lag_ps=None)
print(json.dumps(dec["species"]["H3O"], indent=1)[:600])
"""),

    # ------------------------------------------------------------------ 7
    md(r"""
## 7. Reading the real n=608 outputs

If the production outputs exist on this machine (`refactor/results/outputs_ensemble/`,
git-ignored), this section reads them; otherwise it says so. The full presentation
of the ensemble is `03_ensemble_evaluation.ipynb`; current numbers with their
provenance are in `docs/STATUS.md`.
"""),
    code(r"""
E = REFACTOR / "results" / "outputs_ensemble"
run1 = E / "neutral_run_1"
if not (run1 / "summary.json").exists():
    print("No production outputs here -- run the pipeline (refactor/README.md §10).")
else:
    s = json.loads((run1 / "summary.json").read_text())
    hb = s["hbond_network"]
    print(f"run_1: {s['n_frames']} frames, oxygen D = {s['diffusion_coefficient_ang2_per_ps']:.3f} "
          f"± {s['diffusion_coefficient_ang2_per_ps_sem']:.3f} Å²/ps")
    print(f"recombination at {s['recombination']['time_ps']} ps")
    print(f"H3O+ committed hops {hb['h3o_committed_hops']}, rate {hb['h3o_hop_rate_per_ps']:.2f}/ps; "
          f"wire present {100*hb['wire_present_fraction']:.1f} %  ({hb['wire_definition']})")
    z = np.load(run1 / "ion_trace.npz")
    t = np.arange(z["first_h3o"].size) * float(z["timestep_ps"])
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(t, z["first_h3o"], lw=0.4)
    ax.set(xlabel="time (ps)", ylabel="H3O+ pivot oxygen index",
           title="run_1: which oxygen carries the excess proton (continuity-tracked)")
    plt.show()
"""),
    code(r"""
ens_file = E / "ensemble" / "ensemble_summary.json"
if ens_file.exists():
    ens = json.loads(ens_file.read_text())
    for sp in ("H3O", "OH"):
        d = ens[sp]
        print(f"{sp:4s} ({d['n_runs']} runs, {d['error_method']}, fit {d['fit_lag_ps']} ps)")
        for k in ("D_total", "D_vehicular", "D_hop", "D_cross", "hop_fraction"):
            if k in d:
                print(f"   {k:<14}{d[k]['value']:8.4f} ± {d[k]['error']:.4f}")
else:
    print("No ensemble decomposition yet (results/aggregate_msd_decomposition.py).")
"""),

    md(r"""
## Recap

* Track **one** ion continuously; never difference `first_*`.
* De-rattle with `min_residence`, then book every step with retro labels — the
  total path, and therefore D_total, is independent of the threshold.
* Report the mechanism as D_hop/D_total (`hop_fraction`) with a jackknife error,
  not as a projection of one run's net displacement.
* A Grotthuss wire is a **directed** donor→acceptor path H₃O⁺ → OH⁻; its statistics
  depend on the H-bond cutoff.
* The pipeline is resumable (stages skip existing outputs) and every output
  carries provenance keys (`wire_definition`, `hop_labelling`, `tracking`).

Next: `03_ensemble_evaluation.ipynb` for the pooled results; `refactor/README.md`
§6.9–6.10 and §9–10 for the API, the physics conventions and the command
reference.
"""),
]


def main() -> None:
    out = Path(__file__).parent / "04_mechanism_and_pipeline.ipynb"
    out.write_text(json.dumps(
        notebook(CELLS, "Ion transport mechanism and the production pipeline"), indent=1),
        encoding="utf-8")
    print(f"wrote {out}  ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
