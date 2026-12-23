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
| 8 | figure gallery: every `mdwater.viz.plots` figure of the mechanism analysis | `plot_*` (24 functions) |

Sections 1–6 use synthetic data only and run anywhere in a few seconds. Figures are drawn
with `mdwater.viz.plots` (the same functions the drivers use); each returns `(fig, axes)`
and accepts `style="thesis"|"slides"` plus overrides such as `xlim=`, `ylabel=`, `title=` (the thesis style draws no titles: a
LaTeX caption replaces them; `style="slides"` does).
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
from mdwater.viz import plots
np.set_printoptions(precision=3, suppress=True)
# Every results driver selects matplotlib's file-only "Agg" backend when imported, which
# silently stops figures from appearing in a notebook. Re-enable inline display after
# importing a driver (done here and in sections 6 and 8).
%matplotlib inline

def synthetic(fig):
    # The thesis style draws no titles, so mark figures made from invented data on the figure itself.
    fig.text(0.995, 0.995, "SYNTHETIC INPUT (API demo)", ha="right", va="top",
             color="#b00000", fontsize=9, fontweight="bold")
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
# plot_msd_decomposition: the four channels, their sum as a check, D values in a box.
fig, ax = plots.plot_msd_decomposition(acc, fit=D, max_lag_fraction=0.1)
synthetic(fig)
"""),
    md(r"""
The same walk's hop record: `proton_jump_analysis` on the whole series, drawn with
`plot_proton_jump_summary` — (a) committed hops accumulate in steps; (b) how much of the
net displacement the summed hop vector carries.
"""),
    code(r"""
pj = proton_jump_analysis(idx, pos, box, min_residence=20)
print(f"{pj.n_jumps} committed hops in {idx.size * dt:.0f} ps")
fig, axes = plots.plot_proton_jump_summary(pj, timestep_ps=dt)
synthetic(fig)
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
    md(r"""
The pipeline stores the sampled wire per frame in `hbond_network_timeseries.csv`
(`wire_n_oxy`, 0 = no wire; `wire_oo_ang`, NaN = no wire). Three plots read those columns;
here they are fed a made-up series (two wire episodes, the second shrinking and compressing
before a recombination at 10 ps). §8 draws them for a real run.
"""),
    code(r"""
t_w = np.arange(0, 10, 0.0025)                          # ps, every 5th frame
n_w = np.zeros(t_w.size, int)
n_w[(t_w > 2) & (t_w < 3.5)] = 6
n_w[t_w > 8] = np.where(t_w[t_w > 8] < 9.2, 5, 3)
rng_w = np.random.default_rng(0)
oo_w = np.where(n_w > 0, 2.72 - 0.08 * (t_w > 9.5) + 0.03 * rng_w.standard_normal(t_w.size), np.nan)

synthetic(plots.plot_wire_length_timeseries(n_w, time=t_w, recombination_x=10.0, smooth_window=20)[0])
synthetic(plots.plot_wire_oo_distance(oo_w, time=t_w, recombination_x=10.0)[0])
synthetic(plots.plot_wire_length_histogram(n_w[n_w > 0], bins=4)[0])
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
    pj1 = proton_jump_analysis(z["first_h3o"], z["h3o_pos"], z["box"],
                               min_residence=int(z["min_residence"]))
    print(f"committed hops from ion_trace.npz: {pj1.n_jumps} (summary.json: {hb['h3o_committed_hops']})")
    fig, axes = plots.plot_proton_jump_summary(pj1, timestep_ps=float(z["timestep_ps"]),
                                               )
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

    # ------------------------------------------------------------------ 8
    md(r"""
## 8. Figure gallery: the mechanism figures from `mdwater.viz.plots`

Every driver draws its figures with one function from `mdwater.viz.plots`, and those
functions take plain arrays, so any figure can be redrawn (restyled, cropped, combined)
from the files a driver wrote, without re-running the analysis. This section does that for
every mechanism figure, reading the n=608 outputs if they exist on this machine.

| § | figures | read from |
|---|---|---|
| 8.1 | one run: ion counts, ion distance, ion speed, H-bond ratio and cluster size, wire length / O–O / histogram | `<run>/*.csv`, `ion_trace.npz` |
| 8.2 | ensemble: g(r), oxygen MSD, recombination survival, de-rattle threshold scan, H-bond cutoff scan | `ensemble/*.csv`, `min_residence_scan.json`, HDF5 |
| 8.3 | wire compression before recombination, proton position on the wire | run folders, `proton_position_aligned.csv` |
| 8.4 | recombination direction and proton flip order (Figures 1–4) | `ion_trace.npz`, `ensemble/*` |

Three figures need per-frame data from the 12 GB HDF5 that no driver stores
(`plot_link_resolved_pooled`, `plot_link_resolved_by_length`, `plot_wire_compression_run`).
They are shown on a small **synthetic** input, stamped as such on the figure, followed by
the real figure the driver saved.

`plot_rdf`, `plot_rdf_grid`, `plot_msd`, `plot_rotational_msd`, `plot_orientation_correlation`,
`plot_ion_distance` and `plot_hbond_count_timeseries` are shown in `01_tutorial.ipynb`.
"""),
    code(r"""
from IPython.display import Image, display
from mdwater.pbc import minimum_image
from mdwater.observables.recombination_approach import closure_split
from results import ensemble_compression, recombination_direction, scan_hbond_cutoff
%matplotlib inline

E = REFACTOR / "results" / "outputs_ensemble"
ENS = E / "ensemble"
RUNS = [REFACTOR / "results" / "outputs" / "neutral_run_0"] + [E / f"neutral_run_{i}" for i in range(1, 5)]
RUNS = [r for r in RUNS if (r / "summary.json").exists()]
HAVE = bool(RUNS) and (ENS / "ensemble_summary.json").exists()

def csv(path):
    return np.genfromtxt(path, delimiter=",", names=True)

def saved(path, width=650):
    # Show a figure a driver wrote, if it exists (after the figures drawn so far in the cell).
    plt.show()
    if Path(path).exists():
        display(Image(filename=str(path), width=width))

print("runs found:", [r.name for r in RUNS] if HAVE else "none -- sections 8.1-8.4 print a skip message")
"""),
    md(r"""
### 8.1 One run

Run 1, from the CSVs `run_full_analysis` wrote. The ion speed is computed here from the
tracked positions in `ion_trace.npz`, as the displacement over 1 ps per ps (shorter
windows are dominated by single 2.5 Å hops). The pivot is the tracked ion, so this speed
includes Grotthuss hops, not just the molecule's motion.
"""),
    code(r"""
if HAVE:
    run = E / "neutral_run_1"
    s = json.loads((run / "summary.json").read_text())
    dt = float(s["timestep_ps"])
    rec = s["recombination"]
    t_rec = rec["frame"] * dt if rec["recombined"] else None

    c = csv(run / "ion_counts.csv")
    plots.plot_ion_counts(c["t_ps"], c["n_OH"], c["n_H3O"], recombination_time=t_rec)
    d = csv(run / "ion_pair_distance.csv")
    plots.plot_ion_pair_distance(d["t_ps"], d["oh_h3o_distance_ang"])

    z = np.load(run / "ion_trace.npz")
    step = 2000                                      # 1 ps
    def speed(p):
        p, b = p[::step], z["box"][::step]
        return np.linalg.norm(minimum_image(np.diff(p, axis=0), b[1:]), axis=1) / (step * dt)
    plots.plot_ion_speed(speed(z["oh_pos"]), speed(z["h3o_pos"]), dt_ps=step * dt,
                         ylabel=r"$|\Delta r|$ / 1 ps (Å/ps)")
else:
    print("no production outputs")
"""),
    code(r"""
if HAVE:
    h = csv(run / "hbond_network_timeseries.csv")
    oh_b, h3_b = np.clip(h["oh_cluster_bonds"], 0, None), np.clip(h["h3o_cluster_bonds"], 0, None)
    win = max(5, h.size // 100)                      # as in run_full_analysis
    depth = int(s["hbond_network"]["hbond_network_depth"])
    plots.plot_hbond_ratio(oh_b, h3_b, int(s["n_oxygen"]), smooth_window=win)
    plots.plot_ion_cluster_size(h["t_ps"], oh_b, h3_b, smooth_window=win, depth=depth,
                                recombination_x=t_rec)

    n_ox = h["wire_n_oxy"].astype(int)
    plots.plot_wire_length_timeseries(n_ox, time=h["t_ps"], recombination_x=t_rec, smooth_window=win)
    plots.plot_wire_oo_distance(h["wire_oo_ang"], time=h["t_ps"], recombination_x=t_rec)
    plots.plot_wire_length_histogram(n_ox[n_ox > 0], bins=int(n_ox.max() - 1))
"""),
    md(r"""
### 8.2 Ensemble

From `ensemble_aggregate` (g(r), oxygen MSD, recombination survival; errors are
leave-one-run-out jackknife) and `scan_min_residence` (D components and surviving hops
against the de-rattle threshold; D_total must stay flat). The H-bond cutoff scan is
computed live on 20 frames of run 1's HDF5 (the driver uses 2000).
"""),
    code(r"""
if HAVE:
    panels = []
    for key in ("OO", "OH_ion", "H3O_ion"):
        g = csv(ENS / f"ensemble_rdf_{key}.csv")
        runs = [(r["r_ang"], r["g_r"]) for r in (csv(rd / f"rdf_{key}.csv") for rd in RUNS
                                                  if (rd / f"rdf_{key}.csv").exists())]
        panels.append({"pair": key, "r": g["r_ang"], "g": g["g_r"],
                       "err": g["g_r_jackknife_err"], "runs": runs})
    plots.plot_ensemble_rdf(panels)

    ov = json.loads((ENS / "ensemble_overview.json").read_text())
    m = csv(ENS / "ensemble_msd_oxygen.csv")
    dv = ov["scalars"]["diffusion_coefficient_ang2_per_ps"]
    plots.plot_ensemble_msd(m["t_ps"], m["msd_ang2"], m["msd_jackknife_err"],
                            runs=[(x["t_ps"], x["msd_ang2"]) for x in (csv(rd / "msd_oxygen.csv") for rd in RUNS)],
                            d_value=dv["value"], d_error=dv["error"])

    sv, rc = csv(ENS / "ensemble_recombination_survival.csv"), ov["recombination"]
    names = list(rc["times_ps"])
    plots.plot_recombination_survival(sv["t_ps"], sv["survival_still_ionised"], names,
                                      [rc["times_ps"][n] for n in names],
                                      n_recombined=rc["n_recombined"], n_runs=rc["n_runs"],
                                      n_censored=rc["n_censored"])
"""),
    code(r"""
if HAVE:
    res = json.loads((ENS / "min_residence_scan.json").read_text())
    fs = np.asarray(res["values"], float) * res["timestep_ps"] * 1000.0
    plots.plot_min_residence_scan(fs, res["species"])

h5 = Path("Z:/cluster_runs/n_608/run_20251210_n608_neutral/results/neutral_run_1/trjwater.h5")
if h5.exists():
    from mdwater import constants
    rows = scan_hbond_cutoff.scan(h5, [2.5, 2.7, 2.85, 3.0, 3.2, 3.5], max_frames=400, stride=20,
                                  criterion="hoo30", depth=3, atom_types=AtomTypes())
    %matplotlib inline
    plots.plot_cutoff_scan([r["cutoff_ang"] for r in rows],
                           [100 * r["wire_present_fraction"] for r in rows],
                           [r["mean_wire_n_oxygen"] for r in rows],
                           [r["mean_oh_cluster_bonds"] for r in rows],
                           [r["mean_h3o_cluster_bonds"] for r in rows],
                           hop_ready=constants.HBOND_OO_HOPREADY_ANGSTROM,
                           structural=constants.HBOND_OO_CUTOFF_ANGSTROM,
                           )
    print("20 frames only: the curves are noisy; the driver default is 2000 frames")
else:
    print("HDF5 not reachable -- python -m results.scan_hbond_cutoff draws this from a trajectory")
"""),
    md(r"""
### 8.3 Wire compression and proton position before recombination

`plot_compression_ensemble` aligns every recombining run on its recombination time; the
inputs are rebuilt here with the driver's own helpers (`ensemble_compression.per_run_series`).
`plot_proton_position` reads the aligned curves `proton_position.py` saved.
"""),
    code(r"""
if HAVE:
    ec = ensemble_compression
    st = json.loads((ENS / "ensemble_compression_stats.json").read_text())
    W, B, RB, MR = st["window_fs"], st["bin_fs"], st["resid_bin_fs"], st["min_events_per_bin"]
    wires = [ec.load_wire_series(r) for r in RUNS]          # all runs feed the length reference
    ref_oo = ec.wire_length_reference(wires)
    series = [x for x in (ec.per_run_series(r, 5e-4, ref_oo) for r in RUNS) if x]
    r_edges, edges = np.arange(-W, RB, RB), np.arange(-W, B, B)
    resid = np.stack([ec._bin(x["tau_fs"], x["residual"], r_edges) for x in series])
    r_m, r_e, _ = ec.jackknife_curves(wires, lambda ws: ec.residual_curves(ws, 5e-4, r_edges), MR)
    p_m, p_e, _ = ec._jackknife(np.stack([ec._bin(x["tau_fs"], x["has_wire"], edges) for x in series]), MR)
    d_m, d_e, _ = ec._jackknife(np.stack([ec._bin(x["ion_tau_fs"], x["ion_dist"], edges) for x in series]), MR)
    plots.plot_compression_ensemble(0.5 * (r_edges[1:] + r_edges[:-1]), 0.5 * (edges[1:] + edges[:-1]),
                                    list(resid), r_m, r_e, p_m, p_e, d_m, d_e, window_fs=W)

    pp, ref = csv(ENS / "proton_position_aligned.csv"), json.loads((ENS / "proton_position.json").read_text())
    plots.plot_proton_position(pp["tau_fs"], {k: (pp[k], pp[k + "_err"]) for k in ("d_OH", "d_HO", "d_OO")},
                               (pp["delta"], pp["delta_err"]), reference=ref["reference"],
                               approach_ps=ref["approach_ps"], n_events=ref["n_events"])
"""),
    md(r"""
The link-resolved and single-run compression figures need per-link O–O distances from the
HDF5, which the drivers do not store. Synthetic inputs below show the argument structure;
the real figures the drivers saved follow each one.
"""),
    code(r"""
rng8 = np.random.default_rng(3)
t8 = np.arange(-1475.0, 0.0, 50.0)                      # bin centres, fs before recombination
ramp = np.exp(t8 / 300.0)                               # compression grows towards the event
curve = lambda base, amp: (base - amp * ramp + 0.005 * rng8.standard_normal(t8.size),
                           np.full(t8.size, 0.01))
pooled = {"res_max": curve(0.02, 0.03), "res_mean": curve(0.0, 0.06), "res_min": curve(-0.03, 0.09),
          "frac_compressed": (np.clip(0.5 + 0.45 * ramp, 0, 1), np.full(t8.size, 0.05)),
          "n_links": (4 - 1.5 * ramp, np.full(t8.size, 0.2))}
synthetic(plots.plot_link_resolved_pooled(t8, pooled, approach_ps=1.5, n_events=4)[0])
by_len = [(k, {"max": curve(0.02, 0.02 * k), "mean": curve(0.0, 0.015 * k),
               "min": curve(-0.02, 0.025 * k), "spread": curve(0.05, 0.01)}) for k in (4, 5)]
synthetic(plots.plot_link_resolved_by_length(t8, by_len, approach_ps=1.5, n_events=4)[0])
if HAVE:
    saved(ENS / "link_resolved_pooled.png"); saved(ENS / "link_resolved_compression.png")
"""),
    code(r"""
tau = np.arange(-1000.0, 0.0, 2.5)                      # fs, one sample per 5 frames
n_ox = np.where((tau > -800) & (tau < -500), 6, 0)
n_ox[tau > -300] = 5
n_ox[tau > -60] = 3
links = [2.75 - 0.15 * np.exp(t / 80.0) + 0.04 * rng8.standard_normal(max(n - 1, 0)) for t, n in zip(tau, n_ox)]
oo_mean = np.array([l.mean() if l.size else np.nan for l in links])
ion_d = 9.0 - 4.5 * np.exp(tau / 400.0)
ep_min = np.append(-0.05 + 0.04 * rng8.standard_normal(40), -0.17)  # last episode = terminal
synthetic(plots.plot_wire_compression_run(tau, n_ox, links, oo_mean, ion_d, [3, 5, 6], ep_min,
                                          terminal=40, hbond_cutoff=2.85)[0])
if HAVE:
    saved(E / "neutral_run_1" / "compression" / "wire_compression.png")
"""),
    md(r"""
### 8.4 Recombination direction and proton flip order

Figure 1 (`plot_approach_spacetime`): who closes the ion gap in the last 5 ps, split into
H₃O⁺ / OH⁻ × hop / vehicular (`closure_split`, the four channels sum to the change of the
distance). Figure 2 (`plot_hop_activity_vs_distance`): hop rate and the fraction of hops
toward the partner against the ion distance, with the isotropic null.
"""),
    code(r"""
if HAVE:
    rdir = recombination_direction
    panels, rec_frames = [], []
    for rd in RUNS:
        sm = json.loads((rd / "summary.json").read_text())["recombination"]
        if not sm["recombined"]:
            continue
        z = np.load(rd / "ion_trace.npz")
        mr, dt = int(z["min_residence"]), float(z["timestep_ps"])
        hi, oi = z["first_h3o"], z["first_oh"]
        start, stop = rdir._window(hi, oi, int(round(5.0 / dt)) + 1, mr)
        panels.append((rd.name.replace("neutral_", "").replace("_", " "),
                       closure_split(hi, z["h3o_pos"], oi, z["oh_pos"], z["box"], start, stop, mr)))
        rec_frames.append(int(sm["frame"]))
    plots.plot_approach_spacetime(panels, timestep_ps=dt, recombination_frames=rec_frames)

    ha = csv(ENS / "hop_activity_vs_distance.csv")
    sp = ("H3O", "OH")
    plots.plot_hop_activity_vs_distance(
        0.5 * (ha["d_lo"] + ha["d_hi"]),
        {k: (ha[f"rate_{k}"], ha[f"rate_{k}_err"]) for k in sp},
        {k: (ha[f"toward_{k}"], ha[f"toward_{k}_err"]) for k in sp},
        {k: ha[f"null_{k}"] for k in sp}, counts={k: ha[f"n_{k}"] for k in sp}, n_runs=len(RUNS))
"""),
    md(r"""
Figure 3 (`plot_final_transfer`): the final proton transfer on the frozen wire — per-link
proton coordinate δ (positive = proton moved to the acceptor) above the charge ladder of the
wire oxygens. Figure 4 (`plot_first_flip_position`): which link flips first over all
transient wire episodes, against a uniform null, and how often an attempt at each end commits.
"""),
    code(r"""
if HAVE:
    fto = json.loads((ENS / "final_transfer_order.json").read_text())
    events = []
    for ev in fto["events"]:
        if ev["status"] != "ok":
            continue
        a, n = np.loadtxt(ENS / f"final_transfer_{ev['name']}.csv", delimiter=",", skiprows=1), ev["n_links"]
        events.append({"name": ev["name"].replace("neutral_", "").replace("_", " "),
                       "t": a[:, 0], "delta": a[:, 1:1 + n], "charge": a[:, 1 + n:2 + 2 * n],
                       "tau": np.asarray(ev["tau_fs"], float), "t_ref": ev["reference_fs"],
                       "label": ev["pattern"] + (", concerted" if ev["concerted"] else "")})
    plots.plot_final_transfer(events, delta0=fto["delta0_ang"], xlim=(-25, 10))

    tt = json.loads((ENS / "transient_transfer_order.json").read_text())
    f1, cp = tt["first_committed_flip"], tt["commit_probability_by_first_crossing_end"]
    pos3 = ("h3o_end", "middle", "oh_end")
    plots.plot_first_flip_position(
        {p: (f1["observed"][p]["value"], f1["observed"][p]["error"]) for p in pos3},
        f1["null_uniform"],
        {e: (cp[e].get("value", np.nan), cp[e].get("error", np.nan), cp[e]["attempts"])
         for e in ("h3o_end", "oh_end")},
        n_episodes=f1["n_episodes"], n_runs=len(f1["per_run"]), final=tt["final_events"])
"""),

    md(r"""
## 9. Ion solvation, presolvation and the capture radius

Two questions about *what decides* a transfer (`mdwater.observables.solvation`,
`results/ion_solvation.py`, `results/capture_radius.py`):

* **Presolvation** (Marx et al. 1999; Tuckerman et al. 2002): is the shell of the
  oxygen that receives the charge already product-like before the proton moves? For
  H₃O⁺ → water: the water accepts no other H-bond. For water → OH⁻: the water donates
  no other H-bond, and the OH⁻ is not hypercoordinated (accepts ≤ 3).
* **Capture radius**: P(a wire episode ends in recombination | it got to ≤ n links or
  ≤ x Å), the committor over the approach (`committor_by_minimum`).

First the building blocks on hand-built geometries, then the real figures redrawn from the
saved JSON. Proton sharing δ = d(O_ion,H) − d(O_other,H) has no agreed Zundel threshold,
so fractions are reported as a sweep. Shell counts are given for the Luzar–Chandler criterion
(`hoo30`, main) and for D–H⋯A ≥ 150° (`dha150`, sensitivity; FINDINGS F23). Hops to a new
host and back-hops are kept apart: at a back-hop the receiving water was the ion just before (F29).
"""),
    code(r"""
from mdwater.observables.solvation import (hydrogen_bonds_of, most_shared_proton,
                                           presolvated, shell_counts, transfer_shells)
from mdwater.observables.recombination_approach import committor_by_minimum
from mdwater.ions.tracker import assign_hydrogen_to_oxygen
from mdwater.config import HBondConfig

box = np.array([20.0, 20.0, 20.0])
# A Zundel-like pair: proton exactly between two oxygens 2.4 A apart -> delta = 0
O = np.array([[10.0, 10, 10], [12.4, 10, 10]])
H = np.array([[11.2, 10, 10], [10.0, 10.96, 10], [12.4, 10.96, 10]])
print("shared proton:", most_shared_proton(O, H, box, 0))

# OH- with n waters donating a linear H-bond: hypercoordinated (4) vs active (3)
def hydroxide(n):
    c = np.array([10.0, 10, 10])
    dirs = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], float)[:n]
    O = [c] + [c + 2.7 * d for d in dirs]
    H = [c + [0, 0, 0.97]] + [x for d in dirs for x in (c + 1.7 * d, c + 2.7 * d + [0, 0, 0.96])]
    return np.array(O), np.array(H)

for n in (3, 4):
    O, H = hydroxide(n)
    bonds = hydrogen_bonds_of(H, O, assign_hydrogen_to_oxygen(H, O, box), box, range(len(O)),
                              HBondConfig())
    ts = transfer_shells(bonds, donor_o=1, acceptor_o=0)        # water 1 -> OH-
    print(f"OH- with {n} donors: accepts {shell_counts(bonds, [0]).accepted[0]}; "
          f"(water presolvated, OH- presolvated) = {presolvated(ts, 'to_oh')}")

# Toy committor: 3 runs, episodes with their fewest links and outcome
c = committor_by_minimum(np.array([1, 2, 4, 1, 3, 2, 6.0]),
                         np.array([True, False, False, True, False, False, False]),
                         np.array([1.0, 2.0, 3.0, 6.0]), np.array([0, 0, 0, 1, 1, 2, 2]))
for x, ns, nr, p_, e_ in zip(c.thresholds, c.n_success, c.n_reached, c.p, c.err):
    print(f"<= {x:g} links: {ns}/{nr} = {p_:.2f} +/- {e_:.2f}")
"""),
    code(r"""
from mdwater.viz.style import hbond_angle_label

def arr(x):
    return np.array([np.nan if v is None else v for v in x], dtype=float)

SOLV, CAPT = ENS / "ion_solvation.json", ENS / "capture_radius.json"
if HAVE and SOLV.exists():
    sv = json.loads(SOLV.read_text())
    main_crit = next(iter(sv["by_criterion"]))
    s_main = sv["by_criterion"][main_crit]
    tup = lambda t: (arr(t[0]), arr(t[1]), t[2])
    plots.plot_shell_populations(
        {ion: {g: tup(t) for g, t in s_main["populations"][ion].items() if g != "final"}
         for ion in ("oh", "h3o")}, sv["categories"],
        hbond_label=r"H-bond: O-O $\leq$ 3.5, " + hbond_angle_label(main_crit))
    plots.plot_sharing_delta(arr(sv["delta_edges"]),
                             {i: (arr(v[0]), arr(v[1])) for i, v in sv["delta"]["hist"].items()},
                             arr(sv["distance_edges"]),
                             {i: {float(k): (arr(v[0]), arr(v[1])) for k, v in d.items()}
                              for i, d in sv["delta"]["shared"].items()})
    plots.plot_presolvation_aligned(
        arr(sv["tau_fs"]),
        {(i, sd): (arr(s_main["aligned"][i][sd][0]), arr(s_main["aligned"][i][sd][1]))
         for i in ("h3o", "oh") for sd in ("water", "ion")},
        {(i, sd): tuple(s_main["presolvation"][i][sd]["background"][:2])
         for i in ("h3o", "oh") for sd in ("water", "ion")},
        {i: s_main["aligned"][f"n_{i}_hops"] for i in ("h3o", "oh")})
    plots.plot_attempt_presolvation(
        {i: {sd: {g: (v[0], np.nan if v[1] is None else v[1], v[2]) for g, v in d.items()}
             for sd, d in s_main["presolvation"][i].items()} for i in ("h3o", "oh")})
else:
    print("ion_solvation.json not found: run results/ion_solvation.py (see README)")

if HAVE and CAPT.exists():
    cr = json.loads(CAPT.read_text())
    lab = lambda k: "no gap merging" if k == "0" else f"{k} missed samples"
    pick = lambda key: {lab(k): (arr(v[key]["thresholds"]), arr(v[key]["p"]), arr(v[key]["err"]),
                                 np.array(v[key]["n_reached"]), np.array(v[key]["n_success"]))
                        for k, v in cr["by_missed_samples"].items()}
    plots.plot_capture_committor(pick("links"), pick("distance"),
                                 hbond_cutoff=cr["hbond_cutoff_ang"])
else:
    print("capture_radius.json not found: run results/capture_radius.py (see README)")
"""),

    md(r"""
## 10. Ion reorientation: frame rotation vs reorientation by proton hops

`mdwater.observables.ion_rotation`, `results/ion_rotation.py`. Body axis on the ion oxygen O*:
OH⁻ the O→H bond, H₃O⁺ the threefold axis (normalised sum of the three O→H unit vectors;
Liu et al. 2022). At a committed hop the axis jumps to the new O*.

* **C_l(t) = ⟨P_l(u(0)·u(t))⟩** of the committed-pivot axis, following the charge, and restricted
  to one committed O* (frame). D_r is taken **from these times**: D_r = 1/(τ₁ + 3τ₂) (exact for
  small-step diffusion; Wilkins et al. 2017).
* **Extended jump model** (Laage & Hynes 2006; Ivanov 1964): jump and frame rates add,
  1/τ_l = k (1 − ⟨P_l(cos α)⟩) + l(l+1) D_r^frame with the hop rate k and the jump angle α.
  Most hops at a short residence threshold are immediate back-hops, so the jump is defined at a
  scanned residence threshold.
* The rotational MSD of the unbounded rotation vector is **not** used for D_r: a jittering axis
  makes ⟨φ²⟩ grow without reorienting (FINDINGS F24) -- shown in the first cell.
"""),
    code(r"""
from mdwater.observables.ion_rotation import (d_r_from_times, ion_rotational_msd,
                                              jump_frame_tau, orientation_tcf, tcf_time)
rng = np.random.default_rng(0)

# F24: an axis jittering in a ~10 deg cone never reorients, yet its rotational MSD grows
T, dt = 20000, 0.0005
x = np.zeros((T, 2))
for i in range(1, T):
    x[i] = 0.8 * x[i - 1] + np.deg2rad(10) * np.sqrt(0.4) * rng.normal(size=2)
u = np.c_[x, np.ones(T)]; u /= np.linalg.norm(u, axis=1, keepdims=True)
c = orientation_tcf(u, np.zeros(T, int), dt, 2001)
for st in (1, 20):
    f = ion_rotational_msd(np.zeros(T // st, int), u[::st], dt * st).fit_diffusion(fit_lag_ps=(0.3, 1.0))
    print(f"stride {st * 0.5:4.1f} fs: 'D_r' from the rotational MSD = {f['D_total']:.3f} rad^2/ps")
t1, _ = tcf_time(c.lag_times, c.c1, (0.3, 1.0)); t2, _ = tcf_time(c.lag_times, c.c2, (0.3, 1.0))
print(f"C_1(1 ps) = {c.c1[-1]:.2f};  D_r from the times = {d_r_from_times(abs(t1), abs(t2)):.4f} rad^2/ps")

# Jump model on a synthetic jump process: Poisson jumps (k = 2 /ps) of 90 deg, no frame motion
def rot(v, w):
    th = np.linalg.norm(w); k_ = w / th
    return v * np.cos(th) + np.cross(k_, v) * np.sin(th) + k_ * (k_ @ v) * (1 - np.cos(th))
acc = None
for _ in range(100):
    v = np.empty((1000, 3)); v[0] = [0, 0, 1.0]
    for i in range(1, 1000):
        if rng.random() < 2.0 * 0.01:
            p = rng.normal(size=3); p -= (p @ v[i - 1]) * v[i - 1]
            v[i] = rot(v[i - 1], np.pi / 2 * p / np.linalg.norm(p))
        else:
            v[i] = v[i - 1]
    a = orientation_tcf(v, np.zeros(1000, int), 0.01, 200)
    acc = a if acc is None else acc + a
tau2, _ = tcf_time(acc.lag_times, acc.c2, (0.1, 1.0))
print(f"jump process: tau_2 fitted {tau2:.3f} ps, jump model {jump_frame_tau(2, 2.0, np.full(5, np.pi/2), 0.0):.3f} ps")
"""),
    code(r"""
ROT = ENS / "ion_rotation.json"
if HAVE and ROT.exists():
    rot_res = json.loads(ROT.read_text())
    print(f"{'ion':4s} {'res (fs)':>8s} {'hops':>6s} {'k (1/ps)':>14s} {'back':>12s} "
          f"{'tau2 direct':>14s} {'tau2 model':>14s} {'D_r frame':>16s}")
    for s, rows in rot_res["species"].items():
        for d in rows:
            f = lambda k, n=2: f"{d[k][0]:.{n}f}+-{d[k][1]:.{n}f}"
            print(f"{s:4s} {d['residence_fs']:8.0f} {d['n_hops']:6d} {f('hop_rate_per_ps'):>14s} "
                  f"{f('back_hop_fraction'):>12s} {f('tau2_follow_ps'):>14s} "
                  f"{f('tau2_jump_model_ps'):>14s} {f('D_r_frame', 3):>16s}"
                  f"   ln(model/direct) l=1 {f('ln_tau1_model_over_direct')}, l=2 {f('ln_tau2_model_over_direct')}")
    saved(ENS / "rotation_tcf.png"); saved(ENS / "rotation_jump_scan_l1.png")
    saved(ENS / "rotation_jump_scan_l2.png")
else:
    print("ion_rotation.json not found: run results/ion_rotation.py (see README)")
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

* Every figure is one `mdwater.viz.plots` call on plain arrays (§8), so it can be redrawn
  from saved outputs without re-running a driver.
* Presolvation and capture (§9) are measured at the last frame with the proton still on
  its donor; shell counts depend on the H-bond criterion (F23), so two are reported.
* Ion reorientation (§10): D_r from correlation times, never from the rotational MSD of a
  jittering axis (F24); the jump model needs jumps that are not undone (residence scan).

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
