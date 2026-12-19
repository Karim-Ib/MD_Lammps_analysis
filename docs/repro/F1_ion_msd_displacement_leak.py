"""F1 -- ion-MSD hop/vehicular split does not conserve the total displacement.

`mdwater.observables.ion_msd._cumulative_split` drops every step taken while the
raw pivot differs from the committed (de-rattled) pivot ("filtered rattle"
branch). Two consequences:

  (a) the committed pivot's own drift during an excursion is lost (small);
  (b) a hop through a short-lived intermediate, A -> B (< min_residence) -> C,
      loses the whole A -> B step (~2.5 A) from *every* channel.

So R_tot != true displacement and D_total depends on min_residence, although it
must not (it is a property of the ion's trajectory, not of the labelling).

Run from the repo root:
    python docs/repro/F1_ion_msd_displacement_leak.py            # synthetic only
    python docs/repro/F1_ion_msd_displacement_leak.py --real     # + production traces
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "refactor"))

from mdwater.observables.hbond_network import committed_identity  # noqa: E402
from mdwater.observables.ion_msd import (  # noqa: E402
    IonMSDAccumulator, _contiguous_runs, _cumulative_split, msd_sum_fft)
from mdwater.pbc import minimum_image  # noqa: E402

BOX = np.array([30.0, 30.0, 30.0])


def labelled_split(committed, raw, pos, box, scheme):
    """Exact splits (fix candidates): every step's displacement is booked *at the
    frame it happens*, so r_hop + r_veh equals the raw cumulative path at every
    frame and D_total cannot depend on min_residence. Only the label differs:

    scheme="retro": a step during an excursion (raw pivot != committed pivot) is
        labelled hop if the excursion ends in a committed identity change, and
        vehicular if it returns to the committed pivot (a rattle: its steps
        telescope to ~0 and add only bounded noise to the vehicular channel).
    scheme="raw":   a step is hop iff the raw pivot changed in that step
        (min_residence then only affects hop *counting*, not the MSD split).

    (A first attempt that deferred excursion steps to the end of the excursion
    conserved endpoints but time-shifted displacement, and D_total still drifted
    with min_residence -- any fix must book steps in place.)"""
    m = committed.size
    dr = np.zeros((m, 3))
    for i in range(1, m):
        L = box if box.ndim == 1 else box[i]
        dr[i] = minimum_image(pos[i] - pos[i - 1], L)
    is_hop = np.zeros(m, dtype=bool)
    if scheme == "raw":
        is_hop[1:] = raw[1:] != raw[:-1]
    else:
        pending = []
        for i in range(1, m):
            if committed[i] != committed[i - 1]:
                is_hop[pending + [i]] = True
                pending = []
            elif raw[i] == committed[i] and raw[i - 1] == committed[i - 1]:
                pass                                  # on the pivot: vehicular
            else:
                pending.append(i)
                if raw[i] == committed[i]:            # rattle resolved: vehicular
                    pending = []
    r_hop = np.cumsum(np.where(is_hop[:, None], dr, 0.0), axis=0)
    r_veh = np.cumsum(np.where(is_hop[:, None], 0.0, dr), axis=0)
    return r_hop + r_veh, r_hop, r_veh


def decompose(idx, pos, box, dt, mr, variant):
    com = committed_identity(idx, mr)
    acc = None
    for a, b in _contiguous_runs(com >= 0):
        if b - a < 2:
            continue
        bx = box if box.ndim == 1 else box[a:b]
        if variant == "current":
            rt, rh, rv, _ = _cumulative_split(com[a:b], pos[a:b], bx, raw=idx[a:b])
        elif variant == "old":                   # pre-f7e76dd behaviour (raw ignored)
            rt, rh, rv, _ = _cumulative_split(com[a:b], pos[a:b], bx, raw=None)
        else:
            rt, rh, rv = labelled_split(com[a:b], idx[a:b], pos[a:b], bx, variant)
        s_t, n = msd_sum_fft(rt)
        seg = IonMSDAccumulator(dt=dt, n=n, s_tot=s_t, s_hop=msd_sum_fft(rh)[0],
                                s_veh=msd_sum_fft(rv)[0])
        acc = seg if acc is None else acc + seg
    return acc


def minimal_case():
    # Oxygens: A at x=0, B at x=2.5, C at x=5.0 (static). Raw pivot A A A B C C C C.
    O = {0: [10.0, 10, 10], 1: [12.5, 10, 10], 2: [15.0, 10, 10]}
    raw = np.array([0, 0, 0, 1, 2, 2, 2, 2])
    pos = np.array([O[i] for i in raw], dtype=float)
    com = committed_identity(raw, 3)
    rt, rh, rv, _ = _cumulative_split(com, pos, BOX, raw=raw)
    print("minimal A->B(1 frame)->C, min_residence=3")
    print(f"  committed      : {com.tolist()}")
    print(f"  true |R|       : {np.linalg.norm(pos[-1] - pos[0]):.2f} A")
    print(f"  current R_tot  : {np.linalg.norm(rt[-1]):.2f} A  (hop {rh[-1][0]:.2f}, veh {rv[-1][0]:.2f})")
    ct, ch, cv = labelled_split(com, raw, pos, BOX, "retro")
    print(f"  retro (fix)    : {np.linalg.norm(ct[-1]):.2f} A  (hop {ch[-1][0]:.2f}, veh {cv[-1][0]:.2f})")


def synthetic_walk(seed=0, T=40000, dt=0.0005):
    """Pivot hops on a lattice of oxygens (2.5 A) with Zundel rattles and short
    intermediates, plus vehicular Brownian drift of the pivot."""
    rng = np.random.default_rng(seed)
    raw = np.empty(T, dtype=np.int64)
    pos = np.empty((T, 3))
    site, k, drift = 0, 0, np.zeros(3)
    centre = {0: np.zeros(3)}                       # oxygen site -> position (A)

    def neighbour(of):                               # new site one O-O shell away
        v = rng.normal(size=3)
        return centre[of] + 2.5 * v / np.linalg.norm(v)
    nxt = 0
    while k < T:
        stay = rng.integers(20, 400)                 # residence on committed site
        for _ in range(stay):
            if k >= T:
                break
            drift = drift + rng.normal(scale=0.02, size=3)
            raw[k], pos[k] = site, centre[site] + drift
            k += 1
            if rng.random() < 0.02 and k < T - 10:      # rattle: out 1-8 frames, back
                nxt += 1
                centre[nxt] = neighbour(site)
                for _ in range(rng.integers(1, 9)):
                    if k >= T:
                        break
                    raw[k], pos[k] = nxt, centre[nxt] + drift
                    k += 1
        prev = site
        if rng.random() < 0.3:                       # hop via short intermediate
            nxt += 1
            centre[nxt] = neighbour(prev)
            prev = nxt
            for _ in range(rng.integers(2, 15)):
                if k >= T:
                    break
                raw[k], pos[k] = prev, centre[prev] + drift
                k += 1
        nxt += 1
        centre[nxt] = neighbour(prev)
        site = nxt
    pos = np.mod(pos, BOX)
    print("\nsynthetic hop/rattle walk (T=%d): D_total must be identical for every min_residence" % T)
    for mr in (1, 5, 20, 80):
        row = []
        for v in ("old", "current", "retro", "raw"):
            f = decompose(raw, pos, BOX, dt, mr, v).fit_diffusion(fit_lag_ps=(0.2, 1.0))
            row.append(f"{v}: tot {f['D_total']:.3f} hop {f['D_hop']:.3f} veh {f['D_vehicular']:.3f}")
        print(f"  mr={mr:3d}  " + " | ".join(row))


def real(runs=("neutral_run_1", "neutral_run_2", "neutral_run_3", "neutral_run_4")):
    base = ROOT / "refactor/results/outputs_ensemble"
    traces = [np.load(base / r / "ion_trace.npz") for r in runs if (base / r / "ion_trace.npz").exists()]
    print(f"\nproduction traces ({len(traces)} runs: {', '.join(runs)}), pooled, fit 1-5 ps")
    for sp, ik, pk in (("H3O", "first_h3o", "h3o_pos"), ("OH", "first_oh", "oh_pos")):
        for mr in (1, 20, 80, 320):
            row = []
            for v in ("old", "current", "retro", "raw"):
                acc = sum(decompose(z[ik], z[pk], z["box"], float(z["timestep_ps"]), mr, v) for z in traces)
                f = acc.fit_diffusion(fit_lag_ps=(1.0, 5.0))
                row.append(f"{v}: tot {f['D_total']:.4f} veh {f['D_vehicular']:.4f} "
                           f"hop {f['D_hop']:.4f} x {f['D_cross']:+.4f}")
            print(f"  {sp} mr={mr:4d}  " + " | ".join(row))


if __name__ == "__main__":
    minimal_case()
    synthetic_walk()
    if "--real" in sys.argv:
        real()
