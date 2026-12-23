#!/usr/bin/env python
"""Absolute O-H and H...O distances along the wire, approaching recombination.

Everything else in this analysis is expressed as a *residual* -- compressed
relative to a typical wire -- which is the right way to remove the wire-length
confound but gives numbers that cannot be compared to anything published. This
driver reports the **raw distances in Angstrom** instead:

    O_donor --- H ......... O_acceptor
             d_OH        d_HO
    \\________________________________/
                 d_OO

for every link of the H3O+ -> OH- wire, event-aligned on recombination and
averaged over events, with the proton-transfer asymmetry

    delta = d_OH - d_HO        (0 = proton exactly shared)

Reference values for orientation only (rounded textbook values, no single source):

    bulk water H-bond      d_OH ~ 0.98    d_HO ~ 1.85    d_OO ~ 2.85    delta ~ -0.9
    Eigen H3O+ core        d_OH ~ 1.00    d_HO ~ 1.5     d_OO ~ 2.5-2.6
    Zundel H5O2+ (shared)  d_OH ~ d_HO ~ 1.20             d_OO ~ 2.4     delta ~ 0

**Link orientation matters and is checked.** A wire edge is only useful for the
relay if the bridging proton is covalently held by the *upstream* oxygen (the
H3O+ side) and pointing downstream. The wire is a directed donor -> acceptor path, so
this holds by construction; the reported fraction of correctly oriented links is a check.

Usage
-----
    python -m results.proton_position \
        --runs RUNDIR=HDF5 [RUNDIR=HDF5 ...] \
        --out results/outputs_ensemble/ensemble --approach-ps 1.0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")

from mdwater.viz import plots
from mdwater.viz.style import save_figure

from mdwater.config import (AtomTypes, DEFAULT_HBOND_CRITERION, HBOND_CRITERION_HELP,
                            HBondConfig)
from mdwater.observables.hbond import find_hydrogen_bonds
from mdwater.observables.hbond_network import WIRE_DEFINITION_DIRECTED, connecting_wire
from mdwater.pbc import minimum_image
from mdwater.trajectory import Trajectory

REFERENCE = {
    "bulk water H-bond": dict(d_OH=0.98, d_HO=1.85, d_OO=2.85),
    "Eigen H3O+ core": dict(d_OH=1.00, d_HO=1.50, d_OO=2.55),
    "Zundel H5O2+ (shared)": dict(d_OH=1.20, d_HO=1.20, d_OO=2.40),
}


def per_frame_links(run_dir: Path, hdf5: Path, approach_ps: float, dt: float,
                    cutoff: float, criterion: str, types: AtomTypes) -> dict | None:
    """Raw d_OH / d_HO / d_OO per wire link over the approach to recombination."""
    summary = json.loads((run_dir / "summary.json").read_text())
    rec = summary.get("recombination", {})
    if not rec.get("recombined"):
        return None
    rf = int(rec["frame"])
    z = np.load(run_dir / "ion_trace.npz", allow_pickle=False)
    first_oh, first_h3o = z["first_oh"], z["first_h3o"]
    start = max(0, rf - int(approach_ps / dt))
    stop = min(rf + 1, first_oh.size)

    cfg = HBondConfig.from_tag(criterion, cutoff)
    tau, d_oh, d_ho, d_oo, oriented, nlink = [], [], [], [], [], []

    with Trajectory.from_hdf5(hdf5, mode="full", atom_types=types,
                              snapshot_range=(start, stop)) as trj:
        O_all, H_all, box_all = (trj.oxygen_positions, trj.hydrogen_positions,
                                 trj.box_size)
        for local in range(trj.n_snapshots):
            g = start + local
            oh_i, h3_i = int(first_oh[g]), int(first_h3o[g])
            if oh_i < 0 or h3_i < 0:
                continue
            O, Hp, box = O_all[local], H_all[local], box_all[local]
            bonds = find_hydrogen_bonds(Hp, O, trj.hydrogen_to_oxygen[local],
                                        box, cfg)
            wire = connecting_wire(bonds, h3_i, oh_i)
            if wire is None or len(wire) < 2:
                continue
            # index bonds by ordered (donor, acceptor)
            fwd = {(b.donor_o_idx, b.acceptor_o_idx): b.hydrogen_idx for b in bonds}
            oh_l, ho_l, oo_l, ok_l = [], [], [], []
            for a, b in zip(wire[:-1], wire[1:]):
                h = fwd.get((a, b))
                good = h is not None
                if not good:                       # edge recorded the other way
                    h = fwd.get((b, a))
                    if h is None:
                        continue
                    up, dn = b, a                  # proton points back up the wire
                else:
                    up, dn = a, b
                oh_l.append(float(np.linalg.norm(minimum_image(Hp[h] - O[up], box))))
                ho_l.append(float(np.linalg.norm(minimum_image(O[dn] - Hp[h], box))))
                oo_l.append(float(np.linalg.norm(minimum_image(O[b] - O[a], box))))
                ok_l.append(float(good))
            if not oo_l:
                continue
            tau.append((g - rf) * dt * 1000.0)
            d_oh.append(np.mean(oh_l)); d_ho.append(np.mean(ho_l))
            d_oo.append(np.mean(oo_l)); oriented.append(np.mean(ok_l))
            nlink.append(len(oo_l))
    return {"name": run_dir.name, "tau": np.asarray(tau),
            "d_OH": np.asarray(d_oh), "d_HO": np.asarray(d_ho),
            "d_OO": np.asarray(d_oo), "oriented": np.asarray(oriented),
            "n_links": np.asarray(nlink, dtype=float)}


def _bin(tau, vals, edges):
    idx = np.digitize(tau, edges) - 1
    out = np.full(edges.size - 1, np.nan)
    ok = (idx >= 0) & (idx < out.size)
    for b in np.unique(idx[ok]):
        sel = vals[ok][idx[ok] == b]
        sel = sel[np.isfinite(sel)]
        if sel.size:
            out[b] = sel.mean()
    return out


def _jack(curves, min_runs=2):
    counts = np.sum(np.isfinite(curves), axis=0)
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(curves, axis=0)
    mean = np.where(counts >= min_runs, mean, np.nan)
    n = curves.shape[0]
    if n < 2:
        return mean, np.full(mean.shape, np.nan)
    loo = np.stack([np.nanmean(np.delete(curves, i, axis=0), axis=0)
                    for i in range(n)])
    err = np.sqrt((n - 1) / n * np.nansum((loo - np.nanmean(loo, axis=0)) ** 2,
                                          axis=0))
    return mean, np.where(counts >= min_runs, err, np.nan)


def build(pairs, out: Path, approach_ps: float, bin_fs: float, dt: float,
          cutoff: float, criterion: str, types: AtomTypes,
          plot_style: str = "thesis") -> dict:
    series = []
    for rd, h5 in pairs:
        s = per_frame_links(rd, h5, approach_ps, dt, cutoff, criterion, types)
        if s and s["tau"].size:
            series.append(s)
            print(f"  {rd.name}: {s['tau'].size} wire frames, "
                  f"{100*s['oriented'].mean():.0f}% links correctly oriented",
                  flush=True)
    if not series:
        raise SystemExit("no recombining runs with wire frames")

    edges = np.arange(-approach_ps * 1000.0, bin_fs, bin_fs)
    centres = 0.5 * (edges[1:] + edges[:-1])
    curves = {k: _jack(np.stack([_bin(s["tau"], s[k], edges) for s in series]))
              for k in ("d_OH", "d_HO", "d_OO", "oriented", "n_links")}
    delta = (curves["d_OH"][0] - curves["d_HO"][0],
             np.hypot(curves["d_OH"][1], curves["d_HO"][1]))

    # Absolute values averaged over the final windows, for the literature table.
    windows = [(-1000, -500), (-500, -200), (-200, -100), (-100, 0)]
    table = {}
    for lo, hi in windows:
        m = (centres >= lo) & (centres < hi)
        row = {}
        for k in ("d_OH", "d_HO", "d_OO", "oriented"):
            v = curves[k][0][m]
            e = curves[k][1][m]
            row[k] = (float(np.nanmean(v)) if np.isfinite(v).any() else None,
                      float(np.nanmean(e)) if np.isfinite(e).any() else None)
        row["delta"] = ((row["d_OH"][0] - row["d_HO"][0])
                        if row["d_OH"][0] and row["d_HO"][0] else None)
        table[f"{lo}..{hi} fs"] = row

    _figure(centres, series, curves, delta, out, approach_ps, len(series), plot_style)
    np.savetxt(out / "proton_position_aligned.csv",
               np.column_stack([centres, curves["d_OH"][0], curves["d_OH"][1],
                                curves["d_HO"][0], curves["d_HO"][1],
                                curves["d_OO"][0], curves["d_OO"][1],
                                delta[0], delta[1], curves["oriented"][0],
                                curves["n_links"][0]]),
               delimiter=",", fmt="%.6g", comments="",
               header=("tau_fs,d_OH,d_OH_err,d_HO,d_HO_err,d_OO,d_OO_err,"
                       "delta,delta_err,frac_oriented,n_links"))
    res = {"n_events": len(series), "bin_fs": bin_fs, "wire_definition": WIRE_DEFINITION_DIRECTED,
           "hbond_cutoff_ang": cutoff, "hbond_criterion": criterion,
           "approach_ps": approach_ps, "windows": table, "reference": REFERENCE}
    (out / "proton_position.json").write_text(json.dumps(res, indent=2))
    return res


def _figure(t, series, c, delta, out, approach_ps, n, plot_style="thesis"):
    fig, _ = plots.plot_proton_position(t, c, delta, reference=REFERENCE,
                                        approach_ps=approach_ps, n_events=n,
                                        style=plot_style)
    save_figure(fig, out / "proton_position.png", plot_style, close=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="RUNDIR=HDF5 pairs")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--approach-ps", type=float, default=1.0)
    p.add_argument("--bin-fs", type=float, default=25.0)
    p.add_argument("--timestep-ps", type=float, default=5e-4)
    p.add_argument("--hbond-cutoff", type=float, default=2.85)
    p.add_argument("--hbond-criterion", default=DEFAULT_HBOND_CRITERION,
                   help=HBOND_CRITERION_HELP)
    p.add_argument("--h-type", type=int, default=1)
    p.add_argument("--o-type", type=int, default=2)
    p.add_argument("--plot-style", choices=("thesis", "slides"), default="thesis")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    pairs = [(Path(s.split("=")[0]), Path(s.split("=", 1)[1])) for s in a.runs]
    res = build(pairs, a.out, a.approach_ps, a.bin_fs, a.timestep_ps,
                a.hbond_cutoff, a.hbond_criterion,
                AtomTypes(hydrogen=a.h_type, oxygen=a.o_type), a.plot_style)
    print(f"\n{res['n_events']} events, absolute distances (A):")
    print(f"  {'window':<18}{'d(O-H)':>9}{'d(H..O)':>10}{'d(O-O)':>9}"
          f"{'delta':>9}{'oriented':>10}")
    for w, r in res["windows"].items():
        def f(k):
            return f"{r[k][0]:.3f}" if r[k][0] is not None else "   -  "
        dstr = f"{r['delta']:+.3f}" if r["delta"] is not None else "   -  "
        print(f"  {w:<18}{f('d_OH'):>9}{f('d_HO'):>10}{f('d_OO'):>9}"
              f"{dstr:>9}{f('oriented'):>10}")


if __name__ == "__main__":
    main()
