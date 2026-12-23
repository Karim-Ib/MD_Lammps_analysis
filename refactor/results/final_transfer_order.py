#!/usr/bin/env python
"""Order of the proton flips in the final (recombining) transfer of every run.

Per recombining run:

1. Reference wire: going back from the last frame with both ions present at least
   ``min_residence`` frames before recombination, the first frame whose directed
   H3O+ -> OH- wire has every bridging proton still on its donor (delta_k < -delta0).
   Its oxygens O_0..O_n and bridging protons H_1..H_n are frozen.
2. Over [min(reference, t_rec - before), t_rec + after]: per-link delta_k(t) of the
   frozen atoms and the charge ladder (n_H - 2 per wire oxygen, nearest-O ownership).
3. Committed flips (beyond +/-delta0, held ``hold`` frames; time = interpolated zero
   crossing), the order of the final flips and the spread; concerted if the spread is
   below ``--concerted-fs`` (default 10 fs, about one O-H stretch period).

Validity, reported per event: every link transferred at the end of the window
(completion), frames where the wire set's total charge is not 0 (a proton left the
set), and the largest per-frame step of a frozen proton (index stability; > 0.5 A would
mean the atom order changed). The order is re-derived for each ``--robust-delta0``.

Ion labels are used only to find the reference wire, never for the flips.

Usage
-----
    python -m results.final_transfer_order \
        --runs RUNDIR=HDF5 [RUNDIR=HDF5 ...] --out results/outputs_ensemble/ensemble
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")

from mdwater.config import (AtomTypes, DEFAULT_HBOND_CRITERION, HBOND_CRITERION_HELP,
                            HBondConfig)
from mdwater.ions.tracker import assign_hydrogen_to_oxygen
from mdwater.observables.hbond_network import WIRE_DEFINITION_DIRECTED
from mdwater.observables.proton_transfer import (
    charge_ladder,
    clean_reference_wire,
    classify_order,
    flip_times,
    link_delta,
)
from mdwater.pbc import minimum_image
from mdwater.trajectory import Trajectory
from mdwater.viz import plots
from mdwater.viz.style import save_figure


def _last_resolved(hi: np.ndarray, oi: np.ndarray, exclude_tail: int) -> int:
    valid = (hi >= 0) & (oi >= 0)
    valid[max(0, valid.size - exclude_tail):] = False
    if not valid.any():
        raise ValueError("ions never present together")
    return int(np.flatnonzero(valid)[-1])


def _reference(trj, lo: int, g_end: int, hi: np.ndarray, oi: np.ndarray,
               cfg: HBondConfig, delta0: float):
    """Latest frame <= g_end with a clean directed wire; (frame, oxygens, protons)."""
    O_all, H_all, box_all = trj.oxygen_positions, trj.hydrogen_positions, trj.box_size
    for g in range(g_end, lo - 1, -1):
        loc = g - lo
        owner = assign_hydrogen_to_oxygen(H_all[loc], O_all[loc], box_all[loc])
        ref = clean_reference_wire(H_all[loc], O_all[loc], owner, box_all[loc],
                                   int(hi[g]), int(oi[g]), cfg, delta0)
        if ref is not None:
            return (g, *ref)
    return None


def analyse_run(run_dir: Path, hdf5: Path, before_fs: float, after_fs: float,
                search_ps: float, delta0: float, hold: int, concerted_fs: float,
                robust: list[float], cfg: HBondConfig, types: AtomTypes) -> dict | None:
    summary = json.loads((run_dir / "summary.json").read_text())
    rec = summary.get("recombination", {})
    if not rec.get("recombined"):
        return None
    rf = int(rec["frame"])
    z = np.load(run_dir / "ion_trace.npz", allow_pickle=False)
    hi, oi = z["first_h3o"], z["first_oh"]
    dt_fs = float(z["timestep_ps"]) * 1000.0
    mr = int(z["min_residence"])
    g_end = _last_resolved(hi, oi, mr)
    before, after = int(round(before_fs / dt_fs)), int(round(after_fs / dt_fs))
    lo = max(0, g_end - int(round(search_ps * 1000.0 / dt_fs)))
    stop = min(rf + after + 1, int(summary["n_frames"]))

    with Trajectory.from_hdf5(hdf5, mode="full", atom_types=types,
                              snapshot_range=(lo, stop)) as trj:
        ref = _reference(trj, lo, g_end, hi, oi, cfg, delta0)
        if ref is None:
            return {"name": run_dir.name, "status": "no clean reference wire",
                    "search_frames": [lo, g_end]}
        g_ref, ox, pr = ref
        a = min(g_ref, rf - before) - lo
        b = stop - lo
        O = trj.oxygen_positions[a:b]
        H = trj.hydrogen_positions[a:b]
        box = trj.box_size[a:b]
        owner = trj.hydrogen_to_oxygen[a:b]

    frames = np.arange(lo + a, lo + b)
    t = (frames - rf) * dt_fs
    delta = link_delta(O, H, box, ox, pr)
    ladder = charge_ladder(owner, ox)
    step = np.linalg.norm(minimum_image(np.diff(H[:, pr, :], axis=0), box[1:, None, :]),
                          axis=-1)
    # Flips only from the reference on (all protons on their donors there by construction);
    # before it the frozen atoms need not form a wire at all.
    after_ref = frames >= g_ref
    t_r, d_r = t[after_ref], delta[after_ref]
    ft = flip_times(d_r, t_r, delta0, hold, initial_state=-1)
    order = classify_order(ft.tau, concerted_fs)
    zc = [int(np.sum(np.diff(np.sign(d_r[:, k])) != 0)) for k in range(d_r.shape[1])]
    rob = {}
    for d0 in robust:
        f2 = flip_times(d_r, t_r, d0, hold, initial_state=-1)
        o2 = classify_order(f2.tau, concerted_fs)
        rob[f"{d0:g}"] = {"pattern": o2.pattern, "first_link": o2.first_link,
                          "spread_fs": o2.spread, "tau_fs": f2.tau.tolist()}
    return {
        "name": run_dir.name, "status": "ok",
        "reference_frame": int(g_ref), "reference_fs": float((g_ref - rf) * dt_fs),
        "recombination_frame": rf, "n_links": int(pr.size),
        "wire_oxygens": ox.tolist(), "bridging_protons": pr.tolist(),
        "tau_fs": ft.tau.tolist(),
        "events_fs": [[[float(tt), int(s)] for tt, s in ev] for ev in ft.events],
        "completed": ft.completed.tolist(),
        "pattern": order.pattern, "first_link": order.first_link,
        "spread_fs": order.spread, "concerted": order.concerted,
        "intermediate_lifetimes_fs": order.intermediate_lifetimes.tolist(),
        "zero_crossings_after_reference": zc,
        "leaked_frames_after_reference": int(ladder.leaked[after_ref].sum()),
        "leaked_frames_before_reference": int(ladder.leaked[~after_ref].sum()),
        "max_proton_step_ang": float(step.max()) if step.size else 0.0,
        "robustness": rob,
        "_t": t, "_delta": delta, "_charge": ladder.charge, "_leaked": ladder.leaked,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="RUNDIR=HDF5 pairs")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--before-fs", type=float, default=200.0)
    p.add_argument("--after-fs", type=float, default=100.0)
    p.add_argument("--search-ps", type=float, default=1.0,
                   help="how far back to look for a clean reference wire")
    p.add_argument("--delta0", type=float, default=0.25,
                   help="A; half the Eigen asymmetry d_OH 1.0 vs d_HO 1.5 A")
    p.add_argument("--hold-frames", type=int, default=20, help="10 fs at 0.5 fs/frame")
    p.add_argument("--concerted-fs", type=float, default=10.0,
                   help="about one O-H stretch period (~3400 cm^-1)")
    p.add_argument("--robust-delta0", type=float, nargs="+", default=[0.15, 0.25, 0.35])
    p.add_argument("--hbond-cutoff", type=float, default=2.85)
    p.add_argument("--hbond-criterion", default=DEFAULT_HBOND_CRITERION,
                   help=HBOND_CRITERION_HELP)
    p.add_argument("--h-type", type=int, default=1)
    p.add_argument("--o-type", type=int, default=2)
    p.add_argument("--plot-window-fs", type=float, nargs=2, default=[-25.0, 10.0],
                   help="x range of the figure (the CSV keeps the whole window)")
    p.add_argument("--plot-style", choices=("thesis", "slides"), default="thesis")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = HBondConfig.from_tag(a.hbond_criterion, a.hbond_cutoff)
    types = AtomTypes(hydrogen=a.h_type, oxygen=a.o_type)

    results, panels = [], []
    for spec in a.runs:
        rd, h5 = Path(spec.split("=")[0]), Path(spec.split("=", 1)[1])
        r = analyse_run(rd, h5, a.before_fs, a.after_fs, a.search_ps, a.delta0,
                        a.hold_frames, a.concerted_fs, a.robust_delta0, cfg, types)
        if r is None:
            print(f"  {rd.name}: never recombined -- skipped", flush=True)
            continue
        print(f"  {rd.name}: {r['status']}", flush=True)
        if r["status"] == "ok":
            n = r["n_links"]
            np.savetxt(a.out / f"final_transfer_{rd.name}.csv",
                       np.column_stack([r["_t"], r["_delta"], r["_charge"], r["_leaked"]]),
                       delimiter=",", fmt="%.6g", comments="",
                       header=",".join(["t_minus_trec_fs"]
                                       + [f"delta_{k + 1}" for k in range(n)]
                                       + [f"charge_O{k}" for k in range(n + 1)] + ["leaked"]))
            lab = (f"{r['pattern']}"
                   + (f"\nspread {r['spread_fs']:.1f} fs" if np.isfinite(r["spread_fs"]) else "")
                   + (", concerted" if r["concerted"] else ""))
            panels.append({"name": rd.name.replace("neutral_", "").replace("_", " "),
                           "t": r["_t"], "delta": r["_delta"], "charge": r["_charge"],
                           "tau": np.asarray(r["tau_fs"]), "label": lab,
                           "t_ref": r["reference_fs"]})
        results.append({k: v for k, v in r.items() if not k.startswith("_")})

    if panels:
        fig, _ = plots.plot_final_transfer(panels, delta0=a.delta0, style=a.plot_style,
                                           xlim=tuple(a.plot_window_fs))
        save_figure(fig, a.out / "final_transfer_order.png", a.plot_style, close=True)
    res = {"delta0_ang": a.delta0, "hold_frames": a.hold_frames,
           "concerted_fs": a.concerted_fs, "before_fs": a.before_fs, "after_fs": a.after_fs,
           "wire_definition": WIRE_DEFINITION_DIRECTED,
           "hbond_cutoff_ang": a.hbond_cutoff, "hbond_criterion": a.hbond_criterion,
           "events": results}
    (a.out / "final_transfer_order.json").write_text(json.dumps(res, indent=2))

    print(f"\nFinal transfer (delta0 = {a.delta0:g} A, hold {a.hold_frames} frames, "
          f"concerted < {a.concerted_fs:g} fs):")
    for r in results:
        if r["status"] != "ok":
            print(f"  {r['name']}: {r['status']}")
            continue
        taus = ", ".join("-" if not np.isfinite(x) else f"{x:+.1f}" for x in r["tau_fs"])
        print(f"  {r['name']}: {r['n_links']} link(s), reference {r['reference_fs']:+.1f} fs; "
              f"final flips [{taus}] fs; {r['pattern']}, first link {r['first_link']}, "
              f"spread {r['spread_fs']:.1f} fs{' concerted' if r['concerted'] else ''}")
        nev = [len(e) for e in r["events_fs"]]
        print(f"      committed flips per link {nev}; zero crossings after reference "
              f"{r['zero_crossings_after_reference']}; completed {r['completed']}")
        print(f"      leaked frames after/before reference {r['leaked_frames_after_reference']}"
              f"/{r['leaked_frames_before_reference']}; max proton step "
              f"{r['max_proton_step_ang']:.2f} A")
        print("      robustness: " + "; ".join(
            f"d0={k}: {v['pattern']}/{v['first_link']} ({v['spread_fs']:.1f} fs)"
            for k, v in r["robustness"].items()))


if __name__ == "__main__":
    main()
