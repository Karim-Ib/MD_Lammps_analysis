"""Redraw one run's 2D figures from the files ``run_full_analysis`` already wrote.

No trajectory is read: the figures come from the CSVs, ``summary.json`` and
``ion_trace.npz`` in the run's output folder, with the same ``mdwater.viz``
calls ``run_full_analysis.analyze`` makes. Use it to restyle figures after a
plotting change; a change to an observable still needs the full analysis.

Redrawn: msd_oxygen, ion_counts, ion_pair_distance, rdf, hbond_cluster_size,
hbond_participation, wire_length, wire_oo_distance, proton_jumps_h3o.
Not redrawn: the 3D figures/animations and msd_decomp_* (that is
``decompose_ion_msd``) and compression/ (``analyze_wire_compression``).

    python -m results.replot_run --run results/outputs/neutral_run_0 [--plot-style slides]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mdwater.observables.hbond_network import proton_jump_analysis
from mdwater.observables.msd import MSDResult
from mdwater.observables.rdf import RDFResult
from mdwater.viz import plots as vplots
from mdwater.viz.style import save_figure


def _csv(path: Path) -> np.ndarray:
    return np.atleast_2d(np.genfromtxt(path, delimiter=",", skip_header=1))


def replot(run: Path, plot_style: str = "thesis") -> list[str]:
    """Redraw the 2D figures of one run folder; returns the file names written."""
    s = json.loads((run / "summary.json").read_text())
    dt = float(s["timestep_ps"])
    rec = s["recombination"]
    recomb_x = rec["frame"] * dt if rec["recombined"] else None
    written: list[str] = []

    def save(fig, name):
        save_figure(fig, run / name, plot_style, close=True)
        written.append(name)

    m = _csv(run / "msd_oxygen.csv")
    fig, _ = vplots.plot_msd(MSDResult(t=m[:, 0], msd=m[:, 1], n_molecules=int(s["n_oxygen"])),
                             diffusion_coefficient=s["diffusion_coefficient_ang2_per_ps"],
                             diffusion_error=s["diffusion_coefficient_ang2_per_ps_sem"],
                             label="oxygen MSD", style=plot_style, title="Oxygen MSD")
    save(fig, "msd_oxygen.png")

    c = _csv(run / "ion_counts.csv")
    fig, _ = vplots.plot_ion_counts(c[:, 1], c[:, 2], c[:, 3], style=plot_style,
                                    recombination_time=recomb_x)
    save(fig, "ion_counts.png")

    if (run / "ion_pair_distance.csv").exists():
        d = _csv(run / "ion_pair_distance.csv")
        fig, _ = vplots.plot_ion_pair_distance(d[:, 1], d[:, 2], style=plot_style)
        save(fig, "ion_pair_distance.png")

    rdfs, sems = [], []
    for pair in s.get("rdf_pair_types", []):
        f = run / f"rdf_{pair}.csv"
        if not f.exists():
            continue
        a = _csv(f)
        rdfs.append(RDFResult(r=a[:, 0], gr=a[:, 1], n_frames=0, pair_type=pair))
        sems.append(None if np.all(np.isnan(a[:, 2])) else a[:, 2])
    if rdfs:
        fig, _ = vplots.plot_rdf(rdfs, sems=sems, sem_label="block SEM", style=plot_style)
        save(fig, "rdf.png")

    hb_csv = run / "hbond_network_timeseries.csv"
    if hb_csv.exists():
        h = _csv(hb_csv)
        tHB = h[:, 1]
        oh_c = np.clip(h[:, 2], 0, None)
        h3_c = np.clip(h[:, 3], 0, None)
        wnoxy = h[:, 4].astype(np.int64)
        woo = h[:, 5]
        win = max(5, tHB.size // 100)                    # as in run_full_analysis
        depth = int(s["hbond_network"]["hbond_network_depth"])
        save(vplots.plot_ion_cluster_size(tHB, oh_c, h3_c, smooth_window=win, depth=depth,
                                          recombination_x=recomb_x, style=plot_style)[0],
             "hbond_cluster_size.png")
        save(vplots.plot_hbond_count_timeseries((oh_c + h3_c).astype(float), frame_indices=tHB,
                                                n_water=int(s["n_oxygen"]), smooth_window=win,
                                                style=plot_style, xlabel="$t$ (ps)")[0],
             "hbond_participation.png")
        save(vplots.plot_wire_length_timeseries(wnoxy, time=tHB, recombination_x=recomb_x,
                                                smooth_window=win, style=plot_style)[0],
             "wire_length.png")
        save(vplots.plot_wire_oo_distance(woo, time=tHB, recombination_x=recomb_x,
                                          style=plot_style)[0], "wire_oo_distance.png")

        tr = np.load(run / "ion_trace.npz")
        pj = proton_jump_analysis(tr["first_h3o"], tr["h3o_pos"], tr["box"],
                                  min_residence=int(tr["min_residence"]))
        expected = s["hbond_network"].get("h3o_committed_hops")
        if expected is not None and pj.n_jumps != expected:
            raise RuntimeError(f"{run}: {pj.n_jumps} committed hops from ion_trace.npz, "
                               f"summary.json says {expected}; outputs are inconsistent")
        save(vplots.plot_proton_jump_summary(pj, timestep_ps=dt, style=plot_style,
                                             title="H3O+ committed hops vs vehicular drift")[0],
             "proton_jumps_h3o.png")
    return written


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, nargs="+", required=True, help="run output folder(s)")
    p.add_argument("--plot-style", choices=("thesis", "slides"), default="thesis")
    args = p.parse_args()
    for run in args.run:
        names = replot(run, args.plot_style)
        print(f"{run}: {len(names)} figures ({', '.join(names)})")


if __name__ == "__main__":
    main()
