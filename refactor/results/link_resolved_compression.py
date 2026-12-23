#!/usr/bin/env python
"""Is the pre-recombination compression collective, or carried by one link?

``ensemble_compression.py`` averages the *mean* O-O distance along the wire. That
cannot distinguish two very different mechanisms:

* **collective** -- every link of the bridge contracts together, so the mean drops
  and the links stay bunched;
* **localised** -- one link contracts sharply while the others relax outward, so
  the mean still drops but the links fan apart.

Per-run testing at n=4 pointed at the second (9/13 links contract, several
*expand* at z ~ +3 to +4.6), but "which link is the reactive one" is not a
well-posed question: in a concerted multi-proton transfer *every* link passes a
proton. So instead of trying to label a reactive link, this script measures the
**spread** of O-O distances within the wire:

    spread(t) = max_link O-O  -  min_link O-O

and tracks min / mean / max together, event-aligned on recombination.

    collective  ->  min, mean and max all fall; spread flat or shrinking
    localised   ->  min falls, max rises; spread grows

Spread depends on how many links there are, so everything is computed **at fixed
wire length** and reported per length -- pooling a 2-link and a 3-link bridge
would manufacture a trend out of topology alone.

Requires the HDF5 mirrors (per-link geometry is not in the summary CSVs).

Usage
-----
    python -m results.link_resolved_compression \
        --runs results/outputs/neutral_run_0=Z:/.../neutral_run_0/trjwater.h5 \
               results/outputs_ensemble/neutral_run_1=Z:/.../neutral_run_1/trjwater.h5 \
        --out results/outputs_ensemble/ensemble --approach-ps 1.5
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

from mdwater.config import (AtomTypes, DEFAULT_HBOND_CRITERION, HBOND_CRITERION_HELP)
from results.analyze_wire_compression import (load_wire_series, per_link_series,
                                              wire_link_reference)
from results.ensemble_compression import jackknife_curves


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


def collect(run_dir: Path, hdf5: Path, approach_ps: float, dt: float,
            cutoff: float, criterion: str, types: AtomTypes) -> dict | None:
    summary = json.loads((run_dir / "summary.json").read_text())
    rec = summary.get("recombination", {})
    if not rec.get("recombined"):
        return None
    rf = int(rec["frame"])
    start = max(0, rf - int(approach_ps / dt))
    s = per_link_series(hdf5, run_dir / "ion_trace.npz", start, rf + 1,
                        cutoff, criterion, types)

    tau = (s["frame"] - rf) * dt * 1000.0
    n_oxy = s["wire_n_oxy"]
    stats = {"name": run_dir.name, "tau": tau, "n_oxy": n_oxy}
    for key, fn in (("min", np.min), ("mean", np.mean), ("max", np.max)):
        stats[key] = np.array([fn(L) if L.size else np.nan for L in s["links"]])
    stats["spread"] = stats["max"] - stats["min"]

    # Raw links are kept; residuals need the pooled reference (link_residuals).
    stats["links"] = s["links"]
    stats["n_links"] = np.where(n_oxy > 1, n_oxy - 1, np.nan).astype(float)
    return stats


RESIDUAL_KEYS = ("res_min", "res_mean", "res_max", "frac_compressed")


def link_residuals(series: dict, reference: dict[tuple[int, int], float]) -> dict:
    """Per frame: min / mean / max over links of (O-O minus the reference of the same link in
    non-reactive wires of the same length) and the fraction of links below it.

    That fraction does not shrink mechanically with the link count (max - min does). Its null
    value is 0.5: the reference is the median. Collective compression -> 1. NaN if any link of
    the wire has no reference (FINDINGS F25)."""
    out = {k: np.full(len(series["links"]), np.nan) for k in RESIDUAL_KEYS}
    for i, (L, k) in enumerate(zip(series["links"], series["n_oxy"])):
        if L.size == 0:
            continue
        r = L - np.array([reference.get((int(k), j + 1), np.nan) for j in range(L.size)])
        if np.isfinite(r).all():
            out["res_min"][i], out["res_mean"][i], out["res_max"][i] = r.min(), r.mean(), r.max()
            out["frac_compressed"][i] = np.mean(r < 0.0)
    return out


def build(pairs: list[tuple[Path, Path]], out: Path, approach_ps: float,
          bin_fs: float, dt: float, cutoff: float, criterion: str,
          types: AtomTypes, plot_style: str = "thesis") -> dict:
    wires = [load_wire_series(rd) for rd, _ in pairs]     # all runs: reference
    series = []
    for rd, h5 in pairs:
        s = collect(rd, h5, approach_ps, dt, cutoff, criterion, types)
        if s:
            series.append(s)
            print(f"  {rd.name}: {s['tau'].size} frames, wire lengths "
                  f"{sorted(set(s['n_oxy'][s['n_oxy'] > 1].tolist()))}", flush=True)
    if not series:
        raise SystemExit("no recombining runs with an HDF5 mirror")

    edges = np.arange(-approach_ps * 1000.0, bin_fs, bin_fs)
    centres = 0.5 * (edges[1:] + edges[:-1])

    # Which wire lengths have enough coverage in at least two events?
    lengths = sorted({int(k) for s in series
                      for k in np.unique(s["n_oxy"][s["n_oxy"] > 1])})
    result = {"n_events": len(series), "bin_fs": bin_fs,
              "approach_ps": approach_ps, "by_wire_length": {}}
    panels = []
    for k in lengths:
        curves = {}
        for key in ("min", "mean", "max", "spread"):
            stack = []
            for s in series:
                at_k = np.where(s["n_oxy"] == k, s[key], np.nan)
                stack.append(_bin(s["tau"], at_k, edges))
            curves[key] = _jack(np.stack(stack))
        # only worth showing if the spread is defined somewhere
        if np.isfinite(curves["spread"][0]).sum() < 3:
            continue
        panels.append((k, curves))
        sp_m = curves["spread"][0]
        fin = np.flatnonzero(np.isfinite(sp_m))
        result["by_wire_length"][str(k)] = {
            "n_bins_resolved": int(fin.size),
            "spread_first_ang": float(sp_m[fin[0]]) if fin.size else None,
            "spread_last_ang": float(sp_m[fin[-1]]) if fin.size else None,
            "spread_change_ang": (float(sp_m[fin[-1]] - sp_m[fin[0]])
                                  if fin.size else None),
        }
    # Pooled over all wire lengths, using the length-controlled per-link residuals.
    pooled = {}
    by_name = {s["name"]: s for s in series}
    cache: dict = {}

    def residuals_of(ws):
        names = tuple(w["name"] for w in ws)
        if names not in cache:
            ref = wire_link_reference(ws)
            cache[names] = {n: link_residuals(by_name[n], ref) for n in names if n in by_name}
        return cache[names]

    for key in RESIDUAL_KEYS:
        pooled[key] = jackknife_curves(wires, lambda ws: np.stack(
            [_bin(by_name[n]["tau"], r[key], edges) for n, r in residuals_of(ws).items()]))[:2]
    pooled["n_links"] = _jack(np.stack([_bin(s["tau"], s["n_links"], edges) for s in series]))
    late = {}
    for n, r in residuals_of(wires).items():
        m = (by_name[n]["tau"] >= -100.0) & (by_name[n]["n_oxy"] > 1)
        ok = m & np.isfinite(r["frac_compressed"])
        late[n] = {"frac_compressed": float(r["frac_compressed"][ok].mean()) if ok.any() else None,
                   "fraction_without_reference": float(1 - ok.sum() / m.sum()) if m.any() else None}
    result["reference_runs"] = [w["name"] for w in wires]
    result["hbond_criterion"] = criterion
    result["last_100fs_by_event"] = late
    pooled["res_spread"] = (pooled["res_max"][0] - pooled["res_min"][0],
                            np.hypot(pooled["res_max"][1], pooled["res_min"][1]))
    _figure_pooled(centres, pooled, out, approach_ps, len(series), plot_style)

    fin = np.flatnonzero(np.isfinite(pooled["res_min"][0]))
    if fin.size:
        result["pooled"] = {
            "n_bins_resolved": int(fin.size),
            "res_min_last_ang": float(pooled["res_min"][0][fin[-1]]),
            "res_max_last_ang": float(pooled["res_max"][0][fin[-1]]),
            "res_mean_last_ang": float(pooled["res_mean"][0][fin[-1]]),
            "spread_first_ang": float(pooled["res_spread"][0][fin[0]]),
            "spread_last_ang": float(pooled["res_spread"][0][fin[-1]]),
            "spread_is_confounded": ("max-min narrows mechanically as the link "
                                     "count falls; use frac_compressed instead"),
            "frac_compressed_null": 0.5,
            "frac_compressed_first": float(pooled["frac_compressed"][0][fin[0]]),
            "frac_compressed_last": float(pooled["frac_compressed"][0][fin[-1]]),
            "frac_compressed_err_last": float(pooled["frac_compressed"][1][fin[-1]]),
            "n_links_first": float(pooled["n_links"][0][fin[0]]),
            "n_links_last": float(pooled["n_links"][0][fin[-1]]),
        }

    if panels:
        _figure(centres, panels, out, approach_ps, len(series), plot_style)
    (out / "link_resolved_compression.json").write_text(json.dumps(result, indent=2))
    return result


def _figure_pooled(t, p, out, approach_ps, n_events, plot_style="thesis"):
    """All wire lengths pooled via length-controlled per-link residuals."""
    fig, _ = plots.plot_link_resolved_pooled(t, p, approach_ps=approach_ps,
                                             n_events=n_events, style=plot_style)
    save_figure(fig, out / "link_resolved_pooled.png", plot_style, close=True)


def _figure(t, panels, out, approach_ps, n_events, plot_style="thesis"):
    fig, _ = plots.plot_link_resolved_by_length(t, panels, approach_ps=approach_ps,
                                                n_events=n_events, style=plot_style)
    save_figure(fig, out / "link_resolved_compression.png", plot_style, close=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True,
                   help="RUNDIR=HDF5 pairs")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--approach-ps", type=float, default=1.5)
    p.add_argument("--bin-fs", type=float, default=50.0)
    p.add_argument("--timestep-ps", type=float, default=5e-4)
    p.add_argument("--hbond-cutoff", type=float, default=2.85)
    p.add_argument("--hbond-criterion", default=DEFAULT_HBOND_CRITERION,
                   help=HBOND_CRITERION_HELP)
    p.add_argument("--h-type", type=int, default=1)
    p.add_argument("--o-type", type=int, default=2)
    p.add_argument("--plot-style", choices=("thesis", "slides"), default="thesis")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    pairs = []
    for spec in a.runs:
        rd, _, h5 = spec.partition("=")
        pairs.append((Path(rd), Path(h5)))
    res = build(pairs, a.out, a.approach_ps, a.bin_fs, a.timestep_ps,
                a.hbond_cutoff, a.hbond_criterion,
                AtomTypes(hydrogen=a.h_type, oxygen=a.o_type), a.plot_style)
    print(f"\n{res['n_events']} events")
    for k, v in res["by_wire_length"].items():
        print(f"  {k}-oxygen bridge: spread {v['spread_first_ang']:.3f} -> "
              f"{v['spread_last_ang']:.3f} A "
              f"(change {v['spread_change_ang']:+.3f}) over {v['n_bins_resolved']} bins")


if __name__ == "__main__":
    main()
