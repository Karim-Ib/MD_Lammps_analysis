#!/usr/bin/env python
"""Capture radius: from which wire length / ion distance is recombination certain?

Episodes = connecting-wire episodes of ``hbond_network_timeseries.csv`` (directed
H3O+ -> OH- wire at the run's H-bond cutoff, the hop-ready 2.85 A in production,
sampled every ``hbond_stride`` frames), merged across up to ``k`` missed samples
(``--missed-samples``, gap_merge = (k + 1) * stride - 1; k = 0 is the Phase B /
``n_wire_events`` definition).

Final episodes are cut at the clean pre-transfer reference frame of Phase A: later the
wire is short because the protons are already moving (FINDINGS F27).

Per episode: fewest wire links (wire O count - 1) and closest ion O-O distance
(tracked ions of ``ion_trace.npz``, per-frame box) inside it; outcome:

* success   = the run recombines and the episode lasts to the last trace frame
              (within one sample) -- the final wire;
* censored  = the run does not recombine and the episode reaches the trajectory end
              (outcome unknown, left out);
* failure   = everything else (the wire broke before recombination).

Committor p(x) = P(success | episode got to <= x), jackknife over runs
(``committor_by_minimum``), for x in wire links and in A. For the final episodes,
also the time from first reaching n links to recombination.

Usage
-----
    python -m results.capture_radius --runs RUNDIR [...] --out <ensemble dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")

from mdwater.config import stored_hbond_criterion
from mdwater.observables.hbond_network import wire_episodes
from mdwater.observables.recombination_approach import committor_by_minimum
from mdwater.pbc import minimum_image

LINKS = np.arange(1, 9, dtype=float)
DIST = np.round(np.arange(2.5, 9.01, 0.5), 2)


def load_run(rd: Path) -> dict:
    ts = np.genfromtxt(rd / "hbond_network_timeseries.csv", delimiter=",", names=True)
    summary = json.loads((rd / "summary.json").read_text())
    z = np.load(rd / "ion_trace.npz", allow_pickle=False)
    frames = ts["frame"].astype(np.int64)
    stride = int(np.median(np.diff(frames)))
    n_oxy = ts["wire_n_oxy"]
    d = np.linalg.norm(minimum_image(z["oh_pos"] - z["h3o_pos"], z["box"]), axis=-1)
    rec = summary["recombination"]
    hb = summary.get("hbond_network", {})
    return {"name": rd.name, "frames": frames, "stride": stride, "n_oxy": n_oxy,
            "oo": ts["wire_oo_ang"], "distance": d, "n_trace": int(z["first_h3o"].size),
            "recombined": bool(rec["recombined"]), "rec_frame": int(rec["frame"]),
            "dt_fs": float(z["timestep_ps"]) * 1000.0,
            "hbond_cutoff_ang": hb.get("hbond_cutoff_ang"),
            "hbond_criterion": stored_hbond_criterion(hb),
            "wire_definition": hb.get("wire_definition")}


def episodes(run: dict, missed: int) -> list[dict]:
    """Episodes of one run with their minima and outcome."""
    fr, st = run["frames"], run["stride"]
    has = np.zeros(int(fr[-1]) + 1, dtype=bool)
    has[fr[run["n_oxy"] > 0]] = True
    links = np.full(has.size, np.nan)
    links[fr] = np.where(run["n_oxy"] > 0, run["n_oxy"] - 1, np.nan)
    d = run["distance"]
    end_frame = run["n_trace"]
    out = []
    for s, e in wire_episodes(has, gap_merge=(missed + 1) * st - 1):
        reaches_end = e + st >= end_frame
        # A final episode counts only up to the last frame with every proton on its donor:
        # afterwards the wire shortens because the transfer is under way (FINDINGS F27).
        cut = e
        if reaches_end and run["recombined"] and run.get("reference_frame") is not None:
            cut = max(s, min(e, run["reference_frame"] + 1))
        lk = links[s:cut]
        dd = d[s:min(cut, d.size)]
        if reaches_end and not run["recombined"]:
            outcome = "censored"
        elif reaches_end and run["recombined"]:
            outcome = "success"
        else:
            outcome = "failure"
        first = {}
        if outcome == "success":
            for n in LINKS:
                idx = np.where(lk <= n)[0]
                if idx.size:
                    first[int(n)] = (run["rec_frame"] - (s + int(idx[0]))) * run["dt_fs"]
        out.append({"run": run["name"], "start": int(s), "end": int(e),
                    "min_links": float(np.nanmin(lk)) if np.isfinite(lk).any() else np.nan,
                    "min_distance": float(np.nanmin(dd)) if np.isfinite(dd).any() else np.nan,
                    "outcome": outcome, "cut": int(cut), "fs_before_recombination": first})
    return out


def committors(eps: list[dict], run_names: list[str]) -> dict:
    keep = [e for e in eps if e["outcome"] != "censored"]
    run = np.array([run_names.index(e["run"]) for e in keep], dtype=np.int64)
    ok = np.array([e["outcome"] == "success" for e in keep])
    res = {}
    for key, thr, col in (("links", LINKS, "min_links"), ("distance", DIST, "min_distance")):
        c = committor_by_minimum(np.array([e[col] for e in keep]), ok, thr, run, len(run_names))
        res[key] = {"thresholds": c.thresholds, "n_reached": c.n_reached,
                    "n_success": c.n_success, "p": c.p, "err": c.err,
                    "n_runs_used": c.n_runs_used}
    res["n_episodes"] = len(keep)
    res["n_success"] = int(ok.sum())
    res["n_censored"] = len(eps) - len(keep)
    return res


def link_length(runs: list[dict]) -> dict:
    """Mean consecutive O-O distance of sampled wires, by wire length (links)."""
    out = {}
    for n in LINKS.astype(int):
        v = np.concatenate([r["oo"][(r["n_oxy"] - 1) == n] for r in runs])
        v = v[np.isfinite(v)]
        if v.size:
            out[str(n)] = {"mean_link_oo_ang": float(v.mean()), "n_samples": int(v.size)}
    return out


def _tolist(x):
    if isinstance(x, dict):
        return {str(k): _tolist(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_tolist(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_tolist(v) for v in x.tolist()]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--final-transfer", type=Path, default=None,
                   help="Phase A JSON with the pre-transfer reference frames "
                        "(default: <out>/final_transfer_order.json)")
    p.add_argument("--missed-samples", type=int, nargs="+", default=[0, 5, 12],
                   help="episode gap tolerance in missed samples; the first is the main result")
    p.add_argument("--plot-style", choices=("thesis", "slides"), default="thesis")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    runs = [load_run(rd) for rd in a.runs]
    fpath = a.final_transfer or a.out / "final_transfer_order.json"
    if not fpath.exists():
        raise SystemExit(f"{fpath} missing: run results.final_transfer_order first (F27)")
    ref = {e["name"]: e.get("reference_frame") for e in json.loads(fpath.read_text())["events"]}
    for r in runs:
        r["reference_frame"] = ref.get(r["name"])
        if r["recombined"] and r["reference_frame"] is None:
            raise SystemExit(f"{r['name']}: no clean pre-transfer reference in {fpath}")
    names = [r["name"] for r in runs]
    for key in ("stride", "hbond_cutoff_ang", "hbond_criterion", "dt_fs"):
        if len({r[key] for r in runs}) != 1:
            raise SystemExit(f"runs differ in {key}")
    res = {"runs": names, "wire_definition": runs[0]["wire_definition"],
           "hbond_cutoff_ang": runs[0]["hbond_cutoff_ang"],
           "hbond_criterion": runs[0]["hbond_criterion"],
           "final_episode_cut": "clean pre-transfer reference frame (FINDINGS F27)",
           "reference_frames": {r["name"]: r["reference_frame"] for r in runs},
           "sample_stride_frames": runs[0]["stride"], "dt_fs": runs[0]["dt_fs"],
           "link_length": link_length(runs), "by_missed_samples": {}}
    rows = []
    for k in a.missed_samples:
        eps = [e for r in runs for e in episodes(r, k)]
        c = committors(eps, names)
        c["final_episodes"] = [{"run": e["run"], "start": e["start"],
                                "min_links": e["min_links"], "min_distance": e["min_distance"],
                                "fs_before_recombination_at_links": e["fs_before_recombination"]}
                               for e in eps if e["outcome"] == "success"]
        res["by_missed_samples"][str(k)] = c
        rows += [(k, e["run"], e["start"], e["end"], e["min_links"], e["min_distance"],
                  e["outcome"]) for e in eps]
    (a.out / "capture_radius.json").write_text(json.dumps(_tolist(res), indent=1))
    with open(a.out / "capture_radius_episodes.csv", "w") as f:
        f.write("missed_samples,run,start,end,min_links,min_distance_ang,outcome\n")
        for r in rows:
            f.write(",".join("" if (isinstance(v, float) and not np.isfinite(v)) else str(v)
                             for v in r) + "\n")

    from mdwater.viz import plots
    from mdwater.viz.style import save_figure
    dt_sample = runs[0]["stride"] * runs[0]["dt_fs"]
    variants = {f"{k} missed samples ({k * dt_sample:g} fs)" if k else "no gap merging":
                res["by_missed_samples"][str(k)] for k in a.missed_samples}
    fig, _ = plots.plot_capture_committor(
        {lab: (v["links"]["thresholds"], v["links"]["p"], v["links"]["err"],
               v["links"]["n_reached"], v["links"]["n_success"]) for lab, v in variants.items()},
        {lab: (v["distance"]["thresholds"], v["distance"]["p"], v["distance"]["err"],
               v["distance"]["n_reached"], v["distance"]["n_success"])
         for lab, v in variants.items()},
        hbond_cutoff=runs[0]["hbond_cutoff_ang"], style=a.plot_style)
    save_figure(fig, a.out / "capture_committor.png", a.plot_style, close=True)

    for k in a.missed_samples:
        c = res["by_missed_samples"][str(k)]
        print(f"\n=== merge across {k} missed samples: {c['n_episodes']} episodes "
              f"({c['n_success']} final, {c['n_censored']} censored) ===")
        for key, unit in (("links", "links"), ("distance", "A")):
            d = c[key]
            print(f"  committor vs {key}:")
            for x, nr, ns, pv, pe, nu in zip(d["thresholds"], d["n_reached"], d["n_success"],
                                             d["p"], d["err"], d["n_runs_used"]):
                if nr:
                    print(f"    <= {x:g} {unit}: {ns}/{nr} = {pv:.3f} +/- {pe:.3f} ({nu} runs)")
        for e in c["final_episodes"]:
            t = ", ".join(f"<= {n}: {v:.1f}" for n, v in e["fs_before_recombination_at_links"].items())
            print(f"  final {e['run']}: min {e['min_links']:g} links, {e['min_distance']:.2f} A; "
                  f"fs before recombination at first reaching [{t}]")
    print("\nMean link O-O by wire length:", {k: round(v["mean_link_oo_ang"], 3)
                                               for k, v in res["link_length"].items()})


if __name__ == "__main__":
    main()
