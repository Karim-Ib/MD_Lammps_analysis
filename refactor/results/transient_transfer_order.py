#!/usr/bin/env python
"""Which link of an H3O+ -> OH- wire flips first, over all transient wire episodes.

Phase B of the final-transfer analysis (``final_transfer_order``): the same frozen-wire
method applied to every wire episode of every run except the one that ends in
recombination, for statistics the 4 final events cannot give.

Per episode (``wire_episodes`` on the sampled wire flags of hbond_network_timeseries.csv,
merged across gaps of stride - 1 frames = the ``n_wire_events`` definition):

1. reference = first frame of the episode with a clean directed wire (every bridging
   proton on its donor, delta_k < -delta0); its atoms are frozen;
2. delta_k from the reference to the episode end + ``--after-fs`` + hold;
3. committed flips (beyond +delta0, held ``hold`` frames, starting side donor); the first
   committed flip and the first zero crossing per episode; protons leaving the set.

For wires of >= 2 links with a committed flip, the first flip's position (H3O+ end /
middle / OH- end) is compared with the null "every link equally likely": expected
fractions mean(1/n), mean((n-2)/n), mean(1/n). Errors: delete-one-run jackknife of the
pooled fractions. Reading: link 1 flipping is an H3O+ hop along the wire, link n an OH-
hop back along it, so the per-ion hop rates (H3O+ ~7x OH-) already predict an H3O+-end
excess; the comparison of interest is with the final (recombining) transfers.

Usage
-----
    python -m results.transient_transfer_order --runs RUNDIR=HDF5 [...] \
        --out results/outputs_ensemble/ensemble [--final results/.../final_transfer_order.json]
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
from mdwater.observables.hbond_network import WIRE_DEFINITION_DIRECTED, wire_episodes
from mdwater.observables.proton_transfer import (
    charge_ladder,
    clean_reference_wire,
    first_flip,
    first_link_position,
    flip_times,
    link_delta,
    uniform_first_link_null,
)
from mdwater.trajectory import Trajectory
from mdwater.viz import plots
from mdwater.viz.style import save_figure

POSITIONS = ("h3o_end", "middle", "oh_end")


def episodes_of_run(run_dir: Path) -> tuple[list[tuple[int, int]], int]:
    ts = np.genfromtxt(run_dir / "hbond_network_timeseries.csv", delimiter=",", names=True)
    frames = ts["frame"].astype(np.int64)
    stride = int(np.median(np.diff(frames))) if frames.size > 1 else 1
    has = np.zeros(int(frames[-1]) + 1, dtype=bool)
    has[frames[ts["wire_n_oxy"] > 0]] = True
    return wire_episodes(has, gap_merge=stride - 1), stride


def analyse_episode(hdf5: Path, types: AtomTypes, start: int, end: int, stop_max: int,
                    hi: np.ndarray, oi: np.ndarray, cfg: HBondConfig, delta0: float,
                    hold: int, after: int, dt_fs: float, stride: int) -> dict:
    lo = max(0, start - stride + 1)
    stop = min(end + after + hold, stop_max)
    rec: dict = {"start": int(start), "end": int(end)}
    with Trajectory.from_hdf5(hdf5, mode="full", atom_types=types,
                              snapshot_range=(lo, stop)) as trj:
        O, H, box = trj.oxygen_positions, trj.hydrogen_positions, trj.box_size
        ref = None
        for g in range(lo, min(end, stop)):
            loc = g - lo
            own = assign_hydrogen_to_oxygen(H[loc], O[loc], box[loc])
            ref = clean_reference_wire(H[loc], O[loc], own, box[loc], int(hi[g]),
                                       int(oi[g]), cfg, delta0)
            if ref is not None:
                break
        if ref is None:
            rec["status"] = "no clean reference"
            return rec
        ox, pr = ref
        a = g - lo
        Ow, Hw, bw = O[a:], H[a:], box[a:]
        owner = np.stack([assign_hydrogen_to_oxygen(Hw[i], Ow[i], bw[i])
                          for i in range(Hw.shape[0])])
    t = np.arange(Hw.shape[0]) * dt_fs
    delta = link_delta(Ow, Hw, bw, ox, pr)
    ft = flip_times(delta, t, delta0, hold, initial_state=-1)
    k1, t1 = first_flip(ft)
    cross = [int(np.argmax(delta[:, k] > 0)) if np.any(delta[:, k] > 0) else -1
             for k in range(delta.shape[1])]
    first_cross = (int(np.argmin([c if c >= 0 else 1 << 30 for c in cross])) + 1
                   if any(c >= 0 for c in cross) else 0)
    leaked = charge_ladder(owner, ox).leaked
    rec.update({
        "status": "ok", "reference_frame": int(g), "n_links": int(pr.size),
        "first_flip_link": k1, "first_flip_fs": None if k1 == 0 else float(t1),
        "first_cross_link": first_cross,
        "first_cross_fs": None if first_cross == 0 else float(t[cross[first_cross - 1]]),
        # global frame of the first zero crossing and the frozen wire (H3O+ end first),
        # so attempts can be tied back to atoms (ion_solvation)
        "first_cross_frame": None if first_cross == 0 else int(g + cross[first_cross - 1]),
        "ref_oxygens": [int(o) for o in ox],
        "ref_protons": [int(h) for h in pr],
        "n_links_flipped": int(sum(1 for ev in ft.events if any(s == 1 for _, s in ev))),
        "n_flips": int(sum(len(ev) for ev in ft.events)),
        "leaked_frames": int(leaked.sum()),
        "first_leak_fs": float(t[np.argmax(leaked)]) if leaked.any() else None,
    })
    return rec


_TIME = {"first_flip_link": "first_flip_fs", "first_cross_link": "first_cross_fs"}


def _counts(r: dict, key: str) -> bool:
    """Episode enters the statistics: ok, >= 2 links, a first event, and that event
    before any proton left the frozen set (afterwards the charge is off the wire)."""
    if r.get("status") != "ok" or r["n_links"] < 2 or r[key] == 0:
        return False
    leak = r.get("first_leak_fs")
    return leak is None or r[_TIME[key]] < leak


def _fractions(recs: list[dict], key: str) -> dict:
    """Per-run counts of first-link positions (episodes passing ``_counts``)."""
    out = {}
    for r in recs:
        if not _counts(r, key):
            continue
        c = out.setdefault(r["run"], {p: 0 for p in POSITIONS} | {"n": [], "total": 0})
        c[first_link_position(r[key], r["n_links"])] += 1
        c["n"].append(r["n_links"])
        c["total"] += 1
    return out


def _jack_fraction(per_run: dict, pos: str) -> tuple[float, float]:
    runs = sorted(per_run)
    num = np.array([per_run[r][pos] for r in runs], float)
    den = np.array([per_run[r]["total"] for r in runs], float)
    est = num.sum() / den.sum()
    R = len(runs)
    if R < 2:
        return float(est), float("nan")
    loo = (num.sum() - num) / (den.sum() - den)
    return float(est), float(np.sqrt((R - 1) / R * np.sum((loo - loo.mean()) ** 2)))


def summarise(recs: list[dict], key: str) -> dict:
    per_run = _fractions(recs, key)
    if not per_run:
        return {"n_episodes": 0}
    n_all = np.concatenate([per_run[r]["n"] for r in per_run])
    null = uniform_first_link_null(n_all)
    obs = {p: _jack_fraction(per_run, p) for p in POSITIONS}
    by_len = {}
    for n in sorted(set(n_all.tolist())):
        sub = [r for r in recs if r.get("status") == "ok" and r["n_links"] == n]
        pr = _fractions(sub, key)
        cnt = {p: sum(pr[r][p] for r in pr) for p in POSITIONS}
        v, e = _jack_fraction(pr, "oh_end")
        by_len[str(n)] = {"n_episodes": sum(pr[r]["total"] for r in pr), **cnt,
                          "oh_end_fraction": v, "oh_end_error": e, "null_oh_end": 1.0 / n,
                          "n_runs": len(pr)}
    return {"n_episodes": int(n_all.size),
            "per_run": {r: {p: per_run[r][p] for p in POSITIONS} | {"total": per_run[r]["total"]}
                        for r in per_run},
            "observed": {p: {"value": v, "error": e} for p, (v, e) in obs.items()},
            "null_uniform": null, "by_wire_length": by_len}


def commit_probability(recs: list[dict]) -> dict:
    """For episodes whose first zero crossing is at an end link (and before any leak):
    fraction where that same link then makes a committed flip, per end, jackknife over
    runs. Reads: how often an attempt started at the H3O+ / OH- end completes its step."""
    runs = sorted({r["run"] for r in recs})
    out = {}
    for end in ("h3o_end", "oh_end"):
        num, den = np.zeros(len(runs)), np.zeros(len(runs))
        for r in recs:
            if not _counts(r, "first_cross_link"):
                continue
            if first_link_position(r["first_cross_link"], r["n_links"]) != end:
                continue
            i = runs.index(r["run"])
            den[i] += 1
            num[i] += r["first_flip_link"] == r["first_cross_link"]
        per = {"per_run": {rn: [int(num[i]), int(den[i])] for i, rn in enumerate(runs)},
               "attempts": int(den.sum()), "committed": int(num.sum())}
        if den.sum() > 0:
            v, e = _jack_fraction({rn: {"x": num[i], "total": den[i]}
                                   for i, rn in enumerate(runs) if den[i] > 0}, "x")
            per.update(value=v, error=e)
        out[end] = per
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="RUNDIR=HDF5 pairs")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--final", type=Path, default=None,
                   help="final_transfer_order.json to overlay (default: <out>/final_transfer_order.json)")
    p.add_argument("--after-fs", type=float, default=20.0)
    p.add_argument("--delta0", type=float, default=0.25)
    p.add_argument("--hold-frames", type=int, default=20)
    p.add_argument("--hbond-cutoff", type=float, default=2.85)
    p.add_argument("--hbond-criterion", default=DEFAULT_HBOND_CRITERION,
                   help=HBOND_CRITERION_HELP)
    p.add_argument("--h-type", type=int, default=1)
    p.add_argument("--o-type", type=int, default=2)
    p.add_argument("--plot-style", choices=("thesis", "slides"), default="thesis")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = HBondConfig.from_tag(a.hbond_criterion, a.hbond_cutoff)
    types = AtomTypes(hydrogen=a.h_type, oxygen=a.o_type)

    recs: list[dict] = []
    for spec in a.runs:
        rd, h5 = Path(spec.split("=")[0]), Path(spec.split("=", 1)[1])
        summary = json.loads((rd / "summary.json").read_text())
        z = np.load(rd / "ion_trace.npz", allow_pickle=False)
        hi, oi = z["first_h3o"], z["first_oh"]
        dt_fs = float(z["timestep_ps"]) * 1000.0
        rec = summary.get("recombination", {})
        # Frames beyond the trace (after recombination) have no ions; the episode that runs
        # into recombination is the final transfer (Phase A) and is left out.
        limit = hi.size - (int(z["min_residence"]) if rec.get("recombined") else 0)
        eps, stride = episodes_of_run(rd)
        after = int(round(a.after_fs / dt_fs))
        kept = [(s, e) for s, e in eps if e + after + a.hold_frames <= limit]
        print(f"  {rd.name}: {len(eps)} episodes, {len(kept)} analysed", flush=True)
        for i, (s, e) in enumerate(kept):
            r = analyse_episode(h5, types, s, e, limit, hi, oi, cfg, a.delta0,
                                a.hold_frames, after, dt_fs, stride)
            r["run"] = rd.name
            recs.append(r)
            if (i + 1) % 50 == 0:
                print(f"    {i + 1}/{len(kept)}", flush=True)

    res = {"delta0_ang": a.delta0, "hold_frames": a.hold_frames, "after_fs": a.after_fs,
           "wire_definition": WIRE_DEFINITION_DIRECTED,
           "first_committed_flip": summarise(recs, "first_flip_link"),
           "first_zero_crossing": summarise(recs, "first_cross_link"),
           "commit_probability_by_first_crossing_end": commit_probability(recs),
           "counts": {
               "episodes": len(recs),
               "no_clean_reference": sum(r["status"] != "ok" for r in recs),
               "ok": sum(r["status"] == "ok" for r in recs),
               "single_link": sum(r.get("n_links") == 1 for r in recs),
               "with_committed_flip": sum(r.get("first_flip_link", 0) > 0 for r in recs),
               "with_leak": sum(r.get("leaked_frames", 0) > 0 for r in recs),
        "flip_after_leak_excluded": sum(
            r.get("first_flip_link", 0) > 0 and r.get("first_leak_fs") is not None
            and r["first_flip_fs"] >= r["first_leak_fs"] for r in recs)},
           "episodes": recs}
    final_path = a.final or (a.out / "final_transfer_order.json")
    final = None
    if final_path.exists():
        fe = [e for e in json.loads(final_path.read_text())["events"]
              if e.get("status") == "ok" and e["n_links"] >= 2 and e["first_link"] > 0]
        final = {p: sum(first_link_position(e["first_link"], e["n_links"]) == p for e in fe)
                 for p in POSITIONS} | {"total": len(fe)}
        res["final_events"] = final
    (a.out / "transient_transfer_order.json").write_text(json.dumps(res, indent=2))

    s = res["first_committed_flip"]
    if s["n_episodes"]:
        cp = res["commit_probability_by_first_crossing_end"]
        fig, _ = plots.plot_first_flip_position(
            {p: (s["observed"][p]["value"], s["observed"][p]["error"]) for p in POSITIONS},
            s["null_uniform"],
            {e: (cp[e].get("value", np.nan), cp[e].get("error", np.nan), cp[e]["attempts"])
             for e in ("h3o_end", "oh_end")},
            n_episodes=s["n_episodes"], n_runs=len(s["per_run"]), final=final,
            style=a.plot_style)
        save_figure(fig, a.out / "transient_transfer_order.png", a.plot_style, close=True)

    c = res["counts"]
    print(f"\nEpisodes {c['episodes']}: no clean reference {c['no_clean_reference']}, "
          f"single link {c['single_link']}, with a committed flip {c['with_committed_flip']}, "
          f"with a proton leaving the set {c['with_leak']} (first flip after the leak, "
          f"excluded: {c['flip_after_leak_excluded']})")
    for key in ("first_committed_flip", "first_zero_crossing"):
        s = res[key]
        if not s["n_episodes"]:
            continue
        print(f"\n{key} (wires >= 2 links, {s['n_episodes']} episodes; jackknife over runs):")
        for p_ in POSITIONS:
            o = s["observed"][p_]
            print(f"  {p_:<8} observed {o['value']:.3f} +/- {o['error']:.3f}   "
                  f"uniform null {s['null_uniform'][p_]:.3f}")
        for n, b in s["by_wire_length"].items():
            print(f"  n={n}: {b['n_episodes']} episodes; H3O end {b['h3o_end']}, middle "
                  f"{b['middle']}, OH end {b['oh_end']} (null OH-end {b['null_oh_end']:.2f})")
    cp = res["commit_probability_by_first_crossing_end"]
    print("\nAttempt (first zero crossing) committed at the same link, by end "
          "(jackknife over runs):")
    for e in ("h3o_end", "oh_end"):
        c = cp[e]
        val = f"{c['value']:.2f} +/- {c['error']:.2f}" if "value" in c else "-"
        print(f"  {e:<8} {c['committed']}/{c['attempts']} = {val}   per run {c['per_run']}")
    if final:
        print(f"\nFinal transfers (Phase A): {final}")


if __name__ == "__main__":
    main()
