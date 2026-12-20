#!/usr/bin/env python
"""Which ion closes the gap before recombination, and does OH- become active near H3O+?

Two figures from the tracked ion pivots (``ion_trace.npz``; no trajectory access):

1. ``recombination_direction_spacetime``: per recombining run, the last ``--window-ps``
   before recombination. Top: both ions' displacement projected on the H3O+ -> OH- axis
   at the window start. Bottom: d(t) - d(t0) split exactly into H3O+ hop / H3O+
   vehicular / OH- hop / OH- vehicular (two-player Shapley split per step, retro hop
   labels; ``mdwater.observables.recombination_approach``).
2. ``hop_activity_vs_distance``: every committed hop of both ions in all runs (incl.
   non-recombining ones), binned by the ion-ion distance before the hop. (a) hop rate
   per ion = hops / time the pair spent in the bin; (b) fraction of hops that reduce the
   distance vs the isotropic-hop null (1 - l/2d)/2 from the measured hop lengths.
   Errors: delete-one-run jackknife of the pooled ratios.

Committed hops use the trace's ``min_residence`` (10 fs at the default 20 frames).
The final proton transfer of a wire is faster than that: the tracker books it as a
*tail-committed* hop in the last few frames (or, as in run 2, the ions vanish and
reappear first). Figure 1 therefore ends its window at the last frame with both ions
present at least ``min_residence`` frames before recombination; the rest is the
unresolved final event (shaded; its start distance is reported). Figure 2 drops
tail-committed hops. Bins stop at 12 A by default: the isotropic null is exact only
while d + l < L/2 (minimum image), about 11 A here.

Usage
-----
    python -m results.recombination_direction \
        --runs results/outputs/neutral_run_0 results/outputs_ensemble/neutral_run_{1,2,3,4} \
        --out results/outputs_ensemble/ensemble --window-ps 5.0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")

from mdwater.observables.recombination_approach import (
    closure_split,
    hop_events,
    isotropic_toward_probability,
)
from mdwater.pbc import minimum_image
from mdwater.viz import plots
from mdwater.viz.style import save_figure

SPECIES = (("H3O", "first_h3o", "h3o_pos", "oh_pos"),
           ("OH", "first_oh", "oh_pos", "h3o_pos"))
SUB_WINDOWS_PS = (1.0, 0.2)


def _window(hi: np.ndarray, oi: np.ndarray, n_frames: int,
            exclude_tail: int) -> tuple[int, int]:
    """Last stretch with both ions present, ending at least ``exclude_tail`` frames
    before the end of the series, at most ``n_frames`` long."""
    valid = (hi >= 0) & (oi >= 0)
    valid[max(0, valid.size - exclude_tail):] = False
    if not valid.any():
        raise ValueError("ions never present together")
    stop = int(np.flatnonzero(valid)[-1]) + 1
    gaps = np.flatnonzero(~valid[:stop])
    start = max(stop - n_frames, int(gaps[-1]) + 1 if gaps.size else 0)
    return start, stop


def _jack_ratio(num: np.ndarray, den: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pooled ratio sum(num)/sum(den) per bin and its delete-one-run jackknife error."""
    R = num.shape[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        est = num.sum(0) / den.sum(0)
        loo = (num.sum(0) - num) / (den.sum(0) - den)
    est = np.where(den.sum(0) > 0, est, np.nan)
    if R < 2:
        return est, np.full(est.shape, np.nan)
    ok = np.all(np.isfinite(loo), axis=0)
    err = np.sqrt((R - 1) / R * np.sum((loo - loo.mean(0)) ** 2, axis=0))
    return est, np.where(ok, err, np.nan)


def _sub_totals(cs, frames_back: int) -> dict:
    k = max(0, cs.frames.size - 1 - frames_back)
    out = {}
    for key, arr in (("h3o_hop", cs.h3o_hop), ("h3o_veh", cs.h3o_veh),
                     ("oh_hop", cs.oh_hop), ("oh_veh", cs.oh_veh),
                     ("delta_distance", cs.distance - cs.distance[0])):
        out[key] = float(arr[-1] - arr[k])
    dd = out["delta_distance"]
    out["h3o_share"] = ((out["h3o_hop"] + out["h3o_veh"]) / dd) if dd else float("nan")
    out["d_start"] = float(cs.distance[k])
    return out


def build(runs: list[Path], out: Path, window_ps: float, edges: np.ndarray,
          plot_style: str = "thesis") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    B = edges.size - 1
    panels, rec_frames, per_run = [], [], {}
    counts = {sp: [] for sp, *_ in SPECIES}
    toward = {sp: [] for sp, *_ in SPECIES}
    null = {sp: [] for sp, *_ in SPECIES}
    time_in_bin = []
    dt = mr = None

    for rd in runs:
        z = np.load(rd / "ion_trace.npz", allow_pickle=False)
        summary = json.loads((rd / "summary.json").read_text())
        dt_r, mr_r = float(z["timestep_ps"]), int(z["min_residence"])
        if dt is None:
            dt, mr = dt_r, mr_r
        elif (dt_r, mr_r) != (dt, mr):
            raise SystemExit(f"{rd}: timestep/min_residence differ from the first run")
        box = z["box"]
        hi, oi = z["first_h3o"], z["first_oh"]
        hp, op = z["h3o_pos"], z["oh_pos"]
        rec = summary.get("recombination", {})
        entry: dict = {"recombined": bool(rec.get("recombined"))}

        # Figure 2 inputs: time per distance bin, hops per bin.
        both = (hi >= 0) & (oi >= 0)
        d = np.full(hi.size, np.nan)
        d[both] = np.linalg.norm(minimum_image(op[both] - hp[both], box[both]), axis=1)
        time_in_bin.append(np.histogram(d[both], edges)[0] * dt)
        for sp, ik, pk, qk in SPECIES:
            ev = hop_events(z[ik], z[pk], z[qk], box, mr, sp)
            b = np.digitize(ev.d_before, edges) - 1
            ok = (b >= 0) & (b < B) & ~ev.tail_committed
            entry[f"n_tail_committed_{sp}"] = int(ev.tail_committed.sum())
            counts[sp].append(np.bincount(b[ok], minlength=B).astype(float))
            toward[sp].append(np.bincount(b[ok], weights=ev.toward[ok].astype(float),
                                          minlength=B))
            null[sp].append(np.bincount(
                b[ok], weights=isotropic_toward_probability(ev.length[ok], ev.d_before[ok]),
                minlength=B))
            entry[f"n_hops_{sp}"] = int(ev.frame.size)

        # Figure 1: recombining runs only.
        if entry["recombined"]:
            start, stop = _window(hi, oi, int(round(window_ps / dt)) + 1, mr)
            cs = closure_split(hi, hp, oi, op, box, start, stop, mr)
            rf = int(rec["frame"])
            panels.append((rd.name.replace("neutral_", "").replace("_", " "), cs))
            rec_frames.append(rf)
            entry["window_frames"] = [start, stop]
            entry["recombination_frame"] = rf
            entry["window"] = {**cs.totals(), "d_start": float(cs.distance[0]),
                               "d_end": float(cs.distance[-1])}
            entry["unresolved_final_event"] = {
                "from_fs": float((stop - 1 - rf) * dt * 1000.0),
                "d_at_start": float(cs.distance[-1]),
                "frames_ions_absent": int(np.sum((hi[stop:] < 0) | (oi[stop:] < 0)))}
            for w in SUB_WINDOWS_PS:
                entry[f"last_{w:g}_ps"] = _sub_totals(cs, int(round(w / dt)))
            np.savetxt(out / f"recombination_direction_{rd.name}.csv",
                       np.column_stack([(cs.frames - rf) * dt, cs.distance, cs.h3o_hop,
                                        cs.h3o_veh, cs.oh_hop, cs.oh_veh, cs.x_h3o,
                                        cs.x_oh, cs.hop_step_h3o, cs.hop_step_oh]),
                       delimiter=",", fmt="%.6g", comments="",
                       header=("t_minus_trec_ps,distance,h3o_hop,h3o_veh,oh_hop,oh_veh,"
                               "x_h3o,x_oh,hop_step_h3o,hop_step_oh"))
        per_run[rd.name] = entry

    T = np.stack(time_in_bin)
    centres = 0.5 * (edges[1:] + edges[:-1])
    rate, frac, nul, cnt = {}, {}, {}, {}
    for sp, *_ in SPECIES:
        N = np.stack(counts[sp])
        rate[sp] = _jack_ratio(N, T)
        frac[sp] = _jack_ratio(np.stack(toward[sp]), N)
        with np.errstate(invalid="ignore"):
            nul[sp] = np.where(N.sum(0) > 0, np.stack(null[sp]).sum(0) / N.sum(0), np.nan)
        cnt[sp] = N.sum(0)

    if panels:
        fig, _ = plots.plot_approach_spacetime(panels, timestep_ps=dt,
                                               recombination_frames=rec_frames,
                                               style=plot_style)
        save_figure(fig, out / "recombination_direction_spacetime.png", plot_style, close=True)
    fig, _ = plots.plot_hop_activity_vs_distance(centres, rate, frac, nul, counts=cnt,
                                                 n_runs=len(runs), style=plot_style)
    save_figure(fig, out / "hop_activity_vs_distance.png", plot_style, close=True)

    cols, head = [edges[:-1], edges[1:], T.sum(0)], ["d_lo", "d_hi", "time_ps"]
    for sp in ("H3O", "OH"):
        cols += [cnt[sp], rate[sp][0], rate[sp][1], frac[sp][0], frac[sp][1], nul[sp]]
        head += [f"n_{sp}", f"rate_{sp}", f"rate_{sp}_err", f"toward_{sp}",
                 f"toward_{sp}_err", f"null_{sp}"]
    np.savetxt(out / "hop_activity_vs_distance.csv", np.column_stack(cols), delimiter=",",
               fmt="%.6g", comments="", header=",".join(head))

    def _l(a):
        return [None if not np.isfinite(v) else float(v) for v in np.asarray(a, float)]

    res = {
        "runs": [str(r) for r in runs], "timestep_ps": dt, "min_residence": mr,
        "window_ps": window_ps, "split": "two-player Shapley per step; retro hop labels",
        "per_run": per_run,
        "hop_activity": {
            "edges_ang": _l(edges), "time_ps": _l(T.sum(0)),
            "error": f"delete-one-run jackknife over {len(runs)} runs",
            **{sp: {"n_hops": _l(cnt[sp]), "rate_per_ps": _l(rate[sp][0]),
                    "rate_err": _l(rate[sp][1]), "toward_fraction": _l(frac[sp][0]),
                    "toward_err": _l(frac[sp][1]), "isotropic_null": _l(nul[sp])}
               for sp in ("H3O", "OH")},
        },
    }
    (out / "recombination_direction.json").write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", type=Path, required=True, help="run output folders")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--window-ps", type=float, default=5.0)
    p.add_argument("--edges", type=float, nargs="+",
                   default=[4, 5, 6, 7, 8, 10, 12],
                   help="distance bin edges (A)")
    p.add_argument("--plot-style", choices=("thesis", "slides"), default="thesis")
    a = p.parse_args()
    res = build(a.runs, a.out, a.window_ps, np.asarray(a.edges, float), a.plot_style)

    print(f"Gap closing, Delta d split (A); window {a.window_ps:g} ps and the last "
          f"{', '.join(f'{w:g}' for w in SUB_WINDOWS_PS)} ps:")
    print(f"  {'run':<15}{'window':>9}{'d0':>7}{'dd':>8}{'H3O hop':>9}{'H3O veh':>9}"
          f"{'OH hop':>8}{'OH veh':>8}{'H3O share':>10}")
    for name, e in res["per_run"].items():
        if not e["recombined"]:
            continue
        for key, lab in [("window", f"{a.window_ps:g} ps")] + \
                        [(f"last_{w:g}_ps", f"{w:g} ps") for w in SUB_WINDOWS_PS]:
            r = e[key]
            print(f"  {name:<15}{lab:>9}{r['d_start']:>7.2f}{r['delta_distance']:>8.2f}"
                  f"{r['h3o_hop']:>9.2f}{r['h3o_veh']:>9.2f}{r['oh_hop']:>8.2f}"
                  f"{r['oh_veh']:>8.2f}{r['h3o_share']:>10.2f}")
        u = e["unresolved_final_event"]
        print(f"  {'':<15}final event from {u['from_fs']:.1f} fs at d = {u['d_at_start']:.2f} A"
              f" (ions absent in {u['frames_ions_absent']} of its frames)")
    h = res["hop_activity"]
    print(f"\nHop activity vs distance ({h['error']}):")
    print(f"  {'d (A)':<10}{'t (ps)':>8}{'nH3O':>6}{'rate H3O':>14}{'nOH':>5}{'rate OH':>13}"
          f"{'toward H3O':>16}{'null':>6}{'toward OH':>16}{'null':>6}")
    E = h["edges_ang"]

    def f(v, e, w=".2f"):
        return "     -     " if v is None else f"{v:{w}}+/-{e:{w}}" if e is not None else f"{v:{w}}"
    for i in range(len(E) - 1):
        H, O = h["H3O"], h["OH"]
        nh = "-" if H["isotropic_null"][i] is None else f"{H['isotropic_null'][i]:.2f}"
        no = "-" if O["isotropic_null"][i] is None else f"{O['isotropic_null'][i]:.2f}"
        print(f"  {E[i]:>4g}-{E[i+1]:<5g}{h['time_ps'][i]:>8.1f}{int(H['n_hops'][i]):>6}"
              f"{f(H['rate_per_ps'][i], H['rate_err'][i]):>14}{int(O['n_hops'][i]):>5}"
              f"{f(O['rate_per_ps'][i], O['rate_err'][i]):>13}"
              f"{f(H['toward_fraction'][i], H['toward_err'][i]):>16}{nh:>6}"
              f"{f(O['toward_fraction'][i], O['toward_err'][i]):>16}{no:>6}")


if __name__ == "__main__":
    main()
