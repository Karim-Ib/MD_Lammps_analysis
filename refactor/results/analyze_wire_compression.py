#!/usr/bin/env python
"""Test whether the H-bond wire bridging OH- and H3O+ compresses before recombination.

The literature claim (Hassanali, Prakash, Eshet, Parrinello, PNAS 108, 20410 (2011), ab
initio MD) is that the
final neutralization step requires a **collective compression** of the water wire
connecting the two ions: the O-O distances along the bridge contract together over
~0.5 ps, which is what enables the concerted multi-proton jump.

This driver tests that claim on an unbiased NNP trajectory, and is deliberately
built so the test can *fail*. Three things are separated:

1. **Time course.** Per-link O-O distances over the approach to recombination, at
   full time resolution, aligned on the recombination frame.

2. **Collectivity.** Whether *every* link of the wire contracts (collective) or one
   link shortens while the rest sit still (localised). The per-frame mean used by
   ``run_full_analysis.py`` cannot distinguish these; ``wire_bond_distances``
   resolves the individual links.

3. **Is it anomalous?** The confound: shorter wires have systematically shorter
   mean O-O (Spearman rho ~ +0.4 over the ion lifetime), and the wire *does* get
   shorter as the ions approach. So a raw "O-O is lower near the event" statement
   is circular. We remove the wire-length dependence with a length-conditional
   reference built from **non-terminal episodes only** (pooled over
   ``--reference-runs``; a wire length without a reference has no residual), then
   ask where the terminal episode's lowest residual ranks among the episodes of
   comparable length.

**Honest limit up front:** this trajectory contains exactly *one* recombination
event. Nothing here can establish a population-level claim. What it can do is
(a) describe that event at full resolution and (b) ask whether it is an outlier
against the ~129 non-reactive wire episodes in the same run. Treat the p-value as
"how surprising is this episode within this run", not as a rate or a mechanism
proven across events. Aggregating replicas is what would make it a real test --
see the survival/committor plan in the project notes.

Usage
-----
    python -m results.analyze_wire_compression \
        --hdf5   Z:/.../trjwater.h5 \
        --trace  results/outputs/neutral_run_0/ion_trace.npz \
        --series results/outputs/neutral_run_0/hbond_network_timeseries.csv \
        --out    results/outputs/neutral_run_0/compression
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
from mdwater.observables.hbond_network import (WIRE_DEFINITION_DIRECTED, connecting_wire,
                                               wire_bond_distances)
from mdwater.pbc import minimum_image
from mdwater.stats import block_average
from mdwater.trajectory import Trajectory


# ---------------------------------------------------------------------------
# 1. Baseline: length-controlled residuals over the whole ion lifetime
# ---------------------------------------------------------------------------
def split_episodes(present: np.ndarray) -> list[np.ndarray]:
    """Indices of each contiguous run of ``True`` in a sampled presence mask."""
    idx = np.flatnonzero(present)
    if idx.size == 0:
        return []
    return np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)


MIN_REFERENCE_SAMPLES = 10


def load_wire_series(run_dir: Path) -> dict:
    """Sampled wire series of one run plus the mask of samples allowed in a reference.

    ``ref_mask`` = wire samples of every episode except the reactive one (the last episode
    of a run that recombines). ``links`` (frame, n_oxygens, link, O-O; from
    ``wire_links.csv``) carries the same selection.
    """
    d = np.genfromtxt(run_dir / "hbond_network_timeseries.csv", delimiter=",", names=True)
    rec = json.loads((run_dir / "summary.json").read_text())["recombination"]
    oo, n_oxy, frame = d["wire_oo_ang"], d["wire_n_oxy"], d["frame"]
    episodes = split_episodes(np.isfinite(oo))
    recombined = bool(rec["recombined"])
    mask = np.zeros(oo.size, dtype=bool)
    for e in (episodes[:-1] if recombined else episodes):
        mask[e] = True
    out = {"name": run_dir.name, "oo": oo, "n_oxy": n_oxy, "frame": frame,
           "episodes": episodes, "ref_mask": mask, "recombined": recombined,
           "recomb_frame": int(rec["frame"]) if recombined else None}
    p = run_dir / "wire_links.csv"
    if p.exists():
        L = np.loadtxt(p, delimiter=",", skiprows=1, ndmin=2)
        out["links"] = L[np.isin(L[:, 0], frame[mask])]
    return out


def wire_length_reference(runs: list[dict], min_samples: int = MIN_REFERENCE_SAMPLES
                          ) -> dict[int, float]:
    """Median mean-O-O of non-reactive wires per wire length, pooled over ``runs``.

    A length with fewer than ``min_samples`` samples gets **no** entry: it has no baseline
    and must not borrow another length's (FINDINGS F25).
    """
    oo = np.concatenate([r["oo"][r["ref_mask"]] for r in runs])
    k = np.concatenate([r["n_oxy"][r["ref_mask"]] for r in runs]).astype(int)
    return {int(n): float(np.median(oo[k == n])) for n in np.unique(k)
            if np.count_nonzero(k == n) >= min_samples}


def wire_link_reference(runs: list[dict], min_samples: int = MIN_REFERENCE_SAMPLES
                        ) -> dict[tuple[int, int], float]:
    """Median O-O of non-reactive wires per (wire length, link index from the H3O+ end).

    Position matters: the links next to the ions are shorter than the middle ones. Against
    this reference a typical non-reactive wire has half of its links "compressed"."""
    if any("links" not in r for r in runs):
        raise FileNotFoundError("wire_links.csv missing: re-run run_full_analysis")
    L = np.concatenate([r["links"] for r in runs])
    key = L[:, 1].astype(int) * 1000 + L[:, 2].astype(int)
    return {(int(q) // 1000, int(q) % 1000): float(np.median(L[key == q, 3]))
            for q in np.unique(key) if np.count_nonzero(key == q) >= min_samples}


def length_controlled_residuals(oo: np.ndarray, n_oxy: np.ndarray,
                                reference: dict[int, float]) -> np.ndarray:
    """Mean O-O minus the reference of the *same* wire length; NaN without a reference."""
    base = np.array([reference.get(int(k), np.nan) for k in n_oxy], dtype=float)
    return np.asarray(oo, dtype=float) - base


def terminal_rank(resid: np.ndarray, episodes: list[np.ndarray],
                  min_length_ratio: float = 0.5) -> dict:
    """Rank of the last episode's lowest residual among episodes of comparable length.

    The minimum of a longer episode is lower by chance (extreme value), so episodes with
    fewer than ``min_length_ratio`` times the terminal episode's usable samples are left
    out (FINDINGS F26). ``rank`` counts episodes at least as low, itself included."""
    n = np.array([np.isfinite(resid[e]).sum() for e in episodes])
    ep_min = np.array([np.nanmin(resid[e]) if m else np.nan for e, m in zip(episodes, n)])
    t = len(episodes) - 1
    if n[t] == 0:
        return {"ep_min": ep_min, "terminal_samples": 0, "rank": None, "pool": 0, "p": None}
    pool = n >= max(1.0, min_length_ratio * n[t])
    rank = int(np.sum(ep_min[pool] <= ep_min[t]))
    return {"ep_min": ep_min, "terminal_samples": int(n[t]), "rank": rank,
            "pool": int(pool.sum()), "p": rank / int(pool.sum())}


# ---------------------------------------------------------------------------
# 2. Full-resolution per-link geometry over the approach
# ---------------------------------------------------------------------------
def per_link_series(hdf5: Path, trace: Path, start: int, stop: int,
                    hbond_cutoff: float, hbond_criterion: str,
                    atom_types: AtomTypes) -> dict:
    """Per-frame wire and per-link O-O distances over ``[start, stop)``."""
    z = np.load(trace, allow_pickle=False)
    first_oh, first_h3o = z["first_oh"], z["first_h3o"]
    # The trace only spans the ion lifetime; the recombination frame itself and
    # everything after it has no ion pair to bridge.
    stop = min(stop, first_oh.size)
    if stop <= start:
        raise ValueError("requested window lies outside the tracked ion lifetime")

    cfg = HBondConfig.from_tag(hbond_criterion, hbond_cutoff)
    out: dict = {"frame": [], "wire_n_oxy": [], "links": [],
                 "ion_distance": [], "oo_mean": [], "oo_max": []}

    with Trajectory.from_hdf5(hdf5, mode="full", atom_types=atom_types,
                              snapshot_range=(start, stop)) as trj:
        O_all = trj.oxygen_positions
        H_all = trj.hydrogen_positions
        box_all = trj.box_size
        for local in range(trj.n_snapshots):
            g = start + local
            oh_i, h3_i = int(first_oh[g]), int(first_h3o[g])
            if oh_i < 0 or h3_i < 0:
                continue
            O, box = O_all[local], box_all[local]
            bonds = find_hydrogen_bonds(H_all[local], O,
                                        trj.hydrogen_to_oxygen[local], box, cfg)
            wire = connecting_wire(bonds, h3_i, oh_i)
            links = (wire_bond_distances(wire, O, box)
                     if wire is not None else np.empty(0))
            out["frame"].append(g)
            out["wire_n_oxy"].append(len(wire) if wire is not None else 0)
            out["links"].append(links)
            out["oo_mean"].append(float(links.mean()) if links.size else np.nan)
            out["oo_max"].append(float(links.max()) if links.size else np.nan)
            out["ion_distance"].append(
                float(np.linalg.norm(minimum_image(O[h3_i] - O[oh_i], box))))
    for k in ("frame", "wire_n_oxy", "ion_distance", "oo_mean", "oo_max"):
        out[k] = np.asarray(out[k])
    return out


def _effective_sample_size(x: np.ndarray) -> float:
    """N / (1 + 2*sum_k rho_k): independent samples in a correlated series.

    Summed until the autocorrelation first goes non-positive (initial-positive-
    sequence rule). Floors at 1.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n < 4 or x.std() == 0:
        return float(n)
    c = x - x.mean()
    ac = np.correlate(c, c, mode="full")[n - 1:]
    ac /= ac[0]
    tail = 0.0
    for k in range(1, n):
        if ac[k] <= 0:
            break
        tail += ac[k]
    return float(max(1.0, n / (1.0 + 2.0 * tail)))


def collectivity(series: dict, recomb_frame: int, dt: float,
                 window_ps: float = 0.1, min_frames: int = 20,
                 n_blocks: int = 8) -> dict:
    """Do all links contract together, or does one link carry the change?

    Reported **separately for each wire length** present during the approach.
    Links are only comparable frame-to-frame at fixed wire length: link 1 of a
    3-oxygen wire is a different physical bond from link 1 of a 4-oxygen one, so
    pooling lengths would mix topologies. Within one length, links are indexed
    from the H3O+ end (``connecting_wire`` walks source -> target).

    For each length, the mean per-link distance in the final ``window_ps`` is
    compared against its mean over the earlier part of the tracked approach.
    """
    n_oxy, frame = series["wire_n_oxy"], series["frame"]
    tau = (frame - recomb_frame) * dt
    late_mask = tau >= -window_ps

    per_length: list[dict] = []
    for k in sorted(set(n_oxy[n_oxy > 1].tolist())):
        at_k = n_oxy == k
        sel, early = at_k & late_mask, at_k & ~late_mask
        if sel.sum() < min_frames or early.sum() < min_frames:
            continue
        L = np.stack([series["links"][i] for i in np.flatnonzero(sel)])
        L0 = np.stack([series["links"][i] for i in np.flatnonzero(early)])
        late_m, early_m = L.mean(axis=0), L0.mean(axis=0)
        delta = late_m - early_m

        # Standard error from *block* means, not from frame scatter. Frames are
        # 0.5 fs apart and an O-O distance decorrelates over tens of fs, so
        # treating frames as independent inflates the significance by roughly
        # sqrt(tau_corr / dt) -- an order of magnitude here. block_average
        # collapses each contiguous block to one sample first.
        _, se_late = block_average(L, n_blocks=n_blocks)
        _, se_early = block_average(L0, n_blocks=n_blocks)
        se = np.sqrt(se_late ** 2 + se_early ** 2)
        n_eff = [_effective_sample_size(L[:, j]) for j in range(L.shape[1])]

        per_length.append({
            "wire_n_oxy": int(k),
            "n_links": int(L.shape[1]),
            "n_frames_late": int(sel.sum()),
            "n_frames_early": int(early.sum()),
            "effective_independent_samples_late":
                [round(float(v), 1) for v in n_eff],
            "per_link_early_ang": [round(float(v), 4) for v in early_m],
            "per_link_late_ang": [round(float(v), 4) for v in late_m],
            "per_link_delta_ang": [round(float(v), 4) for v in delta],
            "per_link_delta_blockerr_ang": [round(float(v), 4) for v in se],
            "per_link_z_block": [round(float(v), 2)
                                 for v in delta / np.maximum(se, 1e-12)],
            "n_links_contracting": int((delta < 0).sum()),
            "all_links_contract": bool((delta < 0).all()),
            "contraction_spread_ang": round(float(delta.max() - delta.min()), 4),
        })

    if not per_length:
        return {"resolved": False,
                "reason": f"no wire length with >= {min_frames} frames on both "
                          "sides of the window"}
    total_links = sum(p["n_links"] for p in per_length)
    return {
        "resolved": True,
        "window_ps": window_ps,
        "by_wire_length": per_length,
        "total_links_examined": total_links,
        "total_links_contracting": sum(p["n_links_contracting"] for p in per_length),
        "every_link_contracts": all(p["all_links_contract"] for p in per_length),
    }


# ---------------------------------------------------------------------------
# 3. Driver
# ---------------------------------------------------------------------------
def run(args) -> dict:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dt = args.timestep_ps

    # -- baseline over the whole ion lifetime ------------------------------
    run_dir = Path(args.series).parent
    own = load_wire_series(run_dir)
    others_dirs = {Path(p).resolve() for p in (getattr(args, "reference_runs", None) or [])}
    pool = [own] + [load_wire_series(p) for p in sorted(others_dirs - {run_dir.resolve()})]
    reference = wire_length_reference(pool)
    oo, episodes, frames = own["oo"], own["episodes"], own["frame"]
    resid = length_controlled_residuals(oo, own["n_oxy"], reference)

    # Episode-level statistic: the most compressed sample in each episode.
    terminal = len(episodes) - 1
    tr = terminal_rank(resid, episodes)
    ep_min = tr["ep_min"]
    others = np.delete(ep_min, terminal)
    others = others[np.isfinite(others)]

    # -- full-resolution approach -----------------------------------------
    start = max(0, args.recomb_frame - int(args.approach_ps / dt))
    series = per_link_series(Path(args.hdf5), Path(args.trace), start,
                             args.recomb_frame + 1, args.hbond_cutoff,
                             args.hbond_criterion,
                             AtomTypes(hydrogen=args.h_type, oxygen=args.o_type))
    coll = collectivity(series, args.recomb_frame, dt, args.collective_window_ps)

    stats = {
        "recomb_frame": args.recomb_frame,
        "timestep_ps": dt,
        "hbond_cutoff_ang": args.hbond_cutoff,
        "hbond_criterion": args.hbond_criterion,
        "wire_definition": WIRE_DEFINITION_DIRECTED,
        "n_wire_episodes": len(episodes),
        "length_control_reference_median_oo_by_n_oxy":
            {str(k): round(v, 4) for k, v in sorted(reference.items())},
        "length_control_reference_runs": [r["name"] for r in pool],
        "terminal_episode": {
            "index": terminal,
            "n_samples": int(len(episodes[terminal])),
            "n_samples_with_reference": tr["terminal_samples"],
            "min_residual_ang": round(float(ep_min[terminal]), 4),
            "min_raw_oo_ang": round(float(np.nanmin(oo[episodes[terminal]])), 4),
        },
        "other_episodes_min_residual_ang": {
            "mean": round(float(np.mean(others)), 4),
            "min": round(float(np.min(others)), 4),
            "p5": round(float(np.percentile(others, 5)), 4),
        },
        "terminal_rank_among_comparable_length": {"rank": tr["rank"], "pool": tr["pool"],
                                                  "p": tr["p"], "min_length_ratio": 0.5},
        "collectivity": coll,
        "caveat": ("Single recombination event; the rank compares this episode "
                   "with wire episodes of comparable length in the same run, it is not "
                   "a rate and not an across-event significance."),
    }
    (out_dir / "compression_stats.json").write_text(json.dumps(stats, indent=2))
    _figure(series, resid, ep_min, terminal, episodes, frames, args, out_dir, coll)
    return stats


def _figure(series, resid, ep_min, terminal, episodes, frames, args, out_dir, coll):
    plot_style = getattr(args, "plot_style", "thesis")
    tau = (series["frame"] - args.recomb_frame) * args.timestep_ps * 1000.0   # fs to event
    n_oxy = series["wire_n_oxy"]
    # Per-link lines are drawn only within stretches of constant wire length, so a given
    # colour is always the same physical bond.
    lengths = ([p["wire_n_oxy"] for p in coll.get("by_wire_length", [])]
               if coll.get("resolved") else sorted(set(n_oxy[n_oxy > 1].tolist())))
    fig, _ = plots.plot_wire_compression_run(
        tau, n_oxy, series["links"], series["oo_mean"], series["ion_distance"], lengths,
        ep_min, terminal, hbond_cutoff=args.hbond_cutoff, style=plot_style)
    save_figure(fig, out_dir / "wire_compression.png", plot_style, close=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hdf5", required=True)
    p.add_argument("--trace", required=True, help="ion_trace.npz")
    p.add_argument("--series", required=True, help="hbond_network_timeseries.csv")
    p.add_argument("--out", required=True)
    p.add_argument("--reference-runs", nargs="+", default=None,
                   help="run folders whose non-reactive wires join the length reference")
    p.add_argument("--recomb-frame", type=int, default=47046)
    p.add_argument("--timestep-ps", type=float, default=0.0005)
    p.add_argument("--approach-ps", type=float, default=1.0,
                   help="how far back from the event to resolve per-link (ps)")
    p.add_argument("--collective-window-ps", type=float, default=0.1)
    p.add_argument("--hbond-cutoff", type=float, default=2.85)
    p.add_argument("--hbond-criterion", default=DEFAULT_HBOND_CRITERION,
                   help=HBOND_CRITERION_HELP)
    p.add_argument("--h-type", type=int, default=1)
    p.add_argument("--o-type", type=int, default=2)
    p.add_argument("--plot-style", choices=("thesis", "slides"), default="thesis")
    args = p.parse_args()

    stats = run(args)
    t = stats["terminal_episode"]
    print(f"terminal episode: min residual {t['min_residual_ang']:+.4f} A "
          f"(raw {t['min_raw_oo_ang']:.4f} A)")
    q = stats["terminal_rank_among_comparable_length"]
    print(f"rank of the terminal minimum among episodes of comparable length: "
          f"{q['rank']}/{q['pool']}")
    c = stats["collectivity"]
    if c["resolved"]:
        print(f"collectivity (last {c['window_ps']} ps vs earlier approach):")
        for p in c["by_wire_length"]:
            print(f"  wire of {p['wire_n_oxy']} O ({p['n_links']} links, "
                  f"{p['n_frames_early']}->{p['n_frames_late']} frames, "
                  f"n_eff {p['effective_independent_samples_late']}): "
                  f"{p['n_links_contracting']}/{p['n_links']} contract, "
                  f"delta {p['per_link_delta_ang']} "
                  f"+/- {p['per_link_delta_blockerr_ang']} A, "
                  f"z_block {p['per_link_z_block']}")
        print(f"  every link contracts at every wire length: "
              f"{c['every_link_contracts']} "
              f"({c['total_links_contracting']}/{c['total_links_examined']})")
    else:
        print(f"collectivity unresolved: {c['reason']}")


if __name__ == "__main__":
    main()
