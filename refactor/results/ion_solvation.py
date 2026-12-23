#!/usr/bin/env python
"""Ion solvation shells, proton sharing and presolvation around proton transfers.

Per run (stage ``runs``, output ``<run>/solvation.npz``, skipped if present unless
``--force``), every frame of the HDF5 up to the ion trace's end (plus the last event
window):

* both ions (raw per-frame identity ``first_h3o``/``first_oh``: a per-frame property,
  never differenced): H-bonds accepted / donated, at every ``--angles`` value;
* background presolvation of the ion's first shell: waters accepting from H3O+ that
  accept nothing else, waters donating to OH- that donate nothing else;
* the most shared proton of each ion (delta, angle-independent) and the ion O-O distance.

Events, each with donor -> acceptor oxygens and a window ``[-before, +after]`` (fs) of
``transfer_shells`` (the transferring bond left out of the counts) at every angle:

* committed hops (``hop_events``, the run's ``min_residence``; tail-committed hops, i.e.
  the final transfer itself, left out). H3O+ hop: old H3O+ -> new (kind "from_h3o");
  OH- hop: new OH- (a water) -> old OH- ("to_oh"). tau = 0 at ``start_frame``, the last
  frame before the hop's first hop-labelled step;
* wire attempts from Phase B (``transient_transfer_order.json``): the first zero crossing
  at an end link of episodes passing its counting rule; committed = that link then makes
  a committed flip (same rule as Figure 4b). tau = 0 at the first frame with delta > 0;
* final transfers from Phase A (``final_transfer_order.json``, wires >= 2 links): the
  first link's committed flip. tau = 0 at the first frame with delta > 0.

Shells "at the transfer" are read at the last frame with the proton still on its donor:
tau = 0 for hops, tau = -1 frame for attempts and final transfers (``_reference_index``).

Stage ``ensemble`` pools the runs (delete-one-run jackknife, ``mdwater.stats.
jackknife_ratio``) into ``<out>/ion_solvation.json`` and Figures 5-8.

Usage
-----
    python -m results.ion_solvation --runs RUNDIR=HDF5 [...] --out <ensemble dir> \
        [--stage runs|ensemble|all] [--angles 150 135] [--before-fs 100 --after-fs 20]
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import matplotlib
matplotlib.use("Agg")

from mdwater import constants
from mdwater.config import AtomTypes, DEFAULT_HBOND_CRITERION, HBondConfig
from mdwater.io.hdf5_backend import load_hdf5_trajectory
from mdwater.ions.tracker import assign_hydrogen_to_oxygen
from mdwater.observables.hbond_network import committed_identity
from mdwater.observables.proton_transfer import first_link_position
from mdwater.observables.recombination_approach import hop_events
from mdwater.observables.solvation import (
    hydrogen_bonds_of,
    most_shared_proton,
    shell_counts,
    transfer_shells,
)
from mdwater.observables.ion_rotation import back_hops
from mdwater.pbc import minimum_image
from mdwater.stats import jackknife_ratio
from mdwater.trajectory import Trajectory

EVENT_TYPES = ("h3o_hop", "oh_hop", "attempt_h3o_end", "attempt_oh_end",
               "final_h3o_end", "final_oh_end")
KIND = {"h3o_hop": "from_h3o", "oh_hop": "to_oh", "attempt_h3o_end": "from_h3o",
        "attempt_oh_end": "to_oh", "final_h3o_end": "from_h3o", "final_oh_end": "to_oh"}
SHELL_FIELDS = ("donor_accepted", "donor_donated", "acceptor_accepted", "acceptor_donated",
                "bond_present")
NPZ = "solvation.npz"


def _git_commit() -> str:
    try:
        here = Path(__file__).resolve().parent
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=here, capture_output=True, text=True).stdout.strip()
        return rev + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------
def _counts_attempt(r: dict) -> bool:
    """Phase B counting rule for first zero crossings (transient_transfer_order._counts)."""
    if r.get("status") != "ok" or r["n_links"] < 2 or r["first_cross_link"] == 0:
        return False
    leak = r.get("first_leak_fs")
    return leak is None or r["first_cross_fs"] < leak


def collect_events(z, run_name: str, phase_b: dict | None, phase_a: dict | None) -> list[dict]:
    """All events of one run: hops from the ion trace, attempts from Phase B / A."""
    mr = int(z["min_residence"])
    dt_fs = float(z["timestep_ps"]) * 1000.0
    box = z["box"]
    ev: list[dict] = []
    for typ, ik, pk, qk in (("h3o_hop", "first_h3o", "h3o_pos", "oh_pos"),
                            ("oh_hop", "first_oh", "oh_pos", "h3o_pos")):
        idx = np.asarray(z[ik], dtype=np.int64)
        he = hop_events(idx, z[pk], z[qk], box, mr, "H3O" if typ == "h3o_hop" else "OH")
        com = committed_identity(idx, mr)
        is_back = dict(zip(*(x.tolist() for x in back_hops(com))))
        for f, s, d, tc in zip(he.frame, he.start_frame, he.d_before, he.tail_committed):
            if tc:
                continue
            old, new = int(com[s]), int(com[f])
            donor, acc = (old, new) if typ == "h3o_hop" else (new, old)
            ev.append({"type": typ, "frame0": int(s), "donor": donor, "acceptor": acc,
                       "committed": True, "d_before": float(d),
                       "back": is_back.get(int(f), False)})
    for r in (phase_b or {}).get("episodes", []):
        if r.get("run") != run_name or not _counts_attempt(r):
            continue
        pos = first_link_position(r["first_cross_link"], r["n_links"])
        if pos == "middle":
            continue
        k = r["first_cross_link"]
        ox = r["ref_oxygens"]
        ev.append({"type": f"attempt_{pos}", "frame0": int(r["first_cross_frame"]),
                   "donor": int(ox[k - 1]), "acceptor": int(ox[k]),
                   "committed": bool(r["first_flip_link"] == k), "d_before": float("nan")})
    for e in (phase_a or {}).get("events", []):
        if e.get("name") != run_name or e.get("status") != "ok" or e["n_links"] < 2:
            continue
        k = int(e["first_link"])
        ts = [t for t, s in e["events_fs"][k - 1] if s == 1]
        if not ts:
            continue
        pos = first_link_position(k, e["n_links"])
        if pos == "middle":
            continue
        ox = e["wire_oxygens"]
        ev.append({"type": f"final_{pos}",
                   "frame0": int(e["recombination_frame"]) + math.ceil(ts[0] / dt_fs),
                   "donor": int(ox[k - 1]), "acceptor": int(ox[k]),
                   "committed": True, "d_before": float("nan")})
    return ev


# ---------------------------------------------------------------------------
# Per-run stage
# ---------------------------------------------------------------------------
def _ion_shell_background(bonds, ion: int, toward: str) -> tuple[int, int]:
    """(# first-shell waters, # presolvated) for one ion in one frame.

    H3O+ ("from_h3o"): waters accepting from it that accept nothing else.
    OH- ("to_oh"): waters donating to it that donate nothing else."""
    if ion < 0:
        return -1, -1
    if toward == "from_h3o":
        partners = sorted({b.acceptor_o_idx for b in bonds if b.donor_o_idx == ion})
        ready = sum(transfer_shells(bonds, ion, w).acceptor_accepted == 0 for w in partners)
    else:
        partners = sorted({b.donor_o_idx for b in bonds if b.acceptor_o_idx == ion})
        ready = sum(transfer_shells(bonds, w, ion).donor_donated == 0 for w in partners)
    return len(partners), int(ready)


def analyse_run(run_dir: Path, hdf5: Path, *, phase_b: dict | None, phase_a: dict | None,
                criteria: list[str], before_fs: float, after_fs: float, cutoff: float,
                atom_types: AtomTypes, chunk: int = 4000, max_frames: int | None = None,
                log=print) -> dict:
    z = np.load(run_dir / "ion_trace.npz", allow_pickle=False)
    hi = np.asarray(z["first_h3o"], dtype=np.int64)
    oi = np.asarray(z["first_oh"], dtype=np.int64)
    T = hi.size if max_frames is None else min(hi.size, max_frames)
    dt_fs = float(z["timestep_ps"]) * 1000.0
    before, after = int(round(before_fs / dt_fs)), int(round(after_fs / dt_fs))
    tau = np.arange(-before, after + 1, dtype=np.int64)
    cfgs = [HBondConfig.from_tag(c, cutoff) for c in criteria]
    # Superset for the neighbour search: D-H...A >= x implies H-O_d...O_a <= 180 - x.
    cfg = HBondConfig(oo_cutoff_angstrom=cutoff, max_hoo_angle_degrees=max(
        180.0 - c.min_angle_degrees if c.uses_dha else c.max_hoo_angle_degrees for c in cfgs))
    events = collect_events(z, run_dir.name, phase_b, phase_a)

    with load_hdf5_trajectory(hdf5, mode="lazy") as h5:     # frame count only, no data read
        n_h5 = int(h5.n_snapshots)
    stop = T
    for e in events:
        stop = max(stop, min(e["frame0"] + after + 1, n_h5))
    if max_frames is not None:
        stop = min(stop, max_frames)
    ok_ev = [(e["frame0"] - before >= 0) and (e["frame0"] + after < stop) for e in events]
    need: dict[int, list[tuple[int, int]]] = {}
    for i, e in enumerate(events):
        if ok_ev[i]:
            for j, t in enumerate(tau):
                need.setdefault(int(e["frame0"] + t), []).append((i, j))

    nA = len(cfgs)
    ser = {k: np.full((nA, T), -1, dtype=np.int16) for k in
           ("h3o_acc", "h3o_don", "oh_acc", "oh_don", "h3o_nbr_n", "h3o_nbr_ready",
            "oh_nbr_n", "oh_nbr_ready")}
    h3o_delta = np.full(T, np.nan, dtype=np.float32)
    oh_delta = np.full(T, np.nan, dtype=np.float32)
    h3o_partner = np.full(T, -1, dtype=np.int32)
    oh_partner = np.full(T, -1, dtype=np.int32)
    ion_dist = np.full(T, np.nan, dtype=np.float32)
    shells = np.full((nA, len(events), tau.size, len(SHELL_FIELDS)), -1, dtype=np.int16)

    for c0 in range(0, stop, chunk):
        c1 = min(c0 + chunk, stop)
        with Trajectory.from_hdf5(hdf5, mode="full", atom_types=atom_types,
                                  snapshot_range=(c0, c1)) as trj:
            O, H, B = trj.oxygen_positions, trj.hydrogen_positions, trj.box_size
        for loc in range(c1 - c0):
            f = c0 + loc
            o, h, bx = O[loc], H[loc], B[loc]
            ions = (int(hi[f]), int(oi[f])) if f < T else (-1, -1)
            evs = need.get(f, ())
            if ions == (-1, -1) and not evs:
                continue
            own = assign_hydrogen_to_oxygen(h, o, bx)
            b1 = hydrogen_bonds_of(h, o, own, bx, [i for i in ions if i >= 0], cfg)
            tg = {i for i in ions if i >= 0}
            tg |= {x for b in b1 for x in (b.donor_o_idx, b.acceptor_o_idx)}
            for i, _ in evs:
                tg |= {events[i]["donor"], events[i]["acceptor"]}
            b2 = hydrogen_bonds_of(h, o, own, bx, tg, cfg)
            for a, crit in enumerate(cfgs):
                bb = [b for b in b2 if crit.accepts_angles(b.dha_angle_deg, b.hoo_angle_deg)]
                if f < T:
                    sc = shell_counts(bb, ions)
                    ser["h3o_acc"][a, f], ser["oh_acc"][a, f] = sc.accepted
                    ser["h3o_don"][a, f], ser["oh_don"][a, f] = sc.donated
                    ser["h3o_nbr_n"][a, f], ser["h3o_nbr_ready"][a, f] = \
                        _ion_shell_background(bb, ions[0], "from_h3o")
                    ser["oh_nbr_n"][a, f], ser["oh_nbr_ready"][a, f] = \
                        _ion_shell_background(bb, ions[1], "to_oh")
                for i, j in evs:
                    ts = transfer_shells(bb, events[i]["donor"], events[i]["acceptor"])
                    shells[a, i, j] = (ts.donor_accepted, ts.donor_donated,
                                       ts.acceptor_accepted, ts.acceptor_donated,
                                       int(ts.bond_present))
            if f < T:
                for ion, dl, pt in ((ions[0], h3o_delta, h3o_partner),
                                    (ions[1], oh_delta, oh_partner)):
                    if ion >= 0:
                        sp = most_shared_proton(o, h, bx, ion)
                        dl[f], pt[f] = sp.delta[0], sp.partner_o[0]
                if min(ions) >= 0:
                    ion_dist[f] = np.linalg.norm(minimum_image(o[ions[1]] - o[ions[0]], bx))
        log(f"  {run_dir.name}: frames {c1}/{stop}")

    prov = {"code": _git_commit(), "hdf5": str(hdf5), "hbond_criteria": list(criteria),
            "hbond_cutoff_ang": cutoff, "before_fs": before_fs, "after_fs": after_fs,
            "dt_fs": dt_fs, "min_residence": int(z["min_residence"]),
            "identity": "first_h3o/first_oh (raw per-frame)", "n_trace_frames": int(hi.size),
            "max_frames": max_frames}
    out = {
        "provenance": json.dumps(prov), "criteria": np.asarray(criteria), "tau": tau,
        **ser, "h3o_delta": h3o_delta, "oh_delta": oh_delta, "h3o_partner": h3o_partner,
        "oh_partner": oh_partner, "ion_distance": ion_dist,
        "ev_type": np.asarray([EVENT_TYPES.index(e["type"]) for e in events], dtype=np.int8),
        "ev_frame0": np.asarray([e["frame0"] for e in events], dtype=np.int64),
        "ev_donor": np.asarray([e["donor"] for e in events], dtype=np.int64),
        "ev_acceptor": np.asarray([e["acceptor"] for e in events], dtype=np.int64),
        "ev_committed": np.asarray([e["committed"] for e in events], dtype=bool),
        "ev_back": np.asarray([e.get("back", False) for e in events], dtype=bool),
        "ev_d_before": np.asarray([e["d_before"] for e in events], dtype=np.float64),
        "ev_in_range": np.asarray(ok_ev, dtype=bool),
        "ev_shells": shells,
    }
    np.savez_compressed(run_dir / NPZ, **out)
    return out


# ---------------------------------------------------------------------------
# Ensemble stage
# ---------------------------------------------------------------------------
CATEGORIES = {"oh": ("<=2", "3", "4", ">=5"), "h3o": ("0", "1", ">=2")}
DELTA_EDGES = np.round(np.arange(0.0, 1.0001, 0.02), 4)      # bins of |delta|
DIST_EDGES = np.array([2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 14.0])


def _category(acc: NDArray, ion: str) -> NDArray:
    """Category index of an accepted-H-bond count (see CATEGORIES); -1 if absent."""
    acc = np.asarray(acc, dtype=np.int64)
    if ion == "oh":
        c = np.clip(acc, 2, 5) - 2
    else:
        c = np.clip(acc, 0, 2)
    return np.where(acc < 0, -1, c)


def _reference_index(z, typ: NDArray) -> NDArray:
    """Window index of the last frame with the proton still on its donor: tau = 0 for
    hops (``start_frame``), tau = -1 for attempts and final transfers (whose tau = 0 is
    the first frame with delta > 0, where the proton already belongs to the acceptor and
    the transferring bond is counted in the reverse direction)."""
    tau = z["tau"]
    j0 = int(np.where(tau == 0)[0][0])
    return np.where(np.char.endswith(typ.astype(str), "_hop"), j0, j0 - 1)


def event_measures(z, a: int, j0: int | None = None) -> dict:
    """Per event at window index ``j0`` (default: the last frame before the transfer,
    ``_reference_index``): the ion's accepted count and the presolvation flags of water
    and ion side (NaN where the window is missing).

    Ion = acceptor for "to_oh" (OH-; total accepted incl. the transferring bond if present),
    donor for "from_h3o" (H3O+). Flags as ``mdwater.observables.solvation.presolvated``."""
    typ = np.asarray([EVENT_TYPES[t] for t in z["ev_type"]])
    j = _reference_index(z, typ) if j0 is None else np.full(typ.size, j0)
    sh = z["ev_shells"][a][np.arange(typ.size), j, :].astype(np.int64).reshape(-1, 5)
    to_oh = np.array([KIND[t] == "to_oh" for t in typ], dtype=bool)
    dA, dD, aA, aD, bond = sh.T
    valid = z["ev_in_range"] & (dA >= 0)
    ion_acc = np.where(to_oh, aA + bond, dA)
    water = np.where(to_oh, dD == 0, aA == 0).astype(float)
    ion = np.where(to_oh, ion_acc <= constants.OH_ACTIVE_MAX_ACCEPTED, dA == 0).astype(float)
    water[~valid] = np.nan
    ion[~valid] = np.nan
    return {"type": typ, "valid": valid, "ion_acc": np.where(valid, ion_acc, -1),
            "water": water, "ion": ion, "committed": z["ev_committed"],
            "back": z["ev_back"] if "ev_back" in z else np.zeros(typ.size, dtype=bool)}


_GROUP_SEL = {
    "oh": {"hops": ("oh_hop", None), "new_hops": ("oh_hop", "new"),
           "back_hops": ("oh_hop", "back"), "attempts_committed": ("attempt_oh_end", True),
           "attempts_failed": ("attempt_oh_end", False), "final": ("final_oh_end", None)},
    "h3o": {"hops": ("h3o_hop", None), "new_hops": ("h3o_hop", "new"),
            "back_hops": ("h3o_hop", "back"), "attempts_committed": ("attempt_h3o_end", True),
            "attempts_failed": ("attempt_h3o_end", False), "final": ("final_h3o_end", None)},
}


def _select(m: dict, typ: str, committed) -> NDArray:
    sel = (m["type"] == typ) & m["valid"]
    if isinstance(committed, str):        # "new" / "back" = return to the previous host (F29)
        sel &= m["back"] == (committed == "back")
    elif committed is not None:
        sel &= m["committed"] == committed
    return sel


def _jr(num, den):
    v, e, n = jackknife_ratio(np.asarray(num, float), np.asarray(den, float))
    return v, e, n


def summarise_angle(zs: list, a: int) -> dict:
    """Pooled (jackknife over runs) populations and presolvation fractions at angle a."""
    R = len(zs)
    res: dict = {"populations": {}, "presolvation": {}, "aligned": {}}
    ms = [event_measures(z, a) for z in zs]
    for ion in ("oh", "h3o"):
        K = len(CATEGORIES[ion])
        pops = {}
        # background: every frame with the ion present
        num = np.zeros((R, K))
        for r, z in enumerate(zs):
            c = _category(z[f"{ion}_acc"][a], ion)
            num[r] = np.bincount(c[c >= 0], minlength=K)
        den = num.sum(1, keepdims=True).repeat(K, 1)
        v, e, _ = _jr(num, den)
        pops["background"] = (v, e, int(num.sum()))
        for g, (typ, com) in _GROUP_SEL[ion].items():
            num = np.zeros((R, K))
            for r, m in enumerate(ms):
                c = _category(m["ion_acc"][_select(m, typ, com)], ion)
                num[r] = np.bincount(c[c >= 0], minlength=K)
            if num.sum() == 0:
                continue
            den = num.sum(1, keepdims=True).repeat(K, 1)
            v, e, _ = _jr(num, den)
            pops[g] = (v, e, int(num.sum()))
        res["populations"][ion] = pops
        # presolvation at tau = 0
        pres = {}
        for side in ("water", "ion"):
            out = {}
            if side == "water":
                num = [np.clip(z[f"{ion}_nbr_ready"][a], 0, None).sum() for z in zs]
                den = [np.clip(z[f"{ion}_nbr_n"][a], 0, None).sum() for z in zs]
            else:
                acc = [z[f"{ion}_acc"][a] for z in zs]
                ok = [x[x >= 0] for x in acc]
                num = [((x <= constants.OH_ACTIVE_MAX_ACCEPTED) if ion == "oh" else (x == 0)).sum()
                       for x in ok]
                den = [x.size for x in ok]
            v, e, _ = _jr(np.array(num)[:, None], np.array(den)[:, None])
            out["background"] = (float(v[0]), float(e[0]), int(sum(den)))
            for g, (typ, com) in _GROUP_SEL[ion].items():
                num = np.array([[np.nansum(m[side][_select(m, typ, com)])] for m in ms])
                den = np.array([[_select(m, typ, com).sum()] for m in ms])
                if den.sum() == 0:
                    continue
                v, e, _ = _jr(num, den)
                out[g] = (float(v[0]), float(e[0]), int(den.sum()))
            pres[side] = out
        res["presolvation"][ion] = pres
        # aligned curves around hops to a new host (at a back-hop the partner was the ion before)
        typ = f"{ion}_hop"
        nt = zs[0]["tau"].size
        al = {}
        for side in ("water", "ion"):
            num, den = np.zeros((R, nt)), np.zeros((R, nt))
            for r, z in enumerate(zs):
                for j in range(nt):
                    m = event_measures(z, a, j)
                    sel = _select(m, typ, "new")
                    num[r, j] = np.nansum(m[side][sel])
                    den[r, j] = sel.sum()
            v, e, _ = _jr(num, den)
            al[side] = (v, e)
        res["aligned"][ion] = al
        res["aligned"][f"n_{ion}_hops"] = int(sum(_select(m, typ, "new").sum() for m in ms))
    return res


def summarise_delta(zs: list) -> dict:
    """|delta| histograms (density; delta never changes sign for a nearest-O ion, so the
    signed distribution ends at 0 by definition) and the sharing sweep against distance."""
    R = len(zs)
    w = np.diff(DELTA_EDGES)
    out = {"hist": {}, "shared": {}}
    for ion in ("h3o", "oh"):
        num = np.zeros((R, w.size))
        tot = np.zeros((R, 1))
        for r, z in enumerate(zs):
            d = z[f"{ion}_delta"]
            d = d[np.isfinite(d)]
            num[r] = np.histogram(np.abs(d), DELTA_EDGES)[0]
            tot[r] = d.size
        v, e, _ = _jr(num, tot.repeat(w.size, 1))
        out["hist"][ion] = (v / w, e / w)
        sw = {}
        for thr in constants.ZUNDEL_DELTA_SWEEP_ANGSTROM:
            nb = DIST_EDGES.size - 1
            num, den = np.zeros((R, nb)), np.zeros((R, nb))
            for r, z in enumerate(zs):
                d, x = z[f"{ion}_delta"], z["ion_distance"]
                ok = np.isfinite(d) & np.isfinite(x)
                b = np.digitize(x[ok], DIST_EDGES) - 1
                inb = (b >= 0) & (b < nb)
                den[r] = np.bincount(b[inb], minlength=nb)
                num[r] = np.bincount(b[inb], weights=(np.abs(d[ok]) < thr)[inb], minlength=nb)
            v, e, _ = _jr(num, den)
            sw[float(thr)] = (v, e)
            out.setdefault("overall", {}).setdefault(ion, {})[float(thr)] = \
                tuple(float(q[0]) for q in _jr(num.sum(1, keepdims=True), den.sum(1, keepdims=True))[:2])
        out["shared"][ion] = sw
    return out


def _tolist(x):
    if isinstance(x, dict):
        return {str(k): _tolist(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [_tolist(v) for v in x]
    if isinstance(x, np.ndarray):
        return [None if (isinstance(q, float) and not np.isfinite(q)) else q
                for q in x.tolist()]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def build_ensemble(run_dirs: list[Path], out: Path, plot_style: str) -> dict:
    from mdwater.viz import plots
    from mdwater.viz.style import ANG, hbond_angle_label, save_figure
    zs = [np.load(rd / NPZ, allow_pickle=False) for rd in run_dirs]
    criteria = [str(x) for x in zs[0]["criteria"]]
    for z in zs[1:]:
        if not np.array_equal(z["criteria"], zs[0]["criteria"]) or not np.array_equal(z["tau"], zs[0]["tau"]):
            raise SystemExit("runs were analysed with different criteria / windows")
    prov = [json.loads(str(z["provenance"])) for z in zs]
    dt_fs = prov[0]["dt_fs"]
    tau_fs = zs[0]["tau"] * dt_fs
    res = {"runs": [rd.name for rd in run_dirs], "provenance": prov, "categories": CATEGORIES,
           "tau_fs": tau_fs, "delta_edges": DELTA_EDGES, "distance_edges": DIST_EDGES,
           "oh_active_max_accepted": constants.OH_ACTIVE_MAX_ACCEPTED,
           "event_counts": {t: int(sum((z["ev_type"] == i).sum() for z in zs))
                            for i, t in enumerate(EVENT_TYPES)},
           "events_in_window": {t: int(sum(((z["ev_type"] == i) & z["ev_in_range"]).sum()
                                           for z in zs)) for i, t in enumerate(EVENT_TYPES)},
           "by_criterion": {}}
    delta = summarise_delta(zs)
    res["delta"] = delta
    for a, crit in enumerate(criteria):
        s = summarise_angle(zs, a)
        res["by_criterion"][crit] = s
        tag = f"_{crit}"
        lab = (rf"H-bond: O-O $\leq$ {prov[0]['hbond_cutoff_ang']:g} {ANG}, "
               + hbond_angle_label(crit))
        fig, _ = plots.plot_shell_populations(
            {ion: {g: s["populations"][ion][g] for g in s["populations"][ion] if g != "final"}
             for ion in ("oh", "h3o")}, CATEGORIES, hbond_label=lab, style=plot_style)
        save_figure(fig, out / f"solvation_shells{tag}.png", plot_style, close=True)
        fig, _ = plots.plot_presolvation_aligned(
            tau_fs, {(ion, side): s["aligned"][ion][side] for ion in ("h3o", "oh")
                     for side in ("water", "ion")},
            {(ion, side): s["presolvation"][ion][side]["background"][:2]
             for ion in ("h3o", "oh") for side in ("water", "ion")},
            {ion: s["aligned"][f"n_{ion}_hops"] for ion in ("h3o", "oh")}, style=plot_style)
        save_figure(fig, out / f"presolvation_aligned{tag}.png", plot_style, close=True)
        fig, _ = plots.plot_attempt_presolvation(s["presolvation"], style=plot_style)
        save_figure(fig, out / f"presolvation_attempts{tag}.png", plot_style, close=True)
    fig, _ = plots.plot_sharing_delta(DELTA_EDGES, delta["hist"], DIST_EDGES, delta["shared"],
                                      style=plot_style)
    save_figure(fig, out / "proton_sharing.png", plot_style, close=True)
    (out / "ion_solvation.json").write_text(json.dumps(_tolist(res), indent=1))
    _report(res)
    return res


def _report(res: dict) -> None:
    print("\nEvents (in window / total):",
          {t: f"{res['events_in_window'][t]}/{res['event_counts'][t]}" for t in EVENT_TYPES})
    for crit, s in res["by_criterion"].items():
        print(f"\n=== H-bond criterion {crit} ===")
        for ion in ("oh", "h3o"):
            print(f"  {ion} accepted-count populations ({', '.join(CATEGORIES[ion])}):")
            for g, (v, e, n) in s["populations"][ion].items():
                vs = ", ".join(f"{x:.3f}+/-{y:.3f}" if np.isfinite(y) else f"{x:.3f}"
                               for x, y in zip(v, e))
                print(f"    {g:<20} n={n:<7} {vs}")
            for side, d in s["presolvation"][ion].items():
                print(f"  {ion} presolvated, {side} side:")
                for g, (v, e, n) in d.items():
                    print(f"    {g:<20} n={n:<7} {v:.3f} +/- {e:.3f}")
    print("\nSharing fraction |delta| < x (pooled, jackknife):")
    for ion, d in res["delta"]["overall"].items():
        print(f"  {ion}: " + ", ".join(f"<{k}: {v[0]:.3f}+/-{v[1]:.3f}" for k, v in d.items()))


def _load_json(p: Path | None) -> dict | None:
    return json.loads(p.read_text()) if p is not None and p.exists() else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="RUNDIR=HDF5 pairs")
    p.add_argument("--out", type=Path, required=True, help="ensemble directory")
    p.add_argument("--stage", choices=("runs", "ensemble", "all"), default="all")
    p.add_argument("--force", action="store_true", help="redo per-run outputs")
    p.add_argument("--hbond-criteria", nargs="+",
                   default=[DEFAULT_HBOND_CRITERION, f"dha{constants.HBOND_MIN_ANGLE_DEG:g}"],
                   help="first = main result, others = sensitivity; hoo<deg> or dha<deg>")
    p.add_argument("--hbond-cutoff", type=float, default=constants.HBOND_OO_CUTOFF_ANGSTROM)
    p.add_argument("--before-fs", type=float, default=100.0)
    p.add_argument("--after-fs", type=float, default=20.0)
    p.add_argument("--chunk", type=int, default=4000)
    p.add_argument("--max-frames", type=int, default=None, help="test: stop after N frames")
    p.add_argument("--h-type", type=int, default=1)
    p.add_argument("--o-type", type=int, default=2)
    p.add_argument("--plot-style", choices=("thesis", "slides"), default="thesis")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    types = AtomTypes(hydrogen=a.h_type, oxygen=a.o_type)
    runs = [(Path(s.split("=")[0]), Path(s.split("=", 1)[1])) for s in a.runs]
    if a.stage in ("runs", "all"):
        pb = _load_json(a.out / "transient_transfer_order.json")
        pa = _load_json(a.out / "final_transfer_order.json")
        if pb is None or pa is None:
            print("warning: Phase A/B JSON missing in --out; attempts are skipped")
        if pb is not None and not all("first_cross_frame" in r for r in pb["episodes"]
                                      if r.get("status") == "ok"):
            raise SystemExit("transient_transfer_order.json predates first_cross_frame: re-run it")
        for rd, h5 in runs:
            if (rd / NPZ).exists() and not a.force:
                print(f"  {rd.name}: {NPZ} exists, skipped")
                continue
            analyse_run(rd, h5, phase_b=pb, phase_a=pa, criteria=a.hbond_criteria,
                        before_fs=a.before_fs, after_fs=a.after_fs, cutoff=a.hbond_cutoff,
                        atom_types=types, chunk=a.chunk, max_frames=a.max_frames,
                        log=lambda s: print(s, flush=True))
    if a.stage in ("ensemble", "all"):
        build_ensemble([rd for rd, _ in runs], a.out, a.plot_style)


if __name__ == "__main__":
    main()
