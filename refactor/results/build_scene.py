"""Build a scene file (VIZ_SPEC §5) for a 3D renderer from one analysed run.

Reads the run's HDF5 trajectory (read-only), ``ion_trace.npz`` (tracked ion
identity, D4) and ``summary.json``, computes H-bonds at every stored frame with
the hop-ready criterion (2.85 A, 150 deg; §6.4) and the directed H3O+ -> OH-
wire (F2), and writes ``<out>.npz`` + ``<out>.json``. No rendering happens here.

Clip (default): the last N merged wire episodes before recombination, each
padded, the last running on past recombination (D7, D8, D14). The lookback
grows in chunks until N complete episodes are found, or stops with a message
saying how many exist.

    python -m results.build_scene --run results/outputs/neutral_run_0 --out scenes/run0_clip
    python -m results.build_scene --run <dir> --out <stem> --snapshot --time 23.5
    python -m results.build_scene --run <dir> --out <stem> --snapshot --frame 1000 --centre-o 17
    python -m results.build_scene --run <dir> --out <stem> --snapshot --frame 1000 --whole-box
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from mdwater import constants
from mdwater.config import (AtomTypes, DEFAULT_HBOND_CRITERION, HBOND_CRITERION_HELP,
                            HBondConfig)
from mdwater.observables.hbond import find_hydrogen_bonds
from mdwater.observables.hbond_network import WIRE_DEFINITION_DIRECTED, wire_episodes
from mdwater.trajectory import Trajectory
from mdwater.viz import scene as sc


def _git_commit() -> str:
    try:
        here = Path(__file__).resolve().parent
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=here, capture_output=True, text=True).stdout.strip()
        return rev + ("+dirty" if dirty else "")
    except Exception:          # no git: provenance degrades, the scene is still valid
        return "unknown"


def _load(hdf5: Path, start: int, stop: int, atom_types: AtomTypes):
    """Positions, box and nearest-O ownership for frames ``[start, stop)``."""
    with Trajectory.from_hdf5(hdf5, mode="full", atom_types=atom_types,
                              snapshot_range=(start, stop)) as trj:
        return (np.asarray(trj.oxygen_positions), np.asarray(trj.hydrogen_positions),
                np.asarray(trj.box_size), np.asarray(trj.hydrogen_to_oxygen))


def _frame_topology(O, H, h2o, box, h3o, oh, cfg):
    bonds = find_hydrogen_bonds(H, O, h2o, box, cfg)
    return bonds, sc.frame_wire(bonds, int(h3o), int(oh))


def find_clip_segments(hdf5: Path, trace: dict, recomb: int, *, n: int, gap_merge: int,
                       pad: int, frames_after: int, chunk: int, cfg: HBondConfig,
                       atom_types: AtomTypes, log=print):
    """Grow the lookback from recombination until ``n`` complete episodes exist."""
    hi = lo = recomb
    has = np.zeros(0, dtype=bool)
    while True:
        new_lo = max(0, lo - chunk)
        O, H, box, h2o = _load(hdf5, new_lo, lo, atom_types)
        frames = np.arange(new_lo, lo)
        h3o, oh = sc.ions_at(trace, frames)
        part = np.zeros(frames.size, dtype=bool)
        for k in range(frames.size):
            if h3o[k] >= 0 and oh[k] >= 0:
                part[k] = _frame_topology(O[k], H[k], h2o[k], box[k], h3o[k], oh[k], cfg)[1] is not None
        has = np.concatenate([part, has])
        lo = new_lo
        local = wire_episodes(has, gap_merge=gap_merge)
        complete = sc.complete_episodes(local, lo, gap_merge)
        log(f"lookback to frame {lo} ({(hi - lo)} frames): {len(complete)} complete episode(s)")
        if len(complete) >= n or lo == 0:
            break
    episodes = [(s + lo, e + lo) for s, e in complete]
    segments = sc.clip_segments(episodes, n, pad=pad, recomb_frame=recomb,
                                frames_after=frames_after)
    return episodes, segments, lo


def build_clip(args, summary, trace, hdf5, cfg, atom_types):
    rec = summary["recombination"]
    if not rec["recombined"]:
        raise SystemExit("this run never recombines: no clip; use --snapshot")
    recomb = int(rec["frame"])
    t0 = time.time()
    episodes, segments, lookback = find_clip_segments(
        hdf5, trace, recomb, n=args.n_episodes, gap_merge=args.gap_merge, pad=args.pad,
        frames_after=args.frames_after, chunk=args.chunk, cfg=cfg, atom_types=atom_types)
    n_total = int(summary["n_frames"])
    segments = [(s, min(e, n_total)) for s, e in segments]
    print(f"segments {segments} ({sum(e - s for s, e in segments)} frames)")

    cols = {k: [] for k in ("O", "H", "box", "h2o", "frame", "seg", "h3o", "oh", "bonds", "wires")}
    for i, (s, e) in enumerate(segments):
        O, H, box, h2o = _load(hdf5, s, e, atom_types)
        frames = np.arange(s, e)
        h3o, oh = sc.ions_at(trace, frames)
        for k in range(frames.size):
            b, w = _frame_topology(O[k], H[k], h2o[k], box[k], h3o[k], oh[k], cfg)
            cols["bonds"].append(b)
            cols["wires"].append(w)
        for key, val in (("O", O), ("H", H), ("box", box), ("h2o", h2o), ("frame", frames),
                         ("seg", np.full(frames.size, i)), ("h3o", h3o), ("oh", oh)):
            cols[key].append(val)
    cat = {k: np.concatenate(v) for k, v in cols.items() if k not in ("bonds", "wires")}
    meta = {
        "mode": "clip", "recombination_frame": recomb,
        "n_episodes": args.n_episodes, "episodes": episodes[-args.n_episodes:],
        "segments": segments, "gap_merge": args.gap_merge, "pad": args.pad,
        "frames_after": args.frames_after, "frame_stride": 1, "lookback_start": lookback,
    }
    s = sc.build_scene(cat["O"], cat["H"], cat["h2o"], cat["box"], cat["frame"], cat["seg"],
                       cat["h3o"], cat["oh"], cols["bonds"], cols["wires"], shells=args.shells,
                       meta=meta)
    print(f"built in {time.time() - t0:.0f}s")
    return s


def build_snapshot(args, summary, trace, hdf5, cfg, atom_types):
    dt = float(summary["timestep_ps"])
    frame = int(args.frame) if args.frame is not None else int(round(args.time / dt))
    if not 0 <= frame < int(summary["n_frames"]):
        raise SystemExit(f"frame {frame} outside the trajectory (0..{summary['n_frames'] - 1})")
    if args.time is not None:
        print(f"time {args.time} ps -> frame {frame} (t = {frame * dt:.4f} ps)")
    O, H, box, h2o = _load(hdf5, frame, frame + 1, atom_types)
    h3o, oh = sc.ions_at(trace, np.array([frame]))
    b, w = _frame_topology(O[0], H[0], h2o[0], box[0], h3o[0], oh[0], cfg)
    kw: dict = {}
    if args.whole_box:
        kw = {"o_src": np.arange(O.shape[1]), "keep_wrapped": True}
        rule = "whole box (wrapped)"
    elif args.centre_o is not None:
        o_src, shell = sc.snapshot_display_set(args.centre_o, b, shells=args.shells)
        kw = {"o_src": o_src, "shell": shell}
        rule = f"centre oxygen {args.centre_o} + {args.shells} H-bond shell(s)"
    elif h3o[0] < 0 and oh[0] < 0:
        raise SystemExit(f"frame {frame} has no ions: pass --centre-o <oxygen> or --whole-box")
    else:
        rule = sc.DISPLAY_SET_RULE
    meta = {"mode": "snapshot", "time_ps": frame * dt, "display_set_rule": rule,
            "recombination_frame": summary["recombination"]["frame"]
            if summary["recombination"]["recombined"] else None}
    return sc.build_scene(O, H, h2o, box, np.array([frame]), np.array([0]), h3o, oh, [b], [w],
                          shells=args.shells, meta=meta, **kw)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, required=True,
                   help="run output folder (ion_trace.npz, summary.json)")
    p.add_argument("--hdf5", type=Path, default=None, help="default: summary.json 'hdf5'")
    p.add_argument("--out", type=Path, required=True, help="output stem (.npz + .json)")
    p.add_argument("--snapshot", action="store_true", help="one frame instead of a clip")
    p.add_argument("--frame", type=int, default=None)
    p.add_argument("--time", type=float, default=None, help="ps; nearest stored frame")
    p.add_argument("--centre-o", type=int, default=None, help="snapshot centre oxygen index")
    p.add_argument("--whole-box", action="store_true")
    p.add_argument("--n-episodes", type=int, default=1)
    p.add_argument("--gap-merge", type=int, default=50, help="frames")
    p.add_argument("--pad", type=int, default=100, help="frames")
    p.add_argument("--frames-after", type=int, default=100, help="frames past recombination")
    p.add_argument("--shells", type=int, default=1)
    p.add_argument("--chunk", type=int, default=2000, help="lookback chunk, frames")
    p.add_argument("--hbond-cutoff", type=float, default=constants.HBOND_OO_HOPREADY_ANGSTROM)
    p.add_argument("--hbond-criterion", default=DEFAULT_HBOND_CRITERION,
                   help=HBOND_CRITERION_HELP)
    args = p.parse_args()
    if args.snapshot and (args.frame is None) == (args.time is None):
        p.error("--snapshot needs exactly one of --frame / --time")

    summary = json.loads((args.run / "summary.json").read_text())
    trace_path = args.run / "ion_trace.npz"
    trace = sc.load_ion_trace(trace_path)
    hdf5 = args.hdf5 or Path(summary["hdf5"])
    cfg = HBondConfig.from_tag(args.hbond_criterion, args.hbond_cutoff)
    atom_types = AtomTypes()
    build = build_snapshot if args.snapshot else build_clip
    scene = build(args, summary, trace, hdf5, cfg, atom_types)
    scene.meta.update({
        "timestep_ps": float(summary["timestep_ps"]),
        "hbond_cutoff_ang": args.hbond_cutoff, "hbond_criterion": args.hbond_criterion,
        "wire_definition": WIRE_DEFINITION_DIRECTED,
        "sources": {"hdf5": str(hdf5), "ion_trace": str(trace_path),
                    "summary": str(args.run / "summary.json")},
        "git_commit": _git_commit(),
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    })
    npz, js = sc.save_scene(scene, args.out)
    print(f"wrote {npz} and {js}: {scene.n_frames} frames, {scene.o_src.size} O, "
          f"{scene.h_src.size} H, {scene.hbonds.shape[0]} H-bond entries")


if __name__ == "__main__":
    main()
