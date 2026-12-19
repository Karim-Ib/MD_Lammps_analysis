"""F2 -- `connecting_wire` ignores H-bond direction.

`build_adjacency` makes the H-bond graph undirected, so a "Grotthuss wire"
H3O+ -> W -> OH- is reported even when a link points the wrong way (W donates to
H3O+, or OH- donates to W). Such a chain cannot relay a proton from H3O+ to OH-:
each link of a relay path must be donated from the H3O+ side. constants.py itself
defines the hop-ready wire as "a connected path of bonds a proton could actually
traverse".

Run from the repo root:
    python docs/repro/F2_undirected_wire.py                 # synthetic
    python docs/repro/F2_undirected_wire.py --hdf5 RUN [RUN...]  # + production frames, e.g.
        --hdf5 neutral_run_1   (reads Z:/cluster_runs/n_608/run_20251210_n608_neutral/
        results/<RUN>/trjwater.h5 and refactor/results/outputs_ensemble/<RUN>/ion_trace.npz)
"""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "refactor"))

from mdwater.observables.hbond import HBond  # noqa: E402
from mdwater.observables.hbond_network import connecting_wire  # noqa: E402


def directed_wire(bonds, source, target):
    """Shortest donor->acceptor path source -> target (the fix candidate)."""
    adj: dict[int, set[int]] = {}
    for b in bonds:
        adj.setdefault(b.donor_o_idx, set()).add(b.acceptor_o_idx)
    prev = {source: source}
    q = deque([source])
    while q:
        u = q.popleft()
        if u == target:
            path = [u]
            while prev[u] != u:
                u = prev[u]
                path.append(u)
            return path[::-1]
        for v in adj.get(u, ()):
            if v not in prev:
                prev[v] = u
                q.append(v)
    return None


def synthetic():
    # O0 = H3O+, O1 = water, O2 = OH-.  H3O+ donates to O1 (good), but the second
    # link is O2 (OH-) donating to O1 -- reversed relative to proton flow.
    bonds = [HBond(donor_o_idx=0, hydrogen_idx=0, acceptor_o_idx=1, oo_distance=2.6, dha_angle_deg=170),
             HBond(donor_o_idx=2, hydrogen_idx=5, acceptor_o_idx=1, oo_distance=2.7, dha_angle_deg=165)]
    print("synthetic H3O+(0) -> W(1) <- OH-(2)")
    print("  connecting_wire (current):", connecting_wire(bonds, 0, 2))
    print("  directed wire   (fix)    :", directed_wire(bonds, 0, 2))


def real(run: str, cutoff: float = 2.85, step: int = 10):
    from mdwater import Trajectory
    from mdwater.config import HBondConfig
    from mdwater.observables.hbond import find_hydrogen_bonds
    h5 = Path(f"Z:/cluster_runs/n_608/run_20251210_n608_neutral/results/{run}/trjwater.h5")
    z = np.load(ROOT / f"refactor/results/outputs_ensemble/{run}/ion_trace.npz")
    oh, h3 = z["first_oh"], z["first_h3o"]
    end = oh.size
    cfg = HBondConfig(oo_cutoff_angstrom=cutoff)
    for label, (a, b) in {"mid-lifetime": (end // 2 - 2000, end // 2 + 2000),
                          "final 2 ps": (end - 4000, end)}.items():
        n = nu = nd = same = 0
        with Trajectory.from_hdf5(h5, mode="full", snapshot_range=(a, b)) as trj:
            for loc in range(0, b - a, step):
                i, j = int(h3[a + loc]), int(oh[a + loc])
                if i < 0 or j < 0:
                    continue
                n += 1
                bonds = find_hydrogen_bonds(trj.hydrogen_positions[loc], trj.oxygen_positions[loc],
                                            trj.hydrogen_to_oxygen[loc], trj.box_size[loc], cfg)
                u, d = connecting_wire(bonds, i, j), directed_wire(bonds, i, j)
                nu += u is not None
                nd += d is not None
                same += (u is not None and u == d)
        print(f"{run} {label}: {n} ion-pair frames (every {step}th); undirected wire {nu} "
              f"({nu / n:.1%}); directed {nd} ({nd / n:.1%}); identical where both exist: {same}/{nd}")


if __name__ == "__main__":
    synthetic()
    if "--hdf5" in sys.argv:
        for run in sys.argv[sys.argv.index("--hdf5") + 1:]:
            real(run)
