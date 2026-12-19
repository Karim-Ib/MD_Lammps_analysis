"""F3 -- `proton_jump_analysis` books the first step of a hop through a short-lived
intermediate as vehicular drift, and counts the two-shell relocation as one hop.

Raw pivot A A B C C C (B held < min_residence): committed A A A C C C.
The A->B step happens while committed == A, so it goes to R_vehicular; only B->C
goes to R_jump. Total is conserved (R_jump + R_veh == R_total), the *split* is not.
Feeds summary.json: h3o_hop_contribution, h3o_committed_hops, h3o_hop_rate_per_ps,
h3o_mean_hop_distance_ang (and the OH- equivalents).

Run from the repo root:
    python docs/repro/F3_intermediate_hop_attribution.py [--real]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "refactor"))

from mdwater.observables.hbond_network import committed_identity, proton_jump_analysis  # noqa: E402
from mdwater.pbc import minimum_image  # noqa: E402

BOX = np.array([30.0, 30.0, 30.0])


def retro_jump_vector(idx, pos, box, mr):
    """Fix candidate: excursion steps that end in a commit are hop steps (same
    labelling as the F1 'retro' scheme); rattles stay vehicular."""
    com = committed_identity(idx, mr)
    R_jump = np.zeros(3)
    R_tot = np.zeros(3)
    pending = []
    for t in range(1, com.size):
        if com[t] < 0 or com[t - 1] < 0:
            pending = []
            continue
        L = box if box.ndim == 1 else box[t]
        d = minimum_image(pos[t] - pos[t - 1], L)
        R_tot += d
        if com[t] != com[t - 1]:
            R_jump += d + sum(pending, np.zeros(3))
            pending = []
        elif idx[t] == com[t] and idx[t - 1] == com[t - 1]:
            pass
        else:
            pending.append(d)
            if idx[t] == com[t]:
                pending = []
    n2 = R_tot @ R_tot
    return (R_jump @ R_tot) / n2 if n2 > 0 else 0.0


def minimal():
    O = {0: [10.0, 10, 10], 1: [12.5, 10, 10], 2: [15.0, 10, 10]}
    raw = np.array([0, 0, 1, 2, 2, 2, 2])
    pos = np.array([O[i] for i in raw], dtype=float)
    r = proton_jump_analysis(raw, pos, BOX, min_residence=3)
    print("minimal A A B C C C C, min_residence=3")
    print(f"  current: n_jumps={r.n_jumps}, R_jump={r.R_jump[0]:.2f} A, R_veh={r.R_vehicular[0]:.2f} A,"
          f" jump_contribution={r.jump_contribution:.2f}")
    print(f"  fix    : jump_contribution={retro_jump_vector(raw, pos, BOX, 3):.2f} (two shells = 5.0 A of hop)")


def real(mr=20):
    base = ROOT / "refactor/results/outputs_ensemble"
    print(f"\nproduction traces, min_residence={mr} (production default)")
    for r in ("neutral_run_1", "neutral_run_2", "neutral_run_3", "neutral_run_4"):
        z = np.load(base / r / "ion_trace.npz")
        for sp, ik, pk in (("H3O", "first_h3o", "h3o_pos"), ("OH", "first_oh", "oh_pos")):
            idx, pos, box = z[ik], z[pk], z["box"]
            res = proton_jump_analysis(idx, pos, box, min_residence=mr)
            com = res.committed_index
            jf = res.jump_frames
            via_intermediate = int(np.sum(idx[jf - 1] != com[jf - 1])) if jf.size else 0
            print(f"  {r} {sp}: commits {res.n_jumps}, of which via an uncommitted intermediate "
                  f"{via_intermediate} ({via_intermediate / max(res.n_jumps, 1):.0%}); "
                  f"jump_contribution current {res.jump_contribution:.3f} -> fix "
                  f"{retro_jump_vector(idx, pos, box, mr):.3f}")


if __name__ == "__main__":
    minimal()
    if "--real" in sys.argv:
        real()
