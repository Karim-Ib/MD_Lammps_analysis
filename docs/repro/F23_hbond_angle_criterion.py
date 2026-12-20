"""F23: the H-bond angle criterion D-H...A >= 150 deg is stricter than Luzar-Chandler.

Luzar & Chandler (Nature 379, 55 (1996)) accept a bond for O-O <= 3.5 A and
angle(H-O_d...O_a) <= 30 deg (angle at the donor oxygen between O_d->H and
O_d->O_a). mdwater uses D-H...A >= 150 deg (angle at H) and calls it Luzar-Chandler
(constants.HBOND_MIN_ANGLE_DEG, HBondConfig docstring).

Part 1 (synthetic): one geometry accepted by Luzar-Chandler but rejected by mdwater.
Part 2 (--real): H-bonds per water molecule on real frames of run 1 under
  (a) D-H...A >= 150 deg (mdwater default), (b) D-H...A >= 135 deg,
  (c) exact Luzar-Chandler angle(H-O_d...O_a) <= 30 deg; all with O-O <= 3.5 A.

Run from the repo root: python docs/repro/F23_hbond_angle_criterion.py [--real]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "refactor"))
from mdwater.config import AtomTypes, HBondConfig                     # noqa: E402
from mdwater.ions.tracker import assign_hydrogen_to_oxygen           # noqa: E402
from mdwater.observables.hbond import find_hydrogen_bonds            # noqa: E402
from mdwater.pbc import minimum_image                                # noqa: E402


def angles(od, h, oa, box):
    """(D-H...A angle at H, H-O_d...O_a angle at O_d), degrees."""
    r_hd, r_ha = minimum_image(od - h, box), minimum_image(oa - h, box)
    dha = np.degrees(np.arccos(np.dot(r_hd, r_ha) / np.linalg.norm(r_hd) / np.linalg.norm(r_ha)))
    r_dh, r_da = minimum_image(h - od, box), minimum_image(oa - od, box)
    hoo = np.degrees(np.arccos(np.dot(r_dh, r_da) / np.linalg.norm(r_dh) / np.linalg.norm(r_da)))
    return dha, hoo


def part1():
    box = np.array([20.0, 20.0, 20.0])
    od, oa = np.array([10.0, 10, 10]), np.array([12.8, 10, 10])
    th = np.radians(25.0)                                   # O-H tilted 25 deg off the O-O axis
    h = od + 0.97 * np.array([np.cos(th), np.sin(th), 0.0])
    dha, hoo = angles(od, h, oa, box)
    own = np.array([0])
    n = len(find_hydrogen_bonds(h[None], np.stack([od, oa]), own, box, HBondConfig()))
    print(f"Part 1: O-O 2.80 A, O-H 0.97 A, H-O_d...O_a = {hoo:.1f} deg (LC: accepted), "
          f"D-H...A = {dha:.1f} deg -> mdwater finds {n} bond(s)")
    # D-H...A equivalent of the LC limit at this geometry
    th = np.radians(30.0)
    h = od + 0.97 * np.array([np.cos(th), np.sin(th), 0.0])
    print(f"        at the LC limit (30 deg) D-H...A = {angles(od, h, oa, box)[0]:.1f} deg "
          f"(O-O 2.80 A); at O-O 3.20 A: "
          f"{angles(od, h, np.array([13.2, 10, 10]), box)[0]:.1f} deg")


def part2():
    from mdwater.trajectory import Trajectory
    h5 = r"Z:\cluster_runs\n_608\run_20251210_n608_neutral\results\neutral_run_1\trjwater.h5"
    frames = range(20000, 100000, 4000)
    per = {"DHA>=150": [], "DHA>=135": [], "LC HOO<=30": []}
    loose = HBondConfig(min_angle_degrees=90.0)
    for f in frames:
        with Trajectory.from_hdf5(h5, mode="full", atom_types=AtomTypes(hydrogen=1, oxygen=2),
                                  snapshot_range=(f, f + 1)) as trj:
            O, H, B = trj.oxygen_positions[0], trj.hydrogen_positions[0], trj.box_size[0]
        own = assign_hydrogen_to_oxygen(H, O, B)
        bonds = find_hydrogen_bonds(H, O, own, B, loose)
        n_w = O.shape[0]
        dha = np.array([b.dha_angle_deg for b in bonds])
        hoo = np.array([angles(O[b.donor_o_idx], H[b.hydrogen_idx], O[b.acceptor_o_idx], B)[1]
                        for b in bonds])
        per["DHA>=150"].append(2 * (dha >= 150).sum() / n_w)
        per["DHA>=135"].append(2 * (dha >= 135).sum() / n_w)
        per["LC HOO<=30"].append(2 * (hoo <= 30).sum() / n_w)
    print(f"Part 2: run 1, {len(frames)} frames (20000..96000, every 4000), O-O <= 3.5 A; "
          "H-bonds per molecule (2 N_HB / N_O), mean +/- SEM over frames:")
    for k, v in per.items():
        v = np.asarray(v)
        print(f"  {k:<11} {v.mean():.3f} +/- {v.std(ddof=1) / np.sqrt(v.size):.3f}")


if __name__ == "__main__":
    part1()
    if "--real" in sys.argv:
        part2()
