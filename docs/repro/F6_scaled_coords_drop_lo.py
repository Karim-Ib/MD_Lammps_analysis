"""F6 -- scaled -> Angstrom conversion drops the box origin: x = xs*L instead of
lo + xs*L (Trajectory.from_hdf5, io.lammpstrj._apply_scale 'to_unscaled'; the
'to_scaled' branch likewise divides x by L without subtracting lo). LAMMPS NPT
rescales about the box centre, so lo moves (production dumps are 'dump atom' =
xs ys zs) and every atom gets the same spurious per-frame translation -dlo.

Run from the repo root: python docs/repro/F6_scaled_coords_drop_lo.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "refactor"))
from mdwater.io.writers import write_lammpstrj  # noqa: E402
from mdwater import Trajectory  # noqa: E402
import tempfile, os  # noqa: E402

# One atom pair at rest in real space while the box shrinks about its centre.
c, L0, L1 = 16.0, 32.0, 30.0
x_real = np.array([[10.0, 10.0, 10.0], [12.0, 10.0, 10.0]])
box = np.array([[[c - L / 2, c + L / 2]] * 3 for L in (L0, L1)])
xs = np.stack([(x_real - b[:, 0]) / (b[:, 1] - b[:, 0]) for b in box])
atoms = np.zeros((2, 2, 5)); atoms[..., 0] = [1, 2]; atoms[..., 1] = [2, 1]; atoms[..., 2:] = xs
with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "t.lammpstrj"); write_lammpstrj(p, atoms, box, scaled=True)
    trj = Trajectory.from_lammpstrj(p)
    shift = trj.atoms[1, :, 2:] - trj.atoms[0, :, 2:]
print(f"atoms at rest; box {L0}->{L1} A about centre: apparent displacement of every atom = {shift[0]} A"
      f" (= -dlo = {(L0 - L1) / 2:.1f} per axis); pair distance unchanged: {np.allclose(*[np.linalg.norm(trj.atoms[t,0,2:]-trj.atoms[t,1,2:]) for t in (0,1)])}")
if (ROOT / "refactor/results/outputs_ensemble/neutral_run_1/ion_trace.npz").exists():
    z = np.load(ROOT / "refactor/results/outputs_ensemble/neutral_run_1/ion_trace.npz")
    Lx = z["box"][:, 0]; k = int(1.0 / float(z["timestep_ps"]))
    print(f"production run_1 (assuming centre-fixed rescaling): spurious MSD term 3<dlo^2> at 1 ps ="
          f" {3 * np.mean(((Lx[k:] - Lx[:-k]) / 2) ** 2):.4f} A^2 vs oxygen MSD ~1.9 A^2")
