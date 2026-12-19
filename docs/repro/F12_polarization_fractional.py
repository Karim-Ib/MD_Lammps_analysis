"""F12 -- geometry.com.polarization_vector normalises a vector built in FRACTIONAL
coordinates; for a non-cubic box the direction is distorted. Production boxes are
isotropic (iso NPT, cubic), so no current result is affected.

Run from the repo root: python docs/repro/F12_polarization_fractional.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "refactor"))
from mdwater.geometry.com import polarization_vector  # noqa: E402

box = np.array([20.0, 40.0, 20.0])
com = np.array([10.0, 10.0, 10.0]); h1 = com + [0.5, 0.5, 0.0]; h2 = com + [-0.5, 0.5, 0.0]
p = polarization_vector(h1 / box, h2 / box, com / box)
print("true dipole direction [0, 1, 0]; fractional-space result", np.round(p, 3), "(only correct because the vector is axis-aligned)")
h1 = com + [0.5, 0.5, 0.5]; h2 = com + [-0.5, 0.5, 0.5]
p = polarization_vector(h1 / box, h2 / box, com / box)
print("true direction", np.round([0, 0.5, 0.5] / np.linalg.norm([0, 0.5, 0.5]), 3), "fractional result", np.round(p, 3))
