"""F7 -- io.hdf5_backend._RangeView (lazy + snapshot_range) mis-indexes:
negative ints/slice bounds are offset from the window start (view[-1] reads the
frame BEFORE the window), slice stops past the window read beyond it, tuple keys
raise TypeError. No current caller does this (from_hdf5 uses [:] only): latent.

Run from the repo root: python docs/repro/F7_rangeview_indexing.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "refactor"))
import h5py, tempfile, os  # noqa: E402
from mdwater.io.hdf5_backend import load_hdf5_trajectory  # noqa: E402

with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "t.h5")
    with h5py.File(p, "w") as f:
        f["atoms"] = np.arange(10, dtype=float)[:, None, None] * np.ones((10, 1, 5))
        f["box"] = np.zeros((10, 3, 2)); f.attrs["n_atoms"] = 1
    h = load_hdf5_trajectory(p, mode="lazy", snapshot_range=(4, 7))
    print("window frames 4..6; view[-1] ->", h.atoms[-1][0, 0], "(expected 6)")
    print("view[0:10] ->", h.atoms[0:10][:, 0, 0].tolist(), "(expected [4, 5, 6])")
    try:
        h.atoms[0, 0]
    except TypeError as e:
        print("view[0, 0] -> TypeError:", e)
    h.close()
