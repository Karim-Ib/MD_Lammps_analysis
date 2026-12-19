"""F20 -- mdwater/plotting.py hull_moving_average: the final WMA(sqrt n) pass runs on the
intermediate series with its leading NaNs replaced by 0, but only the first
half + root - 2 outputs are masked. Outputs (window-1) .. (window-1)+(root-2) therefore
average real values with zeros and come out too low. The first output that is fully valid
is (window-1) + (root-1).

Check: a constant input of 1.0 must give exactly 1.0 (or NaN) everywhere.
Run from the repo root: python docs/repro/F20_hma_startup_bias.py
"""
from __future__ import annotations
import sys
import warnings
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "refactor"))
warnings.filterwarnings("ignore")
from mdwater.plotting import hull_moving_average  # noqa: E402

for window in (20, 51, 201):
    root = max(2, int(round(np.sqrt(window))))
    y = hull_moving_average(np.ones(2000), window)
    finite = np.flatnonzero(~np.isnan(y))
    wrong = finite[np.abs(y[finite] - 1.0) > 1e-12]
    print(f"window {window:3d}: first finite index {finite[0]:3d}, min {np.nanmin(y):.3f}, "
          f"wrong values: {wrong.size} (last index {wrong.max() if wrong.size else '-'}); "
          f"first valid index should be (window-1)+(root-1) = {(window - 1) + (root - 1)}")
