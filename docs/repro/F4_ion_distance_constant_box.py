"""F4 -- run_full_analysis.py computes the ion-pair distance with ONE box
(box_ref = the first paired frame's box) for every frame, although the run is NPT
and the per-frame box is stored next to it in ion_oxy. Whenever a pair straddles a box face (wrapped component difference > L/2), the
image shift subtracted is L_ref instead of L_t, so the distance is off by up to
|L_t - L_ref| per axis -- also for CLOSE pairs. ion_pair_distance.csv feeds
ensemble_compression.py (event-aligned ion separation before recombination).

Run from the repo root: python docs/repro/F4_ion_distance_constant_box.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "refactor"))
from mdwater.observables.ion_distance import ion_pair_distance  # noqa: E402

rng = np.random.default_rng(0)
L_ref = 27.47                                  # box of first paired frame (production range 26.75-27.57 A)
L_t = rng.uniform(26.75, 27.57, 200000)        # per-frame boxes
oh = rng.uniform(0, 1, (L_t.size, 3)) * L_t[:, None]   # wrapped into each frame's own box
h3 = rng.uniform(0, 1, (L_t.size, 3)) * L_t[:, None]
box_t = np.repeat(L_t[:, None], 3, axis=1)
d_true = ion_pair_distance(oh, h3, box_t)
d_code = ion_pair_distance(oh, h3, np.full(3, L_ref))
err = np.abs(d_code - d_true)
print(f"uniformly placed pairs: fraction with any error {np.mean(err > 1e-9):.3%}, max error {err.max():.3f} A,"
      f" mean error {err.mean():.5f} A; smallest affected true distance {d_true[err > 1e-9].min():.2f} A")
# Approach regime: pairs at a fixed true separation, random orientation and position.
for sep in (3.3, 5.0, 9.5):
    u = rng.normal(size=(L_t.size, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    a = rng.uniform(0, 1, (L_t.size, 3)) * L_t[:, None]
    b = np.mod(a + sep * u, L_t[:, None])
    e = np.abs(ion_pair_distance(a, b, np.full(3, L_ref)) - sep)
    print(f"true separation {sep} A: {np.mean(e > 1e-9):.1%} of frames wrong, mean |error| {e.mean():.3f} A, "
          f"mean error among wrong frames {e[e > 1e-9].mean():.3f} A")
