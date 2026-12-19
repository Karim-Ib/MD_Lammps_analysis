"""F11 -- block_decomposition re-derives the committed identity inside each block,
so block accumulators are not a partition of the whole-trajectory accumulator:
hops near block edges appear/disappear (commit-at-block-start, tail-commit rule at
block end). Only the jackknife *errors* use the blocks.

Run from the repo root: python docs/repro/F11_block_hops_not_partition.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "refactor"))
from mdwater.observables.ion_msd import block_decomposition, ion_msd_decomposition  # noqa: E402

p = ROOT / "refactor/results/outputs_ensemble/neutral_run_1/ion_trace.npz"
z = np.load(p)
for mr in (20, 320):
    full = ion_msd_decomposition(z["first_h3o"], z["h3o_pos"], z["box"], 5e-4, min_residence=mr)
    blocks = block_decomposition(z["first_h3o"], z["h3o_pos"], z["box"], 5e-4, n_blocks=8, min_residence=mr)
    print(f"run_1 H3O mr={mr}: full n_hops={full.n_hops}, sum over 8 blocks={sum(b.n_hops for b in blocks)}")
