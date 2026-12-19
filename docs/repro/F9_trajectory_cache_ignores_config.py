"""F9 -- Trajectory.ion_trajectory(config) / recombination(config) cache their
first result and silently ignore a different config on later calls.

Run from the repo root: python docs/repro/F9_trajectory_cache_ignores_config.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "refactor"))
from mdwater import Trajectory  # noqa: E402
from mdwater.config import RecombinationConfig  # noqa: E402

# 3 waters; frames 1-2 are ion-free, frames 0 and 3 carry an OH-/H3O+ pair.
O = np.array([[2.0, 2, 2], [5, 2, 2], [8, 2, 2]])
water = np.array([[2.6, 2, 2], [1.4, 2.0, 2.4], [5.6, 2, 2], [4.4, 2.0, 2.4], [8.6, 2, 2], [7.4, 2, 2.4]])
ion = water.copy(); ion[0] = [4.3, 2.6, 2]          # H moved from O0 to O1
frames = [ion, water, water, ion, water, water, water]
atoms = np.array([np.vstack([np.c_[np.arange(1, 7), np.ones(6), H], np.c_[np.arange(7, 10), 2 * np.ones(3), O]]) for H in frames])
box = np.tile([[0, 20.0]] * 3, (len(frames), 1, 1))
t = Trajectory(atoms=atoms, box_dim=box)
a = t.recombination(RecombinationConfig(min_dwell_frames=2))
b = t.recombination(RecombinationConfig(min_dwell_frames=3))
print(f"dwell=2 -> frame {a.frame}; then dwell=3 -> frame {b.frame} dwell_frames={b.dwell_frames} (stale: should be 4)")
