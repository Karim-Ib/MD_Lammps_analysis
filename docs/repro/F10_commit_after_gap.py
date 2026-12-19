"""F10 -- committed_identity_flags: after a -1 gap the first present frame is
committed immediately, without the residence check. If the segment starts during
a rattle excursion, the excursion oxygen becomes the committed pivot and the
return to the real pivot is booked as a committed hop (spurious hop at segment
start).

Run from the repo root: python docs/repro/F10_commit_after_gap.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "refactor"))
from mdwater.observables.hbond_network import committed_identity  # noqa: E402

raw = np.array([5, 5, -1, 7, 5, 5, 5, 5, 5])        # gap, then a 1-frame excursion to 7
print("raw      :", raw.tolist())
print("committed:", committed_identity(raw, 3).tolist(), " -> spurious 7->5 hop at frame 4")
