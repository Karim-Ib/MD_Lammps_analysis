"""F5 -- run_full_analysis.py: (a) the H-bond/wire time series (hb_frames) is
collected for every sampled frame with a tracked ion over the WHOLE trajectory,
but summary.json labels the averages as over the ion lifetime [0, end); frames
after recombination with transient ions would enter. (b) wire_lifetimes() is run
on the sampled series as if samples were consecutive, so two wire episodes
separated by a stretch with no tracked ion merge into one, and lifetime is
'samples x hbond_stride'.

Measured on runs 0-4: 0 sampled frames >= end in every run, so (a) is latent for
the existing results. Run from the repo root: python docs/repro/F5_wire_stats_window.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "refactor"))
from mdwater.observables.hbond_network import wire_lifetimes  # noqa: E402

# Sampled every 5 frames; ions untracked for frames 15..995 (no samples there).
hb_frames = np.array([0, 5, 10, 1000, 1005])
has_wire = np.array([True, True, True, True, True])
mean, lifetimes = wire_lifetimes(has_wire)
print(f"two episodes 985 frames apart -> wire_lifetimes sees {lifetimes.size} event of {lifetimes.tolist()} samples"
      f" (= {mean * 5:.0f} frames after the x hbond_stride conversion); true: 2 events of 15 and 10 frames")
import glob, json  # real-data check for (a)
for d in sorted(glob.glob(str(ROOT / "refactor/results/outputs*/neutral_run_*"))):
    s = json.load(open(Path(d) / "summary.json"))
    hb = np.loadtxt(Path(d) / "hbond_network_timeseries.csv", delimiter=",", skiprows=1)
    end = s["recombination"]["frame"] if s["recombination"]["recombined"] else s["n_frames"]
    gaps = np.diff(hb[:, 0])
    print(f"{Path(d).name}: samples >= end: {int((hb[:, 0] >= end).sum())}; sample gaps > stride: {int((gaps > 5).sum())}")
