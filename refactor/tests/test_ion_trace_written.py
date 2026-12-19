"""ion_trace.npz must not depend on the H-bond stage (FINDINGS F13)."""
from pathlib import Path

import numpy as np
import pytest

from mdwater.config import AtomTypes
from mdwater.io.lammpstrj_stream import stream_lammpstrj_to_hdf5
from mdwater.io.writers import write_lammpstrj


def _ion_pair_trajectory(path: Path, n_frames: int = 30, L: float = 12.0):
    """8 oxygens on a 6 A grid; O0 carries 3 H (H3O+), O7 carries 1 H (OH-),
    the rest 2 H each (16 H total). Small rigid jitter, no hops."""
    rng = np.random.default_rng(1)
    grid = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)],
                    dtype=float) * 6.0 + 3.0
    n_h = {0: 3, 7: 1}
    offsets = np.array([[0.97, 0, 0], [-0.3, 0.92, 0], [-0.3, -0.4, 0.85]])
    rows = []
    for o in range(8):
        rows.append((2, o, None))
        for h in range(n_h.get(o, 2)):
            rows.append((1, o, h))
    atoms = np.zeros((n_frames, len(rows), 5))
    box = np.zeros((n_frames, 3, 2))
    box[:, :, 1] = L
    for t in range(n_frames):
        shift = 0.02 * rng.standard_normal((8, 3))
        for a, (typ, o, h) in enumerate(rows):
            p = grid[o] + shift[o] + (offsets[h] if h is not None else 0.0)
            atoms[t, a] = (a + 1, typ, *np.mod(p, L))
    write_lammpstrj(path, atoms, box, scaled=False)


def test_ion_trace_written_without_hbond_stage(tmp_path):
    m = pytest.importorskip("results.run_full_analysis")
    src = tmp_path / "pair.lammpstrj"
    _ion_pair_trajectory(src)
    h5 = tmp_path / "pair.h5"
    stream_lammpstrj_to_hdf5(src, h5)
    out = tmp_path / "out"
    m.analyze(h5, out, timestep_ps=5e-4, msd_stride=1, chunk=10, rdf_max_frames=30,
              dwell_frames=5, max_ion_frames=30, atom_types=AtomTypes(),
              do_hbond_network=False)
    z = np.load(out / "ion_trace.npz")
    assert z["first_h3o"].size == 30
    assert np.all(z["first_h3o"] >= 0) and np.all(z["first_oh"] >= 0)
    assert np.all(np.isfinite(z["h3o_pos"]))
    assert str(z["tracking"]) == "continuous"
