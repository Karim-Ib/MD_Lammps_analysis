"""Ion-pair separation under NPT (FINDINGS F4)."""
import numpy as np
import pytest

from mdwater.observables.ion_distance import ion_pair_distance


def test_per_frame_box_minimum_image():
    """A pair straddling the x face must be imaged with *its own* frame's box.

    Frame 1's box has shrunk (NPT); the ions sit 0.5 A either side of the
    face, so the true separation is 1.0 A. Imaging with frame 0's box would
    give 1.0 + (27.57 - 26.75) = 1.82 A.
    """
    boxes = np.array([[27.57] * 3, [26.75] * 3])
    oh = np.array([[5.0, 1.0, 1.0], [0.5, 1.0, 1.0]])
    h3o = np.array([[8.3, 1.0, 1.0], [26.25, 1.0, 1.0]])
    d = ion_pair_distance(oh, h3o, boxes)
    assert d == pytest.approx([3.3, 1.0])
    d_const = ion_pair_distance(oh, h3o, boxes[0])
    assert d_const[1] == pytest.approx(1.82)


def test_driver_uses_per_frame_box():
    """run_full_analysis.paired_ion_separation passes each sampled frame's box."""
    rfa = pytest.importorskip("results.run_full_analysis")
    O0 = np.array([[5.0, 1.0, 1.0], [8.3, 1.0, 1.0]])
    O1 = np.array([[0.5, 1.0, 1.0], [26.25, 1.0, 1.0]])
    ion_oxy = {10: (O0, np.array([27.57] * 3)), 20: (O1, np.array([26.75] * 3))}
    first_oh = np.full(30, -1)
    first_h3o = np.full(30, -1)
    first_oh[[10, 20]] = 0
    first_h3o[[10, 20]] = 1
    d = rfa.paired_ion_separation(ion_oxy, [10, 20], first_oh, first_h3o)
    assert d == pytest.approx([3.3, 1.0])
