"""H-bond/wire statistics window and lifetime sampling (FINDINGS F5)."""
import numpy as np
import pytest


def _mod():
    return pytest.importorskip("results.run_full_analysis")


def test_samples_after_recombination_are_excluded():
    """Frames >= end carry a transient post-recombination ion pair with a wire;
    they must not enter the ion-lifetime averages."""
    m = _mod()
    hbf = np.arange(0, 200, 5)                 # 40 samples, stride 5
    end = 100                                  # first 20 samples in the lifetime
    wnoxy = np.where(hbf < end, 0, 4)          # wires only after recombination
    oh = np.full(hbf.size, 3)
    h3 = np.where(hbf < end, 6, 50)
    s = m.hbond_window_stats(hbf, oh, h3, wnoxy, end, stride=5)
    assert s["sampled_frames"] == 20 and s["sampled_frames_after_end"] == 20
    assert s["wire_present_fraction"] == 0.0
    assert s["n_wire_events"] == 0
    assert s["mean_h3o_cluster_bonds"] == pytest.approx(6.0)


def test_sample_gap_splits_wire_episode_and_absent_ion_is_not_zero():
    """Ion untracked for frames 15..995 -> no samples; the two wire stretches are
    two events (15 and 10 frames). OH- absent (-1) in one sample is skipped,
    not averaged in as an empty cluster."""
    m = _mod()
    hbf = np.array([0, 5, 10, 1000, 1005, 1010])
    wnoxy = np.array([3, 3, 3, 4, 4, 0])
    oh = np.array([2, 2, 2, 2, 2, -1])
    h3 = np.array([5, 5, 5, 5, 5, 5])
    s = m.hbond_window_stats(hbf, oh, h3, wnoxy, end=2000, stride=5)
    assert s["n_wire_events"] == 2
    assert s["mean_wire_lifetime_frames"] == pytest.approx(12.5)
    assert s["mean_oh_cluster_bonds"] == pytest.approx(2.0)
    assert s["wire_present_fraction"] == pytest.approx(5 / 6)
