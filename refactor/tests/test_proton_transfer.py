"""Proton flip order in a frozen wire (mdwater.observables.proton_transfer)."""
import numpy as np
import pytest

from mdwater.ions.tracker import assign_hydrogen_to_oxygen
from mdwater.observables.proton_transfer import (
    charge_ladder,
    classify_order,
    flip_times,
    link_delta,
)

BOX = np.array([30.0, 30.0, 30.0])


def _relay(T=200, t1=60, t2=120, ramp=10):
    """O0 (H3O+) - O1 - O2 (OH-) on a line, 2.5 A apart. H1 (bridging O0->O1) moves
    across from frame t1, H2 (O1->O2) from frame t2, each over ``ramp`` frames.
    Dangling H: two on O0, one on O1, one on O2. Returns O (T,3,3), H (T,6,3)."""
    O = np.tile(np.array([[5.0, 5, 5], [7.5, 5, 5], [10.0, 5, 5]]), (T, 1, 1))

    def track(x0, x1, start):
        f = np.clip((np.arange(T) - start) / ramp, 0, 1)
        return np.column_stack([x0 + (x1 - x0) * f, np.full(T, 5.0), np.full(T, 5.0)])

    H = np.zeros((T, 6, 3))
    H[:, 0] = track(6.0, 6.5, t1)          # H1: 1.0 A from O0 -> 1.0 A from O1
    H[:, 1] = track(8.5, 9.0, t2)          # H2: 1.0 A from O1 -> 1.0 A from O2
    H[:, 2] = [5.0, 6.0, 5.0]; H[:, 3] = [5.0, 4.0, 5.0]     # dangling on O0
    H[:, 4] = [7.5, 6.0, 5.0]                                # dangling on O1
    H[:, 5] = [10.0, 6.0, 5.0]                               # dangling on O2
    return O, H


def test_delta_is_minus_asymmetry_on_donor_and_plus_after_transfer():
    O, H = _relay()
    d = link_delta(O, H, BOX, np.array([0, 1, 2]), np.array([0, 1]))
    np.testing.assert_allclose(d[0], [-0.5, -0.5])       # 1.0 - 1.5
    np.testing.assert_allclose(d[-1], [0.5, 0.5])


def test_delta_is_minimum_imaged():
    O = np.array([[[0.5, 5, 5], [28.0, 5, 5]]])           # 2.5 A apart across the boundary
    H = np.array([[[29.5, 5, 5]]])                        # 1.0 A from O0, 1.5 A from O1
    np.testing.assert_allclose(link_delta(O, H, BOX, np.array([0, 1]), np.array([0])), [[-0.5]])


def test_forward_relay_is_found_in_order_with_exact_crossings():
    """Linear ramps: delta crosses 0 exactly half way through each ramp."""
    O, H = _relay(t1=60, t2=120, ramp=10)
    t = np.arange(200) * 0.5
    d = link_delta(O, H, BOX, np.array([0, 1, 2]), np.array([0, 1]))
    ft = flip_times(d, t, delta0=0.25, hold=20)
    np.testing.assert_allclose(ft.tau, [(60 + 5) * 0.5, (120 + 5) * 0.5])
    assert ft.completed.all()
    o = classify_order(ft.tau, concerted=10.0)
    assert (o.pattern, o.first_link, o.concerted) == ("forward", 1, False)
    np.testing.assert_allclose(o.intermediate_lifetimes, [30.0])


def test_backward_and_concerted_classification():
    o = classify_order(np.array([12.0, 4.0]), concerted=10.0)
    assert (o.pattern, o.first_link, o.concerted, o.spread) == ("backward", 2, True, 8.0)
    o = classify_order(np.array([3.0, 0.0, 6.0]), concerted=10.0)
    assert (o.pattern, o.first_link) == ("mixed", 2)
    assert classify_order(np.array([5.0]), 10.0).pattern == "single"
    assert classify_order(np.array([5.0, np.nan]), 10.0).pattern == "incomplete"


def test_a_shared_proton_that_falls_back_is_not_a_flip():
    t = np.arange(100.0)
    d = np.full(100, -0.5)
    d[40:45] = 0.6                                       # 5 frames on the acceptor
    ft = flip_times(d, t, delta0=0.25, hold=20)
    assert ft.events == [[]] and not ft.completed[0] and np.isnan(ft.tau[0])


def test_failed_transfer_then_final_transfer():
    """Flip, held, flip back, held, flip again: three events; tau is the last."""
    t = np.arange(200.0)
    d = np.full(200, -0.5)
    d[40:80] = 0.5
    d[120:] = 0.5
    ft = flip_times(d, t, delta0=0.25, hold=20)
    assert [s for _, s in ft.events[0]] == [1, -1, 1]
    assert ft.tau[0] == pytest.approx(119.5)
    assert ft.completed[0]


def test_hysteresis_edge_and_unfinished_hold():
    t = np.arange(100.0)
    d = np.full(100, -0.5); d[50:] = 0.25                 # reaches delta0, never beyond
    assert flip_times(d, t, 0.25, 20).events == [[]]
    d = np.full(100, -0.5); d[90:] = 0.5                  # beyond, but only 10 frames left
    assert flip_times(d, t, 0.25, 20).events == [[]]


def test_charge_ladder_conserves_charge_through_the_relay():
    """Ownership from positions: (+1, 0, -1) -> (0, +1, -1) -> (0, 0, 0); total 0 always."""
    O, H = _relay()
    owner = np.stack([assign_hydrogen_to_oxygen(H[i], O[i], BOX) for i in range(len(O))])
    cl = charge_ladder(owner, np.array([0, 1, 2]))
    np.testing.assert_array_equal(cl.charge[0], [1, 0, -1])
    np.testing.assert_array_equal(cl.charge[100], [0, 1, -1])
    np.testing.assert_array_equal(cl.charge[-1], [0, 0, 0])
    assert not cl.leaked.any()


def test_charge_ladder_flags_a_proton_leaving_the_set():
    O, H = _relay()
    O = np.concatenate([O, np.tile([[7.5, 9.0, 5.0]], (len(O), 1, 1))], axis=1)  # outside O3
    H[150:, 4] = [7.5, 8.0, 5.0]                          # O1's dangling H goes to O3
    owner = np.stack([assign_hydrogen_to_oxygen(H[i], O[i], BOX) for i in range(len(O))])
    cl = charge_ladder(owner, np.array([0, 1, 2]))
    assert not cl.leaked[:150].any() and cl.leaked[150:].all()


def test_known_starting_side_overrides_inference():
    """Starting just inside the band (-0.3 > -delta0): inferred start would be the
    acceptor side and the flip lost; with initial_state=-1 it is found."""
    t = np.arange(100.0)
    d = np.full(100, -0.3); d[50:] = 0.5
    assert flip_times(d, t, 0.35, 20).events == [[]]
    ft = flip_times(d, t, 0.35, 20, initial_state=-1)
    assert [s for _, s in ft.events[0]] == [1] and ft.completed[0]
    assert ft.tau[0] == pytest.approx(49 + 0.3 / 0.8)


def test_clean_reference_wire_finds_the_relay_and_its_protons():
    from mdwater.config import HBondConfig
    from mdwater.observables.proton_transfer import clean_reference_wire
    O, H = _relay()
    cfg = HBondConfig(oo_cutoff_angstrom=2.85, min_angle_degrees=150.0)
    own = assign_hydrogen_to_oxygen(H[0], O[0], BOX)
    ox, pr = clean_reference_wire(H[0], O[0], own, BOX, 0, 2, cfg, 0.25)
    np.testing.assert_array_equal(ox, [0, 1, 2])
    np.testing.assert_array_equal(pr, [0, 1])
    # half-way through the first transfer the link is not clean any more
    own = assign_hydrogen_to_oxygen(H[65], O[65], BOX)
    assert clean_reference_wire(H[65], O[65], own, BOX, 0, 2, cfg, 0.25) is None
    assert clean_reference_wire(H[0], O[0], own, BOX, -1, 2, cfg, 0.25) is None


def test_first_flip_and_positions_and_null():
    from mdwater.observables.proton_transfer import (FlipTimes, first_flip,
                                                     first_link_position,
                                                     uniform_first_link_null)
    ft = FlipTimes(events=[[(5.0, 1)], [(3.0, -1), (4.0, 1)], []],
                   tau=np.array([5.0, 4.0, np.nan]), completed=np.array([1, 1, 0], bool))
    assert first_flip(ft) == (2, 4.0)
    assert first_flip(FlipTimes([[], []], np.full(2, np.nan), np.zeros(2, bool)))[0] == 0
    assert [first_link_position(k, 3) for k in (1, 2, 3)] == ["h3o_end", "middle", "oh_end"]
    assert uniform_first_link_null([2, 4]) == {"h3o_end": 0.375, "middle": 0.25,
                                               "oh_end": 0.375}
    with pytest.raises(ValueError):
        uniform_first_link_null([1, 3])


def test_transient_record_ties_first_crossing_to_global_frame_and_atoms(tmp_path):
    """Phase B record keys used by ion_solvation: the frozen wire's atoms and the
    global frame of the first zero crossing (H1 reaches delta = 0 exactly at frame 65;
    the driver takes the first frame with delta > 0, i.e. 66)."""
    m = pytest.importorskip("results.transient_transfer_order")
    from mdwater.config import AtomTypes, HBondConfig
    from mdwater.io.lammpstrj_stream import stream_lammpstrj_to_hdf5
    from mdwater.io.writers import write_lammpstrj

    T = 200
    O, H = _relay(T=T)
    pos = np.concatenate([O, H], axis=1)                     # O0..O2, then H0..H5
    types = [2, 2, 2] + [1] * 6
    atoms = np.zeros((T, 9, 5))
    for a in range(9):
        atoms[:, a, 0], atoms[:, a, 1] = a + 1, types[a]
        atoms[:, a, 2:] = pos[:, a]
    box = np.zeros((T, 3, 2))
    box[:, :, 1] = BOX
    src, h5 = tmp_path / "relay.lammpstrj", tmp_path / "relay.h5"
    write_lammpstrj(src, atoms, box, scaled=False)
    stream_lammpstrj_to_hdf5(src, h5)
    hi, oi = np.zeros(T, dtype=int), np.full(T, 2)
    rec = m.analyse_episode(h5, AtomTypes(), 10, 150, T, hi, oi,
                            HBondConfig(oo_cutoff_angstrom=2.85, min_angle_degrees=150.0),
                            delta0=0.25, hold=5, after=0, dt_fs=0.5, stride=1)
    assert rec["status"] == "ok" and rec["reference_frame"] == 10
    assert rec["ref_oxygens"] == [0, 1, 2] and rec["ref_protons"] == [0, 1]
    assert rec["first_cross_link"] == 1
    assert rec["first_cross_frame"] == 66
    assert rec["first_cross_frame"] == rec["reference_frame"] + rec["first_cross_fs"] / 0.5
