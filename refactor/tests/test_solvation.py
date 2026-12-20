"""Ion shells, proton sharing and presolvation (mdwater.observables.solvation)."""
import numpy as np
import pytest

from mdwater import constants
from mdwater.config import HBondConfig
from mdwater.ions.tracker import assign_hydrogen_to_oxygen
from mdwater.observables.hbond import HBond, find_hydrogen_bonds
from mdwater.observables.solvation import (
    event_aligned,
    hydrogen_bonds_of,
    most_shared_proton,
    presolvated,
    shell_counts,
    transfer_shells,
)

BOX = np.array([20.0, 20.0, 20.0])
CFG = HBondConfig()


def _random_water(seed=0, n=40, L=11.0):
    """Molecules on a jittered lattice, two H at 0.96 A in random directions."""
    rng = np.random.default_rng(seed)
    g = int(np.ceil(n ** (1 / 3)))
    grid = np.array([[i, j, k] for i in range(g) for j in range(g) for k in range(g)])[:n]
    O = (grid + 0.5) * (L / g) + rng.normal(0, 0.3, (n, 3))
    v = rng.normal(size=(2 * n, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    H = np.repeat(O, 2, axis=0) + 0.96 * v
    box = np.array([L, L, L])
    return O % L, H % L, box


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bonds_of_selected_oxygens_match_full_search(seed):
    O, H, box = _random_water(seed)
    own = assign_hydrogen_to_oxygen(H, O, box)
    full = find_hydrogen_bonds(H, O, own, box, CFG)
    targets = [0, 5, 17, 33]
    expect = sorted((b.donor_o_idx, b.hydrogen_idx, b.acceptor_o_idx) for b in full
                    if b.donor_o_idx in targets or b.acceptor_o_idx in targets)
    got = [(b.donor_o_idx, b.hydrogen_idx, b.acceptor_o_idx)
           for b in hydrogen_bonds_of(H, O, own, box, targets, CFG)]
    assert len(full) > 0
    assert got == expect


def test_every_bond_counted_once_as_accepted_and_once_as_donated():
    O, H, box = _random_water(3)
    own = assign_hydrogen_to_oxygen(H, O, box)
    bonds = find_hydrogen_bonds(H, O, own, box, CFG)
    s = shell_counts(bonds, range(O.shape[0]))
    assert s.accepted.sum() == s.donated.sum() == len(bonds)


def _hydroxide(n_donors=4):
    """OH- at the centre (its H along +z), ``n_donors`` waters donating a linear
    H-bond at 2.7 A from the -z hemisphere and the equator."""
    c = np.array([10.0, 10.0, 10.0])
    dirs = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], float)[:n_donors]
    O = [c] + [c + 2.7 * d for d in dirs]
    H = [c + np.array([0, 0, 0.97])]
    for d in dirs:
        H.append(c + 1.7 * d)                       # bridging H, 1.0 A from the water
        H.append(c + 2.7 * d + np.array([0, 0, 0.96]))   # dangling H
    return np.array(O), np.array(H)


@pytest.mark.parametrize("n", [3, 4])
def test_hydroxide_accepts_one_bond_per_donating_water(n):
    O, H = _hydroxide(n)
    own = assign_hydrogen_to_oxygen(H, O, BOX)
    bonds = hydrogen_bonds_of(H, O, own, BOX, [0], CFG)
    s = shell_counts(bonds, [0])
    assert (s.accepted[0], s.donated[0]) == (n, 0)


def test_absent_ion_has_minus_one_counts():
    s = shell_counts([], [-1, 2])
    assert s.accepted.tolist() == [-1, 0] and s.donated.tolist() == [-1, 0]


def test_hypercoordinated_hydroxide_is_not_presolvated():
    for n, expect in ((4, False), (3, True)):
        O, H = _hydroxide(n)
        own = assign_hydrogen_to_oxygen(H, O, BOX)
        bonds = hydrogen_bonds_of(H, O, own, BOX, range(O.shape[0]), CFG)
        ts = transfer_shells(bonds, donor_o=1, acceptor_o=0)   # water 1 -> OH-
        assert ts.acceptor_accepted == n - 1 and ts.bond_present   # bond left out of counts
        assert presolvated(ts, "to_oh") == (True, expect)
    assert constants.OH_ACTIVE_MAX_ACCEPTED == 3


def _b(d, a, h=0):
    return HBond(donor_o_idx=d, hydrogen_idx=h, acceptor_o_idx=a,
                 oo_distance=2.7, dha_angle_deg=170.0)


def test_presolvation_flags_by_hand():
    # H3O+ (0) -> water (1); water 1 also accepts from 2 and donates to 3
    bonds = [_b(0, 1), _b(2, 1), _b(1, 3)]
    ts = transfer_shells(bonds, 0, 1)
    assert presolvated(ts, "from_h3o") == (True, False)
    ts = transfer_shells([_b(0, 1), _b(1, 3)], 0, 1)
    assert presolvated(ts, "from_h3o") == (True, True)
    # water (1) -> OH- (0); the water still donates to 3: not ready to become OH-
    ts = transfer_shells([_b(1, 0), _b(1, 3), _b(4, 0), _b(5, 0)], 1, 0)
    assert presolvated(ts, "to_oh") == (False, True)
    with pytest.raises(ValueError):
        presolvated(ts, "sideways")


def test_hydroxide_total_counts_the_transferring_bond_only_if_present():
    # OH- (0) accepts from 4, 5, 6; the water 1 -> OH- bond fails the criterion
    ts = transfer_shells([_b(4, 0), _b(5, 0), _b(6, 0)], 1, 0)
    assert not ts.bond_present and presolvated(ts, "to_oh")[1]          # total 3
    ts = transfer_shells([_b(1, 0), _b(4, 0), _b(5, 0), _b(6, 0)], 1, 0)
    assert ts.bond_present and not presolvated(ts, "to_oh")[1]          # total 4


def _zundel(x_h):
    """O0 at x=10, O1 at x=12.4, shared H at x_h; one extra H on each O."""
    O = np.array([[10.0, 10, 10], [12.4, 10, 10]])
    H = np.array([[x_h, 10, 10], [10.0, 10.96, 10], [12.4, 10.96, 10]])
    return O, H


def test_symmetric_proton_has_zero_delta():
    O, H = _zundel(11.2)
    sp = most_shared_proton(O, H, BOX, 0)
    assert sp.delta[0] == pytest.approx(0.0, abs=1e-12)
    assert (sp.proton[0], sp.partner_o[0]) == (0, 1)


def test_delta_sign_own_versus_donated_proton():
    O, H = _zundel(11.0)                         # 1.0 from O0, 1.4 from O1
    assert most_shared_proton(O, H, BOX, 0).delta[0] == pytest.approx(-0.4)
    assert most_shared_proton(O, H, BOX, 1).delta[0] == pytest.approx(0.4)


def test_delta_unchanged_across_periodic_boundary():
    O, H = _zundel(11.0)
    shift = np.array([-10.6, 0, 0])              # O0 lands just inside x=0 ... O1 wraps
    O2, H2 = (O + shift) % BOX, (H + shift) % BOX
    assert most_shared_proton(O2, H2, BOX, 0).delta[0] == pytest.approx(-0.4)


def test_pruned_search_equals_unpruned():
    O, H, box = _random_water(4)
    for i in range(0, 40, 7):
        a = most_shared_proton(O, H, box, i)
        b = most_shared_proton(O, H, box, i, search=1e9)
        assert a.delta[0] == pytest.approx(b.delta[0])
        assert a.proton[0] == b.proton[0]


def test_series_with_absent_ion_and_per_frame_box():
    O, H = _zundel(11.0)
    Os, Hs = np.stack([O, O]), np.stack([H, H])
    boxes = np.array([BOX, BOX * 1.1])
    sp = most_shared_proton(Os, Hs, boxes, np.array([0, -1]))
    assert sp.delta[0] == pytest.approx(-0.4)
    assert np.isnan(sp.delta[1]) and sp.proton[1] == -1


def test_event_aligned_step_lands_at_tau_zero_and_edges_excluded():
    s = np.zeros(100)
    s[40:] = 1.0
    ea = event_aligned(s, [40, 3, 98], before=5, after=4)
    assert ea.kept.tolist() == [0] and ea.n_excluded_edge == 2
    j0 = int(np.where(ea.tau == 0)[0][0])
    assert ea.values[0, :j0].sum() == 0 and np.all(ea.values[0, j0:] == 1)
