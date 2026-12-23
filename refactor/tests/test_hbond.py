"""Hydrogen-bond geometric criterion."""
from __future__ import annotations

import numpy as np
import pytest

from mdwater.config import HBondConfig
from mdwater.observables.hbond import build_hbond_wire, find_hydrogen_bonds


def test_linear_hbond_accepted():
    """The legacy code rejected linear D-H...A because of sign-flipped vectors."""
    box = np.array([20.0, 20.0, 20.0])
    oxy = np.array([[0.0, 0.0, 0.0],   # acceptor
                    [0.0, 0.0, 3.0]])  # donor
    hyd = np.array([[0.0, 0.0, 2.0]])   # between them (linear)
    h_to_o = np.array([1])
    bonds = find_hydrogen_bonds(hyd, oxy, h_to_o, box, HBondConfig())
    assert len(bonds) == 1
    b = bonds[0]
    assert b.donor_o_idx == 1
    assert b.acceptor_o_idx == 0
    assert abs(b.dha_angle_deg - 180.0) < 1e-3


def test_perpendicular_hbond_rejected():
    """O-H at 90 deg to the O-O axis: outside either angle criterion."""
    box = np.array([20.0, 20.0, 20.0])
    oxy = np.array([[0.0, 0.0, 0.0],
                    [3.0, 0.0, 0.0]])  # donor to the +x side
    hyd = np.array([[3.0, 0.0, 1.0]])   # donor's O-H perpendicular to O-O
    h_to_o = np.array([1])              # H belongs to donor
    bonds = find_hydrogen_bonds(hyd, oxy, h_to_o, box, HBondConfig())
    assert bonds == []


def test_hbond_rejects_far_pair():
    """O-O distance beyond cutoff -> rejected regardless of angle."""
    box = np.array([50.0, 50.0, 50.0])
    oxy = np.array([[0.0, 0.0, 0.0],
                    [0.0, 0.0, 5.0]])   # OO > 3.5 A
    hyd = np.array([[0.0, 0.0, 4.0]])
    h_to_o = np.array([1])
    bonds = find_hydrogen_bonds(hyd, oxy, h_to_o, box, HBondConfig())
    assert bonds == []


def test_hbond_pbc_across_boundary():
    """A donor on one face and acceptor on the opposite face should bond."""
    box = np.array([10.0, 10.0, 10.0])
    oxy = np.array([[0.5, 0.0, 0.0],
                    [9.5, 0.0, 0.0]])   # 1 A apart across boundary
    hyd = np.array([[9.9, 0.0, 0.0]])   # H just inside the donor side
    h_to_o = np.array([1])
    bonds = find_hydrogen_bonds(hyd, oxy, h_to_o, box, HBondConfig())
    assert len(bonds) == 1
    assert abs(bonds[0].oo_distance - 1.0) < 1e-6


def test_hbond_config_validates():
    from mdwater.errors import ConfigError
    with pytest.raises(ConfigError):
        HBondConfig(oo_cutoff_angstrom=-1)
    with pytest.raises(ConfigError):
        HBondConfig(min_angle_degrees=200)


@pytest.mark.parametrize("tilt, lc, dha150", [(5.0, 1, 1), (25.0, 1, 0), (29.9, 1, 0),
                                               (30.1, 0, 0)])
def test_luzar_chandler_angle_is_measured_at_the_donor(tilt, lc, dha150):
    """F23: O-H 0.97 A tilted off a 2.8 A O-O axis; 30 deg at O_d is ~136 deg at H."""
    box = np.array([20.0, 20.0, 20.0])
    oxy = np.array([[10.0, 10, 10], [12.8, 10, 10]])
    a = np.radians(tilt)
    hyd = oxy[:1] + 0.97 * np.array([[np.cos(a), np.sin(a), 0.0]])
    own = np.array([0])
    bonds = find_hydrogen_bonds(hyd, oxy, own, box, HBondConfig())
    assert len(bonds) == lc
    if lc:
        assert bonds[0].hoo_angle_deg == pytest.approx(tilt)
    assert len(find_hydrogen_bonds(hyd, oxy, own, box,
                                   HBondConfig(min_angle_degrees=150.0))) == dha150


def test_criterion_tag_round_trip_and_no_ambiguous_config():
    from mdwater.errors import ConfigError
    assert HBondConfig().tag == "hoo30"
    for tag in ("hoo30", "hoo25", "dha150"):
        cfg = HBondConfig.from_tag(tag, 2.85)
        assert cfg.tag == tag and cfg.oo_cutoff_angstrom == 2.85
    with pytest.raises(ConfigError):
        HBondConfig(min_angle_degrees=150.0, max_hoo_angle_degrees=30.0)
    with pytest.raises(ConfigError):
        HBondConfig.from_tag("150")


def test_build_hbond_wire_from_seed():
    from mdwater.observables.hbond import HBond
    bonds = [
        HBond(0, 0, 1, 2.8, 170),
        HBond(1, 1, 2, 2.8, 170),
        HBond(2, 2, 3, 2.8, 170),
    ]
    paths = build_hbond_wire(seed_oxygen=0, bonds=bonds, max_depth=3)
    # Should include at least one 3-hop wire 0->1->2->3.
    assert any(p == [0, 1, 2, 3] for p in paths)
