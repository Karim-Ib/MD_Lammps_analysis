"""Water-box generator physics."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import cKDTree

from mdwater.pbc import clip_for_ckdtree
from mdwater.water_box import WaterBoxSpec, generate_water_box, write_lammps_data


def test_generated_box_respects_min_oo(small_water_box):
    L = small_water_box.box
    O = small_water_box.O_positions
    O_clipped = clip_for_ckdtree(O, L)
    tree = cKDTree(O_clipped, boxsize=L)
    d, _ = tree.query(O_clipped, k=2)
    nearest = d[:, 1]  # k=1 is self, k=2 is nearest neighbour
    # The generator uses min_OO=2.5 for the small fixture.
    assert nearest.min() >= 2.4


def test_generated_box_has_correct_stoichiometry(small_water_box):
    assert small_water_box.O_positions.shape[0] == 32
    assert small_water_box.H_positions.shape[0] == 64


def test_writer_produces_readable_file(tmp_path, small_water_box):
    path = tmp_path / "water.data"
    write_lammps_data(small_water_box, path)
    text = path.read_text()
    # LAMMPS data files have an atoms count and Atoms block.
    assert "atoms" in text.lower()
    assert "Atoms" in text


def test_seed_makes_generator_deterministic():
    a = generate_water_box(WaterBoxSpec(n_molecules=8, number_density=0.03, seed=7))
    b = generate_water_box(WaterBoxSpec(n_molecules=8, number_density=0.03, seed=7))
    assert np.allclose(a.O_positions, b.O_positions)
    assert np.allclose(a.H_positions, b.H_positions)


def _closest_intermolecular_hh(box_obj):
    from mdwater.water_box.generator import intermolecular_contacts
    return intermolecular_contacts(box_obj.H_positions, box_obj.O_positions,
                                   box_obj.box)[0]


def test_hydrogens_do_not_overlap_between_molecules():
    """Regression: min_OO constrained oxygens only.

    Two oxygens at the 2.4 A floor with O-H bonds facing each other put protons
    2.4 - 2*0.96 = 0.48 A apart. Purely random orientations produced ~25 H-H
    contacts below 1.2 A per 608-water box; orientation rejection sampling now
    keeps the closest approach near the liquid-water value.
    """
    from mdwater.constants import water_density_to_number_density
    wb = generate_water_box(WaterBoxSpec(
        n_molecules=200, number_density=water_density_to_number_density(),
        min_OO=2.4, seed=11))
    assert _closest_intermolecular_hh(wb) > 1.2


def test_intramolecular_geometry_is_exact_after_orientation_search():
    """The rejection sampling must only rotate molecules, never distort them."""
    from mdwater.constants import HOH_ANGLE_DEG, R_OH
    from mdwater.pbc import minimum_image
    wb = generate_water_box(WaterBoxSpec(n_molecules=64, number_density=0.0333,
                                         seed=3))
    v1 = minimum_image(wb.H_positions[0::2] - wb.O_positions, wb.box)
    v2 = minimum_image(wb.H_positions[1::2] - wb.O_positions, wb.box)
    d1, d2 = np.linalg.norm(v1, axis=1), np.linalg.norm(v2, axis=1)
    assert np.allclose(d1, R_OH) and np.allclose(d2, R_OH)
    angle = np.degrees(np.arccos(
        np.clip(np.einsum("ij,ij->i", v1, v2) / (d1 * d2), -1.0, 1.0)))
    assert np.allclose(angle, HOH_ANGLE_DEG)


def test_generator_reports_remaining_min_OO_violations():
    """Non-convergence must be visible in the result, not only as a warning.

    A box that ships with sub-cutoff O-O contacts is exactly the input where a
    neural-network potential is least reliable, so callers need to be able to
    assert on it. Previously the only signal was a RuntimeWarning that the test
    suite emitted and ignored.
    """
    from mdwater.constants import water_density_to_number_density
    wb = generate_water_box(WaterBoxSpec(
        n_molecules=64, number_density=water_density_to_number_density(),
        min_OO=2.3, seed=7))
    assert hasattr(wb, "n_min_OO_violations")
    assert wb.n_min_OO_violations == 0          # 2.3 A converges at bulk density

    # And the reported count is consistent with the geometry itself.
    L = wb.box
    O = clip_for_ckdtree(wb.O_positions, L)
    tree = cKDTree(O, boxsize=L)
    assert len(tree.query_pairs(r=2.3, output_type="ndarray")) == 0


def test_triclinic_cell_is_refused():
    """F18: overlaps were removed in the untilted cell only."""
    tilted = np.array([[12.0, 0, 0], [4.0, 11.0, 0], [2.0, 3.0, 10.0]])
    with pytest.raises(ValueError, match="triclinic"):
        generate_water_box(WaterBoxSpec(n_molecules=44, box_length=tilted, seed=0))
    wb = generate_water_box(WaterBoxSpec(n_molecules=30, box_length=np.diag([12.0, 11, 10]), seed=0))
    np.testing.assert_allclose(wb.box, [12, 11, 10])


def test_ion_inputs_can_be_seeded_at_a_chosen_separation():
    """F31: one OH-/H3O+ pair at the requested distance, everything else neutral."""
    g = pytest.importorskip("results.generate_ion_inputs_n608")
    a, b = np.random.SeedSequence(3).spawn(2)
    atoms, box, info = g.generate_one(a, b, target_oo=11.0)
    assert abs(info["oo_distance"] - 11.0) <= g.OO_EPS
    assert atoms.shape == (3 * 608, 5)
    assert min(info["h3o_hoh_angles_deg"]) > 100


def test_ion_input_defaults_spread_the_separation(tmp_path, monkeypatch):
    """F31: the default batch covers 8-15 A at 0.90 g/cm3; distances re-measured from the files."""
    import json
    from mdwater.ions.tracker import identify_ions
    from mdwater.pbc import minimum_image
    g = pytest.importorskip("results.generate_ion_inputs_n608")
    n = len(g.TARGET_OO)
    monkeypatch.setattr("sys.argv", ["x", "--out-dir", str(tmp_path), "--n-runs", str(n)])
    g.main()
    runs = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))["runs"]
    measured = []
    for r in runs:
        lines = (tmp_path / r["file"]).read_text().splitlines()
        box = np.array([float(ln.split()[1]) - float(ln.split()[0]) for ln in lines
                        if ln.rstrip().endswith("hi") and "lo" in ln])
        start = next(i for i, ln in enumerate(lines) if ln.startswith("Atoms")) + 2
        a = np.array([ln.split()[:5] for ln in lines[start:start + 3 * 608]], dtype=float)
        H, O = a[a[:, 1] == 1, 2:], a[a[:, 1] == 2, 2:]
        ions = identify_ions(H, O, box)
        d = minimum_image(O[ions.oh_indices[0]] - O[ions.h3o_indices[0]], box)
        measured.append(np.linalg.norm(d))
        mass_g = 608 * (2 * 1.008 + 15.999) / 6.02214076e23
        assert mass_g / (box.prod() * 1e-24) == pytest.approx(0.90, rel=1e-3)
        assert r["n_min_OO_violations"] == 0
    np.testing.assert_allclose(measured, [8.0, 9.75, 11.5, 13.25, 15.0], atol=g.OO_EPS + 1e-3)
