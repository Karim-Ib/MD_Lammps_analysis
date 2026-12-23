"""Scene geometry and selection (VIZ_SPEC §11). Geometry and data, not pixels.

Synthetic clusters are laid out in unwrapped space, wrapped into a (possibly
per-frame changing) box, and the scene must recover drawing positions in which
every bonded distance equals its minimum-image distance.
"""
from __future__ import annotations

import numpy as np
import pytest

from mdwater.observables.hbond import HBond
from mdwater.observables.hbond_network import last_wire_episode, wire_episodes
from mdwater.pbc import minimum_image
from mdwater.viz import scene as sc

OH_LEN = 0.98


def _water_chain(n_o, start, step, box_fn, F=1, drift=None):
    """n_o waters along a line (true, unwrapped), wrapped per frame.

    Returns stored O (F, n_o, 3), stored H (F, 2 n_o, 3), h_to_o (F, 2 n_o),
    box (F, 3), true O (F, n_o, 3), true H. Positions scale with the box (NPT):
    true = xs * L(f) for fixed fractional xs, plus an optional small drift.
    """
    box = np.array([box_fn(f) for f in range(F)], dtype=float)
    o0 = np.array([np.asarray(start) + i * np.asarray(step) for i in range(n_o)], dtype=float)
    h0 = np.concatenate([o0 + [0.0, OH_LEN, 0.0], o0 + [0.0, 0.0, OH_LEN]])
    xs_o, xs_h = o0 / box[0], h0 / box[0]
    true_o = xs_o[None] * box[:, None, :]
    true_h = xs_h[None] * box[:, None, :]
    if drift is not None:
        true_o = true_o + drift[:, None, :]
        true_h = true_h + drift[:, None, :]
    stored_o = np.mod(true_o, box[:, None, :])
    stored_h = np.mod(true_h, box[:, None, :])
    h_to_o = np.tile(np.concatenate([np.arange(n_o), np.arange(n_o)]), (F, 1))
    return stored_o, stored_h, h_to_o, box, true_o, true_h


def _chain_bonds(stored_o, box, n_o):
    """Donor i -> acceptor i+1 bonds (H index i is O i's first H)."""
    out = []
    for i in range(n_o - 1):
        d = float(np.linalg.norm(minimum_image(stored_o[i + 1] - stored_o[i], box)))
        out.append(HBond(i, i, i + 1, d, 170.0, 5.0))
    return out


def _build(n_o=5, start=(10.0, 5.0, 5.0), step=(2.6, 0.0, 0.0), box_fn=lambda f: (12.0, 12.0, 12.0),
           F=1, drift=None, segment=None, h3o=None, oh=None, wire_frames=None):
    so, sh, h2o, box, to, th = _water_chain(n_o, start, step, box_fn, F, drift)
    bonds = [_chain_bonds(so[f], box[f], n_o) for f in range(F)]
    h3o = np.zeros(F, int) if h3o is None else np.asarray(h3o)
    oh = np.full(F, n_o - 1) if oh is None else np.asarray(oh)
    wires = [sc.frame_wire(bonds[f], h3o[f], oh[f]) for f in range(F)]
    if wire_frames is not None:
        wires = [w if f in wire_frames else None for f, w in enumerate(wires)]
    seg = np.zeros(F, int) if segment is None else np.asarray(segment)
    s = sc.build_scene(so, sh, h2o, box, np.arange(F), seg, h3o, oh, bonds, wires)
    return s, so, sh, box, to, th


def _mi(a, b, box):
    return np.linalg.norm(minimum_image(b - a, box), axis=-1)


# -- §11: periodic boundaries ------------------------------------------------
def test_cluster_across_boundary_keeps_minimum_image_bond_lengths():
    s, so, sh, box, *_ = _build(n_o=3, start=(11.0, 11.5, 5.0), step=(2.6, 0.0, 0.0))
    b = box[0]
    # stored chain really is split by the boundary
    assert np.ptp(so[0][:, 0]) > b[0] / 2
    o, h = s.o_pos[0], s.h_pos[0]
    for k, src in enumerate(s.h_src):
        owner = int(np.flatnonzero(s.o_src == src % 3)[0])
        assert np.linalg.norm(h[k] - o[owner]) == pytest.approx(OH_LEN, abs=1e-9)
    w = s.wire_at(0)
    links = np.linalg.norm(np.diff(o[w], axis=0), axis=-1)
    stored = [_mi(so[0][s.o_src[i]], so[0][s.o_src[j]], b) for i, j in zip(w[:-1], w[1:])]
    np.testing.assert_allclose(links, stored, atol=1e-9)


def test_wire_longer_than_half_box_keeps_every_link():
    # 5 oxygens, 4 links of 2.6 A = 10.4 A in a 12 A box (> half box, ~ whole box)
    s, so, *_ = _build(n_o=5)
    w = s.wire_at(0)
    assert len(w) == 5
    links = np.linalg.norm(np.diff(s.o_pos[0][w], axis=0), axis=-1)
    np.testing.assert_allclose(links, 2.6, atol=1e-9)
    end_to_end = np.linalg.norm(s.o_pos[0][w[-1]] - s.o_pos[0][w[0]])
    assert end_to_end == pytest.approx(10.4, abs=1e-9)    # drawn, not minimum image (1.6)


def test_f21_two_ions_close_across_boundary_are_drawn_close():
    """FINDINGS F21: ions 2 A apart across the boundary must not be drawn 24 A apart."""
    box = (26.0, 26.0, 26.0)
    s, *_ = _build(n_o=2, start=(25.0, 13.0, 13.0), step=(2.0, 0.0, 0.0), box_fn=lambda f: box)
    d = np.linalg.norm(s.o_pos[0][s.h3o[0]] - s.o_pos[0][s.oh[0]])
    assert d == pytest.approx(2.0, abs=1e-9)


def test_integer_box_shift_invariant_with_changing_box():
    F = 40
    box_fn = lambda f: (12.0 + 0.05 * np.sin(f / 3.0), 12.0 - 0.03 * f / F, 12.0)
    drift = np.column_stack([np.linspace(0, 7.0, F), np.zeros(F), np.zeros(F)])
    s, so, sh, box, *_ = _build(F=F, box_fn=box_fn, drift=drift)
    for pos, stored, src in ((s.o_pos, so, s.o_src), (s.h_pos, sh, s.h_src)):
        n = (pos - stored[:, src]) / box[:, None, :]
        np.testing.assert_allclose(n, np.round(n), atol=1e-9)


def test_no_atom_moves_more_than_half_box_between_drawn_frames():
    F = 60
    drift = np.column_stack([np.linspace(0, 13.0, F), np.linspace(0, -9.0, F), np.zeros(F)])
    s, so, sh, box, to, th = _build(F=F, drift=drift)
    for pos in (s.o_pos, s.h_pos):
        step = np.abs(np.diff(pos, axis=0))
        assert (step <= box[1:, None, :] / 2 + 1e-9).all()
    # and the drawn path is the true continuous one (up to one global shift)
    d_true = to[:, s.o_src] - to[0, s.o_src]
    np.testing.assert_allclose(s.o_pos - s.o_pos[0], d_true, atol=1e-9)


def test_hard_cut_reseeds_placement_per_segment():
    F = 6
    drift = np.zeros((F, 3))
    drift[3:] = [30.0, 0.0, 0.0]           # picoseconds later: far away, new segment
    s, so, sh, box, *_ = _build(F=F, drift=drift, segment=[0, 0, 0, 1, 1, 1])
    for f in (0, 3):                        # cluster connected again after the cut
        w = s.wire_at(f)
        np.testing.assert_allclose(np.linalg.norm(np.diff(s.o_pos[f][w], axis=0), axis=-1),
                                   2.6, atol=1e-9)


# -- §11: ions ----------------------------------------------------------------
def test_f22_spurious_lower_index_h3o_does_not_change_highlight():
    """FINDINGS F22: the highlight follows the tracked trace, not the lowest index."""
    so, sh, h2o, box, *_ = _water_chain(5, (2.0, 5.0, 5.0), (2.6, 0, 0), lambda f: (12.0,) * 3)
    h2o[0, 2] = 0           # oxygen 0 now owns 3 H: a spurious lower-index "H3O+"
    bonds = [_chain_bonds(so[0], box[0], 5)]
    trace = {"first_h3o": np.array([3]), "first_oh": np.array([4]),
             "tracking": np.array("continuous")}
    h3o, oh = sc.ions_at(trace, np.array([0]))
    s = sc.build_scene(so, sh, h2o, box, np.array([0]), np.array([0]), h3o, oh, bonds,
                       [sc.frame_wire(bonds[0], h3o[0], oh[0])])
    assert s.o_src[s.h3o[0]] == 3 and s.o_src[s.oh[0]] == 4


@pytest.mark.parametrize("tracking", [None, "lowest_index"])
def test_trace_without_continuous_tracking_is_rejected(tmp_path, tracking):
    kw = {} if tracking is None else {"tracking": tracking}
    np.savez(tmp_path / "t.npz", first_h3o=np.zeros(3, int), first_oh=np.ones(3, int), **kw)
    with pytest.raises(ValueError, match="continuous"):
        sc.load_ion_trace(tmp_path / "t.npz")
    np.savez(tmp_path / "ok.npz", first_h3o=np.zeros(3, int), first_oh=np.ones(3, int),
             tracking="continuous")
    assert sc.load_ion_trace(tmp_path / "ok.npz")["first_h3o"].size == 3


def test_frames_after_recombination_have_no_ions_and_no_wire():
    trace = {"first_h3o": np.array([0, 0, 0]), "first_oh": np.array([4, 4, 4])}  # recomb at 3
    frames = np.arange(6)
    h3o, oh = sc.ions_at(trace, frames)
    np.testing.assert_array_equal(h3o, [0, 0, 0, -1, -1, -1])
    np.testing.assert_array_equal(oh, [4, 4, 4, -1, -1, -1])
    s, *_ = _build(F=6, h3o=h3o, oh=oh)
    for f in range(3, 6):
        assert s.h3o[f] == -1 and s.oh[f] == -1 and s.wire_at(f).size == 0
    assert s.wire_at(2).size == 5
    assert sc.frame_wire([], 3, -1) is None


# -- §11: episodes ------------------------------------------------------------
def test_wire_episodes_merge_and_order():
    has = np.zeros(100, bool)
    has[10:13] = True
    has[60:63] = True
    has[70:72] = True                       # 7 absent frames: merged at gap_merge 7
    assert wire_episodes(has, gap_merge=7) == [(10, 13), (60, 72)]
    assert wire_episodes(has, gap_merge=6) == [(10, 13), (60, 63), (70, 72)]
    assert wire_episodes(np.zeros(5, bool)) == []
    assert last_wire_episode(has, gap_merge=7, pad=5) == (55, 77)


def test_clip_segments_hard_cuts_and_too_few_episodes():
    eps = [(100, 120), (400, 410), (900, 950)]
    assert sc.clip_segments(eps, 1, pad=50, recomb_frame=950, frames_after=100) == [(850, 1050)]
    assert sc.clip_segments(eps, 2, pad=50, recomb_frame=950, frames_after=100) == \
        [(350, 460), (850, 1050)]
    # overlapping padded windows are joined, not cut
    assert sc.clip_segments([(100, 120), (150, 160)], 2, pad=50, recomb_frame=160,
                            frames_after=10) == [(50, 210)]
    with pytest.raises(ValueError, match="found 3"):
        sc.clip_segments(eps, 4, pad=50, recomb_frame=950, frames_after=100)


def test_complete_episodes_drops_one_that_may_be_truncated():
    eps = [(3, 10), (80, 90)]
    assert sc.complete_episodes(eps, range_start=500, gap_merge=50) == [(80, 90)]
    assert sc.complete_episodes(eps, range_start=0, gap_merge=50) == eps
    assert sc.complete_episodes([(51, 60)], range_start=500, gap_merge=50) == [(51, 60)]


def test_merged_gap_frame_contains_no_wire():
    s, *_ = _build(F=5, wire_frames={0, 1, 4})   # frames 2, 3: gap inside one episode
    assert [s.wire_at(f).size for f in range(5)] == [5, 5, 0, 0, 5]


# -- §11: file format -----------------------------------------------------------
def test_scene_save_load_roundtrip(tmp_path):
    s, *_ = _build(F=4, drift=np.column_stack([np.arange(4.0), np.zeros(4), np.zeros(4)]))
    s.meta["recombination_frame"] = 3
    sc.save_scene(s, tmp_path / "clip")
    r = sc.load_scene(tmp_path / "clip.npz")
    for k in sc._ARRAYS:
        a, b = getattr(s, k), getattr(r, k)
        assert a.dtype == b.dtype and np.array_equal(a, b), k
    assert r.meta["recombination_frame"] == 3
    assert r.meta["format_version"] == sc.SCENE_FORMAT_VERSION


def test_display_set_shells_and_owned_hydrogens():
    bonds = [[HBond(0, 0, 1, 2.6, 170.0, 5.0), HBond(1, 1, 2, 2.7, 165.0, 8.0), HBond(5, 5, 0, 2.7, 160.0, 10.0)]]
    h_to_o = np.array([[0, 1, 2, 3, 4, 5, 0, 1]])
    o, shell, h = sc.select_display_set(np.array([0]), np.array([-1]), [None], bonds, h_to_o,
                                        shells=1)
    assert dict(zip(o.tolist(), shell.tolist())) == {0: 0, 1: 1, 5: 1}
    np.testing.assert_array_equal(h, [0, 1, 5, 6, 7])
    o2, shell2, _ = sc.select_display_set(np.array([0]), np.array([-1]), [None], bonds, h_to_o,
                                          shells=2)
    assert dict(zip(o2.tolist(), shell2.tolist()))[2] == 2


def test_whole_box_snapshot_keeps_oxygens_wrapped():
    so, sh, h2o, box, *_ = _water_chain(3, (11.0, 5.0, 5.0), (2.6, 0, 0), lambda f: (12.0,) * 3)
    s = sc.build_scene(so, sh, h2o, box, np.array([0]), np.array([0]), np.array([-1]),
                       np.array([-1]), [[]], [None], o_src=np.arange(3), keep_wrapped=True)
    np.testing.assert_array_equal(s.o_pos[0], so[0])
    owner = np.take_along_axis(s.o_pos[0], np.searchsorted(s.o_src, h2o[0][s.h_src])[:, None], 0)
    np.testing.assert_allclose(np.linalg.norm(s.h_pos[0] - owner, axis=-1), OH_LEN, atol=1e-9)
