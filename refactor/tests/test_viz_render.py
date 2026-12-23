"""Drawing conventions of the 3D renderer (VIZ_SPEC §6.3, §6.4, §7.2), tested on numbers.

The PyVista backend draws exactly what ``render_geometry`` returns; one smoke
test renders a tiny scene off screen and is skipped without PyVista.
"""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from mdwater.observables.hbond import HBond
from mdwater.viz import render_geometry as rg
from mdwater.viz import scene as sc
from mdwater.viz.render_config import RenderConfig


def _scene(F=6, segment=None, drift=None, wire_frames=None):
    """Three waters on a line (donor chain 0 -> 1 -> 2), H3O+ = 0, OH- = 2."""
    box = np.full((F, 3), 20.0)
    o0 = np.array([[5.0, 5, 5], [7.6, 5, 5], [10.2, 5, 5]])
    h0 = np.concatenate([o0 + [0.98, 0, 0], o0 + [0, 0.98, 0]])   # H k (k<3) points along the chain
    drift = np.zeros((F, 3)) if drift is None else drift
    O = o0[None] + drift[:, None, :]
    H = h0[None] + drift[:, None, :]
    h2o = np.tile(np.array([0, 1, 2, 0, 1, 2]), (F, 1))
    bonds = [[HBond(0, 0, 1, 2.6, 175.0, 3.0), HBond(1, 1, 2, 2.6, 175.0, 3.0)] for _ in range(F)]
    h3o, oh = np.zeros(F, int), np.full(F, 2)
    wires = [sc.frame_wire(bonds[f], 0, 2) for f in range(F)]
    if wire_frames is not None:
        wires = [w if f in wire_frames else None for f, w in enumerate(wires)]
    seg = np.zeros(F, int) if segment is None else np.asarray(segment)
    s = sc.build_scene(O, H, h2o, box, np.arange(100, 100 + F), seg, h3o, oh, bonds, wires,
                       meta={"timestep_ps": 0.0005, "recombination_frame": 100 + F - 2,
                             "hbond_cutoff_ang": 2.85, "hbond_criterion": "hoo30"})
    return s


def test_stick_strength_full_zero_and_monotone():
    d = np.linspace(0.9, 1.6, 141)
    s = rg.stick_strength(d, 1.10, 1.45)
    assert np.all(s[d <= 1.10] == 1.0) and np.all(s[d >= 1.45] == 0.0)
    assert np.all(np.diff(s) <= 0)
    assert rg.stick_strength(np.array([1.275]), 1.10, 1.45)[0] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        rg.stick_strength(d, 1.2, 1.1)


def test_oh_sticks_follow_distance_not_assignment():
    o = np.array([[0.0, 0, 0], [2.4, 0, 0]])
    h = np.array([[1.2, 0, 0]])          # shared proton: 1.2 A from both oxygens
    oi, hi, s = rg.oh_sticks(o, h, 1.10, 1.45)
    assert sorted(oi.tolist()) == [0, 1] and np.allclose(s, s[0]) and 0 < s[0] < 1


def test_transfer_protons_are_the_wire_hbond_hydrogens():
    s = _scene(wire_frames={0})
    gold = rg.transfer_protons(s, 0)
    assert sorted(s.h_src[gold].tolist()) == [0, 1]
    assert rg.transfer_protons(s, 1).size == 0              # merged-gap frame: no wire, no gold
    assert rg.wire_hbond_mask(s, 0).all() and not rg.wire_hbond_mask(s, 1).any()


def test_hbond_opacity_fades_only_at_the_criterion_edges():
    geom = np.array([[2.60, 175.0], [2.85, 175.0], [2.775, 175.0], [2.6, 150.0], [2.6, 152.5]])
    a = rg.hbond_opacity(geom, 2.85, "dha150", 0.15, 5.0)     # scenes before 2026-12-23
    np.testing.assert_allclose(a, [1.0, 0.0, 0.5, 0.0, 0.5])
    lc = np.array([[2.6, 140.0, 10.0], [2.6, 140.0, 30.0], [2.6, 140.0, 27.5]])
    np.testing.assert_allclose(rg.hbond_opacity(lc, 2.85, "hoo30", 0.15, 5.0), [1.0, 0.0, 0.5])


def test_wire_links_are_never_faded():
    """A wire link at the edge of the criterion (2.827 A, 29.5 deg) must stay visible."""
    s = _scene(wire_frames={0})
    s.hbond_geom[:] = [2.827, 137.0, 29.5]                     # every bond at the criterion edge
    a0 = rg.hbond_draw_opacity(s, 0, 0.15, 5.0)          # frame 0: both bonds are wire links
    a1 = rg.hbond_draw_opacity(s, 1, 0.15, 5.0)          # frame 1: no wire -> ordinary bonds fade
    np.testing.assert_array_equal(a0, [1.0, 1.0])
    assert (a1 < 0.05).all()


def test_camera_smoothing_never_moves_atoms_and_resets_at_cuts():
    F = 40
    drift = np.zeros((F, 3))
    drift[20:, 0] = 6.0                                   # hard cut: segment 1 sits elsewhere
    s = _scene(F=F, segment=[0] * 20 + [1] * 20, drift=drift)
    before = s.o_pos.copy()
    c = rg.camera_centres(s, sigma_frames=10.0)
    np.testing.assert_array_equal(s.o_pos, before)
    raw = s.o_pos.mean(axis=1)
    # constant within each segment -> smoothing must not leak across the cut
    np.testing.assert_allclose(c[:20], raw[:20], atol=1e-12)
    np.testing.assert_allclose(c[20:], raw[20:], atol=1e-12)


def test_default_view_is_perpendicular_to_the_wire():
    s = _scene()
    c = rg.camera_centres(s, 0)
    off, up = rg.default_view(s, c, 30.0, 1.15)
    axis = np.array([1.0, 0, 0])                         # the chain runs along x
    assert abs(off @ axis) < 1e-6 * np.linalg.norm(off)
    assert abs(up @ axis) < 1e-6 and abs(up @ off) < 1e-6 * np.linalg.norm(off)
    # all displayed oxygens fit in the view cone
    half = np.radians(30.0) / 2
    for p in s.o_pos[0] - c[0]:
        v = p - off
        cos = (-off @ v) / (np.linalg.norm(off) * np.linalg.norm(v))
        assert np.arccos(np.clip(cos, -1, 1)) < half


def test_overlay_time_relative_to_recombination_and_cut_marker():
    s = _scene(F=6, segment=[0, 0, 0, 1, 1, 1])
    assert rg.overlay_text(s, 0).startswith("t - t_rec = -2.0 fs")   # frame 100, rec 104
    assert "(time jump)" in rg.overlay_text(s, 3)
    assert "min. image" in rg.overlay_text(s, 0, extras=True)


def test_legend_uses_the_drawing_colours_and_mark_types():
    look = RenderConfig().look
    entries = {e.label: e for e in rg.legend_entries(look, 2.85)}
    assert entries["H3O+"].colour == look.h3o_color and entries["OH-"].colour == look.oh_color
    assert entries["transferring H"].colour == look.proton_color
    wire = entries["wire (H3O+ -> OH-)"]
    assert wire.colour == look.wire_color and wire.kind == "wire"
    assert entries["H-bond (2.85 A)"].kind == "hbond"
    assert {e.kind for e in entries.values() if "H-bond" not in e.label and "wire" not in e.label} == {"atom"}


def test_mathtext_labels_match_the_2d_figures():
    from mdwater.viz import style
    math = rg.legend_entries(RenderConfig().look, 2.85, math=True)
    plain = rg.legend_entries(RenderConfig().look, 2.85)
    assert [e.label for e in math[:2]] == [style.H3O, style.OH]
    assert [(e.colour, e.kind) for e in math] == [(e.colour, e.kind) for e in plain]
    s = _scene()
    assert rg.overlay_lines(s, 0, math=True)[0] == r"$t - t_\mathrm{rec}$ = -2.0 fs"
    assert rg.overlay_lines(s, 0)[0] == "t - t_rec = -2.0 fs"


def test_mesh_resolution_scales_with_image_height():
    assert rg.mesh_resolution(1080) == 24                 # video: unchanged
    assert rg.mesh_resolution(96) == 24                   # never below the base
    assert rg.mesh_resolution(2925) == 65                 # 6.5 in x 0.75 at 600 dpi
    assert rg.mesh_resolution(100000) == 96               # capped
    # facet length in pixels stays at or below the 1080p value
    for h in (1080, 2160, 2925, 4000):
        assert h / rg.mesh_resolution(h) <= 1080 / 24 + 1e-9


def test_overlay_font_scales_with_image_height():
    assert rg.overlay_font_px(22, 1080) == 22               # video: as configured
    assert rg.overlay_font_px(22, 2925) == 60               # print still keeps its share
    assert rg.overlay_font_px(22, 100) == 8                 # readable floor


def test_orthographic_scale_matches_perspective_at_focal_plane():
    # 90 deg view from 10 A away shows +-10 A at the focal point.
    assert rg.parallel_scale(np.array([0.0, 6.0, 8.0]), 90.0) == pytest.approx(10.0)
    off = np.array([3.0, -4.0, 12.0])
    half = rg.parallel_scale(off, 30.0)
    assert half == pytest.approx(13.0 * np.tan(np.radians(15.0)))
    with pytest.raises(ValueError, match="projection"):
        RenderConfig.from_dict({"camera": {"projection": "fisheye"}})


def test_crop_box_finds_drawing_plus_margin():
    img = np.full((50, 80, 3), 255, np.uint8)
    img[10:20, 30:45] = (200, 0, 0)
    assert rg.crop_box(img, (255, 255, 255)) == (10, 20, 30, 45)
    assert rg.crop_box(img, (255, 255, 255), margin_px=5) == (5, 25, 25, 50)
    assert rg.crop_box(img, (255, 255, 255), margin_px=40) == (0, 50, 0, 80)   # clipped to image
    rgba = np.zeros((50, 80, 4), np.uint8)
    rgba[40:45, 2:4, 3] = 255
    assert rg.crop_box(rgba, None) == (40, 45, 2, 4)                         # transparent: alpha
    assert rg.crop_box(np.full((5, 5, 3), 255, np.uint8), (255, 255, 255)) is None


def test_video_frames_and_resume(tmp_path):
    idx = rg.video_frames(10, 3)
    np.testing.assert_array_equal(idx, [0, 3, 6, 9])
    np.testing.assert_array_equal(rg.video_frames(11, 3), [0, 3, 6, 9, 10])
    (tmp_path / "frame_00000.png").write_bytes(b"x")
    (tmp_path / "frame_00002.png").write_bytes(b"x")
    assert rg.pending_frames(tmp_path, idx) == [1, 3]


def test_render_config_roundtrip_and_unknown_keys(tmp_path):
    cfg = RenderConfig()
    cfg.camera.offset = [1.0, 2.0, 3.0]
    cfg.look.shell_opacity = (1.0, 0.5)
    cfg.save(tmp_path / "r.json")
    assert RenderConfig.load(tmp_path / "r.json") == cfg
    assert RenderConfig.load(tmp_path / "missing.json") == RenderConfig()
    with pytest.raises(ValueError, match="unknown"):
        RenderConfig.from_dict({"look": {"colour": "red"}})


def test_import_mdwater_does_not_import_pyvista():
    code = ("import sys, mdwater, mdwater.viz.scene, mdwater.viz.render_geometry, "
            "mdwater.viz.render_config; "
            "print(any(m.split('.')[0] in ('pyvista', 'vtk', 'vtkmodules') for m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_pyvista_smoke_snapshot_and_clip(tmp_path):
    pytest.importorskip("pyvista")
    pytest.importorskip("imageio_ffmpeg")
    from mdwater.viz.backends import pyvista as backend
    s = _scene(F=4)
    cfg = RenderConfig()
    cfg.look.ssao = False
    cfg.output.snapshot_width_in, cfg.output.snapshot_dpi = 2.0, 50
    cfg.output.video_size = (160, 96)
    png = backend.render_snapshot(s, 0, cfg, tmp_path / "s.png")
    import imageio.v2 as imageio
    img = imageio.imread(png)
    assert img.shape[1] == 100 and img[..., :3].std() > 0        # not a blank image
    assert img.shape[0] < 75                                      # trimmed, width kept
    cfg.output.snapshot_trim = False
    full = imageio.imread(backend.render_snapshot(s, 0, cfg, tmp_path / "f.png"))
    assert full.shape[:2] == (75, 100)
    cfg.look.background, cfg.camera.projection = "transparent", "orthographic"
    t = imageio.imread(backend.render_snapshot(s, 0, cfg, tmp_path / "t.png", overlay=True))
    assert t.shape[2] == 4 and t[-1, -1, 3] == 0 and t[..., 3].max() == 255  # real alpha
    cfg.output.snapshot_trim = True
    tt = imageio.imread(backend.render_snapshot(s, 0, cfg, tmp_path / "tt.png"))
    assert tt.shape[1] == 100 and tt.shape[0] < 75                         # trims on alpha
    mp4 = backend.render_clip(s, cfg, tmp_path / "frames", tmp_path / "c.mp4", log=None)
    assert mp4.stat().st_size > 0 and len(list((tmp_path / "frames").glob("*.png"))) == 4


def test_tubes_end_on_the_atom_surfaces():
    """The rim of a trimmed tube lies exactly on both spheres; touching atoms get no tube."""
    a = np.array([[0.0, 0, 0], [0, 0, 0]])
    b = np.array([[0.0, 0, 2.0], [0, 0, 0.5]])
    start, end, vis = rg.surface_segments(a, b, 0.5, 0.3, 0.1)
    assert vis.tolist() == [True, False]
    rim = np.array([0.1, 0, 0])
    assert np.linalg.norm(start[0] + rim - a[0]) == pytest.approx(0.5)
    assert np.linalg.norm(end[0] + rim - b[0]) == pytest.approx(0.3)
