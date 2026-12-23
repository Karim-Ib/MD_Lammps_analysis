"""PyVista backend: scene -> PNG snapshot / MP4 clip (VIZ_SPEC §7, phase 3).

Draws exactly what :mod:`mdwater.viz.render_geometry` computes; nothing here
changes what is shown, only how. Needs the ``viz3d`` extra (pyvista, imageio,
imageio-ffmpeg); imported lazily so ``import mdwater`` stays free of VTK.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from mdwater.viz import render_geometry as rg
from mdwater.viz.render_config import RenderConfig
from mdwater.viz.scene import Scene


def _pv():
    try:
        import pyvista as pv
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("3D rendering needs the viz3d extra: pip install mdwater[viz3d]") from exc
    return pv


def quiet_vtk() -> None:
    """Show only VTK errors on the console (drops repeated OpenGL state warnings)."""
    from vtkmodules.vtkCommonCore import vtkLogger
    vtkLogger.SetStderrVerbosity(vtkLogger.VERBOSITY_ERROR)


_TEXT: dict = {}


def _text_support() -> dict:
    """Mathtext labels (H$_3$O$^+$, as in the 2D figures) and one font for all overlay text.

    Needs matplotlib: VTK then renders ``$...$`` with mathtext, and plain text uses
    matplotlib's DejaVu Sans so both look alike. Without matplotlib: ASCII labels in
    VTK's own font.
    """
    if not _TEXT:
        try:
            import os
            import matplotlib
            import vtkmodules.vtkRenderingMatplotlib  # noqa: F401  (registers mathtext)
            font = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")
            _TEXT.update(math=True, font_file=font if os.path.exists(font) else None)
        except ImportError:
            _TEXT.update(math=False, font_file=None)
    return _TEXT


def _text(p, text: str, xy, font_size: int) -> None:
    font = _text_support()["font_file"]
    kw = dict(font_file=font) if font else dict(font="arial")
    p.add_text(text, position=(int(xy[0]), int(xy[1])), font_size=int(font_size),
               color="black", **kw)


def _shell_opacity(look, shell: np.ndarray) -> np.ndarray:
    levels = np.asarray(look.shell_opacity, dtype=float)
    return levels[np.minimum(shell, levels.size - 1)]


def make_plotter(cfg: RenderConfig, window_size, off_screen: bool = True):
    pv = _pv()
    p = pv.Plotter(off_screen=off_screen, window_size=[int(window_size[0]), int(window_size[1])],
                   lighting="three lights")
    if cfg.look.background != "transparent":
        p.set_background(cfg.look.background)
    else:
        p.set_background("white")
    if cfg.look.ssao:
        try:
            p.enable_ssao(radius=1.0, bias=0.01, kernel_size=128, blur=True)
        except Exception:      # older VTK / software GL: render without AO
            pass
    p.enable_anti_aliasing("ssaa")
    # Sort translucent surfaces per pixel; otherwise they blend in drawing order (streaks).
    p.enable_depth_peeling(number_of_peels=16, occlusion_ratio=0.0)
    return p


def _spheres(pv, centres: np.ndarray, radius: float, res: int = 24):
    pts = pv.PolyData(np.asarray(centres, dtype=float).reshape(-1, 3))
    return pts.glyph(geom=pv.Sphere(radius=radius, theta_resolution=res, phi_resolution=res),
                     scale=False, orient=False)


def _tubes(pv, starts, ends, radius: float, res: int = 20):
    """One mesh of straight open tubes (ends sit on atom surfaces); ``radius`` scalar or per tube."""
    starts = np.asarray(starts, dtype=float).reshape(-1, 3)
    ends = np.asarray(ends, dtype=float).reshape(-1, 3)
    radii = np.broadcast_to(np.asarray(radius, dtype=float), (starts.shape[0],))
    meshes = []
    for a, b, r in zip(starts, ends, radii):
        L = float(np.linalg.norm(b - a))
        if L < 1e-6 or r <= 1e-4:
            continue
        meshes.append(pv.Cylinder(center=(a + b) / 2, direction=b - a, radius=float(r),
                                  height=L, resolution=res, capping=False))
    if not meshes:
        return None
    return meshes[0].merge(meshes[1:]) if len(meshes) > 1 else meshes[0]


def _polygon_2d(p, xy: np.ndarray, colour: str) -> None:
    """A filled 2D polygon (pixel coordinates) in the given colour."""
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    from vtkmodules.vtkRenderingCore import vtkActor2D, vtkPolyDataMapper2D
    pts = vtkPoints()
    for x, y in xy:
        pts.InsertNextPoint(float(x), float(y), 0.0)
    cells = vtkCellArray()
    cells.InsertNextCell(len(xy))
    for k in range(len(xy)):
        cells.InsertCellPoint(k)
    poly = vtkPolyData()
    poly.SetPoints(pts)
    poly.SetPolys(cells)
    mapper = vtkPolyDataMapper2D()
    mapper.SetInputData(poly)
    actor = vtkActor2D()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(_pv().Color(colour).float_rgb)
    p.add_actor(actor, reset_camera=False)


def _add_legend(p, entries, font_size: int, top: float) -> None:
    """Colour key starting below pixel row ``top``: a mark in the drawing colour
    (dot = atom, thin line = H-bond, thick line = wire) + black label.

    (VTK's legend box colours the text like the symbol; labels stay in text ink here.)
    """
    fs = max(8, int(round(font_size * 0.75)))
    line = 2.7 * fs                       # pixels per entry
    x0, y = 0.025 * p.window_size[0], top - 0.6 * line
    r = 0.55 * fs
    for e in entries:
        y -= line
        cx, cy = x0 + r, y + 0.95 * fs
        if e.kind == "atom":
            a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
            _polygon_2d(p, np.c_[cx + r * np.cos(a), cy + r * np.sin(a)], e.colour)
        else:
            half = (0.45 if e.kind == "wire" else 0.15) * r
            _polygon_2d(p, np.array([[x0 - 0.3 * r, cy - half], [x0 + 2.3 * r, cy - half],
                                     [x0 + 2.3 * r, cy + half], [x0 - 0.3 * r, cy + half]]),
                        e.colour)
        _text(p, e.label, (x0 + 3.0 * r, y), fs)


def draw_frame(p, scene: Scene, f: int, cfg: RenderConfig, *, centre, offset, view_up,
               overlay: bool = False) -> None:
    """Replace the plotter's actors with frame ``f`` of the scene (``overlay``: time
    label and, if ``output.legend``, the colour key)."""
    pv = _pv()
    look = cfg.look
    p.clear_actors()
    res = cfg.output.mesh_resolution or rg.mesh_resolution(p.window_size[1])
    tres = max(20, int(round(res * 0.8)))
    # Front faces only: a translucent atom is then one layer, not front + back shell.
    mat = dict(smooth_shading=True, culling="back", specular=look.specular, ambient=0.25, diffuse=0.8)
    o, h = scene.o_pos[f], scene.h_pos[f]
    r_o, r_h = look.vdw_scale * look.o_radius, look.vdw_scale * look.h_radius
    o_op = _shell_opacity(look, scene.shell)
    ions = {int(i): c for i, c in ((scene.h3o[f], look.h3o_color), (scene.oh[f], look.oh_color))
            if i >= 0}

    o_rad = np.full(o.shape[0], r_o)
    o_rad[list(ions)] = r_o * 1.08

    # Oxygens grouped by opacity; ion oxygens in their reserved colour + halo.
    plain = np.array([i for i in range(o.shape[0]) if i not in ions], dtype=int)
    for op in np.unique(o_op[plain]) if plain.size else []:
        sel = plain[o_op[plain] == op]
        p.add_mesh(_spheres(pv, o[sel], r_o, res), color=look.o_color, opacity=float(op), **mat)
    for i, c in ions.items():
        p.add_mesh(_spheres(pv, o[[i]], r_o * 1.08, res), color=c, **mat)
        p.add_mesh(_spheres(pv, o[[i]], r_o * look.halo_scale, res), color=c,
                   opacity=look.halo_opacity, **mat)

    # Hydrogens: opacity of the nearest displayed oxygen's shell; wire protons gold.
    d_ho = np.linalg.norm(h[:, None, :] - o[None, :, :], axis=-1)
    near = d_ho.argmin(axis=1)
    h_op = o_op[near]
    gold = set(rg.transfer_protons(scene, f).tolist())
    for k_set, colour in ((sorted(gold), look.proton_color),
                          ([k for k in range(h.shape[0]) if k not in gold], look.h_color)):
        k_arr = np.asarray(k_set, dtype=int)
        for op in np.unique(h_op[k_arr]) if k_arr.size else []:
            sel = k_arr[h_op[k_arr] == op]
            p.add_mesh(_spheres(pv, h[sel], r_h, res), color=colour, opacity=float(op), **mat)

    # O-H sticks (D11), two-tone, radius by distance.
    oi, hi, s = rg.oh_sticks(o, h, look.oh_full, look.oh_zero)
    if oi.size:
        rad = look.stick_radius * s
        start, end, vis = rg.surface_segments(o[oi], h[hi], o_rad[oi], r_h, rad)
        mid = (start + end) / 2
        op = np.minimum(o_op[oi], h_op[hi])
        o_col = np.array([ions.get(int(i), look.o_color) for i in oi])
        h_col = np.array([look.proton_color if int(k) in gold else look.h_color for k in hi])
        for a, b, cols in ((start, mid, o_col), (mid, end, h_col)):
            for val, colour in sorted(set(zip(op[vis].tolist(), cols[vis].tolist()))):
                m = vis & (op == val) & (cols == colour)
                mesh = _tubes(pv, a[m], b[m], rad[m], tres)
                if mesh is not None:
                    p.add_mesh(mesh, color=str(colour), opacity=float(val), **mat)

    # H-bonds H...acceptor: grey thin, wire links thick in the wire colour; faded at the criterion.
    hb, geom = scene.hbonds_at(f), scene.hbond_geom_at(f)
    if hb.size:
        wire = rg.wire_hbond_mask(scene, f)
        alpha = rg.hbond_draw_opacity(scene, f, look.hbond_fade_dist, look.hbond_fade_angle)
        alpha = np.where(wire, 1.0, alpha * np.minimum(o_op[hb[:, 0]], o_op[hb[:, 2]]))
        for is_wire, radius, colour in ((False, look.hbond_radius, look.hbond_color),
                                        (True, look.wire_radius, look.wire_color)):
            for val in np.unique(np.round(alpha[wire == is_wire], 1)):
                m = (wire == is_wire) & (np.round(alpha, 1) == val)
                if val <= 0 or not m.any():
                    continue
                a, b, vis = rg.surface_segments(h[hb[m, 1]], o[hb[m, 2]], r_h,
                                                o_rad[hb[m, 2]], radius)
                mesh = _tubes(pv, a[vis], b[vis], radius, tres)
                if mesh is not None:
                    p.add_mesh(mesh, color=colour, opacity=float(val), **mat)

    if overlay:
        math = _text_support()["math"]
        W, H = p.window_size
        fs = rg.overlay_font_px(cfg.output.font_size, H)
        lines = rg.overlay_lines(scene, f, cfg.output.overlay_extras, math)
        for k, text in enumerate(lines):          # first line at 90 % height, then downwards
            _text(p, text, (0.025 * W, 0.90 * H - k * 1.45 * fs), fs)
        y = 0.90 * H - (len(lines) - 1) * 1.45 * fs
        if cfg.output.legend:
            _add_legend(p, rg.legend_entries(look, scene.meta.get("hbond_cutoff_ang"), math),
                        fs, y)
    cam = p.camera
    cam.focal_point = tuple(centre)
    cam.position = tuple(np.asarray(centre) + np.asarray(offset))
    cam.up = tuple(view_up)
    cam.view_angle = cfg.camera.view_angle
    if cfg.camera.projection == "orthographic":
        cam.parallel_projection = True
        cam.parallel_scale = rg.parallel_scale(offset, cfg.camera.view_angle)


def view_for(scene: Scene, cfg: RenderConfig):
    """Followed centres and the camera (offset, up) from the config or the auto rule."""
    centres = rg.camera_centres(scene, cfg.camera.smoothing_frames)
    if cfg.camera.offset is not None and cfg.camera.view_up is not None:
        return centres, np.asarray(cfg.camera.offset, float), np.asarray(cfg.camera.view_up, float)
    off, up = rg.default_view(scene, centres, cfg.camera.view_angle, cfg.camera.distance_factor,
                              cfg.camera.fit_percentile)
    return centres, off, up


def _snapshot_image(scene, f, cfg, size, centre, off, up, overlay) -> np.ndarray:
    p = make_plotter(cfg, size)
    try:
        draw_frame(p, scene, f, cfg, centre=centre, offset=off, view_up=up, overlay=overlay)
        return p.screenshot(None, transparent_background=cfg.look.background == "transparent",
                            return_img=True)
    finally:
        p.close()


MAX_WINDOW_PX = 8192


def render_snapshot(scene: Scene, f: int, cfg: RenderConfig, path: str | Path,
                    overlay: bool = False) -> Path:
    """One frame as PNG, ``snapshot_width_in`` x ``snapshot_dpi`` pixels wide.

    With ``output.snapshot_trim`` the image is cropped to the drawing plus a margin;
    it is then rendered again, larger by the cropped-away share, so the trimmed
    image still has the requested width in pixels (no resampling; a rounding
    shortfall of a few pixels is filled with background).
    """
    from PIL import Image
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = cfg.output
    w = int(round(out.snapshot_width_in * out.snapshot_dpi))
    size = (w, int(round(w * out.snapshot_aspect)))
    centres, off, up = view_for(scene, cfg)
    img = _snapshot_image(scene, f, cfg, size, centres[f], off, up, overlay)
    if out.snapshot_trim:
        bg = None if cfg.look.background == "transparent" else \
            tuple(int(round(255 * c)) for c in _pv().Color(cfg.look.background).float_rgb)
        margin = int(round(out.snapshot_margin_in * out.snapshot_dpi))
        box = rg.crop_box(img, bg, margin)
        if box is not None:
            k = min(w / (box[3] - box[2]), MAX_WINDOW_PX / max(size))
            if k > 1.01:
                size = (int(round(size[0] * k)), int(round(size[1] * k)))
                img = _snapshot_image(scene, f, cfg, size, centres[f], off, up, overlay)
                box = rg.crop_box(img, bg, margin) or (0, img.shape[0], 0, img.shape[1])
            img = img[box[0]:box[1], box[2]:box[3]]
            if img.shape[1] < w:              # rounding: widen the margin to the exact width
                pad = w - img.shape[1]
                fill = np.zeros(img.shape[2], img.dtype) if bg is None else \
                    np.array(list(bg) + [255] * (img.shape[2] - 3), img.dtype)
                left = np.broadcast_to(fill, (img.shape[0], pad // 2, img.shape[2]))
                right = np.broadcast_to(fill, (img.shape[0], pad - pad // 2, img.shape[2]))
                img = np.concatenate([left, img, right], axis=1)
    Image.fromarray(np.ascontiguousarray(img)).save(path, dpi=(out.snapshot_dpi,) * 2)
    return path


def render_clip(scene: Scene, cfg: RenderConfig, frames_dir: str | Path,
                mp4: str | Path | None = None, log=print) -> Path | None:
    """Write one PNG per video frame (existing ones are kept: resumable), then the MP4."""
    frames_dir = Path(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    idx = rg.video_frames(scene.n_frames, cfg.output.frame_stride)
    todo = rg.pending_frames(frames_dir, idx)
    centres, off, up = view_for(scene, cfg)
    if todo:
        p = make_plotter(cfg, cfg.output.video_size)
        try:
            for n, k in enumerate(todo):
                f = int(idx[k])
                draw_frame(p, scene, f, cfg, centre=centres[f], offset=off, view_up=up,
                           overlay=cfg.output.overlay)
                p.screenshot(str(frames_dir / f"frame_{k:05d}.png"))
                if log and (n % 100 == 0 or n == len(todo) - 1):
                    log(f"frame {k + 1}/{idx.size}")
        finally:
            p.close()
    if mp4 is None:
        return None
    import imageio.v2 as imageio
    mp4 = Path(mp4)
    with imageio.get_writer(mp4, fps=cfg.output.fps, codec="libx264", quality=9,
                            macro_block_size=8) as wr:
        for k in range(idx.size):
            wr.append_data(imageio.imread(frames_dir / f"frame_{k:05d}.png")[..., :3])
    return mp4


def pick_camera(scene: Scene, f: int, cfg: RenderConfig) -> RenderConfig:
    """Open an interactive window at frame ``f``; the view on closing goes into the config."""
    centres, off, up = view_for(scene, cfg)
    p = make_plotter(cfg, (1280, 900), off_screen=False)
    draw_frame(p, scene, f, cfg, centre=centres[f], offset=off, view_up=up)
    state: dict = {}

    def keep(plotter):
        state["position"] = np.array(plotter.camera.position)
        state["up"] = np.array(plotter.camera.up)
        state["angle"] = float(plotter.camera.view_angle)
        state["focal"] = np.array(plotter.camera.focal_point)
    p.show(before_close_callback=keep)
    if state:
        # Keep the chosen direction and distance relative to the followed centre.
        cfg.camera.offset = (state["position"] - state["focal"]).tolist()
        cfg.camera.view_up = state["up"].tolist()
        cfg.camera.view_angle = state["angle"]
    return cfg
