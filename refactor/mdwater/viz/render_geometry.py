"""What to draw in each frame of a scene: pure numpy, no renderer.

Every backend draws exactly what these functions return, so the drawing
conventions are tested here on numbers rather than on pixels.

Conventions (state them in the caption):

* O-H sticks (D11, VIZ_SPEC §6.3): a stick from H to every displayed oxygen
  within ``oh_zero``; its radius is full below ``oh_full`` and goes smoothly to 0
  at ``oh_zero``. A drawing convention, not a bond order; ion highlighting
  still follows the discrete trace.
* Sticks and H-bond tubes run from atom surface to atom surface, never inside an atom;
  the two-tone joint of a stick is the middle of its visible part, the oxygen half has
  the colour of its oxygen (ions in their reserved colour).
* Transferring protons: the H atoms of the H-bonds that form the wire (between
  consecutive wire oxygens), drawn gold.
* H-bond opacity fades to 0 at the edges of the scene's own criterion so
  bonds do not pop in and out; it encodes geometry, not energy. Wire links are
  never faded: the wire exists in that frame, so every link of it is drawn.
* The camera follows the centre of the displayed oxygens, Gaussian-smoothed
  within each segment; atoms are never smoothed.
* Orthographic stills (``camera.projection``) show the same field at the focal
  plane as the perspective view, so equal lengths look equal at any depth.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from mdwater.config import stored_hbond_criterion
from mdwater.pbc import minimum_image
from mdwater.viz.scene import Scene


def stick_strength(d: NDArray[np.floating], full: float, zero: float) -> NDArray[np.float64]:
    """1 for ``d <= full``, 0 for ``d >= zero``, smoothstep in between (C1, monotone)."""
    if not zero > full:
        raise ValueError("need zero > full")
    x = np.clip((np.asarray(d, dtype=np.float64) - full) / (zero - full), 0.0, 1.0)
    return 1.0 - x * x * (3.0 - 2.0 * x)


def oh_sticks(o: NDArray, h: NDArray, full: float, zero: float
              ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
    """Sticks ``(o_idx, h_idx, strength)`` for every displayed O-H pair closer than ``zero``.

    Distances are taken between *drawn* positions: bonded atoms are drawn at their
    minimum-image distance, so a drawn pair closer than ``zero`` is a real one.
    """
    d = np.linalg.norm(h[None, :, :] - o[:, None, :], axis=-1)        # (nO, nH)
    oi, hi = np.nonzero(d < zero)
    return oi.astype(np.int64), hi.astype(np.int64), stick_strength(d[oi, hi], full, zero)


def surface_segments(a: NDArray, b: NDArray, r_a, r_b, r_tube
                     ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Visible part of tubes joining spheres at ``a`` (radius ``r_a``) and ``b`` (``r_b``).

    Returns ``(start, end, visible)``. Each end sits where the tube's rim meets the sphere,
    ``sqrt(R^2 - r_tube^2)`` from its centre, so no tube is drawn inside an atom: in a
    translucent molecule it would show through as crossed sticks. ``visible`` is False when
    the spheres leave no gap.
    """
    a, b = (np.asarray(x, dtype=np.float64).reshape(-1, 3) for x in (a, b))
    d = np.linalg.norm(b - a, axis=1)
    unit = (b - a) / np.where(d > 0, d, 1.0)[:, None]
    in_a, in_b = (np.broadcast_to(np.sqrt(np.maximum(np.square(r) - np.square(r_tube), 0.0)),
                                  d.shape) for r in (r_a, r_b))
    return a + in_a[:, None] * unit, b - in_b[:, None] * unit, d > in_a + in_b


def transfer_protons(scene: Scene, f: int) -> NDArray[np.int64]:
    """Displayed-H indices of the H-bonds between consecutive wire oxygens."""
    w = scene.wire_at(f)
    if w.size < 2:
        return np.empty(0, dtype=np.int64)
    links = set(zip(w[:-1].tolist(), w[1:].tolist()))
    hb = scene.hbonds_at(f)
    return np.array(sorted({int(h) for d, h, a in hb if (int(d), int(a)) in links}), dtype=np.int64)


def wire_hbond_mask(scene: Scene, f: int) -> NDArray[np.bool_]:
    """Which of the frame's H-bonds are wire links (donor -> acceptor along the wire)."""
    w = scene.wire_at(f)
    hb = scene.hbonds_at(f)
    links = set(zip(w[:-1].tolist(), w[1:].tolist())) if w.size >= 2 else set()
    return np.array([(int(d), int(a)) in links for d, _, a in hb], dtype=bool)


def hbond_opacity(geom: NDArray[np.floating], cutoff: float, criterion: str,
                  fade_dist: float, fade_angle: float) -> NDArray[np.float64]:
    """Opacity per H-bond: 1 well inside the criterion, linearly to 0 at its edges.

    ``geom`` rows: O-O, D-H...A angle, H-O_d...O_a angle (scenes before 2026-12-23 lack the
    last one); ``criterion`` = ``HBondConfig.tag`` says which angle has the edge."""
    geom = np.atleast_2d(np.asarray(geom, dtype=np.float64))
    if geom.size == 0:
        return np.empty(0)
    limit = float(criterion[3:])
    margin = geom[:, 1] - limit if criterion.startswith("dha") else limit - geom[:, 2]
    a = np.clip((cutoff - geom[:, 0]) / fade_dist, 0.0, 1.0) if fade_dist > 0 else 1.0
    b = np.clip(margin / fade_angle, 0.0, 1.0) if fade_angle > 0 else 1.0
    return np.asarray(a * b, dtype=np.float64) * np.ones(geom.shape[0])


def hbond_draw_opacity(scene: Scene, f: int, fade_dist: float, fade_angle: float
                       ) -> NDArray[np.float64]:
    """Opacity per H-bond of frame ``f``: faded at the criterion edges, wire links always 1."""
    alpha = hbond_opacity(scene.hbond_geom_at(f), float(scene.meta.get("hbond_cutoff_ang", 2.85)),
                          stored_hbond_criterion(scene.meta),
                          fade_dist, fade_angle)
    alpha[wire_hbond_mask(scene, f)] = 1.0
    return alpha


def camera_centres(scene: Scene, sigma_frames: float) -> NDArray[np.float64]:
    """Followed centre per frame: mean displayed oxygen, smoothed within each segment."""
    from scipy.ndimage import gaussian_filter1d

    raw = scene.o_pos.mean(axis=1)
    out = raw.copy()
    if sigma_frames <= 0:
        return out
    seg = scene.segment
    for s in np.unique(seg):
        idx = np.flatnonzero(seg == s)
        if idx.size > 1:
            out[idx] = gaussian_filter1d(raw[idx], sigma_frames, axis=0, mode="nearest")
    return out


def default_view(scene: Scene, centres: NDArray, view_angle: float, distance_factor: float,
                 fit_percentile: float = 100.0
                 ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Auto camera ``(offset, view_up)``: looking perpendicular to the wire's main axis.

    The wire axis is the principal axis of all wire oxygens (relative to the
    followed centre) over the clip; without a wire, of all displayed oxygens.
    The view direction is the display set's least-spread axis made
    perpendicular to it; ``view_up`` completes the frame, so the wire runs
    left-right. The distance fits ``fit_percentile`` % of the displayed-oxygen
    distances from the centre (all frames) into the view angle.
    """
    rel = scene.o_pos - centres[:, None, :]                       # (F, nO, 3)
    wire_pts = [rel[f, scene.wire_at(f)] for f in range(scene.n_frames) if scene.wire_at(f).size]
    all_pts = rel.reshape(-1, 3)
    pts = np.concatenate(wire_pts) if wire_pts else all_pts

    def axes(p):
        _, _, vt = np.linalg.svd(p - p.mean(axis=0), full_matrices=False)
        return vt
    axis = axes(pts)[0]
    view = axes(all_pts)[-1]
    view = view - axis * float(view @ axis)
    if np.linalg.norm(view) < 1e-8:                  # degenerate: any perpendicular
        view = np.cross(axis, [0.0, 0.0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0.0, 0.0])
    view /= np.linalg.norm(view)
    up = np.cross(view, axis)
    up /= np.linalg.norm(up)
    radius = float(np.percentile(np.linalg.norm(all_pts, axis=-1), fit_percentile)) + 1.0
    dist = distance_factor * radius / np.tan(np.radians(view_angle) / 2.0)
    return view * dist, up


def overlay_lines(scene: Scene, f: int, extras: bool = False, math: bool = False) -> list[str]:
    """Overlay text lines: time relative to recombination (fs), optionally wire length
    and ion separation. ``math=True`` gives matplotlib mathtext (for renderers that
    support it), otherwise plain ASCII."""
    from mdwater.viz import style
    dt_fs = float(scene.meta.get("timestep_ps", 0.0)) * 1000.0
    rec = scene.meta.get("recombination_frame")
    lines = []
    if rec is not None:
        t = f"{(int(scene.frame[f]) - int(rec)) * dt_fs:+.1f} fs"
        lines.append((r"$t - t_\mathrm{rec}$ = " if math else "t - t_rec = ") + t)
    else:
        lines.append(f"t = {int(scene.frame[f]) * dt_fs / 1000.0:.3f} ps")
    if f > 0 and scene.segment[f] != scene.segment[f - 1]:
        lines.append("(time jump)")
    if extras:
        w = scene.wire_at(f)
        lines.append(f"wire: {w.size} O" if w.size else "wire: none")
        if scene.h3o[f] >= 0 and scene.oh[f] >= 0:
            d = minimum_image(scene.o_pos[f, scene.oh[f]] - scene.o_pos[f, scene.h3o[f]],
                              scene.box[f])
            pair = f"{style.H3O}$\\cdots${style.OH}" if math else "H3O+...OH-"
            unit = style.ANG if math else "A"
            lines.append(f"d({pair}) = {np.linalg.norm(d):.2f} {unit} (min. image)")
    return lines


def overlay_text(scene: Scene, f: int, extras: bool = False) -> str:
    """Plain-text overlay (one string); see :func:`overlay_lines`."""
    return "\n".join(overlay_lines(scene, f, extras, math=False))


class LegendEntry(NamedTuple):
    label: str
    colour: str
    kind: str          # "atom" (dot), "hbond" (thin line) or "wire" (thick line)


def legend_entries(look, cutoff: float | None = None, math: bool = False) -> list[LegendEntry]:
    """The colour key, in the colours and mark types the frame is drawn with."""
    from mdwater.viz import style
    h3o, oh = (style.H3O, style.OH) if math else ("H3O+", "OH-")
    arrow = r"$\rightarrow$" if math else "->"
    unit = style.ANG if math else "A"
    hb = f"H-bond ({cutoff:.2f} {unit})" if cutoff else "H-bond"
    return [LegendEntry(h3o, look.h3o_color, "atom"), LegendEntry(oh, look.oh_color, "atom"),
            LegendEntry(f"wire ({h3o} {arrow} {oh})", look.wire_color, "wire"),
            LegendEntry("transferring H", look.proton_color, "atom"),
            LegendEntry(hb, look.hbond_color, "hbond"),
            LegendEntry("water O / H", look.o_color, "atom")]


def mesh_resolution(image_height_px: int, base: int = 24, ref_height: int = 1080,
                    cap: int = 96) -> int:
    """Sphere/tube polygon resolution for an image of this height.

    Silhouette facets stay about as many pixels long as at ``base`` for 1080 p, so
    print stills get round outlines while video stays fast.
    """
    return int(np.clip(round(base * image_height_px / ref_height), base, cap))


def overlay_font_px(font_size: int, image_height_px: int, ref_height: int = 1080) -> int:
    """Overlay font size in pixels: ``font_size`` is given for 1080 p and scales with the
    image height, so text keeps its share of the image in print stills."""
    return max(8, int(round(font_size * image_height_px / ref_height)))


def parallel_scale(offset: NDArray[np.floating], view_angle: float) -> float:
    """Orthographic half-height (A) that frames what the perspective view shows at
    the focal point: ``|offset| * tan(view_angle / 2)``."""
    return float(np.linalg.norm(offset) * np.tan(np.radians(view_angle) / 2.0))


def crop_box(img: NDArray, background: tuple | None, margin_px: int = 0,
             tol: int = 3) -> tuple[int, int, int, int] | None:
    """Rows/columns ``(r0, r1, c0, c1)`` of the drawn content plus a margin.

    ``background`` is the RGB of the background, or ``None`` for a transparent image
    (content = alpha > 0). ``None`` is returned for an empty image.
    """
    img = np.asarray(img)
    if background is None:
        mask = img[..., 3] > 0
    else:
        diff = np.abs(img[..., :3].astype(np.int16) - np.asarray(background, np.int16)[None, None])
        mask = diff.max(axis=-1) > tol
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if rows.size == 0:
        return None
    h, w = mask.shape
    return (max(0, rows[0] - margin_px), min(h, rows[-1] + 1 + margin_px),
            max(0, cols[0] - margin_px), min(w, cols[-1] + 1 + margin_px))


def video_frames(n_frames: int, stride: int) -> NDArray[np.int64]:
    """Scene frame indices that go into a video: every ``stride``-th, always the last."""
    idx = np.arange(0, n_frames, max(1, int(stride)))
    if idx.size == 0 or idx[-1] != n_frames - 1:
        idx = np.append(idx, n_frames - 1)
    return idx.astype(np.int64)


def pending_frames(frames_dir, indices) -> list[int]:
    """Video frame numbers whose PNG is not on disk yet (resume support)."""
    from pathlib import Path
    d = Path(frames_dir)
    return [k for k in range(len(indices)) if not (d / f"frame_{k:05d}.png").exists()]
