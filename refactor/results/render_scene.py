"""Render a scene file (from ``results/build_scene.py``) to PNG or MP4 with PyVista.

    # snapshot of one frame (default: last frame before recombination)
    python -m results.render_scene --scene scenes/run0_clip --png out/run0.png
    python -m results.render_scene --scene scenes/run0_clip --png out/run0.png --time-fs -50
    # video of the whole clip (frames kept in <mp4 stem>_frames/, resumable)
    python -m results.render_scene --scene scenes/run0_clip --mp4 out/run0.mp4
    # choose the camera interactively; the view is saved into the render config
    python -m results.render_scene --scene scenes/run0_clip --pick-camera --config render.json

Each output gets a ``<output>.render.json`` next to it: the render config, the
scene metadata and the drawing conventions a caption has to state.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mdwater.config import stored_hbond_criterion
from mdwater.viz.render_config import RenderConfig
from mdwater.viz.scene import load_scene

CAPTION_NOTES = [
    "O-H sticks: radius full below {oh_full} A, zero above {oh_zero} A, smooth in between "
    "(drawing convention, not a bond order); ion colours follow the tracked identity.",
    "H-bonds drawn with the hop-ready criterion O-O <= {cutoff} A, angle {angle}, so many ordinary "
    "liquid H-bonds are not shown; opacity fades at the criterion's edges (geometry, not energy).",
    "Wire: directed donor->acceptor path H3O+ -> OH-; its H atoms (transferring protons) in gold.",
    "Stored frames only, no interpolation; the camera follows the smoothed centre of the "
    "displayed oxygens; the atoms are not smoothed.",
]


def _pick_frame(scene, args) -> int:
    if args.frame is not None:
        hits = np.flatnonzero(scene.frame == args.frame)
        if not hits.size:
            raise SystemExit(f"frame {args.frame} is not in the scene "
                             f"({scene.frame[0]}..{scene.frame[-1]})")
        return int(hits[0])
    rec = scene.meta.get("recombination_frame")
    if args.time_fs is not None:
        if rec is None:
            raise SystemExit("--time-fs needs a scene with a recombination frame")
        dt_fs = float(scene.meta["timestep_ps"]) * 1000.0
        f = int(np.argmin(np.abs((scene.frame - rec) * dt_fs - args.time_fs)))
        print(f"--time-fs {args.time_fs} -> frame {scene.frame[f]} "
              f"(t - t_rec = {(scene.frame[f] - rec) * dt_fs:+.1f} fs)")
        return f
    if rec is not None and (scene.frame < rec).any():
        return int(np.flatnonzero(scene.frame < rec)[-1])
    return 0


def _provenance(out: Path, scene, cfg: RenderConfig, extra: dict) -> None:
    look = cfg.look
    notes = [n.format(oh_full=look.oh_full, oh_zero=look.oh_zero,
                      cutoff=scene.meta.get("hbond_cutoff_ang"),
                      angle=stored_hbond_criterion(scene.meta)) for n in CAPTION_NOTES]
    data = {"render_config": cfg.to_dict(), "scene_meta": scene.meta,
            "caption_notes": notes, **extra}
    Path(str(out) + ".render.json").write_text(json.dumps(data, indent=2, default=str))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scene", type=Path, required=True, help="scene stem or .npz")
    p.add_argument("--config", type=Path, default=None, help="render config JSON (optional)")
    p.add_argument("--png", type=Path, default=None)
    p.add_argument("--mp4", type=Path, default=None)
    p.add_argument("--pick-camera", action="store_true")
    p.add_argument("--frame", type=int, default=None, help="global frame number")
    p.add_argument("--time-fs", type=float, default=None, help="time relative to recombination")
    p.add_argument("--overlay", action="store_true", help="time label on the snapshot too")
    p.add_argument("--stride", type=int, default=None, help="override output.frame_stride")
    args = p.parse_args()
    if not (args.png or args.mp4 or args.pick_camera):
        p.error("give --png, --mp4 and/or --pick-camera")
    if args.config is not None and not args.config.exists() and not args.pick_camera:
        p.error(f"--config {args.config} does not exist (only --pick-camera creates a new one)")

    from mdwater.viz.backends import pyvista as backend
    backend.quiet_vtk()

    scene = load_scene(args.scene)
    cfg = RenderConfig.load(args.config)
    if args.stride:
        cfg.output.frame_stride = args.stride
    f = _pick_frame(scene, args)

    if args.pick_camera:
        cfg = backend.pick_camera(scene, f, cfg)
        target = args.config or Path(str(args.scene).replace(".npz", "") + ".render_config.json")
        cfg.save(target)
        print(f"camera saved to {target}")
    if args.png:
        backend.render_snapshot(scene, f, cfg, args.png, overlay=args.overlay)
        from PIL import Image
        with Image.open(args.png) as im:
            w_px, h_px = im.size
        dpi = cfg.output.snapshot_dpi
        _provenance(args.png, scene, cfg, {"frame": int(scene.frame[f]),
                                           "size_px": [w_px, h_px],
                                           "size_in_at_dpi": [round(w_px / dpi, 3), round(h_px / dpi, 3)]})
        print(f"wrote {args.png} (frame {scene.frame[f]}, {w_px} x {h_px} px = "
              f"{w_px / dpi:.2f} x {h_px / dpi:.2f} in at {dpi} dpi)")
    if args.mp4:
        frames_dir = args.mp4.with_name(args.mp4.stem + "_frames")
        backend.render_clip(scene, cfg, frames_dir, args.mp4)
        _provenance(args.mp4, scene, cfg, {"frames_dir": str(frames_dir)})
        print(f"wrote {args.mp4}")


if __name__ == "__main__":
    main()
