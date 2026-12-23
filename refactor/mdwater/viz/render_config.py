"""Render configuration: look, camera and output size, kept apart from the scene.

One scene can be rendered in several looks, and a camera chosen interactively in
PyVista is stored here so that the same view can be reused. Saved as plain JSON. Colours default to the reserved 2D palette
(``viz.style.COLORS``) so 3D and 2D figures agree.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from mdwater import constants
from mdwater.viz.style import COLORS


@dataclass
class Look:
    background: str = "white"            # colour, or "transparent" (PNG alpha)
    vdw_scale: float = 0.30              # atom radius = scale * Bondi vdW radius
    o_radius: float = constants.VDW_RADIUS_O_ANGSTROM
    h_radius: float = constants.VDW_RADIUS_H_ANGSTROM
    o_color: str = "#C0392B"             # ordinary water oxygen (VIZ_SPEC §6.6: red)
    h_color: str = "#F4F4F4"             # ordinary hydrogen (white)
    h3o_color: str = COLORS["h3o"]
    oh_color: str = COLORS["oh"]
    wire_color: str = COLORS["wire"]
    proton_color: str = COLORS["proton"]
    hbond_color: str = "#8C8C8C"
    shell_opacity: tuple = (1.0, 0.65, 0.4)    # by shell; the last value repeats (one layer:
                                               # back faces are not drawn)
    halo_scale: float = 2.0              # ion halo radius / ion oxygen radius
    halo_opacity: float = 0.25
    stick_radius: float = 0.11           # O-H stick at full strength, Angstrom
    oh_full: float = 1.10                # stick full below this O-H distance (D11)
    oh_zero: float = 1.45                # ... and absent above this one
    hbond_radius: float = 0.035
    wire_radius: float = 0.13
    hbond_fade_dist: float = 0.15        # opacity ramps to 0 over the last 0.15 A ...
    hbond_fade_angle: float = 5.0        # ... and the last 5 deg of the criterion
    ssao: bool = False                   # screen-space AO; off: it darkens atoms inside the
                                         # translucent ion halos (crescent artefact)
    specular: float = 0.0                # matte


@dataclass
class Camera:
    offset: list | None = None           # camera position minus followed centre (A); None = auto
    view_up: list | None = None
    view_angle: float = 30.0             # degrees
    smoothing_frames: float = 40.0       # Gaussian sigma of the centre, frames (camera only)
    distance_factor: float = 0.95        # auto camera: margin around the display set
    fit_percentile: float = 95.0         # auto camera fits this share of displayed oxygens
    projection: str = "perspective"      # or "orthographic": equal lengths look equal at any depth

    def __post_init__(self):
        if self.projection not in ("perspective", "orthographic"):
            raise ValueError(f"camera.projection must be 'perspective' or 'orthographic', "
                             f"not {self.projection!r}")


@dataclass
class Output:
    snapshot_width_in: float = 6.5
    snapshot_dpi: int = 300
    snapshot_aspect: float = 0.75        # height / width (before trimming)
    snapshot_trim: bool = True           # crop stills to the drawing + margin, re-rendered so
                                         # the trimmed width is still width_in x dpi pixels
    snapshot_margin_in: float = 0.05
    mesh_resolution: int | None = None   # sphere/tube polygons; None = from the image height
    video_size: tuple = (1920, 1080)
    fps: int = 30
    frame_stride: int = 1                # every n-th stored frame into the video
    overlay: bool = True                 # time to recombination on video frames
    overlay_extras: bool = False         # + wire length and ion separation
    legend: bool = True                  # colour key under the overlay text
    font_size: int = 22                  # pixels at 1080 p; scales with image height


@dataclass
class RenderConfig:
    look: Look = field(default_factory=Look)
    camera: Camera = field(default_factory=Camera)
    output: Output = field(default_factory=Output)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RenderConfig":
        def make(kind, values):
            known = {f.name: f for f in fields(kind)}
            unknown = set(values) - set(known)
            if unknown:
                raise ValueError(f"unknown {kind.__name__} keys: {sorted(unknown)}")
            vals = {k: (tuple(v) if isinstance(getattr(kind(), k), tuple) else v)
                    for k, v in values.items()}
            return kind(**vals)
        return cls(look=make(Look, d.get("look", {})), camera=make(Camera, d.get("camera", {})),
                   output=make(Output, d.get("output", {})))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    @classmethod
    def load(cls, path: str | Path | None) -> "RenderConfig":
        if path is None or not Path(path).exists():
            return cls()
        return cls.from_dict(json.loads(Path(path).read_text()))
