"""Scene: everything a 3D renderer needs to draw stored frames (VIZ_SPEC §5-§7).

A scene is a fixed set of displayed atoms with drawing positions per frame, the
H-bonds among them, the directed H3O+ -> OH- wire and the ion highlights. It is
written as ``<name>.npz`` (plain arrays, no pickles) plus ``<name>.json``
(metadata); renderers read only these files, so one scene can be drawn by
PyVista and by Blender alike. Style, camera and resolution are *not* part of a
scene.

This module takes arrays and returns a :class:`Scene`; it never opens a
trajectory and never computes H-bonds (that is ``results/build_scene.py``).
Ion identity always comes from the tracked ``ion_trace.npz`` series (D4): the
scene never re-identifies ions.

Drawing positions (§6.1). The stored positions are wrapped into the box. In the
first frame of each segment the displayed atoms are placed as one connected
cluster: the wire link by link, then along H-bonds, then each remaining oxygen
next to its nearest placed oxygen, each H next to its owner oxygen -- every step
a minimum-image step. Every later frame places each atom by minimum image
relative to its own previous drawn position, with that frame's box (NPT). So for
every atom and frame, drawn - stored is an integer multiple of the frame's box
length on each axis, and no atom moves more than half a box between two drawn
frames of one segment. Segments (episodes joined by hard cuts) are placed
independently. A drawn distance between atoms that are not bonded can exceed
the minimum-image distance; labels must say which one they show.
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from mdwater.observables.hbond import HBond
from mdwater.observables.hbond_network import connecting_wire
from mdwater.pbc import minimum_image

SCENE_FORMAT_VERSION = 1
DISPLAY_SET_RULE = ("shell 0: every oxygen that is H3O+, OH- or on the wire in any frame of the "
                    "clip; shell k: oxygens H-bonded to shell k-1 in any frame; H: every H "
                    "owned (nearest O) by a displayed oxygen in any frame")

_ARRAYS = ("o_pos", "h_pos", "o_src", "h_src", "box", "frame", "h3o", "oh", "hbonds",
           "hbond_offsets", "hbond_geom", "wire", "wire_offsets", "segment", "shell")


# ---------------------------------------------------------------------------
# Scene container and file format
# ---------------------------------------------------------------------------
@dataclass
class Scene:
    """Displayed atoms, drawing positions and per-frame topology of one clip.

    F frames, nO / nH displayed oxygens / hydrogens. Atom indices in ``h3o``,
    ``oh``, ``hbonds`` and ``wire`` index the displayed arrays; ``o_src`` /
    ``h_src`` map them back to per-species indices of the trajectory.
    """
    o_pos: NDArray[np.float64]          # (F, nO, 3) drawing positions, Angstrom
    h_pos: NDArray[np.float64]          # (F, nH, 3)
    o_src: NDArray[np.int64]            # (nO,) per-species source index
    h_src: NDArray[np.int64]            # (nH,)
    box: NDArray[np.float64]            # (F, 3) per-frame box lengths
    frame: NDArray[np.int64]            # (F,) global frame number
    h3o: NDArray[np.int64]              # (F,) displayed-oxygen index, -1 = absent
    oh: NDArray[np.int64]               # (F,)
    hbonds: NDArray[np.int64]           # (B, 3) donor O, H, acceptor O
    hbond_offsets: NDArray[np.int64]    # (F+1,)
    hbond_geom: NDArray[np.float64]     # (B, 3) O-O (A), D-H...A, H-O_d...O_a (deg)
    wire: NDArray[np.int64]             # (W,) ordered oxygens H3O+ -> OH-
    wire_offsets: NDArray[np.int64]     # (F+1,)
    segment: NDArray[np.int64]          # (F,) segment (episode) number; cuts between
    shell: NDArray[np.int64]            # (nO,) 0 = ion/wire, k = k-th H-bond shell
    meta: dict = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        return int(self.frame.size)

    def hbonds_at(self, f: int) -> NDArray[np.int64]:
        return self.hbonds[self.hbond_offsets[f]:self.hbond_offsets[f + 1]]

    def hbond_geom_at(self, f: int) -> NDArray[np.float64]:
        return self.hbond_geom[self.hbond_offsets[f]:self.hbond_offsets[f + 1]]

    def wire_at(self, f: int) -> NDArray[np.int64]:
        return self.wire[self.wire_offsets[f]:self.wire_offsets[f + 1]]


def save_scene(scene: Scene, path: str | Path) -> tuple[Path, Path]:
    """Write ``<path>.npz`` and ``<path>.json``; returns both paths."""
    path = Path(path)
    npz, js = path.with_suffix(".npz"), path.with_suffix(".json")
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, **{k: getattr(scene, k) for k in _ARRAYS})
    meta = dict(scene.meta)
    meta.setdefault("format_version", SCENE_FORMAT_VERSION)
    js.write_text(json.dumps(meta, indent=2, default=_json_default))
    return npz, js


def load_scene(path: str | Path) -> Scene:
    """Read a scene written by :func:`save_scene` (either file name or the stem)."""
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta.get("format_version") != SCENE_FORMAT_VERSION:
        raise ValueError(f"{path}: scene format {meta.get('format_version')!r}, "
                         f"this reader understands {SCENE_FORMAT_VERSION}")
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as z:
        arrays = {k: z[k] for k in _ARRAYS}
    return Scene(**arrays, meta=meta)


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# ---------------------------------------------------------------------------
# Ion trace
# ---------------------------------------------------------------------------
def load_ion_trace(path: str | Path) -> dict[str, np.ndarray]:
    """Read ``ion_trace.npz``; reject traces that were not continuously tracked.

    Older traces stored the lowest-index ion per frame, which is not the same
    ion from frame to frame (FINDINGS F22): a scene built on them would
    highlight the wrong molecule, so they are refused rather than drawn.
    """
    with np.load(path, allow_pickle=False) as z:
        tr = {k: z[k] for k in z.files}
    tracking = str(tr.get("tracking", "")) if "tracking" in tr else None
    if tracking != "continuous":
        raise ValueError(f"{path}: tracking={tracking!r}; scenes need a trace written with "
                         "tracking='continuous' (re-run run_full_analysis)")
    return tr


def ions_at(trace: Mapping[str, np.ndarray], frames: NDArray[np.integer]
            ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Tracked (H3O+, OH-) source oxygen per global frame; -1 where absent.

    The trace ends at the recombination frame, so every later frame (and any
    frame before 0) has no ions. Gaps are never filled.
    """
    frames = np.asarray(frames, dtype=np.int64)
    h3o_all, oh_all = trace["first_h3o"], trace["first_oh"]
    inside = (frames >= 0) & (frames < h3o_all.size)
    h3o = np.full(frames.size, -1, dtype=np.int64)
    oh = np.full(frames.size, -1, dtype=np.int64)
    h3o[inside] = h3o_all[frames[inside]]
    oh[inside] = oh_all[frames[inside]]
    return h3o, oh


def frame_wire(bonds: Sequence[HBond], h3o_src: int, oh_src: int) -> list[int] | None:
    """The directed H3O+ -> OH- wire of one frame (F2), ``None`` unless both ions exist.

    Frames after recombination (no ions in the trace) therefore never have a wire.
    """
    if h3o_src < 0 or oh_src < 0:
        return None
    return connecting_wire(bonds, int(h3o_src), int(oh_src), directed=True)


# ---------------------------------------------------------------------------
# Clip window (VIZ_SPEC §7.2)
# ---------------------------------------------------------------------------
def complete_episodes(episodes: Sequence[tuple[int, int]], range_start: int,
                      gap_merge: int) -> list[tuple[int, int]]:
    """Episodes (local ``[start, end)`` in a series starting at global ``range_start``)
    that cannot be truncated by an unseen earlier wire frame.

    An earlier wire frame would merge into an episode if at most ``gap_merge``
    absent frames separate them, so the first episode is complete only if at
    least ``gap_merge + 1`` computed frames precede it -- or the series starts at
    frame 0.
    """
    if range_start == 0:
        return list(episodes)
    return [e for e in episodes if e[0] >= gap_merge + 1]


def clip_segments(episodes: Sequence[tuple[int, int]], n: int, *, pad: int,
                  recomb_frame: int, frames_after: int) -> list[tuple[int, int]]:
    """Global ``[start, end)`` segments of a clip over the last ``n`` episodes.

    Each episode is padded by ``pad`` frames on both sides; the last segment runs
    on to ``recomb_frame + frames_after`` (D8). Segments that touch or overlap
    are joined; the rest are separated by hard cuts (D14). ``episodes`` are in
    global frames and time order. Raises if fewer than ``n`` exist.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    if len(episodes) < n:
        raise ValueError(f"asked for the last {n} wire episodes, found {len(episodes)}")
    chosen = list(episodes)[-n:]
    segs = [[max(0, s - pad), e + pad] for s, e in chosen]
    segs[-1][1] = max(segs[-1][1], recomb_frame + frames_after)
    joined: list[list[int]] = [segs[0]]
    for s, e in segs[1:]:
        if s <= joined[-1][1]:
            joined[-1][1] = max(joined[-1][1], e)
        else:
            joined.append([s, e])
    return [(int(s), int(e)) for s, e in joined]


# ---------------------------------------------------------------------------
# Displayed atoms (VIZ_SPEC §6.2)
# ---------------------------------------------------------------------------
def select_display_set(h3o_src: NDArray[np.integer], oh_src: NDArray[np.integer],
                       wires: Sequence[Sequence[int] | None],
                       bonds: Sequence[Sequence[HBond]],
                       h_to_o: NDArray[np.integer], *, shells: int = 1
                       ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Fixed atom set of a clip: ``(o_src, shell, h_src)``.

    Shell 0 is every oxygen that hosts H3O+ or OH- or lies on the wire in any
    frame; shell k adds oxygens H-bonded (either direction, any frame) to shell
    k-1. H atoms: every H whose nearest oxygen is displayed in any frame. Indices
    are per-species source indices, oxygens sorted by (shell, index).
    """
    core = {int(i) for i in np.concatenate([np.asarray(h3o_src), np.asarray(oh_src)]) if i >= 0}
    for w in wires:
        if w is not None:
            core.update(int(i) for i in w)
    if not core:
        raise ValueError("no ion and no wire in any frame: nothing to centre the scene on")
    nbrs: dict[int, set[int]] = {}
    for frame_bonds in bonds:
        for b in frame_bonds:
            nbrs.setdefault(b.donor_o_idx, set()).add(b.acceptor_o_idx)
            nbrs.setdefault(b.acceptor_o_idx, set()).add(b.donor_o_idx)
    shell_of = {i: 0 for i in core}
    frontier = set(core)
    for k in range(1, shells + 1):
        nxt = {j for i in frontier for j in nbrs.get(i, ())} - shell_of.keys()
        for j in nxt:
            shell_of[j] = k
        frontier = nxt
    o_src = np.array(sorted(shell_of, key=lambda i: (shell_of[i], i)), dtype=np.int64)
    shell = np.array([shell_of[i] for i in o_src], dtype=np.int64)
    h_src = np.flatnonzero(np.isin(np.asarray(h_to_o), o_src).any(axis=0)).astype(np.int64)
    return o_src, shell, h_src


# ---------------------------------------------------------------------------
# Drawing positions (VIZ_SPEC §6.1)
# ---------------------------------------------------------------------------
def _image_near(x: NDArray, ref: NDArray, box: NDArray) -> NDArray:
    """The periodic image of ``x`` closest to ``ref`` (x shifted by whole boxes)."""
    return x - box * np.round((x - ref) / box)


def _seed_frame(o: NDArray, h: NDArray, box: NDArray, wire: Sequence[int],
                anchors: Sequence[int], bond_pairs: NDArray, h_owner: NDArray
                ) -> tuple[NDArray, NDArray]:
    """Place one frame's displayed atoms as a connected cluster (first frame rule)."""
    nO = o.shape[0]
    drawn = np.full_like(o, np.nan)
    placed = np.zeros(nO, dtype=bool)
    adj: list[list[int]] = [[] for _ in range(nO)]
    for a, b in bond_pairs:
        adj[a].append(b)
        adj[b].append(a)

    first = next((int(i) for i in list(wire) + list(anchors) if i >= 0), 0)
    drawn[first] = o[first]
    placed[first] = True
    queue: deque[int] = deque([first])
    for prev, cur in zip(wire[:-1], wire[1:]):           # wire link by link
        if not placed[cur]:
            drawn[cur] = _image_near(o[cur], drawn[prev], box)
            placed[cur] = True
            queue.append(cur)
    queue.extend(int(i) for i in wire if int(i) != first)
    while not placed.all():
        while queue:                                      # along H-bonds
            i = queue.popleft()
            for j in adj[i]:
                if not placed[j]:
                    drawn[j] = _image_near(o[j], drawn[i], box)
                    placed[j] = True
                    queue.append(j)
        if placed.all():
            break
        # No H-bond to the placed cluster in this frame: nearest placed oxygen.
        un, pl = np.flatnonzero(~placed), np.flatnonzero(placed)
        d = np.linalg.norm(minimum_image(o[un][:, None, :] - drawn[pl][None, :, :], box), axis=-1)
        u, p = np.unravel_index(np.argmin(d), d.shape)
        j, i = int(un[u]), int(pl[p])
        drawn[j] = _image_near(o[j], drawn[i], box)
        placed[j] = True
        queue.append(j)

    h_drawn = np.empty_like(h)
    for k in range(h.shape[0]):
        owner = int(h_owner[k])
        if owner < 0:            # owned by an undisplayed oxygen in this frame
            owner = int(np.argmin(np.linalg.norm(minimum_image(drawn - h[k], box), axis=-1)))
        h_drawn[k] = _image_near(h[k], drawn[owner], box)
    return drawn, h_drawn


def place_atoms(o_stored: NDArray[np.floating], h_stored: NDArray[np.floating],
                box: NDArray[np.floating], segment: NDArray[np.integer], *,
                wires: Sequence[Sequence[int]], anchors: NDArray[np.integer],
                bond_pairs: Sequence[NDArray[np.integer]], h_owner: NDArray[np.integer]
                ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Drawing positions for displayed atoms (all indices are display indices).

    ``o_stored`` (F, nO, 3) / ``h_stored`` (F, nH, 3) wrapped positions,
    ``box`` (F, 3), ``segment`` (F,). Per frame: ``wires[f]`` ordered wire,
    ``anchors[f]`` ion oxygens to seed from when there is no wire (-1 = none),
    ``bond_pairs[f]`` (B, 2) donor/acceptor pairs, ``h_owner[f]`` (nH,) owner
    oxygen or -1 if the owner is not displayed. See the module docstring.
    """
    o_stored = np.asarray(o_stored, dtype=np.float64)
    h_stored = np.asarray(h_stored, dtype=np.float64)
    box = np.asarray(box, dtype=np.float64)
    F = o_stored.shape[0]
    o_out = np.empty_like(o_stored)
    h_out = np.empty_like(h_stored)
    for f in range(F):
        b = box[f]
        if f == 0 or segment[f] != segment[f - 1]:
            o_out[f], h_out[f] = _seed_frame(o_stored[f], h_stored[f], b, list(wires[f]),
                                             list(np.atleast_1d(anchors[f])),
                                             np.asarray(bond_pairs[f]).reshape(-1, 2),
                                             np.asarray(h_owner[f]))
        else:
            o_out[f] = _image_near(o_stored[f], o_out[f - 1], b)
            h_out[f] = _image_near(h_stored[f], h_out[f - 1], b)
    return o_out, h_out


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
def _ragged(per_frame: Sequence[np.ndarray], width: int | None, dtype) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.zeros(len(per_frame) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(x) for x in per_frame])
    shape = (int(offsets[-1]),) if width is None else (int(offsets[-1]), width)
    flat = (np.concatenate([np.asarray(x, dtype=dtype).reshape((-1,) + shape[1:])
                            for x in per_frame]) if offsets[-1] else np.empty(shape, dtype=dtype))
    return flat.astype(dtype), offsets


def build_scene(o_all: NDArray[np.floating], h_all: NDArray[np.floating],
                h_to_o: NDArray[np.integer], box: NDArray[np.floating],
                frame: NDArray[np.integer], segment: NDArray[np.integer],
                h3o_src: NDArray[np.integer], oh_src: NDArray[np.integer],
                bonds: Sequence[Sequence[HBond]], wires: Sequence[Sequence[int] | None],
                *, shells: int = 1, o_src: NDArray[np.integer] | None = None,
                shell: NDArray[np.integer] | None = None, keep_wrapped: bool = False,
                meta: Mapping | None = None) -> Scene:
    """Assemble a :class:`Scene` from full per-frame arrays (source indices).

    ``o_all`` (F, nO_total, 3), ``h_all`` (F, nH_total, 3), ``h_to_o`` (F,
    nH_total) nearest-O owner, ``box`` (F, 3), ``frame`` / ``segment`` (F,),
    ``h3o_src`` / ``oh_src`` (F,) tracked ion oxygens (-1 = absent), ``bonds[f]``
    the frame's H-bonds and ``wires[f]`` its directed wire (``None`` = none), all
    in source indices. Pass ``o_src`` / ``shell`` to override the display set
    (snapshots); otherwise :func:`select_display_set` chooses it.
    ``keep_wrapped=True`` (whole-box snapshot) leaves oxygens at their stored,
    wrapped positions and only places each H next to its owner oxygen.
    """
    F = len(frame)
    h_to_o = np.asarray(h_to_o, dtype=np.int64)
    if o_src is None:
        o_src, shell, h_src = select_display_set(h3o_src, oh_src, wires, bonds, h_to_o,
                                                 shells=shells)
    else:
        o_src = np.asarray(o_src, dtype=np.int64)
        shell = np.zeros(o_src.size, dtype=np.int64) if shell is None else np.asarray(shell)
        h_src = np.flatnonzero(np.isin(h_to_o, o_src).any(axis=0)).astype(np.int64)
    o_map = np.full(o_all.shape[1], -1, dtype=np.int64)
    o_map[o_src] = np.arange(o_src.size)
    h_map = np.full(h_all.shape[1], -1, dtype=np.int64)
    h_map[h_src] = np.arange(h_src.size)

    def disp(i: int) -> int:
        return int(o_map[i]) if i >= 0 else -1

    h3o = np.array([disp(int(i)) for i in h3o_src], dtype=np.int64)
    oh = np.array([disp(int(i)) for i in oh_src], dtype=np.int64)
    hb_rows, hb_geom, wire_rows, pairs = [], [], [], []
    for f in range(F):
        rows, geom = [], []
        for b in bonds[f]:
            d, h, a = o_map[b.donor_o_idx], h_map[b.hydrogen_idx], o_map[b.acceptor_o_idx]
            if d >= 0 and h >= 0 and a >= 0:
                rows.append((d, h, a))
                geom.append((b.oo_distance, b.dha_angle_deg, b.hoo_angle_deg))
        hb_rows.append(np.asarray(rows, dtype=np.int64).reshape(-1, 3))
        hb_geom.append(np.asarray(geom, dtype=np.float64).reshape(-1, 3))
        pairs.append(hb_rows[-1][:, [0, 2]])
        w = [] if wires[f] is None else [int(o_map[i]) for i in wires[f]]
        if any(i < 0 for i in w):
            raise ValueError(f"frame {frame[f]}: wire oxygen outside the display set")
        wire_rows.append(np.asarray(w, dtype=np.int64))

    o_stored = np.asarray(o_all, dtype=np.float64)[:, o_src]
    h_stored = np.asarray(h_all, dtype=np.float64)[:, h_src]
    h_owner = o_map[h_to_o[:, h_src]]
    anchors = np.stack([h3o, oh], axis=1)
    if keep_wrapped:
        if (h_owner < 0).any():
            raise ValueError("keep_wrapped needs every displayed H's owner displayed")
        o_pos = o_stored
        owner_pos = np.take_along_axis(o_stored, h_owner[..., None], axis=1)
        h_pos = _image_near(h_stored, owner_pos, np.asarray(box, dtype=np.float64)[:, None, :])
    else:
        o_pos, h_pos = place_atoms(o_stored, h_stored, box, np.asarray(segment),
                                   wires=wire_rows, anchors=anchors, bond_pairs=pairs,
                                   h_owner=h_owner)
    hbonds, hb_off = _ragged(hb_rows, 3, np.int64)
    geom, _ = _ragged(hb_geom, 3, np.float64)
    wire, w_off = _ragged(wire_rows, None, np.int64)
    m = {"format_version": SCENE_FORMAT_VERSION,
         "units": {"length": "angstrom", "time": "ps", "angle": "degree"},
         "display_set_rule": DISPLAY_SET_RULE, "shells": int(shells)}
    m.update(meta or {})
    return Scene(o_pos=o_pos, h_pos=h_pos, o_src=o_src, h_src=h_src,
                 box=np.asarray(box, dtype=np.float64), frame=np.asarray(frame, dtype=np.int64),
                 h3o=h3o, oh=oh, hbonds=hbonds, hbond_offsets=hb_off, hbond_geom=geom,
                 wire=wire, wire_offsets=w_off, segment=np.asarray(segment, dtype=np.int64),
                 shell=np.asarray(shell, dtype=np.int64), meta=m)


def snapshot_display_set(centre_o: int, bonds: Sequence[HBond], *, shells: int = 1
                         ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Display set for a snapshot around one oxygen: ``(o_src, shell)``."""
    o_src, shell, _ = select_display_set(np.array([centre_o]), np.array([-1]), [None],
                                         [bonds], np.zeros((1, 0), dtype=np.int64),
                                         shells=shells)
    return o_src, shell
