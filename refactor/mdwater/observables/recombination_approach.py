"""Who closes the gap before recombination: H3O+ or OH-, by hop or by drift.

Two observables, both from the tracked ion pivots of ``ion_trace.npz``
(``IonTrajectory.track_continuous`` series) -- no trajectory access:

``closure_split``
    The change of the ion-ion distance over a window, split exactly into four
    channels: H3O+ hop, H3O+ vehicular, OH- hop, OH- vehicular. Per frame step
    both ions move at once, so "which ion changed d" is order dependent. The
    split uses the two-player Shapley value (the mean of "this ion moves first"
    and "this ion moves second"):

        phi_H = 1/2 [ (d10 - d00) + (d11 - d01) ]
        phi_O = 1/2 [ (d01 - d00) + (d11 - d10) ]

    with d00 the old distance, d10 / d01 the distance after only H3O+ / only
    OH- moved, d11 the new distance. phi_H + phi_O = d11 - d00 exactly, so the
    four cumulative channels sum to d(t) - d(t0) with no remainder; an ion that
    does not move gets exactly zero. Each ion's share is booked as hop or
    vehicular with the retro step labels (``hop_step_labels``), as in the MSD
    decomposition.

``hop_events``
    Every committed hop of one ion with the ion-ion distance just before it and
    the distance after the ion's own relocation (partner held fixed), so the
    "toward / away" classification isolates the hop. For an isotropic hop of
    length l at distance d the probability to land closer is
    ``isotropic_toward_probability`` = (1 - l/2d)/2 (< 1/2: a sphere around the
    ion is mostly farther from the partner) -- the null against which a
    directional bias is judged.

``committor_by_minimum``
    Point of no return of the approach: over wire episodes (or any approach
    segments) with a progress coordinate (fewest wire links, closest ion
    distance), p(x) = P(the episode ends in recombination | it got to <= x),
    pooled over runs with a delete-one-run jackknife. A sharp rise towards 1
    marks a capture radius.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from mdwater.observables.hbond_network import (
    committed_identity,
    committed_identity_flags,
    hop_step_labels,
)
from mdwater.pbc import minimum_image
from mdwater.stats import jackknife_ratio


def step_hop_labels(ion_o_index_series: NDArray[np.integer],
                    min_residence: int) -> NDArray[np.bool_]:
    """Retro hop label of every step ``i-1 -> i`` of a whole ion series.

    Element ``i`` labels the step into frame ``i`` (element 0 is False). Steps
    touching an absent frame (-1) are False. Labels are computed per contiguous
    ion-present segment, exactly as ``proton_jump_analysis`` does, so slicing
    the result afterwards keeps the retroactive context.
    """
    idx = np.asarray(ion_o_index_series, dtype=np.int64)
    committed = committed_identity(idx, min_residence)
    out = np.zeros(idx.size, dtype=bool)
    present = committed >= 0
    t, T = 0, idx.size
    while t < T:
        if not present[t]:
            t += 1
            continue
        a = t
        while t < T and present[t]:
            t += 1
        out[a:t] = hop_step_labels(committed[a:t], idx[a:t])
    return out


@dataclass(frozen=True)
class ClosureSplit:
    """Ion-ion distance change over ``frames`` split into four channels.

    All arrays have one entry per frame of the window; the cumulative channels
    start at 0 and ``h3o_hop + h3o_veh + oh_hop + oh_veh == distance - distance[0]``.
    ``x_h3o`` / ``x_oh``: cumulative ion displacements projected on the fixed
    axis ``axis`` (H3O+ -> OH- at the first frame), with the H3O+ starting at 0
    and the OH- at ``distance[0]``. ``excursion_h3o`` / ``excursion_oh``: frames
    where the raw pivot is off the committed (de-rattled) one; a display may
    hold values there, every array is exact outside them.
    """

    frames: NDArray[np.int64]
    distance: NDArray[np.float64]
    h3o_hop: NDArray[np.float64]
    h3o_veh: NDArray[np.float64]
    oh_hop: NDArray[np.float64]
    oh_veh: NDArray[np.float64]
    x_h3o: NDArray[np.float64]
    x_oh: NDArray[np.float64]
    hop_step_h3o: NDArray[np.bool_]
    hop_step_oh: NDArray[np.bool_]
    excursion_h3o: NDArray[np.bool_]
    excursion_oh: NDArray[np.bool_]
    axis: NDArray[np.float64]

    @property
    def h3o_total(self) -> NDArray[np.float64]:
        return self.h3o_hop + self.h3o_veh

    @property
    def oh_total(self) -> NDArray[np.float64]:
        return self.oh_hop + self.oh_veh

    def totals(self) -> dict:
        """Final values of the four channels and the H3O+ share of the change."""
        dd = float(self.distance[-1] - self.distance[0])
        h = float(self.h3o_total[-1])
        return {
            "delta_distance": dd,
            "h3o_hop": float(self.h3o_hop[-1]), "h3o_veh": float(self.h3o_veh[-1]),
            "oh_hop": float(self.oh_hop[-1]), "oh_veh": float(self.oh_veh[-1]),
            "h3o_share": h / dd if dd != 0 else float("nan"),
        }


def _box_at(box: NDArray, i: int) -> NDArray:
    return box if box.ndim == 1 else box[i]


def closure_split(h3o_index: NDArray[np.integer], h3o_pos: NDArray[np.floating],
                  oh_index: NDArray[np.integer], oh_pos: NDArray[np.floating],
                  box: NDArray[np.floating], start: int, stop: int,
                  min_residence: int) -> ClosureSplit:
    """Split d(t) - d(t0) over frames ``[start, stop)`` into H3O+/OH- x hop/vehicular.

    The window must have both ions present in every frame (a recombining run
    has, before its recombination frame); ``ValueError`` otherwise. Hop labels
    are computed on the whole series, then sliced (retro labels need the
    context before ``start``). ``box`` is (3,) or per-frame (T, 3) (NPT).
    """
    hi = np.asarray(h3o_index, dtype=np.int64)
    oi = np.asarray(oh_index, dtype=np.int64)
    hp = np.asarray(h3o_pos, dtype=np.float64)
    op = np.asarray(oh_pos, dtype=np.float64)
    box = np.asarray(box, dtype=np.float64)
    if not (0 <= start < stop <= hi.size) or stop - start < 2:
        raise ValueError(f"bad window [{start}, {stop}) for {hi.size} frames")
    if np.any(hi[start:stop] < 0) or np.any(oi[start:stop] < 0):
        raise ValueError("an ion is absent inside the window")
    lab_h = step_hop_labels(hi, min_residence)[start:stop]
    lab_o = step_hop_labels(oi, min_residence)[start:stop]

    n = stop - start
    dist = np.empty(n)
    phi_h = np.zeros(n)
    phi_o = np.zeros(n)
    u_h = np.zeros((n, 3))
    u_o = np.zeros((n, 3))
    s_prev = minimum_image(op[start] - hp[start], _box_at(box, start))
    dist[0] = np.linalg.norm(s_prev)
    axis = s_prev / dist[0]
    for k in range(1, n):
        i = start + k
        L = _box_at(box, i)
        uh = minimum_image(hp[i] - hp[i - 1], L)
        uo = minimum_image(op[i] - op[i - 1], L)
        s_new = minimum_image(op[i] - hp[i], L)
        d00 = dist[k - 1]
        d10 = np.linalg.norm(s_prev - uh)       # only H3O+ moved
        d01 = np.linalg.norm(s_prev + uo)       # only OH- moved
        d11 = np.linalg.norm(s_new)
        phi_h[k] = 0.5 * ((d10 - d00) + (d11 - d01))
        phi_o[k] = 0.5 * ((d01 - d00) + (d11 - d10))
        dist[k] = d11
        u_h[k], u_o[k] = uh, uo
        s_prev = s_new

    c = np.cumsum
    return ClosureSplit(
        frames=np.arange(start, stop, dtype=np.int64),
        distance=dist,
        h3o_hop=c(np.where(lab_h, phi_h, 0.0)),
        h3o_veh=c(np.where(lab_h, 0.0, phi_h)),
        oh_hop=c(np.where(lab_o, phi_o, 0.0)),
        oh_veh=c(np.where(lab_o, 0.0, phi_o)),
        x_h3o=c(u_h @ axis),
        x_oh=dist[0] + c(u_o @ axis),
        hop_step_h3o=lab_h,
        hop_step_oh=lab_o,
        excursion_h3o=(committed_identity(hi, min_residence) != hi)[start:stop],
        excursion_oh=(committed_identity(oi, min_residence) != oi)[start:stop],
        axis=axis,
    )


@dataclass(frozen=True)
class HopEvents:
    """Committed hops of one ion (one entry per hop).

    ``frame``: frame at which the new identity commits; ``start_frame``: frame
    before the hop's first hop-labelled step (a hop through a short-lived
    intermediate spans several steps); ``d_before``: ion-ion distance at
    ``start_frame``; ``d_after``: distance after the ion's summed hop steps with
    the partner held at its ``start_frame`` position; ``length``: |summed hop
    vector|; ``tail_committed``: accepted on a shorter-than-``min_residence``
    window because the series ends (``committed_identity_flags``). In a series
    truncated at recombination these are the final proton transfer itself, not
    an approach hop.
    """

    species: str
    frame: NDArray[np.int64]
    start_frame: NDArray[np.int64]
    d_before: NDArray[np.float64]
    d_after: NDArray[np.float64]
    length: NDArray[np.float64]
    tail_committed: NDArray[np.bool_]

    @property
    def toward(self) -> NDArray[np.bool_]:
        return self.d_after < self.d_before


def hop_events(ion_index: NDArray[np.integer], ion_pos: NDArray[np.floating],
               partner_pos: NDArray[np.floating], box: NDArray[np.floating],
               min_residence: int, species: str) -> HopEvents:
    """Committed hops of one ion, with the distance to the partner before/after.

    Hops whose ``start_frame`` has no partner position (NaN) are dropped.
    """
    idx = np.asarray(ion_index, dtype=np.int64)
    pos = np.asarray(ion_pos, dtype=np.float64)
    ppos = np.asarray(partner_pos, dtype=np.float64)
    box = np.asarray(box, dtype=np.float64)
    committed, tail = committed_identity_flags(idx, min_residence)
    lab = step_hop_labels(idx, min_residence)
    fr, st, db, da, ln, tc = [], [], [], [], [], []
    vec = np.zeros(3)
    first = -1
    for i in range(1, idx.size):
        if not lab[i]:
            vec[:] = 0.0
            first = -1
            continue
        if first < 0:
            first = i - 1
        vec += minimum_image(pos[i] - pos[i - 1], _box_at(box, i))
        if committed[i] != committed[i - 1]:
            if np.all(np.isfinite(ppos[first])) and np.all(np.isfinite(pos[first])):
                s = minimum_image(ppos[first] - pos[first], _box_at(box, first))
                fr.append(i)
                st.append(first)
                db.append(float(np.linalg.norm(s)))
                da.append(float(np.linalg.norm(s - vec)))
                ln.append(float(np.linalg.norm(vec)))
                tc.append(bool(tail[i]))
            vec[:] = 0.0
            first = -1
    return HopEvents(species=species, frame=np.asarray(fr, dtype=np.int64),
                     start_frame=np.asarray(st, dtype=np.int64),
                     d_before=np.asarray(db), d_after=np.asarray(da),
                     length=np.asarray(ln), tail_committed=np.asarray(tc, dtype=bool))


def isotropic_toward_probability(length: NDArray[np.floating] | float,
                                 distance: NDArray[np.floating] | float
                                 ) -> NDArray[np.float64]:
    """P(|s + v| < |s|) for v of length ``length`` in a uniformly random direction,
    |s| = ``distance``: (1 - l / 2d) / 2 for l < 2d, else 0."""
    l = np.asarray(length, dtype=np.float64)
    d = np.asarray(distance, dtype=np.float64)
    return np.clip(0.5 * (1.0 - l / (2.0 * d)), 0.0, 0.5)


@dataclass(frozen=True)
class Committor:
    """p[k] = fraction of segments with ``minimum <= thresholds[k]`` that succeed."""

    thresholds: NDArray[np.float64]
    n_reached: NDArray[np.int64]
    n_success: NDArray[np.int64]
    p: NDArray[np.float64]
    err: NDArray[np.float64]
    n_runs_used: NDArray[np.int64]


def committor_by_minimum(minimum: NDArray[np.floating], success: NDArray[np.bool_],
                         thresholds: NDArray[np.floating], run_index: NDArray[np.integer],
                         n_runs: int | None = None) -> Committor:
    """Probability that a segment succeeds given that its progress coordinate got to
    ``<= threshold``, pooled over runs (jackknife over runs with at least one such
    segment). Segments with a NaN minimum never count as reached. Censored segments
    (outcome unknown) must be removed by the caller."""
    mn = np.asarray(minimum, dtype=np.float64)
    ok = np.asarray(success, dtype=bool)
    run = np.asarray(run_index, dtype=np.int64)
    thr = np.asarray(thresholds, dtype=np.float64)
    R = int(n_runs if n_runs is not None else (run.max() + 1 if run.size else 0))
    num = np.zeros((R, thr.size))
    den = np.zeros((R, thr.size))
    reached = np.isfinite(mn)[:, None] & (mn[:, None] <= thr[None, :])
    for r in range(R):
        sel = run == r
        den[r] = reached[sel].sum(0)
        num[r] = (reached[sel] & ok[sel, None]).sum(0)
    p, err, used = jackknife_ratio(num, den)
    return Committor(thr, den.sum(0).astype(np.int64), num.sum(0).astype(np.int64),
                     p, err, used)


__all__ = ["ClosureSplit", "Committor", "committor_by_minimum", "HopEvents", "closure_split", "hop_events",
           "isotropic_toward_probability", "step_hop_labels"]
