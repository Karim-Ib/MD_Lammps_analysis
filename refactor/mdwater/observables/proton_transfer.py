"""Order of the proton flips in a wire-mediated transfer (no ion labels needed).

A directed H3O+ -> OH- wire O_0 ... O_n with bridging protons H_1 ... H_n (H_k donated
by O_{k-1} to O_k) is frozen at a reference frame; afterwards only distances between
these fixed atoms are used, so the result does not depend on ion tracking or on the
de-rattle threshold.

``link_delta``      per-link proton coordinate delta_k = d(O_{k-1}-H_k) - d(O_k-H_k)
                    (< 0 on the donor, 0 shared, > 0 transferred).
``flip_times``      committed flips per link with hysteresis: a flip is a passage beyond
                    +/-delta0 that is held for ``hold`` frames; its time is the linearly
                    interpolated zero crossing just before. Shorter excursions (a shared
                    proton that falls back) are not flips.
``charge_ladder``   excess charge (n_H - 2) of every wire oxygen from H ownership, with a
                    flag where the set's total charge is not 0 (a proton left the set).
``classify_order``  forward (H3O+ end first: the excess proton runs down the wire),
                    backward (OH- end first: the hole runs up the wire), mixed (starts
                    inside: a transient ion pair in the wire), single (one link), and
                    concerted if all final flips fall within ``concerted_fs``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from mdwater.pbc import minimum_image


def link_delta(o_pos: NDArray[np.floating], h_pos: NDArray[np.floating],
               box: NDArray[np.floating], oxygens: NDArray[np.integer],
               protons: NDArray[np.integer]) -> NDArray[np.float64]:
    """delta_k(t) = d(O_{k-1}, H_k) - d(O_k, H_k), shape (T, n).

    ``o_pos`` (T, nO, 3), ``h_pos`` (T, nH, 3), ``box`` (T, 3) or (3,); ``oxygens``
    (n+1,) wire oxygens from the H3O+ end; ``protons`` (n,) bridging hydrogens.
    """
    o = np.asarray(oxygens, dtype=np.int64)
    h = np.asarray(protons, dtype=np.int64)
    if o.size != h.size + 1:
        raise ValueError("need n+1 oxygens for n protons")
    O = np.asarray(o_pos, dtype=np.float64)
    H = np.asarray(h_pos, dtype=np.float64)
    L = np.asarray(box, dtype=np.float64)
    L = L[:, None, :] if L.ndim == 2 else L
    hp = H[:, h, :]
    d_up = np.linalg.norm(minimum_image(hp - O[:, o[:-1], :], L), axis=-1)
    d_dn = np.linalg.norm(minimum_image(hp - O[:, o[1:], :], L), axis=-1)
    return d_up - d_dn


@dataclass(frozen=True)
class FlipTimes:
    """Committed flips of every link.

    ``events[k]``: list of (time, +1 to acceptor / -1 back to donor) in time order.
    ``tau[k]``: time of the last +1 flip if the link ends transferred, else NaN.
    ``completed[k]``: the link is on the acceptor side (committed) at the end.
    """

    events: list
    tau: NDArray[np.float64]
    completed: NDArray[np.bool_]


def _zero_crossing(d: NDArray, t: NDArray, i: int, sign: int) -> float:
    """Interpolated time of the last crossing of 0 (in direction ``sign``) before index i."""
    for j in range(i - 1, -1, -1):
        if (sign > 0 and d[j] <= 0.0 < d[j + 1]) or (sign < 0 and d[j] >= 0.0 > d[j + 1]):
            return float(t[j] + (0.0 - d[j]) * (t[j + 1] - t[j]) / (d[j + 1] - d[j]))
    return float(t[0])


def flip_times(delta: NDArray[np.floating], t: NDArray[np.floating],
               delta0: float, hold: int, initial_state: int | None = None) -> FlipTimes:
    """Committed flips per link of ``delta`` (T, n) on times ``t`` (T,).

    A link changes side when delta goes beyond +delta0 (to acceptor) or -delta0 (back)
    and stays beyond it for ``hold`` consecutive frames; the flip time is the zero
    crossing just before. The starting side is ``initial_state`` (-1 donor, +1
    acceptor) if given -- e.g. -1 from a reference frame chosen with every proton on its
    donor -- else the side of the first frame beyond +/-delta0 (none: never commits).
    """
    D = np.asarray(delta, dtype=np.float64)
    D = D[:, None] if D.ndim == 1 else D
    t = np.asarray(t, dtype=np.float64)
    if D.shape[0] != t.size:
        raise ValueError(f"delta has {D.shape[0]} frames, t has {t.size}")
    T, n = D.shape
    events, tau, done = [], np.full(n, np.nan), np.zeros(n, dtype=bool)
    for k in range(n):
        d = D[:, k]
        beyond = np.where(d > delta0, 1, np.where(d < -delta0, -1, 0))
        nz = np.flatnonzero(beyond)
        ev: list = []
        if initial_state is not None:
            state, i = int(initial_state), 0
        else:
            state = int(beyond[nz[0]]) if nz.size else 0
            i = int(nz[0]) if nz.size else T
        while i < T:
            s = int(beyond[i])
            if s != 0 and s != state and i + hold <= T and np.all(beyond[i:i + hold] == s):
                ev.append((_zero_crossing(d, t, i, s), s))
                state = s
                i += hold
                continue
            i += 1
        events.append(ev)
        done[k] = state == 1
        ups = [tt for tt, s in ev if s == 1]
        if done[k] and ups:
            tau[k] = ups[-1]
    return FlipTimes(events=events, tau=tau, completed=done)


@dataclass(frozen=True)
class ChargeLadder:
    """``charge`` (T, n+1): n_H(owned) - 2 per wire oxygen; ``leaked`` (T,): the set's
    total charge differs from 0 (a proton left or joined the frozen set)."""

    charge: NDArray[np.int64]
    leaked: NDArray[np.bool_]


def charge_ladder(owner: NDArray[np.integer], oxygens: NDArray[np.integer]) -> ChargeLadder:
    """Charges of the frozen wire oxygens from H ownership ``owner`` (T, nH)
    (index of each H's nearest oxygen per frame)."""
    own = np.asarray(owner, dtype=np.int64)
    o = np.asarray(oxygens, dtype=np.int64)
    ch = np.stack([(own == ok).sum(axis=1) - 2 for ok in o], axis=1)
    return ChargeLadder(charge=ch, leaked=ch.sum(axis=1) != 0)


@dataclass(frozen=True)
class TransferOrder:
    pattern: str            # forward / backward / mixed / single / incomplete
    first_link: int         # 1-based from the H3O+ end; 0 if incomplete
    spread: float           # max - min final flip time (t units)
    concerted: bool
    intermediate_lifetimes: NDArray[np.float64]


def classify_order(tau: NDArray[np.floating], concerted: float) -> TransferOrder:
    """Order of the final flips ``tau`` (link 1 = H3O+ end); ``concerted``: spread
    threshold in the units of ``tau``."""
    tau = np.asarray(tau, dtype=np.float64)
    if tau.size == 0 or not np.all(np.isfinite(tau)):
        return TransferOrder("incomplete", 0, float("nan"), False, np.array([]))
    spread = float(tau.max() - tau.min())
    life = np.diff(np.sort(tau))
    if tau.size == 1:
        pattern = "single"
    elif np.all(np.diff(tau) > 0):
        pattern = "forward"
    elif np.all(np.diff(tau) < 0):
        pattern = "backward"
    else:
        pattern = "mixed"
    return TransferOrder(pattern, int(np.argmin(tau)) + 1, spread,
                         bool(spread < concerted), life)


def clean_reference_wire(h_pos: NDArray[np.floating], o_pos: NDArray[np.floating],
                         h_owner: NDArray[np.integer], box: NDArray[np.floating],
                         h3o: int, oh: int, config, delta0: float
                         ) -> tuple[NDArray[np.int64], NDArray[np.int64]] | None:
    """Directed H3O+ -> OH- wire of one frame with every bridging proton on its donor.

    Returns ``(oxygens, protons)`` (O_0..O_n from the H3O+ end, H_1..H_n) if the frame
    has a directed wire of >= 1 link whose links all carry a forward-donated proton with
    delta_k < -delta0; else None. ``config``: ``HBondConfig``.
    """
    from mdwater.observables.hbond import find_hydrogen_bonds
    from mdwater.observables.hbond_network import connecting_wire

    if h3o < 0 or oh < 0:
        return None
    bonds = find_hydrogen_bonds(h_pos, o_pos, h_owner, box, config)
    wire = connecting_wire(bonds, int(h3o), int(oh))
    if wire is None or len(wire) < 2:
        return None
    fwd = {(b.donor_o_idx, b.acceptor_o_idx): b.hydrogen_idx for b in bonds}
    prot = [fwd.get((a, b)) for a, b in zip(wire[:-1], wire[1:])]
    if any(p is None for p in prot):
        return None
    ox, pr = np.asarray(wire, dtype=np.int64), np.asarray(prot, dtype=np.int64)
    d = link_delta(o_pos[None], h_pos[None], box, ox, pr)[0]
    return (ox, pr) if np.all(d < -delta0) else None


def first_flip(ft: FlipTimes) -> tuple[int, float]:
    """Link (1-based) and time of the earliest committed flip to the acceptor; (0, nan)
    if no link flips."""
    best = (0, float("nan"))
    for k, ev in enumerate(ft.events):
        for tt, s in ev:
            if s == 1 and (best[0] == 0 or tt < best[1]):
                best = (k + 1, tt)
            if s == 1:
                break
    return best


def first_link_position(link: int, n_links: int) -> str:
    """'h3o_end' (link 1), 'oh_end' (link n) or 'middle'; n_links >= 2."""
    if n_links < 2:
        raise ValueError("position needs a wire of >= 2 links")
    return "h3o_end" if link == 1 else "oh_end" if link == n_links else "middle"


def uniform_first_link_null(n_links: NDArray[np.integer]) -> dict:
    """Expected fractions of first flips at the H3O+ end / middle / OH- end if each of
    the n links of every wire were equally likely to flip first (n >= 2)."""
    n = np.asarray(n_links, dtype=np.float64)
    if n.size == 0 or np.any(n < 2):
        raise ValueError("need wires of >= 2 links")
    return {"h3o_end": float(np.mean(1 / n)), "middle": float(np.mean((n - 2) / n)),
            "oh_end": float(np.mean(1 / n))}


__all__ = ["ChargeLadder", "FlipTimes", "TransferOrder", "charge_ladder",
           "classify_order", "clean_reference_wire", "first_flip", "first_link_position",
           "flip_times", "link_delta", "uniform_first_link_null"]
