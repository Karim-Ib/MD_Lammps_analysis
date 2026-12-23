"""Ion solvation shells, proton sharing and presolvation around transfers.

``hydrogen_bonds_of``   every H-bond in which one of the given oxygens is donor or
                        acceptor; the same criterion as ``find_hydrogen_bonds`` but
                        vectorised over a few oxygens (dense windows around events).
``shell_counts``        accepted (A) / donated (D) H-bonds per oxygen, optionally
                        without the transferring bond.
``most_shared_proton``  delta = d(O_ion, H) - d(O_other, H) of the proton with the
                        smallest |delta| near an ion oxygen (O_other = the oxygen
                        nearest to H apart from the ion). Pure geometry: no ion
                        identity, no H-bond criterion. delta < 0: the ion's own
                        proton (H3O+ side); delta > 0: a proton donated to the ion
                        (OH- side); |delta| ~ 0: shared (Zundel-like).
``transfer_shells``     shells of donor and acceptor of one proton transfer
                        O_d -> O_a, with the transferring bond left out.
``presolvated``         does each side already have its product's coordination?
                        kind "to_oh"   (water -> OH-): the water donates nothing else
                                       (it becomes OH-); the OH- accepts at most
                                       ``OH_ACTIVE_MAX_ACCEPTED`` in total, i.e. it is
                                       not hypercoordinated (Tuckerman et al. 2002).
                        kind "from_h3o" (H3O+ -> water): the water accepts nothing
                                       else (it becomes H3O+, Marx et al. 1999); the
                                       H3O+ accepts no H-bond.
``event_aligned``       a per-frame series cut into windows around event frames.

No threshold for "Zundel-like" is set here: the delta distribution is the result and
any fraction below a threshold is reported as a sweep (no agreed literature value was
found; the Eigen/Zundel populations overlap).

References
----------
- M. E. Tuckerman, D. Marx, M. Parrinello, "The nature and transport mechanism of
  hydrated hydroxide ions in aqueous solution", Nature 417, 925 (2002):
  hypercoordinated (4-acceptor) OH- is transfer-inactive; transfer from 3 acceptors.
- D. Marx, M. E. Tuckerman, J. Hutter, M. Parrinello, "The nature of the hydrated
  excess proton in water", Nature 397, 601 (1999): presolvation; the accepting water
  must lose an accepted H-bond before it can become H3O+.
- O. Markovitch, H. Chen, S. Izvekov, F. Paesani, G. A. Voth, N. Agmon, "Special pair
  dance and partner selection: elementary steps in proton transport in liquid water",
  J. Phys. Chem. B 112, 9456 (2008); https://cris.huji.ac.il/en/publications/special-pair-dance-and-partner-selection-elementary-steps-in-prot/
- P. B. Calio, C. Li, G. A. Voth, "Resolving the structural debate for the hydrated
  excess proton in water", J. Am. Chem. Soc. 143, 18672 (2021), DOI 10.1021/jacs.1c08552
  (preprint under another title: arXiv:2101.01782): a distorted, dynamic Eigen cation
  dominates
- ZundEig, "The structure of the proton in liquid water from unsupervised learning",
  arXiv:2308.15319 (2023): Eigen and Zundel distributions overlap, no sharp boundary;
  https://arxiv.org/pdf/2308.15319
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

from mdwater import constants
from mdwater.config import HBondConfig
from mdwater.observables.hbond import HBond
from mdwater.pbc import minimum_image

_KINDS = ("to_oh", "from_h3o")


# ---------------------------------------------------------------------------
# H-bonds of selected oxygens
# ---------------------------------------------------------------------------
def hydrogen_bonds_of(hydrogen_positions: NDArray[np.floating],
                      oxygen_positions: NDArray[np.floating],
                      hydrogen_to_oxygen: NDArray[np.integer],
                      box: NDArray[np.floating],
                      oxygens: Iterable[int],
                      config: HBondConfig | None = None) -> list[HBond]:
    """Every H-bond of one frame whose donor or acceptor is in ``oxygens``.

    Criterion as in :func:`mdwater.observables.hbond.find_hydrogen_bonds`: donor O
    owns H (``hydrogen_to_oxygen``), minimum-image O-O <= cutoff and the angle
    criterion of ``config``. Sorted by (donor, H, acceptor).
    """
    cfg = config or HBondConfig()
    H = np.asarray(hydrogen_positions, dtype=np.float64)
    O = np.asarray(oxygen_positions, dtype=np.float64)
    own = np.asarray(hydrogen_to_oxygen, dtype=np.int64)
    box = np.asarray(box, dtype=np.float64)
    targets = np.unique(np.asarray([int(o) for o in oxygens if int(o) >= 0], dtype=np.int64))
    if targets.size == 0:
        return []
    valid = (own >= 0) & (own < O.shape[0])
    found: dict[tuple[int, int, int], HBond] = {}

    def _add(h_idx: NDArray[np.int64], acc: NDArray[np.int64]) -> None:
        # h_idx (m,), acc (m, k): every pair (h, acceptor candidate)
        if h_idx.size == 0 or acc.size == 0:
            return
        d = own[h_idx]
        hh = np.repeat(h_idx, acc.shape[1])
        dd = np.repeat(d, acc.shape[1])
        aa = acc.ravel()
        keep = aa != dd
        hh, dd, aa = hh[keep], dd[keep], aa[keep]
        r_oo = minimum_image(O[aa] - O[dd], box)
        oo = np.linalg.norm(r_oo, axis=-1)
        r_hd = minimum_image(O[dd] - H[hh], box)
        r_ha = minimum_image(O[aa] - H[hh], box)
        n_hd = np.linalg.norm(r_hd, axis=-1)
        n_ha = np.linalg.norm(r_ha, axis=-1)
        ok = (oo <= cfg.oo_cutoff_angstrom) & (n_hd > 1e-12) & (n_ha > 1e-12)
        cos = np.einsum("ij,ij->i", r_hd[ok], r_ha[ok]) / (n_hd[ok] * n_ha[ok])
        ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
        cos_hoo = np.einsum("ij,ij->i", -r_hd[ok], r_oo[ok]) / (n_hd[ok] * oo[ok])
        hoo = np.degrees(np.arccos(np.clip(cos_hoo, -1.0, 1.0)))
        for h, dn, ac, dist, an, ho in zip(hh[ok], dd[ok], aa[ok], oo[ok], ang, hoo):
            if cfg.accepts_angles(an, ho):
                key = (int(dn), int(h), int(ac))
                found[key] = HBond(int(dn), int(h), int(ac), float(dist), float(an), float(ho))

    all_o = np.arange(O.shape[0], dtype=np.int64)
    # targets as donors: their protons against every oxygen
    h_t = np.where(valid & np.isin(own, targets))[0]
    _add(h_t, np.tile(all_o, (h_t.size, 1)))
    # targets as acceptors: every proton against the targets
    h_all = np.where(valid)[0]
    _add(h_all, np.tile(targets, (h_all.size, 1)))
    return [found[k] for k in sorted(found)]


# ---------------------------------------------------------------------------
# Shell counts
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ShellCounts:
    """H-bonds accepted / donated by each of ``oxygens`` in one frame."""

    oxygens: NDArray[np.int64]
    accepted: NDArray[np.int64]
    donated: NDArray[np.int64]


def shell_counts(bonds: Sequence[HBond], oxygens: Sequence[int],
                 exclude: Iterable[tuple[int, int]] = ()) -> ShellCounts:
    """Count accepted and donated H-bonds per oxygen.

    ``exclude``: (donor, acceptor) oxygen pairs left out (e.g. the transferring bond).
    An oxygen index < 0 (ion absent) gets -1 in both counts.
    """
    ox = np.asarray(list(oxygens), dtype=np.int64)
    skip = {(int(d), int(a)) for d, a in exclude}
    acc = np.zeros(ox.size, dtype=np.int64)
    don = np.zeros(ox.size, dtype=np.int64)
    pos = {}
    for i, o in enumerate(ox):
        pos.setdefault(int(o), []).append(i)
    for b in bonds:
        if (b.donor_o_idx, b.acceptor_o_idx) in skip:
            continue
        for i in pos.get(b.acceptor_o_idx, ()):
            acc[i] += 1
        for i in pos.get(b.donor_o_idx, ()):
            don[i] += 1
    absent = ox < 0
    acc[absent] = -1
    don[absent] = -1
    return ShellCounts(ox, acc, don)


# ---------------------------------------------------------------------------
# Proton sharing
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SharedProton:
    """Most shared proton of an ion oxygen; NaN / -1 where the ion is absent."""

    delta: NDArray[np.float64]
    proton: NDArray[np.int64]
    partner_o: NDArray[np.int64]


def most_shared_proton(o_pos: NDArray[np.floating], h_pos: NDArray[np.floating],
                       box: NDArray[np.floating], ion_o: NDArray[np.integer],
                       search: float = constants.SHARED_PROTON_SEARCH_ANGSTROM
                       ) -> SharedProton:
    """delta = d(O_ion, H) - d(O_other, H) of the proton with the smallest |delta|.

    ``o_pos`` (T, nO, 3) or (nO, 3), ``h_pos`` likewise, ``box`` (T, 3) or (3,),
    ``ion_o`` (T,) or scalar ion oxygen index (-1 = absent). Only protons within
    ``search`` of the ion oxygen are considered (pruning; see constants).
    """
    O = np.asarray(o_pos, dtype=np.float64)
    H = np.asarray(h_pos, dtype=np.float64)
    single = O.ndim == 2
    if single:
        O, H = O[None], H[None]
    T = O.shape[0]
    B = np.broadcast_to(np.asarray(box, dtype=np.float64), (T, 3))
    ion = np.broadcast_to(np.atleast_1d(np.asarray(ion_o, dtype=np.int64)), (T,))
    delta = np.full(T, np.nan)
    proton = np.full(T, -1, dtype=np.int64)
    partner = np.full(T, -1, dtype=np.int64)
    for t in range(T):
        i = int(ion[t])
        if i < 0:
            continue
        d_ion = np.linalg.norm(minimum_image(H[t] - O[t, i], B[t]), axis=-1)
        cand = np.where(d_ion <= search)[0]
        if cand.size == 0:
            continue
        d_all = np.linalg.norm(minimum_image(H[t, cand, None, :] - O[t, None, :, :], B[t]),
                               axis=-1)
        d_all[:, i] = np.inf
        other = np.argmin(d_all, axis=1)
        dl = d_ion[cand] - d_all[np.arange(cand.size), other]
        k = int(np.argmin(np.abs(dl)))
        delta[t], proton[t], partner[t] = dl[k], cand[k], other[k]
    if single:
        return SharedProton(delta[:1], proton[:1], partner[:1])
    return SharedProton(delta, proton, partner)


# ---------------------------------------------------------------------------
# Presolvation of one transfer
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TransferShells:
    """Shells of donor O_d and acceptor O_a of a transfer O_d -> O_a, the
    transferring bond (O_d -> O_a) left out of every count; ``bond_present``:
    that bond meets the H-bond criterion in this frame."""

    donor_accepted: int
    donor_donated: int
    acceptor_accepted: int
    acceptor_donated: int
    bond_present: bool


def transfer_shells(bonds: Sequence[HBond], donor_o: int, acceptor_o: int) -> TransferShells:
    s = shell_counts(bonds, [donor_o, acceptor_o], exclude=[(donor_o, acceptor_o)])
    present = any(b.donor_o_idx == donor_o and b.acceptor_o_idx == acceptor_o for b in bonds)
    return TransferShells(int(s.accepted[0]), int(s.donated[0]),
                          int(s.accepted[1]), int(s.donated[1]), bool(present))


def presolvated(ts: TransferShells, kind: str) -> tuple[bool, bool]:
    """(donor side presolvated, acceptor side presolvated) for a transfer of ``kind``.

    "to_oh":    donor = water becoming OH-, acceptor = OH-. The OH- total counts the
                transferring bond only if it meets the criterion (``bond_present``).
    "from_h3o": donor = H3O+, acceptor = water becoming H3O+.
    """
    if kind == "to_oh":
        total = ts.acceptor_accepted + int(ts.bond_present)
        return ts.donor_donated == 0, total <= constants.OH_ACTIVE_MAX_ACCEPTED
    if kind == "from_h3o":
        return ts.donor_accepted == 0, ts.acceptor_accepted == 0
    raise ValueError(f"kind must be one of {_KINDS}, got {kind!r}")


# ---------------------------------------------------------------------------
# Event alignment
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EventAligned:
    """``values[e, j]`` = series at ``events[kept[e]] + tau[j]`` (tau in frames)."""

    tau: NDArray[np.int64]
    values: NDArray[np.float64]
    kept: NDArray[np.int64]
    n_excluded_edge: int


def event_aligned(series: NDArray, events: Sequence[int], before: int,
                  after: int) -> EventAligned:
    """Windows ``[e - before, e + after]`` of ``series`` around each event frame.

    Events whose window leaves the series are excluded and counted.
    """
    s = np.asarray(series, dtype=np.float64)
    tau = np.arange(-int(before), int(after) + 1, dtype=np.int64)
    ev = np.asarray(list(events), dtype=np.int64)
    ok = (ev - before >= 0) & (ev + after < s.shape[0])
    kept = np.where(ok)[0]
    vals = s[ev[kept, None] + tau[None, :]] if kept.size else np.empty((0, tau.size))
    return EventAligned(tau, vals, kept, int((~ok).sum()))
