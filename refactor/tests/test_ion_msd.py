"""Tests for the vehicular/Grotthuss ion-MSD decomposition."""
import numpy as np
import pytest

from mdwater.observables.hbond_network import committed_identity
from mdwater.observables.ion_msd import (
    IonMSDAccumulator,
    _cumulative_split,
    ion_msd_decomposition,
    msd_sum_fft,
)


def _brute_msd_sum(r):
    """O(N^2) reference: s[tau] = sum_t |r[t+tau]-r[t]|^2, n[tau]=N-tau."""
    n = r.shape[0]
    s = np.zeros(n)
    counts = np.zeros(n)
    for tau in range(n):
        d = r[tau:] - r[: n - tau]
        s[tau] = np.square(d).sum()
        counts[tau] = n - tau
    return s, counts


def test_msd_sum_fft_matches_bruteforce():
    rng = np.random.default_rng(1)
    r = np.cumsum(rng.standard_normal((200, 3)), axis=0)
    s, n = msd_sum_fft(r)
    s_ref, n_ref = _brute_msd_sum(r)
    assert np.allclose(s, s_ref, atol=1e-6)
    assert np.array_equal(n, n_ref)


def test_cross_term_algebra_is_consistent():
    # Guards the accumulator arithmetic only -- NOT the physics of the split.
    # `s_cross` is *defined* as (s_tot - s_hop - s_veh)/2, so this identity
    # holds for any assignment of steps to channels and cannot detect a
    # mis-assignment. The tests that constrain the assignment itself are
    # test_no_hops_is_pure_vehicular, test_pure_hopping_is_not_vehicular,
    # test_rattle_does_not_leak_into_vehicular_msd and
    # test_back_hopping_gives_negative_cross_term.
    rng = np.random.default_rng(2)
    T = 300
    idx = np.repeat(np.arange(T // 20), 20)[:T]          # hops every 20 frames
    pos = np.cumsum(rng.standard_normal((T, 3)) * 0.1, axis=0)
    box = np.array([1000.0, 1000.0, 1000.0])
    acc = ion_msd_decomposition(idx, pos, box, timestep_ps=1.0)
    lhs = acc.msd_tot
    rhs = acc.msd_hop + acc.msd_veh + 2.0 * acc.msd_cross
    m = acc.n > 0
    assert np.allclose(lhs[m], rhs[m], atol=1e-9)


def test_no_hops_is_pure_vehicular():
    rng = np.random.default_rng(3)
    T = 200
    idx = np.zeros(T, dtype=int)                          # identity never changes
    pos = np.cumsum(rng.standard_normal((T, 3)) * 0.1, axis=0)
    box = np.array([1000.0] * 3)
    acc = ion_msd_decomposition(idx, pos, box, timestep_ps=1.0)
    assert acc.n_hops == 0
    assert np.allclose(acc.s_hop, 0.0)
    assert np.allclose(acc.s_cross, 0.0, atol=1e-9)
    assert np.allclose(acc.msd_tot[acc.n > 0], acc.msd_veh[acc.n > 0])


def test_known_diffusion_recovered():
    # Pure Brownian, variance sigma^2 per step per axis -> D = sigma^2/(2*dt).
    rng = np.random.default_rng(4)
    T = 20000
    sigma = 0.3
    steps = rng.standard_normal((T, 3)) * sigma
    pos = np.cumsum(steps, axis=0)
    idx = np.zeros(T, dtype=int)
    acc = ion_msd_decomposition(idx, pos, np.array([1e6] * 3), timestep_ps=1.0)
    # Fit small lags (well-sampled, low-variance regime for a single walk).
    fit = acc.fit_diffusion(fit_lag_ps=(10.0, 500.0))
    assert fit["D_total"] == pytest.approx(sigma ** 2 / 2.0, rel=0.1)
    assert fit["D_hop"] == pytest.approx(0.0, abs=1e-3)
    assert fit["D_total"] == pytest.approx(
        fit["D_vehicular"] + fit["D_hop"] + fit["D_cross"], rel=1e-6)


def test_aggregation_additive():
    rng = np.random.default_rng(5)
    accs = []
    for k in range(3):
        T = 150 + 30 * k                                  # different lifetimes
        idx = np.repeat(np.arange(T // 10), 10)[:T]
        pos = np.cumsum(rng.standard_normal((T, 3)) * 0.1, axis=0)
        accs.append(ion_msd_decomposition(idx, pos, np.array([1e4] * 3), 1.0))
    total = sum(accs)
    assert total.n_runs == 3
    # Additivity at the shortest common lags.
    Lmin = min(a.n.size for a in accs)
    assert np.allclose(total.s_tot[:Lmin],
                       sum(a.s_tot[:Lmin] for a in accs))
    assert np.allclose(total.n[:Lmin], sum(a.n[:Lmin] for a in accs))
    # Identity survives aggregation.
    m = total.n > 0
    assert np.allclose(total.msd_tot[m],
                       (total.msd_hop + total.msd_veh + 2 * total.msd_cross)[m])


def test_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(6)
    idx = np.repeat(np.arange(15), 10)
    pos = np.cumsum(rng.standard_normal((150, 3)) * 0.1, axis=0)
    acc = ion_msd_decomposition(idx, pos, np.array([1e4] * 3), 0.0005, species="H3O")
    p = tmp_path / "acc.npz"
    acc.save(p)
    back = IonMSDAccumulator.load(p)
    assert back.species == "H3O"
    assert np.allclose(back.s_tot, acc.s_tot)
    assert np.allclose((acc + back).s_hop, 2 * acc.s_hop)


def test_rattle_telescopes_and_never_reaches_hop_channel():
    """A filtered rattle (A -> B -> A within min_residence) is booked in place.

    Retro labelling (FINDINGS F1): the excursion returns to the committed
    pivot, so its steps are vehicular; they telescope, so after the rattle the
    vehicular displacement equals that of the rattle-free trajectory exactly,
    the hop channel stays empty, and r_tot is the raw pivot path throughout.
    """
    T = 200
    box = np.array([1000.0] * 3)
    rng = np.random.default_rng(11)

    drift = np.cumsum(rng.standard_normal((T, 3)) * 0.01, axis=0)
    idx_clean = np.zeros(T, dtype=int)
    idx_rattle = idx_clean.copy()
    pos_rattle = drift.copy()
    for t in (100, 101, 102):
        idx_rattle[t] = 1
        pos_rattle[t] = drift[t] + np.array([2.5, 0.0, 0.0])

    committed = committed_identity(idx_rattle, 20)
    assert np.all(committed == 0)               # the rattle really is filtered

    _, _, r_veh_ref, _ = _cumulative_split(idx_clean, drift, box)
    r_tot, r_hop, r_veh, n_hops = _cumulative_split(committed, pos_rattle, box,
                                                    raw=idx_rattle)
    assert n_hops == 0
    assert np.allclose(r_hop, 0.0)
    assert np.allclose(r_tot, pos_rattle - pos_rattle[0])
    outside = np.r_[0:100, 103:T]
    assert np.allclose(r_veh[outside], r_veh_ref[outside], atol=1e-12)


def _shell_walk(T, mr_max, box, seed):
    """Pivot-oxygen walk with committed hops, rattles and hops through a
    short-lived intermediate; each new site is one 2.5 A shell from the last.
    Returns (idx, wrapped positions, unwrapped positions)."""
    rng = np.random.default_rng(seed)
    idx = np.zeros(T, dtype=int)
    unwrapped = np.zeros((T, 3))
    site, site_pos, next_id = 0, np.zeros(3), 1
    t = 1

    def shell():
        v = rng.standard_normal(3)
        return 2.5 * v / np.linalg.norm(v)

    while t < T:
        site_pos = site_pos + rng.standard_normal(3) * 0.03      # vehicular drift
        r = rng.random()
        if r < 0.03:                                             # rattle
            k = int(rng.integers(1, mr_max))
            nb = site_pos + shell()
            for _ in range(k):
                if t >= T:
                    break
                idx[t], unwrapped[t] = next_id, nb
                t += 1
            next_id += 1
            continue
        if r < 0.06:                                             # committed hop,
            if rng.random() < 0.5:                               # maybe via B
                k = int(rng.integers(1, mr_max))
                mid = site_pos + shell()
                for _ in range(k):
                    if t >= T:
                        break
                    idx[t], unwrapped[t] = next_id, mid
                    t += 1
                next_id += 1
                site_pos = mid
            site, site_pos = next_id, site_pos + shell()
            next_id += 1
        if t < T:
            idx[t], unwrapped[t] = site, site_pos
            t += 1
    return idx, np.mod(unwrapped, box), unwrapped


@pytest.mark.parametrize("mr", [1, 5, 20, 80])
def test_total_displacement_and_msd_invariant_under_min_residence(mr):
    """D_total is a property of the trajectory, not of the hop labels.

    For every min_residence, r_hop + r_veh must reproduce the unwrapped raw
    pivot path at every frame (also across periodic boundaries), so the total
    MSD accumulator equals the plain windowed MSD of that path. Regression
    test for FINDINGS F1 (the f7e76dd split dropped excursion steps).
    """
    box = np.array([12.0, 12.0, 12.0])
    idx, pos, unwrapped = _shell_walk(3000, 100, box, seed=5)
    ref = unwrapped - unwrapped[0]
    committed = committed_identity(idx, mr)
    r_tot, r_hop, r_veh, _ = _cumulative_split(committed, pos, box, raw=idx)
    assert np.allclose(r_tot, ref, atol=1e-9)
    assert np.allclose(r_hop + r_veh, ref, atol=1e-9)

    acc = ion_msd_decomposition(idx, pos, box, timestep_ps=1.0, min_residence=mr)
    s_ref, n_ref = msd_sum_fft(ref)
    assert np.allclose(acc.n, n_ref)
    assert np.allclose(acc.s_tot, s_ref, rtol=1e-9, atol=1e-6)


def test_hop_through_intermediate_is_all_hop():
    """A -> B (shorter than min_residence) -> C is one committed hop whose full
    two-shell relocation (5.0 A) lands in the hop channel, none in vehicular."""
    idx = np.array([0, 0, 0, 1, 2, 2, 2, 2])
    pos = np.zeros((8, 3))
    pos[3] = [2.5, 0, 0]
    pos[4:] = [5.0, 0, 0]
    box = np.array([100.0] * 3)
    committed = committed_identity(idx, 3)
    assert list(committed) == [0, 0, 0, 0, 2, 2, 2, 2]
    r_tot, r_hop, r_veh, n_hops = _cumulative_split(committed, pos, box, raw=idx)
    assert n_hops == 1
    assert np.allclose(r_hop[-1], [5.0, 0, 0])
    assert np.allclose(r_veh, 0.0)
    assert np.allclose(r_tot[-1], [5.0, 0, 0])


def test_pure_hopping_is_not_vehicular():
    """Identity changes with no drift in between -> msd_veh stays at zero."""
    T = 240
    box = np.array([1000.0] * 3)
    idx = np.repeat(np.arange(T // 12), 12)[:T]      # commit a hop every 12 frames
    pos = np.zeros((T, 3))
    for t in range(1, T):
        # Move only on the frames where the identity actually changes.
        pos[t] = pos[t - 1] + (np.array([2.5, 0.0, 0.0]) if idx[t] != idx[t - 1]
                               else np.zeros(3))
    acc = ion_msd_decomposition(idx, pos, box, timestep_ps=1.0, min_residence=1)
    assert acc.n_hops == T // 12 - 1
    assert np.allclose(acc.s_veh, 0.0)
    assert np.allclose(acc.msd_tot[acc.n > 0], acc.msd_hop[acc.n > 0])


def test_back_hopping_gives_negative_cross_term():
    """Each hop immediately undone -> hop and drift anti-correlate, D_cross < 0.

    Construct a walker whose vehicular drift is a plain random walk and whose
    hops are deterministically opposed to the drift accumulated since the last
    hop. That is the textbook signature the sign of D_cross is supposed to
    report, so it must come out negative.
    """
    rng = np.random.default_rng(12)
    T = 6000
    box = np.array([1e6] * 3)
    idx = np.zeros(T, dtype=int)
    pos = np.zeros((T, 3))
    ident = 0
    since = np.zeros(3)
    for t in range(1, T):
        if t % 20 == 0:
            ident += 1                       # a hop, opposing recent drift
            step = -1.5 * since / (np.linalg.norm(since) + 1e-12)
            since = np.zeros(3)
        else:
            step = rng.standard_normal(3) * 0.15
            since = since + step
        idx[t] = ident
        pos[t] = pos[t - 1] + step

    acc = ion_msd_decomposition(idx, pos, box, timestep_ps=1.0, min_residence=1)
    fit = acc.fit_diffusion(fit_lag_ps=(20.0, 400.0))
    assert fit["D_cross"] < 0.0
    assert fit["D_hop"] > 0.0 and fit["D_vehicular"] > 0.0
    # the algebraic identity still closes
    assert fit["D_total"] == pytest.approx(
        fit["D_vehicular"] + fit["D_hop"] + fit["D_cross"], rel=1e-6)
