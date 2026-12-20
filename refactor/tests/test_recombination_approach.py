"""Gap-closing split and hop direction before recombination (recombination_approach)."""
import numpy as np
import pytest

from mdwater.observables.recombination_approach import (
    closure_split,
    hop_events,
    isotropic_toward_probability,
    step_hop_labels,
)

L = np.array([30.0, 30.0, 30.0])


def _walk(rng, T, step, start):
    return start + np.cumsum(rng.normal(0, step, (T, 3)), axis=0)


def test_channels_sum_exactly_to_the_distance_change():
    """Conserved sum: the four channels add up to d(t) - d(t0) at every frame,
    with hops, drift, wrapping and a fluctuating (NPT) box."""
    rng = np.random.default_rng(1)
    T = 400
    hp = _walk(rng, T, 0.08, np.array([5.0, 5.0, 5.0]))
    op = _walk(rng, T, 0.08, np.array([14.0, 6.0, 5.0]))
    hp[200:] += np.array([2.5, 0.0, 0.0])          # one H3O+ jump of 2.5 A
    hi = np.zeros(T, int); hi[200:] = 1
    oi = np.full(T, 7)
    box = L + rng.normal(0, 0.05, (T, 3))
    hp_w, op_w = hp % box, op % box                 # wrapped, as stored
    cs = closure_split(hi, hp_w, oi, op_w, box, 0, T, min_residence=5)
    total = cs.h3o_hop + cs.h3o_veh + cs.oh_hop + cs.oh_veh
    np.testing.assert_allclose(total, cs.distance - cs.distance[0], atol=1e-10)
    direct = np.linalg.norm((op_w - hp_w + box / 2) % box - box / 2, axis=1)
    np.testing.assert_allclose(cs.distance, direct, atol=1e-10)


def test_an_ion_that_does_not_move_gets_exactly_zero():
    rng = np.random.default_rng(2)
    T = 200
    hp = np.tile([5.0, 5.0, 5.0], (T, 1))
    op = _walk(rng, T, 0.1, np.array([12.0, 5.0, 5.0]))
    cs = closure_split(np.zeros(T, int), hp, np.ones(T, int), op, L, 0, T, 1)
    assert np.all(cs.h3o_hop == 0) and np.all(cs.h3o_veh == 0)
    np.testing.assert_allclose(cs.oh_veh[-1], cs.distance[-1] - cs.distance[0])


def test_mirror_symmetric_approach_is_shared_equally():
    """Both ions step toward each other by the same amount: equal shares, each half."""
    T = 50
    x = np.linspace(0, 3.0, T)
    hp = np.column_stack([5.0 + x, np.full(T, 5.0), np.full(T, 5.0)])
    op = np.column_stack([17.0 - x, np.full(T, 5.0), np.full(T, 5.0)])
    cs = closure_split(np.zeros(T, int), hp, np.ones(T, int), op, L, 0, T, 1)
    np.testing.assert_allclose(cs.h3o_veh[-1], -3.0, atol=1e-12)
    np.testing.assert_allclose(cs.oh_veh[-1], -3.0, atol=1e-12)
    assert cs.totals()["h3o_share"] == pytest.approx(0.5)


def test_a_pure_hop_lands_in_the_hop_channel():
    """H3O+ relocates 2.5 A toward a fixed OH- in one committed hop, nothing else moves."""
    T = 40
    hp = np.tile([5.0, 5.0, 5.0], (T, 1)); hp[20:, 0] += 2.5
    op = np.tile([15.0, 5.0, 5.0], (T, 1))
    hi = np.zeros(T, int); hi[20:] = 3
    cs = closure_split(hi, hp, np.full(T, 9), op, L, 0, T, min_residence=5)
    assert cs.h3o_hop[-1] == pytest.approx(-2.5)
    assert cs.h3o_veh[-1] == 0 and cs.oh_hop[-1] == 0 and cs.oh_veh[-1] == 0
    np.testing.assert_allclose(cs.x_h3o[-1], 2.5)     # moved toward OH- along the axis
    np.testing.assert_allclose(cs.x_oh, 10.0)


def test_retro_labels_need_context_before_the_window():
    """A hop through a short intermediate that starts before the window is still a hop."""
    idx = np.array([0] * 10 + [1] * 2 + [2] * 10)
    lab = step_hop_labels(idx, min_residence=5)
    np.testing.assert_array_equal(np.flatnonzero(lab), [10, 11, 12])   # whole relocation
    # A window starting at frame 11 keeps steps 11, 12 as hop only if labelled in context;
    # labelling the slice alone sees the intermediate as the start identity.
    assert lab[11:].sum() == 2
    assert step_hop_labels(idx[11:], min_residence=5).sum() == 1


def test_window_with_an_absent_ion_is_rejected():
    T = 10
    hi = np.zeros(T, int); hi[4] = -1
    pos = np.zeros((T, 3)); pos[4] = np.nan
    with pytest.raises(ValueError):
        closure_split(hi, pos, np.ones(T, int), pos + 5, L, 0, T, 1)


def test_hop_events_distance_and_direction():
    """One hop toward and one away from a fixed partner at 10 A."""
    T = 60
    pos = np.tile([0.0, 0.0, 0.0], (T, 1))
    pos[20:, 0] += 2.5          # toward the partner at x = 10
    pos[40:, 0] -= 2.5          # back away
    idx = np.zeros(T, int); idx[20:] = 1; idx[40:] = 2
    partner = np.tile([10.0, 0.0, 0.0], (T, 1))
    ev = hop_events(idx, pos + 1.0, partner + 1.0, L, min_residence=5, species="H3O")
    np.testing.assert_array_equal(ev.frame, [20, 40])
    np.testing.assert_allclose(ev.d_before, [10.0, 7.5])
    np.testing.assert_allclose(ev.d_after, [7.5, 10.0])
    np.testing.assert_allclose(ev.length, [2.5, 2.5])
    np.testing.assert_array_equal(ev.toward, [True, False])


def test_isotropic_null_matches_monte_carlo():
    rng = np.random.default_rng(3)
    v = rng.normal(size=(400_000, 3)); v /= np.linalg.norm(v, axis=1)[:, None]
    for d, l in ((4.0, 2.5), (8.0, 2.5), (1.0, 2.5)):
        s = np.array([d, 0, 0])
        mc = np.mean(np.linalg.norm(s + l * v, axis=1) < d)
        assert mc == pytest.approx(float(isotropic_toward_probability(l, d)), abs=3e-3)
    assert isotropic_toward_probability(2.5, 1.0) == 0.0


def test_a_hop_in_the_last_frames_is_flagged_as_tail_committed():
    """The final transfer before recombination commits on the tail rule: flagged, so
    the driver can keep it out of the approach statistics."""
    T = 40
    pos = np.zeros((T, 3)); pos[20:, 0] += 2.5; pos[T - 3:, 0] += 2.5
    idx = np.zeros(T, int); idx[20:] = 1; idx[T - 3:] = 2
    partner = np.tile([10.0, 0.0, 0.0], (T, 1))
    ev = hop_events(idx, pos + 1.0, partner + 1.0, L, min_residence=5, species="OH")
    np.testing.assert_array_equal(ev.frame, [20, T - 3])
    np.testing.assert_array_equal(ev.tail_committed, [False, True])


def test_committor_counts_by_hand_and_skips_runs_without_reach():
    from mdwater.observables.recombination_approach import committor_by_minimum
    # run 0: minima 1 (success), 2, 4; run 1: 1, 3 (success); run 2: only 6
    mn = np.array([1, 2, 4, 1, 3, 6.0])
    ok = np.array([True, False, False, False, True, False])
    run = np.array([0, 0, 0, 1, 1, 2])
    c = committor_by_minimum(mn, ok, np.array([1.0, 3.0, 6.0]), run)
    assert c.n_reached.tolist() == [2, 4, 6] and c.n_success.tolist() == [1, 2, 2]
    np.testing.assert_allclose(c.p, [0.5, 0.5, 1 / 3])
    assert c.n_runs_used.tolist() == [2, 2, 3]          # run 2 reaches only x = 6
    # threshold 1: run 0 is 1/1, run 1 is 0/1; leaving one out gives 0 and 1
    loo = np.array([0.0, 1.0])
    assert c.err[0] == pytest.approx(np.sqrt(0.5 * np.sum((loo - loo.mean()) ** 2)))


def test_committor_nan_minimum_never_reached():
    from mdwater.observables.recombination_approach import committor_by_minimum
    c = committor_by_minimum(np.array([np.nan, 2.0]), np.array([True, True]),
                             np.array([5.0]), np.array([0, 0]))
    assert c.n_reached.tolist() == [1] and c.p[0] == 1.0
