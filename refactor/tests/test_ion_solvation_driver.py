"""Event bookkeeping of results.ion_solvation (directions, counting rule, flags)."""
import numpy as np
import pytest

m = pytest.importorskip("results.ion_solvation")

BOX = np.array([30.0, 30.0, 30.0])


def _trace(T=120, hop=60):
    """H3O+ hops O0 -> O1 at ``hop``; OH- hops O5 -> O6 at ``hop`` (positions 2.5 A
    apart along x; partner far away)."""
    hi = np.where(np.arange(T) < hop, 0, 1)
    oi = np.where(np.arange(T) < hop, 5, 6)
    hp = np.where((np.arange(T) < hop)[:, None], [5.0, 5, 5], [7.5, 5, 5])
    op = np.where((np.arange(T) < hop)[:, None], [20.0, 5, 5], [22.5, 5, 5])
    return {"first_h3o": hi, "first_oh": oi, "h3o_pos": hp.astype(float),
            "oh_pos": op.astype(float), "box": np.tile(BOX, (T, 1)),
            "min_residence": np.array(5), "timestep_ps": np.array(5e-4)}


def test_hop_directions_follow_the_proton():
    ev = m.collect_events(_trace(), "run", None, None)
    h = [e for e in ev if e["type"] == "h3o_hop"]
    o = [e for e in ev if e["type"] == "oh_hop"]
    assert len(h) == 1 and len(o) == 1
    assert (h[0]["donor"], h[0]["acceptor"]) == (0, 1)      # H3O+ gives its proton away
    assert (o[0]["donor"], o[0]["acceptor"]) == (6, 5)      # the new OH- gave it to the old
    assert h[0]["frame0"] == 59                              # last frame before the hop step


def _ep(**kw):
    r = {"run": "run", "status": "ok", "n_links": 3, "first_cross_link": 3,
         "first_cross_fs": 4.0, "first_cross_frame": 100, "first_flip_link": 3,
         "first_leak_fs": None, "ref_oxygens": [10, 11, 12, 13]}
    r.update(kw)
    return r


def test_attempts_use_the_end_link_and_the_phase_b_counting_rule():
    pb = {"episodes": [
        _ep(),                                                     # OH end, committed
        _ep(first_cross_link=1, first_flip_link=2, first_cross_frame=200),   # H3O end, failed
        _ep(first_cross_link=2),                                   # middle: skipped
        _ep(first_leak_fs=2.0),                                    # leak before: skipped
        _ep(n_links=1, first_cross_link=1, ref_oxygens=[1, 2]),   # single link: skipped
        _ep(run="other"),                                          # other run: skipped
    ]}
    ev = [e for e in m.collect_events(_trace(), "run", pb, None) if "attempt" in e["type"]]
    assert [(e["type"], e["donor"], e["acceptor"], e["committed"], e["frame0"]) for e in ev] == [
        ("attempt_oh_end", 12, 13, True, 100), ("attempt_h3o_end", 10, 11, False, 200)]


def test_final_transfer_frame_is_first_frame_after_the_flip():
    pa = {"events": [{"name": "run", "status": "ok", "n_links": 2, "first_link": 2,
                      "wire_oxygens": [7, 8, 9], "recombination_frame": 1000,
                      "events_fs": [[[-0.4, 1]], [[-0.7, 1]]]}]}
    ev = [e for e in m.collect_events(_trace(), "run", None, pa) if "final" in e["type"]]
    # flip at -0.7 fs = -1.4 frames: delta > 0 first at frame 1000 - 1
    assert [(e["type"], e["donor"], e["acceptor"], e["frame0"]) for e in ev] == [
        ("final_oh_end", 8, 9, 999)]


def test_categories():
    np.testing.assert_array_equal(m._category(np.array([-1, 0, 2, 3, 4, 7]), "oh"),
                                  [-1, 0, 0, 1, 2, 3])
    np.testing.assert_array_equal(m._category(np.array([-1, 0, 1, 3]), "h3o"), [-1, 0, 1, 2])


def test_event_flags_from_window_shells():
    # OH hop and H3O hop read at tau = 0; an attempt read at tau = -1 (its tau = 0
    # already has the proton on the acceptor); one hop out of range
    shells = np.full((1, 4, 3, 5), -1, dtype=np.int16)
    shells[0, 0, 1] = (2, 0, 3, 0, 1)   # donor water donates nothing else; OH- total 4
    shells[0, 1, 1] = (0, 3, 0, 2, 1)   # H3O+ accepts none; water accepts nothing else
    shells[0, 3, 0] = (0, 3, 0, 2, 1)   # attempt at the H3O+ end, last frame before
    shells[0, 3, 1] = (1, 2, 0, 3, 0)   # ... after the crossing: reversed bond counted
    z = {"tau": np.array([-1, 0, 1]), "ev_shells": shells,
         "ev_type": np.array([1, 0, 0, 2], dtype=np.int8),
         "ev_in_range": np.array([True, True, False, True]),
         "ev_committed": np.array([True, True, True, False])}
    r = m.event_measures(z, 0)
    np.testing.assert_array_equal(r["water"][[0, 1, 3]], [1.0, 1.0, 1.0])
    np.testing.assert_array_equal(r["ion"][[0, 1, 3]], [0.0, 1.0, 1.0])   # OH- hyper
    assert r["ion_acc"].tolist() == [4, 0, -1, 0]
    assert np.isnan(r["water"][2]) and not r["valid"][2]


def test_back_hops_are_split_from_new_hops():
    """F29: O0 -> O1 -> O0 -> O2 is new, back, new."""
    host = np.repeat([0, 1, 0, 2], 30)
    x = np.array([5.0, 7.5, 5.0])[host]
    y = np.array([5.0, 5.0, 7.5])[host]
    z = _trace(T=120)
    z["first_h3o"], z["h3o_pos"] = host, np.c_[x, y, np.full(120, 5.0)]
    ev = [e for e in m.collect_events(z, "run", None, None) if e["type"] == "h3o_hop"]
    assert [e["back"] for e in ev] == [False, True, False]
    q = {"type": np.array(["h3o_hop"] * 3), "valid": np.ones(3, bool),
         "committed": np.ones(3, bool), "back": np.array([e["back"] for e in ev])}
    assert m._select(q, "h3o_hop", "new").tolist() == [True, False, True]
    assert m._select(q, "h3o_hop", "back").tolist() == [False, True, False]
    assert m._select(q, "h3o_hop", None).all()
