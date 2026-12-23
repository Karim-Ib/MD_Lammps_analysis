"""Episode outcomes and minima of results.capture_radius."""
import numpy as np
import pytest

m = pytest.importorskip("results.capture_radius")


def _run(recombined=True, T=100):
    """Samples every 5 frames; wire (n_oxy > 0) at frames 10-20 (3 links, then 2),
    40-45 (5 links) and 85-95 (2 links then 1) up to the trace end (T = 100)."""
    frames = np.arange(0, T, 5)
    n_oxy = np.zeros(frames.size)
    for f, n in ((10, 4), (15, 3), (20, 3), (40, 6), (45, 6), (85, 3), (90, 2), (95, 2)):
        n_oxy[frames == f] = n
    d = np.linspace(9.0, 2.5, T)
    return {"name": "r", "frames": frames, "stride": 5, "n_oxy": n_oxy,
            "oo": np.full(frames.size, 2.6), "distance": d, "n_trace": T,
            "recombined": recombined, "rec_frame": T, "dt_fs": 0.5}


def test_outcomes_and_minima():
    eps = m.episodes(_run(), missed=0)
    assert [e["outcome"] for e in eps] == ["failure", "failure", "success"]
    assert [e["min_links"] for e in eps] == [2.0, 5.0, 1.0]
    d = np.linspace(9.0, 2.5, 100)
    assert eps[0]["min_distance"] == pytest.approx(d[20])   # episode = [10, 21): last wire frame 20
    # final episode reached <= 1 link at frame 90: (100 - 90) * 0.5 fs before recombination
    assert eps[2]["fs_before_recombination"][1] == pytest.approx(5.0)


def test_unrecombined_run_last_episode_is_censored_and_dropped():
    eps = m.episodes(_run(recombined=False), missed=0)
    assert eps[-1]["outcome"] == "censored"
    c = m.committors(eps, ["r"])
    assert c["n_censored"] == 1 and c["n_success"] == 0 and c["n_episodes"] == 2


def test_merging_missed_samples_joins_episodes():
    # wire samples 20 and 40 have 3 missed samples between them (25, 30, 35)
    assert len(m.episodes(_run(), missed=0)) == 3
    assert len(m.episodes(_run(), missed=2)) == 3
    assert len(m.episodes(_run(), missed=3)) == 2


def test_final_episode_is_cut_at_the_clean_pre_transfer_frame():
    """F27: links reached only while the protons are already moving do not count."""
    r = _run()
    r["reference_frame"] = 87                               # clean 2-link wire at 85; 1 link at 90
    e = m.episodes(r, missed=0)[-1]
    assert e["outcome"] == "success" and e["min_links"] == 2.0
    assert 1 not in e["fs_before_recombination"]
    assert e["min_distance"] == pytest.approx(np.linspace(9.0, 2.5, 100)[87])
    r["reference_frame"] = 60                               # last clean wire before this episode
    e = m.episodes(r, missed=0)[-1]
    assert e["outcome"] == "success" and np.isnan(e["min_links"]) and np.isnan(e["min_distance"])
    c = m.committors(m.episodes(r, missed=0), ["r"])
    assert c["links"]["n_reached"][0] == 0 and c["n_success"] == 1
