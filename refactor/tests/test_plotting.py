"""Plotting smoke tests.

We do not assert anything about pixel content, only that each function
constructs a Figure/Axes pair without raising, produces at least one line
or artist, and closes cleanly.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # keep tests headless

import matplotlib.pyplot as plt
import numpy as np
import pytest

from mdwater import plotting
from mdwater.observables.msd import MSDResult
from mdwater.observables.rdf import RDFResult


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


# ---------------------------------------------------------------------------
# Hull moving average
# ---------------------------------------------------------------------------
def test_hma_smooths_noisy_signal():
    rng = np.random.default_rng(0)
    signal = 3.0 + 0.5 * rng.standard_normal(200)
    smoothed = plotting.hull_moving_average(signal, window=20)
    tail = smoothed[~np.isnan(smoothed)]
    assert np.std(tail) < np.std(signal)
    assert np.isclose(np.nanmean(tail), signal.mean(), atol=0.2)


@pytest.mark.parametrize("window", [2, 5, 20, 51, 201])
def test_hma_constant_input_is_exact(window):
    # F20: a weighted average of a constant is that constant. Leading outputs whose
    # inputs are incomplete must be NaN, never a partial (zero-padded) average.
    y = plotting.hull_moving_average(np.full(1000, 1.0), window)
    root = max(2, int(round(np.sqrt(window))))
    first_valid = (window - 1) + (root - 1)
    assert np.all(np.isnan(y[:first_valid]))
    assert np.allclose(y[first_valid:], 1.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("window", [5, 20, 51, 201])
def test_hma_linear_input_has_fixed_lag(window):
    # A WMA with weights 1..n lags a straight line by (n-1)/3. Hull's combination
    # 2*WMA(half) - WMA(n) followed by WMA(root) is linear, so a line comes out as
    # the same line shifted by lag = (2*half - window - 1)/3 + (root - 1)/3.
    half = max(2, window // 2)
    root = max(2, int(round(np.sqrt(window))))
    lag = (2 * half - window - 1) / 3 + (root - 1) / 3
    t = np.arange(1000, dtype=float)
    y = plotting.hull_moving_average(2.0 + 0.5 * t, window)
    ok = ~np.isnan(y)
    assert np.flatnonzero(ok)[0] == (window - 1) + (root - 1)
    assert np.allclose(y[ok], 2.0 + 0.5 * (t[ok] - lag), rtol=0, atol=1e-9)


def test_hma_rejects_tiny_window():
    with pytest.raises(ValueError):
        plotting.hull_moving_average(np.arange(10), window=1)


# ---------------------------------------------------------------------------
# 1D plots
# ---------------------------------------------------------------------------
def _dummy_rdf(pair_type: str = "OO") -> RDFResult:
    r = np.linspace(0.1, 5.0, 100)
    gr = np.exp(-((r - 2.8) / 0.4) ** 2)
    return RDFResult(r=r, gr=gr, n_frames=10, pair_type=pair_type)


def test_plot_rdf_single():
    fig, ax = plotting.plot_rdf(_dummy_rdf())
    assert len(ax.lines) >= 1


def test_plot_rdf_multiple_with_labels():
    fig, ax = plotting.plot_rdf(
        [_dummy_rdf("OO"), _dummy_rdf("OH")],
        labels=["oxygen-oxygen", "oxygen-hydrogen"],
    )
    # Two curves + reference line at 1.0
    assert sum(1 for l in ax.lines if l.get_label() and not l.get_label().startswith("_")) >= 2


def test_plot_rdf_grid():
    fig, axes = plotting.plot_rdf_grid([_dummy_rdf("OO"), _dummy_rdf("HH")], ncols=2)
    assert axes.shape == (1, 2)


def test_plot_msd_with_diffusion_overlay():
    t = np.linspace(0, 10, 50)
    msd = 0.6 * t + 0.1 * t ** 0.5
    result = MSDResult(t=t, msd=msd, n_molecules=100)
    fig, ax = plotting.plot_msd(result, diffusion_coefficient=0.1)
    labels = [l.get_label() for l in ax.lines]
    assert any("0.1000" in l for l in labels)   # fitted D shown in the legend


def test_plot_rotational_msd_and_orientation():
    t = np.linspace(0, 5, 40)
    plotting.plot_rotational_msd(t, 0.3 * t, d_rot=0.075)
    plotting.plot_orientation_correlation(t, c1=np.exp(-t), c2=np.exp(-3 * t))


def test_plot_ion_distance_with_recombination_marker():
    d = np.linspace(6.0, 0.5, 50) + 0.05 * np.random.default_rng(0).standard_normal(50)
    fig, ax = plotting.plot_ion_distance(d, recombination_frame=45)
    # An axvline is added.
    assert len(ax.get_lines()) >= 2


def test_plot_ion_speed():
    oh = np.abs(np.random.default_rng(0).standard_normal(40))
    h3 = np.abs(np.random.default_rng(1).standard_normal(40))
    plotting.plot_ion_speed(oh, h3, dt_ps=0.05)


def test_plot_hbond_count_timeseries():
    counts = 1500 + 50 * np.sin(np.linspace(0, 6, 30))
    fig, ax = plotting.plot_hbond_count_timeseries(
        counts, n_water=608, smooth_window=5,
    )
    assert "per water" in ax.get_ylabel()


def test_plot_hbond_ratio_with_smoothing():
    rng = np.random.default_rng(0)
    oh = 5 + rng.standard_normal(50)
    h3 = 5 + rng.standard_normal(50)
    plotting.plot_hbond_ratio(oh, h3, n_water=608, smooth_window=6)


def test_plot_wire_length_histogram():
    lengths = np.array([1, 2, 2, 3, 3, 3, 4, 4, 5])
    fig, ax = plotting.plot_wire_length_histogram(lengths, bins=5)
    assert ax.patches  # histogram bars


# ---------------------------------------------------------------------------
# CSV grid loader
# ---------------------------------------------------------------------------
def test_plot_rdf_grid_from_directory(tmp_path):
    for label in ("OO", "OH"):
        r = np.linspace(0.1, 5.0, 40)
        gr = np.exp(-((r - 2.8) / 0.5) ** 2)
        np.savetxt(tmp_path / f"{label}_RDF_averaged.csv",
                   np.stack([gr, r]), delimiter=",")
    fig, axes = plotting.plot_rdf_grid_from_directory(tmp_path, ncols=2)
    assert axes.shape[0] * axes.shape[1] >= 2


def test_plot_rdf_grid_from_directory_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        plotting.plot_rdf_grid_from_directory(tmp_path)
