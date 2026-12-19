"""Plotting entry point for mdwater (kept for existing imports).

2D figures live in :mod:`mdwater.viz.plots` and are re-exported here unchanged, so
``from mdwater import plotting; plotting.plot_msd(...)`` keeps working; new code should
import ``mdwater.viz.plots`` directly. 3D structure pictures and animations are made
from scene files: :mod:`mdwater.viz.scene` (``results/build_scene.py``) and
:mod:`mdwater.viz.backends.pyvista` (``results/render_scene.py``).

Every function returns ``(fig, ax)``; no ``plt.show()``, no printing.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from matplotlib.figure import Figure

from mdwater.viz.plots import (  # noqa: F401  (re-exported 2D API)
    hull_moving_average,
    plot_hbond_count_timeseries,
    plot_hbond_ratio,
    plot_ion_distance,
    plot_ion_speed,
    plot_msd,
    plot_msd_decomposition,
    plot_orientation_correlation,
    plot_proton_jump_summary,
    plot_rdf,
    plot_rdf_grid,
    plot_rotational_msd,
    plot_wire_length_histogram,
    plot_wire_length_timeseries,
    plot_wire_oo_distance,
)
from mdwater.viz.style import StyleLike


def plot_rdf_grid_from_directory(directory: str | Path, *, ncols: int = 3,
                                 suffix: str = "_RDF_averaged.csv",
                                 style: StyleLike = None,
                                 figsize: tuple[float, float] | None = None,
                                 **opts) -> tuple[Figure, np.ndarray]:
    """Load every ``*<suffix>`` CSV in ``directory`` and plot them as a grid.

    Each CSV holds ``r`` and ``g(r)`` either as two rows (row 0 = g(r), row 1 = r) or as
    two columns (r, g(r)). Drawing is :func:`mdwater.viz.plots.plot_rdf_grid`.
    """
    directory = Path(directory)
    files = sorted(directory.glob(f"*{suffix}"))
    if not files:
        raise FileNotFoundError(f"no {suffix} files under {directory}")
    curves = []
    for f in files:
        data = np.loadtxt(f, delimiter=",")
        if data.ndim == 2 and data.shape[0] == 2:
            gr, r = data[0], data[1]
        elif data.ndim == 2 and data.shape[1] == 2:
            r, gr = data[:, 0], data[:, 1]
        else:
            raise ValueError(f"unexpected CSV shape {data.shape} in {f}")
        curves.append(SimpleNamespace(r=r, gr=gr, pair_type=f.name[: -len(suffix)]))
    opts.setdefault("title", "Radial distribution functions")
    return plot_rdf_grid(curves, ncols=ncols, style=style, figsize=figsize, **opts)


__all__ = [
    "hull_moving_average",
    "plot_hbond_count_timeseries",
    "plot_hbond_ratio",
    "plot_ion_distance",
    "plot_ion_speed",
    "plot_msd",
    "plot_msd_decomposition",
    "plot_orientation_correlation",
    "plot_proton_jump_summary",
    "plot_rdf",
    "plot_rdf_grid",
    "plot_rdf_grid_from_directory",
    "plot_rotational_msd",
    "plot_wire_length_histogram",
    "plot_wire_length_timeseries",
    "plot_wire_oo_distance",
]
