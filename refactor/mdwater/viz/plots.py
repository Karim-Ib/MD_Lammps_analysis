"""All 2D figures (VIZ_SPEC §4).

Conventions for every function here:

- Inputs are arrays or ``mdwater.observables`` dataclasses; nothing is read from disk.
- Returns ``(fig, ax)``; multi-panel figures return ``(fig, axes)`` (an ndarray).
- Keyword options accepted by every function (``**opts``):
  ``title``, ``legend_loc``, ``xlabel``, ``ylabel``, ``xlim``, ``ylim``, ``xscale``, ``yscale``.
  ``title=None`` uses the function's default, ``""`` suppresses it; titles are drawn only
  when the style has ``titles=True`` (slides), so numbers never live only in a title.
  ``legend_loc`` is any matplotlib location, ``"outside"`` (right of the axes),
  ``"below"`` (one row under the figure; default for dense time series) or ``"none"``. In multi-panel figures ``title`` is the figure title, ``xlabel``/``xlim``/
  ``xscale`` apply to every panel and ``ylabel`` may be a sequence (one per panel).
- ``style`` is a :class:`~mdwater.viz.style.PlotStyle` or ``"thesis"``/``"slides"``;
  ``figsize`` overrides the size the style would choose. With ``ax=`` given, the caller's
  figure is used as is.
- Error bands are drawn whenever an uncertainty is passed; the legend says what it is.
- Plotted data equal what the corresponding driver computed: functions only draw.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from mdwater import constants
from mdwater.observables.hbond_network import ProtonJumpResult
from mdwater.observables.ion_msd import IonMSDAccumulator
from mdwater.observables.msd import MSDResult
from mdwater.observables.rdf import RDFResult
from mdwater.viz.style import (
    ANG,
    ANG2,
    BAND_ALPHA,
    COLORS,
    CYCLE,
    D_UNIT,
    H3O,
    OH,
    PM,
    RUNS_ALPHA,
    StyleLike,
    get_style,
    pm,
    species_color,
    species_label,
    style_context,
)

_OPTS = {"title", "legend_loc", "xlabel", "ylabel", "xlim", "ylim", "xscale", "yscale"}
TIME_PS = "$t$ (ps)"
LAG_PS = r"lag $\tau$ (ps)"
FS_BEFORE = "time before recombination (fs)"


# ---------------------------------------------------------------------------
# Smoothing
# ---------------------------------------------------------------------------
def _wma(x: NDArray[np.floating], window: int) -> NDArray[np.float64]:
    """Linear-weighted moving average (weights 1..n), left-padded with NaN."""
    x = np.asarray(x, dtype=np.float64)
    weights = np.arange(1, window + 1, dtype=np.float64)
    weights /= weights.sum()
    y = np.convolve(x, weights[::-1], mode="valid")
    pad = np.full(window - 1, np.nan)
    return np.concatenate([pad, y])


def hull_moving_average(x: NDArray[np.floating], window: int) -> NDArray[np.float64]:
    """Hull moving average smoothing.

    HMA(n) = WMA( 2 * WMA(x, n/2) - WMA(x, n), sqrt(n) )

    See Alan Hull (2005). It uses past points only, so it lags the data, and its
    negative weights can overshoot a step. Outputs whose inputs are incomplete -- the
    first ``(window - 1) + (root - 1)`` with ``root = round(sqrt(window))`` -- are NaN.
    """
    if window < 2:
        raise ValueError("HMA window must be >= 2")
    half = max(2, window // 2)
    root = max(2, int(round(np.sqrt(window))))
    x = np.asarray(x, dtype=np.float64)
    intermediate = 2.0 * _wma(x, half) - _wma(x, window)
    mask = ~np.isnan(intermediate)
    padded = np.where(mask, intermediate, 0.0)
    result = _wma(padded, root)
    result[~mask] = np.nan
    # The WMA(root) pass above saw zeros in place of the leading NaNs of
    # `intermediate`; its first fully valid output is (window-1) + (root-1).
    result[: (window - 1) + (root - 1)] = np.nan
    return result


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------
def _check_opts(opts: Mapping[str, Any]) -> None:
    bad = set(opts) - _OPTS
    if bad:
        raise TypeError(f"unknown option(s) {sorted(bad)}; allowed: {sorted(_OPTS)}")


def _axes(ax: Axes | None, st, figsize, width: float = 1.0,
          aspect: float | None = None) -> tuple[Figure, Axes]:
    if ax is not None:
        return ax.figure, ax
    fig, ax = plt.subplots(figsize=figsize or st.size(width, aspect))
    return fig, ax


def _panels(st, figsize, nrows: int, ncols: int, aspect: float, **kw):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize or st.size(1.0, aspect),
                             squeeze=False, **kw)
    return fig, axes


def _legend(ax: Axes, loc: str | None, **kw) -> None:
    if loc in (None, "none"):
        leg = ax.get_legend()
        if leg is not None:
            leg.remove()
        return
    handles, _ = ax.get_legend_handles_labels()
    if not handles:
        return
    if loc == "outside":
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0, **kw)
    elif loc == "below":
        leg = ax.get_legend()
        if leg is not None:
            leg.remove()
        kw = {k: v for k, v in kw.items() if k != "ncol"}
        ax.figure.legend(handles, _, loc="outside lower center",
                         ncol=min(3, len(handles)), **kw)
    else:
        ax.legend(loc=loc, **kw)


def _apply_axis(ax: Axes, xlabel=None, ylabel=None, xlim=None, ylim=None,
                xscale=None, yscale=None) -> None:
    if xscale:
        ax.set_xscale(xscale)
    if yscale:
        ax.set_yscale(yscale)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)


def _finish(ax: Axes, st, opts: Mapping[str, Any], *, title=None, xlabel=None,
            ylabel=None, legend_loc="best", legend_kw: Mapping | None = None) -> None:
    """Apply defaults, then the caller's overrides, to a single-panel figure."""
    _check_opts(opts)
    _apply_axis(ax,
                xlabel=opts.get("xlabel", xlabel), ylabel=opts.get("ylabel", ylabel),
                xlim=opts.get("xlim"), ylim=opts.get("ylim"),
                xscale=opts.get("xscale"), yscale=opts.get("yscale"))
    t = opts.get("title", title)
    if st.titles and t:
        ax.set_title(t)
    _legend(ax, opts.get("legend_loc", legend_loc), **(legend_kw or {}))


def _finish_panels(fig: Figure, axes: NDArray, st, opts: Mapping[str, Any], *,
                   title=None, legend_loc="best", letters: bool = True) -> None:
    """Multi-panel version: figure title, shared x options, per-panel ylabel, (a)(b)..."""
    _check_opts(opts)
    flat = [a for a in np.asarray(axes).ravel() if a.figure is fig and a.get_visible()]
    ylabels = opts.get("ylabel")
    if ylabels is not None and isinstance(ylabels, str):
        ylabels = [ylabels] * len(flat)
    for i, a in enumerate(flat):
        _apply_axis(a, xlabel=opts.get("xlabel") if "xlabel" in opts else None,
                    ylabel=ylabels[i] if ylabels is not None else None,
                    xlim=opts.get("xlim"), ylim=opts.get("ylim"),
                    xscale=opts.get("xscale"), yscale=opts.get("yscale"))
        loc = opts.get("legend_loc", legend_loc)
        if loc in (None, "none"):
            _legend(a, "none")
        elif a.get_legend() is not None and "legend_loc" in opts:
            _legend(a, loc)
        if letters and len(flat) > 1:
            a.text(0.0, 1.02, f"({chr(97 + i)})", transform=a.transAxes,
                   ha="left", va="bottom", fontweight="bold")
    t = opts.get("title", title)
    if st.titles and t:
        fig.suptitle(t)


def _panel_title(ax: Axes, st, text: str) -> None:
    if st.titles and text:
        ax.set_title(text)


def _band(ax: Axes, x, y, err, color, label=None, clip=None, **kw) -> None:
    """Shaded y +/- err where both are finite; a gap in the data is a gap in the band."""
    x = np.asarray(x); y = np.asarray(y); err = np.asarray(err)
    ok = np.isfinite(y) & np.isfinite(err)
    lo, hi = y - err, y + err
    if clip is not None:
        lo, hi = np.clip(lo, *clip), np.clip(hi, *clip)
    ax.fill_between(x, lo, hi, where=ok, color=color, alpha=BAND_ALPHA, linewidth=0,
                    label=label, **kw)


def _figure_legend(fig: Figure, ax: Axes, ncol: int = 4) -> None:
    """One legend for all panels, below them (handles taken from ``ax``)."""
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside lower center", ncol=min(ncol, len(handles)))


def _textbox(ax: Axes, text: str, loc: str = "lower right") -> None:
    pos = {"lower right": (0.98, 0.04, "right", "bottom"),
           "upper right": (0.98, 0.96, "right", "top"),
           "upper left": (0.02, 0.96, "left", "top"),
           "lower left": (0.02, 0.04, "left", "bottom")}[loc]
    ax.text(pos[0], pos[1], text, transform=ax.transAxes, ha=pos[2], va=pos[3],
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.8", lw=0.6))


def _event_line(ax: Axes, x, label: str | None = "recombination") -> None:
    ax.axvline(x, color=COLORS["event"], ls="--", lw=1.2, label=label)


_PAIR_LABEL = {"OO": "O-O", "OH": "O-H", "HH": "H-H",
               "OH_ion": f"O around {OH}", "H3O_ion": f"O around {H3O}"}
_PAIR_COLOR = {"OO": COLORS["water"], "OH_ion": COLORS["oh"], "H3O_ion": COLORS["h3o"]}


def _pair_label(pair: str) -> str:
    return _PAIR_LABEL.get(pair, pair.replace("_", " "))


def _rdf_color(pair: str, i: int) -> str:
    return _PAIR_COLOR.get(pair, CYCLE[(i + 1) % len(CYCLE)])


# ---------------------------------------------------------------------------
# RDF
# ---------------------------------------------------------------------------
def plot_rdf(result: RDFResult | Sequence[RDFResult], *, labels: Sequence[str] | None = None,
             sems: Sequence | None = None, sem_label: str = "block SEM",
             ax: Axes | None = None, style: StyleLike = None,
             figsize: tuple[float, float] | None = None, **opts) -> tuple[Figure, Axes]:
    """One or several RDFs on one axes; ``sems`` (per result, may hold None) as bands."""
    results = [result] if isinstance(result, RDFResult) else list(result)
    if labels is None:
        labels = [_pair_label(r.pair_type) for r in results]
    if len(labels) != len(results):
        raise ValueError("labels must have the same length as results")
    if sems is not None and len(sems) != len(results):
        raise ValueError("sems must have the same length as results")
    with style_context(style) as st:
        fig, ax = _axes(ax, st, figsize)
        any_band = False
        for i, (r, lbl) in enumerate(zip(results, labels)):
            c = _rdf_color(r.pair_type, i)
            ax.plot(r.r, r.gr, color=c, label=lbl)
            if sems is not None and sems[i] is not None:
                sem = np.asarray(sems[i])
                ax.fill_between(r.r, r.gr - sem, r.gr + sem, color=c, alpha=BAND_ALPHA,
                                linewidth=0)
                any_band = True
        ax.axhline(1.0, color=COLORS["reference"], linestyle=":", lw=0.8)
        if any_band:
            ax.fill_between([], [], [], color=COLORS["neutral"], alpha=BAND_ALPHA,
                            linewidth=0, label=f"band: {sem_label}")
        _finish(ax, st, opts, title="Radial distribution functions",
                xlabel=f"$r$ ({ANG})", ylabel="$g(r)$")
    return fig, ax


def plot_rdf_grid(results: Sequence[Any], *, ncols: int = 3,
                  labels: Sequence[str] | None = None, style: StyleLike = None,
                  figsize: tuple[float, float] | None = None, suptitle: str | None = None,
                  **opts) -> tuple[Figure, np.ndarray]:
    """One panel per RDF. ``results`` items need ``.r``, ``.gr`` and ``.pair_type``."""
    n = len(results)
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))
    if labels is None:
        labels = [_pair_label(r.pair_type) for r in results]
    if suptitle is not None and "title" not in opts:
        opts["title"] = suptitle
    with style_context(style) as st:
        fig, axes = _panels(st, figsize, nrows, ncols, aspect=0.38 * nrows * 3 / ncols)
        flat = axes.ravel()
        for i, (ax, r, lbl) in enumerate(zip(flat, results, labels)):
            ax.plot(r.r, r.gr, color=_rdf_color(r.pair_type, i), label=lbl)
            ax.axhline(1.0, color=COLORS["reference"], linestyle=":", lw=0.8)
            ax.set(xlabel=f"$r$ ({ANG})", ylabel="$g(r)$")
            ax.legend(loc="upper right")
        for spare in flat[n:]:
            fig.delaxes(spare)
        _finish_panels(fig, flat[:n], st, opts, title=None)
    return fig, axes


# ---------------------------------------------------------------------------
# MSD / reorientation
# ---------------------------------------------------------------------------
def plot_msd(result: MSDResult, *, diffusion_coefficient: float | None = None,
             diffusion_error: float | None = None, dimension: int = 3,
             fit_range: tuple[float, float] | None = None, loglog: bool = False,
             sem: NDArray[np.floating] | None = None, sem_label: str = "SEM",
             label: str | None = None, ax: Axes | None = None, style: StyleLike = None,
             figsize: tuple[float, float] | None = None, **opts) -> tuple[Figure, Axes]:
    """MSD(t) with an optional ``2 d D t`` line, marked fit range and log-log view."""
    with style_context(style) as st:
        fig, ax = _axes(ax, st, figsize)
        ax.plot(result.t, result.msd, color=COLORS["water"],
                label=label or f"MSD ({result.n_molecules} molecules)")
        if sem is not None:
            _band(ax, result.t, result.msd, sem, COLORS["water"], label=sem_label)
        if diffusion_coefficient is not None:
            d = diffusion_coefficient
            ax.plot(result.t, 2.0 * dimension * d * result.t, color=COLORS["reference"],
                    ls="--", lw=1.1,
                    label=f"${2 * dimension}Dt$, $D$ = {pm(d, diffusion_error)} {D_UNIT}")
        if fit_range is not None:
            ax.axvspan(*fit_range, color=COLORS["neutral"], alpha=0.12, lw=0, label="fit range")
        if loglog:
            opts.setdefault("xscale", "log")
            opts.setdefault("yscale", "log")
        _finish(ax, st, opts, title="Mean squared displacement", xlabel=LAG_PS,
                ylabel=f"MSD ({ANG2})", legend_loc="upper left")
    return fig, ax


def plot_rotational_msd(t: NDArray[np.floating], msd: NDArray[np.floating], *,
                        d_rot: float | None = None, ax: Axes | None = None,
                        style: StyleLike = None, figsize: tuple[float, float] | None = None,
                        **opts) -> tuple[Figure, Axes]:
    """Rotational MSD (rad^2) with optional ``4 D_r t`` line."""
    with style_context(style) as st:
        fig, ax = _axes(ax, st, figsize)
        ax.plot(t, msd, color=COLORS["water"], label="rotational MSD")
        if d_rot is not None:
            ax.plot(t, 4.0 * d_rot * t, color=COLORS["reference"], ls="--", lw=1.1,
                    label=f"$4D_rt$, $D_r$ = {d_rot:.4f} rad$^2$/ps")
        _finish(ax, st, opts, title="Rotational MSD", xlabel=LAG_PS,
                ylabel="$R(t)$ (rad$^2$)", legend_loc="upper left")
    return fig, ax


def plot_orientation_correlation(t: NDArray[np.floating], *,
                                 c1: NDArray[np.floating] | None = None,
                                 c2: NDArray[np.floating] | None = None,
                                 ax: Axes | None = None, style: StyleLike = None,
                                 figsize: tuple[float, float] | None = None,
                                 **opts) -> tuple[Figure, Axes]:
    """P1 and/or P2 dipole reorientation correlation functions."""
    if c1 is None and c2 is None:
        raise ValueError("at least one of c1, c2 must be provided")
    with style_context(style) as st:
        fig, ax = _axes(ax, st, figsize)
        if c1 is not None:
            ax.plot(t, c1, color=CYCLE[0],
                    label=r"$C_1(t)=\langle P_1(\hat\mu(t)\cdot\hat\mu(0))\rangle$")
        if c2 is not None:
            ax.plot(t, c2, color=CYCLE[1],
                    label=r"$C_2(t)=\langle P_2(\hat\mu(t)\cdot\hat\mu(0))\rangle$")
        ax.axhline(0.0, color=COLORS["reference"], linestyle=":", lw=0.8)
        _finish(ax, st, opts, title="Water dipole reorientation", xlabel=LAG_PS,
                ylabel="reorientation correlation")
    return fig, ax


# ---------------------------------------------------------------------------
# Ions
# ---------------------------------------------------------------------------
def plot_ion_distance(distance: NDArray[np.floating], *,
                      time: NDArray[np.floating] | None = None,
                      recombination_frame: int | None = None, ax: Axes | None = None,
                      style: StyleLike = None, figsize: tuple[float, float] | None = None,
                      **opts) -> tuple[Figure, Axes]:
    """Minimum-image OH- ... H3O+ distance over time (frame index if no ``time``)."""
    with style_context(style) as st:
        fig, ax = _axes(ax, st, figsize)
        x = np.arange(len(distance)) if time is None else np.asarray(time)
        ax.plot(x, distance, color=COLORS["water"], label=f"{OH}$\\cdots${H3O} distance")
        if recombination_frame is not None:
            marker = (x[recombination_frame] if 0 <= recombination_frame < len(x)
                      else recombination_frame)
            _event_line(ax, marker, label=f"recombination (frame {recombination_frame})")
        _finish(ax, st, opts, title=f"{OH} / {H3O} separation",
                xlabel="frame" if time is None else TIME_PS,
                ylabel=f"minimum-image distance ({ANG})")
    return fig, ax


def plot_ion_speed(oh_speed: NDArray[np.floating], h3o_speed: NDArray[np.floating], *,
                   dt_ps: float = 1.0, ax: Axes | None = None, style: StyleLike = None,
                   figsize: tuple[float, float] | None = None,
                   **opts) -> tuple[Figure, Axes]:
    """Ion speed time series for OH- and H3O+."""
    with style_context(style) as st:
        fig, ax = _axes(ax, st, figsize)
        ax.plot(np.arange(len(oh_speed)) * dt_ps, oh_speed, color=COLORS["oh"], label=OH)
        ax.plot(np.arange(len(h3o_speed)) * dt_ps, h3o_speed, color=COLORS["h3o"], label=H3O)
        _finish(ax, st, opts, title="Ion speed", xlabel=TIME_PS, ylabel=r"$|v(t)|$")
    return fig, ax


def plot_ion_counts(t: NDArray[np.floating], n_oh: NDArray, n_h3o: NDArray, *,
                    recombination_time: float | None = None, max_points: int = 20000,
                    ax: Axes | None = None, style: StyleLike = None,
                    figsize: tuple[float, float] | None = None,
                    **opts) -> tuple[Figure, Axes]:
    """Instantaneous OH-/H3O+ counts (nearest-O coordination), down-sampled for display."""
    T = len(t)
    ds = max(1, T // max_points)
    with style_context(style) as st:
        fig, ax = _axes(ax, st, figsize)
        ax.plot(t[::ds], n_oh[::ds], lw=0.6, color=COLORS["oh"], label=f"{OH} count")
        ax.plot(t[::ds], n_h3o[::ds], lw=0.6, color=COLORS["h3o"], alpha=0.8,
                label=f"{H3O} count")
        if recombination_time is not None:
            _event_line(ax, recombination_time,
                        label=f"recombination at {recombination_time:.2f} ps")
        _finish(ax, st, opts, title="Ion population (nearest-O coordination)",
                xlabel=TIME_PS, ylabel="instantaneous ion count", legend_loc="below")
    return fig, ax


def plot_ion_pair_distance(t: NDArray[np.floating], distance: NDArray[np.floating], *,
                           ax: Axes | None = None, style: StyleLike = None,
                           figsize: tuple[float, float] | None = None,
                           **opts) -> tuple[Figure, Axes]:
    """Ion separation for the frames where both ions exist (one dot per frame)."""
    with style_context(style) as st:
        fig, ax = _axes(ax, st, figsize)
        ax.plot(t, distance, ".", ms=2, color=COLORS["water"],
                label=f"{len(t)} frames with both ions")
        _finish(ax, st, opts, title="Ion-pair distance", xlabel=TIME_PS,
                ylabel=f"{OH}$\\cdots${H3O} distance ({ANG})")
    return fig, ax


# ---------------------------------------------------------------------------
# H-bond network
# ---------------------------------------------------------------------------
def plot_hbond_count_timeseries(counts: NDArray[np.floating], *,
                                frame_indices: NDArray | None = None,
                                n_water: int | None = None, smooth_window: int | None = None,
                                ax: Axes | None = None, style: StyleLike = None,
                                figsize: tuple[float, float] | None = None,
                                **opts) -> tuple[Figure, Axes]:
    """H-bonds per frame (or per-water participation 2 N_HB / N_water), optional HMA."""
    x = np.asarray(counts, dtype=np.float64)
    if n_water is not None and n_water > 0:
        x = 2.0 * x / n_water
        ylabel = "H-bonds per water (participation)"
    else:
        ylabel = "H-bonds per frame"
    with style_context(style) as st:
        fig, ax = _axes(ax, st, figsize)
        t = np.arange(len(x)) if frame_indices is None else np.asarray(frame_indices)
        ax.plot(t, x, "o-", markersize=2.5, lw=0.6, color=COLORS["water"], alpha=0.6,
                label="raw")
        if smooth_window is not None and smooth_window >= 2:
            ax.plot(t, hull_moving_average(x, smooth_window), color=COLORS["water"],
                    lw=st.line_width * 1.5, label=f"Hull MA (window {smooth_window})")
        _finish(ax, st, opts, title="Hydrogen-bond density", xlabel="frame", ylabel=ylabel, legend_loc="below")
    return fig, ax


def plot_hbond_ratio(oh_counts: NDArray[np.floating], h3o_counts: NDArray[np.floating],
                     n_water: int, *, smooth_window: int | None = None,
                     ax: Axes | None = None, style: StyleLike = None,
                     figsize: tuple[float, float] | None = None,
                     **opts) -> tuple[Figure, Axes]:
    """OH- and H3O+ H-bond counts normalised by N_water, optional HMA."""
    steps = np.arange(len(oh_counts))
    oh_ratio = np.asarray(oh_counts, dtype=np.float64) / n_water
    h3_ratio = np.asarray(h3o_counts, dtype=np.float64) / n_water
    with style_context(style) as st:
        fig, ax = _axes(ax, st, figsize)
        ax.plot(steps, oh_ratio, color=COLORS["oh"], alpha=0.5, lw=0.8, label=OH)
        ax.plot(steps, h3_ratio, color=COLORS["h3o"], alpha=0.5, lw=0.8, label=H3O)
        if smooth_window is not None and smooth_window >= 2:
            ax.plot(steps, hull_moving_average(oh_ratio, smooth_window), color=COLORS["oh"],
                    lw=st.line_width * 1.5, label=f"{OH} Hull MA")
            ax.plot(steps, hull_moving_average(h3_ratio, smooth_window), color=COLORS["h3o"],
                    lw=st.line_width * 1.5, label=f"{H3O} Hull MA")
        _finish(ax, st, opts, title="Ion H-bond network density", xlabel="frame",
                ylabel=r"$N_\mathrm{HB}/N_\mathrm{water}$", legend_loc="below")
    return fig, ax


def plot_ion_cluster_size(t: NDArray[np.floating], oh_bonds: NDArray, h3o_bonds: NDArray, *,
                          smooth_window: int, depth: int,
                          recombination_x: float | None = None, ax: Axes | None = None,
                          style: StyleLike = None, figsize: tuple[float, float] | None = None,
                          **opts) -> tuple[Figure, Axes]:
    """H-bonds within ``depth`` hops of each ion over time, raw and Hull-smoothed."""
    with style_context(style) as st:
        fig, ax = _axes(ax, st, figsize)
        ax.plot(t, oh_bonds, lw=0.7, color=COLORS["oh"], alpha=0.4, label=f"{OH} raw")
        ax.plot(t, h3o_bonds, lw=0.7, color=COLORS["h3o"], alpha=0.4, label=f"{H3O} raw")
        ax.plot(t, hull_moving_average(np.asarray(oh_bonds, dtype=float), smooth_window),
                lw=st.line_width * 1.5, color=COLORS["oh"],
                label=f"{OH} Hull MA (window {smooth_window})")
        ax.plot(t, hull_moving_average(np.asarray(h3o_bonds, dtype=float), smooth_window),
                lw=st.line_width * 1.5, color=COLORS["h3o"],
                label=f"{H3O} Hull MA (window {smooth_window})")
        if recombination_x is not None:
            _event_line(ax, recombination_x)
        ax.margins(x=0)
        _finish(ax, st, opts, title="Ion-local H-bond cluster size", xlabel=TIME_PS,
                ylabel=f"H-bonds within depth {depth} of ion", legend_loc="below")
    return fig, ax


def plot_wire_length_histogram(wire_lengths: NDArray[np.integer], *, bins: int = 10,
                               ax: Axes | None = None, style: StyleLike = None,
                               figsize: tuple[float, float] | None = None,
                               **opts) -> tuple[Figure, Axes]:
    """Histogram of H-bond wire lengths."""
    with style_context(style) as st:
        fig, ax = _axes(ax, st, figsize, width=0.6, aspect=0.75)
        ax.hist(np.asarray(wire_lengths), bins=bins, color=COLORS["wire"], edgecolor="white",
                linewidth=0.8)
        _finish(ax, st, opts, title="Ion-connecting H-bond wires",
                xlabel="wire length (H-bonds)", ylabel="occurrences", legend_loc="none")
    return fig, ax


def plot_wire_length_timeseries(n_oxygens: NDArray[np.integer], *,
                                time: NDArray[np.floating] | None = None,
                                recombination_x: float | None = None,
                                smooth_window: int | None = None, ax: Axes | None = None,
                                style: StyleLike = None,
                                figsize: tuple[float, float] | None = None,
                                **opts) -> tuple[Figure, Axes]:
    """Oxygens in the directed H3O+ -> OH- wire per frame (0 = no wire); wire frames shaded."""
    n = np.asarray(n_oxygens, dtype=float)
    x = np.arange(n.size) if time is None else np.asarray(time, dtype=float)
    with style_context(style) as st:
        fig, ax = _axes(ax, st, figsize)
        ax.fill_between(x, 0, n, where=n > 0, step="mid", alpha=BAND_ALPHA,
                        color=COLORS["wire"], linewidth=0, label="wire present")
        ax.plot(x, n, lw=0.8, color=COLORS["wire"])
        if smooth_window:
            ax.plot(x, hull_moving_average(n, smooth_window), lw=st.line_width * 1.5,
                    color=COLORS["wire"], ls="--", label=f"Hull MA (window {smooth_window})")
        if recombination_x is not None:
            _event_line(ax, recombination_x)
        ax.margins(x=0)
        _finish(ax, st, opts, title="Grotthuss wire length",
                xlabel="frame" if time is None else TIME_PS, ylabel="oxygens in wire",
                legend_loc="below")
    return fig, ax


def plot_wire_oo_distance(oo_distance: NDArray[np.floating], *,
                          time: NDArray[np.floating] | None = None,
                          recombination_x: float | None = None, ax: Axes | None = None,
                          style: StyleLike = None, figsize: tuple[float, float] | None = None,
                          **opts) -> tuple[Figure, Axes]:
    """Mean O-O distance along the connecting wire vs time (NaN = no wire, left as gaps)."""
    d = np.asarray(oo_distance, dtype=float)
    x = np.arange(d.size) if time is None else np.asarray(time, dtype=float)
    with style_context(style) as st:
        fig, ax = _axes(ax, st, figsize)
        ax.plot(x, d, lw=0.8, color=COLORS["wire"], marker=".", ms=2, ls="-",
                label="mean O-O along wire")
        if recombination_x is not None:
            _event_line(ax, recombination_x)
        ax.margins(x=0)
        _finish(ax, st, opts, title="Mean O-O distance along the ion wire",
                xlabel="frame" if time is None else TIME_PS,
                ylabel=f"mean O-O distance in wire ({ANG})")
    return fig, ax


def plot_cutoff_scan(cutoff: Sequence[float], wire_percent: Sequence[float],
                     mean_wire_oxygens: Sequence[float], oh_bonds: Sequence[float],
                     h3o_bonds: Sequence[float], *,
                     hop_ready: float = constants.HBOND_OO_HOPREADY_ANGSTROM,
                     structural: float = constants.HBOND_OO_CUTOFF_ANGSTROM,
                     style: StyleLike = None, figsize: tuple[float, float] | None = None,
                     **opts) -> tuple[Figure, np.ndarray]:
    """Wire statistics against the H-bond O-O cutoff, reference cutoffs marked."""
    with style_context(style) as st:
        fig, axes = _panels(st, figsize, 1, 3, aspect=0.33)
        ax = axes[0]
        ax[0].plot(cutoff, wire_percent, "o-", color=COLORS["wire"])
        ax[0].set_ylabel("wire present (% of frames)")
        ax[1].plot(cutoff, mean_wire_oxygens, "o-", color=COLORS["wire"])
        ax[1].set_ylabel("mean oxygens in wire")
        ax[2].plot(cutoff, oh_bonds, "o-", color=COLORS["oh"], label=OH)
        ax[2].plot(cutoff, h3o_bonds, "s-", color=COLORS["h3o"], label=H3O)
        ax[2].set_ylabel("mean cluster bonds")
        for i, a in enumerate(ax):
            a.set_xlabel(f"O-O cutoff ({ANG})")
            a.axvline(hop_ready, ls=":", c=COLORS["reference"], lw=1,
                      label=f"hop-ready {hop_ready} {ANG}" if i == 2 else None)
            a.axvline(structural, ls="--", c=COLORS["reference"], lw=1,
                      label=f"structural {structural} {ANG}" if i == 2 else None)
        ax[2].legend(loc="best")
        _finish_panels(fig, ax, st, opts, title="Wire statistics vs H-bond cutoff")
    return fig, ax


# ---------------------------------------------------------------------------
# Grotthuss / mechanism
# ---------------------------------------------------------------------------
def plot_proton_jump_summary(result: ProtonJumpResult, *, timestep_ps: float = 1.0,
                             style: StyleLike = None,
                             figsize: tuple[float, float] | None = None,
                             **opts) -> tuple[Figure, np.ndarray]:
    """(a) cumulative committed hops; (b) magnitudes of the summed hop vector, the
    vehicular remainder and the net displacement of one realisation. The mechanism
    fraction is D_hop/D_total from the MSD decomposition, not this projection."""
    T = result.committed_index.size
    t = np.arange(T) * timestep_ps
    cum = np.zeros(T)
    if result.jump_frames.size:
        cum[result.jump_frames] = 1
    cum = np.cumsum(cum)
    with style_context(style) as st:
        fig, axes = _panels(st, figsize, 1, 2, aspect=0.4)
        ax = axes[0]
        ax[0].plot(t, cum, color=COLORS["hop"])
        ax[0].set(xlabel=TIME_PS, ylabel="cumulative committed hops")
        ax[0].margins(x=0)
        _textbox(ax[0], f"{result.n_jumps} hops\n"
                        f"{result.jump_rate_per_frame * 1000:.2f} per 1000 frames\n"
                        f"mean hop {result.mean_jump_distance:.2f} {ANG}", loc="upper left")
        labels = ["proton\nhops", "vehicular\ndrift", "net"]
        vals = [result.jump_vector_distance, result.vehicular_vector_distance,
                result.net_distance]
        bars = ax[1].bar(labels, vals, color=[COLORS["hop"], COLORS["vehicular"],
                                              COLORS["total"]], edgecolor="white")
        ax[1].set(ylabel=f"displacement vector magnitude ({ANG})")
        ax[1].grid(False, axis="x")
        for b, v in zip(bars, vals):
            ax[1].text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center",
                       va="bottom")
        _panel_title(ax[1], st, "displacement vectors, one realisation")
        _finish_panels(fig, ax, st, opts, title=None)
    return fig, ax


def plot_msd_decomposition(acc: IonMSDAccumulator, *, fit: dict | None = None,
                           bands: tuple | None = None, band_label: str = "block SEM",
                           max_lag_fraction: float = 0.5,
                           run_coverage: tuple[int, float | None, float | None] | None = None,
                           ax: Axes | None = None, style: StyleLike = None,
                           figsize: tuple[float, float] | None = None,
                           **opts) -> tuple[Figure, Axes]:
    """Vehicular / hop / cross decomposition of an ion MSD.

    MSD_tot = MSD_veh + MSD_hop + 2 MSD_cross by construction (dotted overlay). Negative
    cross = back-hopping anti-correlation. ``fit`` (from ``fit_diffusion`` or
    ``jackknife_diffusion``) puts the D values in a text box. ``bands`` =
    ``(tau, {kind: (msd, sem)})``. ``run_coverage`` = ``(n_runs, tau_all, tau_one)``
    shades lags where fewer than ``n_runs`` runs (grey) or a single run (red) contribute.
    """
    t = acc.lag_times
    keep = acc.n > 0
    if keep.any():
        last = int(np.max(np.where(keep))) + 1
        last = max(2, int(last * max_lag_fraction))
    else:
        last = t.size
    sl = slice(0, last)
    two_cross = 2.0 * acc.msd_cross
    colmap = {"tot": COLORS["total"], "veh": COLORS["vehicular"], "hop": COLORS["hop"],
              "cross": COLORS["cross"]}
    def _d(key: str) -> str:
        """', D = v ± e' for the legend, or '' without a fit."""
        if fit is None:
            return ""
        v = fit[key]
        txt = pm(v[0], v[1]) if isinstance(v, (tuple, list)) else f"{v:.4f}"
        return f", $D$ = {txt}"

    with style_context(style) as st:
        fig, ax = _axes(ax, st, figsize, aspect=0.6)
        ax.plot(t[sl], acc.msd_tot[sl], color=colmap["tot"], lw=st.line_width * 1.5,
                label=f"total{_d('D_total')}")
        ax.plot(t[sl], acc.msd_veh[sl], color=colmap["veh"],
                label=f"vehicular{_d('D_vehicular')}")
        ax.plot(t[sl], acc.msd_hop[sl], color=colmap["hop"],
                label=f"hop (Grotthuss){_d('D_hop')}")
        ax.plot(t[sl], two_cross[sl], color=colmap["cross"],
                label=rf"$2\times$cross{_d('D_cross')}")
        ax.plot(t[sl], (acc.msd_veh + acc.msd_hop + two_cross)[sl], color=COLORS["total"],
                lw=0.8, ls=":", label=r"veh + hop + $2\times$cross")
        ax.axhline(0.0, color=COLORS["reference"], lw=0.6)
        if bands is not None:
            bt, bdict = bands
            for kind, (curve, sem) in bdict.items():
                scale = 2.0 if kind == "cross" else 1.0
                m = np.isfinite(sem)
                ax.fill_between(bt[m], scale * (curve[m] - sem[m]),
                                scale * (curve[m] + sem[m]), color=colmap[kind],
                                alpha=0.18, linewidth=0)
            ax.fill_between([], [], [], color=COLORS["neutral"], alpha=0.18, linewidth=0,
                            label=f"band: {band_label}")
        if run_coverage is not None:
            n_runs, tau_all, tau_one = run_coverage
            xmax = ax.get_xlim()[1]
            if tau_all is not None and tau_all < xmax:
                ax.axvspan(tau_all, min(tau_one, xmax), color="grey", alpha=0.10, zorder=0)
                ax.axvline(tau_all, ls=":", c="grey", lw=1.2,
                           label=rf"$<${n_runs} runs ($\tau>${tau_all:.0f} ps)")
            if tau_one is not None and tau_one < xmax:
                ax.axvspan(tau_one, xmax, color=COLORS["h3o"], alpha=0.10, zorder=0)
                ax.axvline(tau_one, ls=":", c=COLORS["h3o"], lw=1.2,
                           label=rf"single run ($\tau>${tau_one:.0f} ps)")
        _finish(ax, st, opts,
                title=f"{species_label(acc.species)} MSD decomposition ({acc.n_runs} run(s))",
                xlabel=LAG_PS, ylabel=f"MSD ({ANG2})", legend_loc="upper left",
                legend_kw={"title": f"$D$ in {D_UNIT}" if fit is not None else None})
    return fig, ax


def plot_min_residence_scan(threshold_fs: NDArray[np.floating],
                            species: Mapping[str, Mapping[str, Any]], *,
                            style: StyleLike = None,
                            figsize: tuple[float, float] | None = None,
                            **opts) -> tuple[Figure, np.ndarray]:
    """D components (top) and surviving hops per run (bottom) vs the de-rattle threshold.

    ``species[sp]`` holds ``{"D_total": {"value": [...], "error": [...]}, ...,
    "mean_hops_per_run": [...]}`` as written by ``scan_min_residence``.
    """
    fs = np.asarray(threshold_fs, dtype=float)
    names = list(species)
    with style_context(style) as st:
        fig, axes = _panels(st, figsize, 2, len(names), aspect=0.75)
        for col, sp in enumerate(names):
            d = species[sp]
            ax = axes[0, col]
            for k, c, lab in (("D_total", COLORS["total"], r"$D_\mathrm{tot}$"),
                              ("D_vehicular", COLORS["vehicular"], r"$D_\mathrm{veh}$"),
                              ("D_hop", COLORS["hop"], r"$D_\mathrm{hop}$"),
                              ("D_cross", COLORS["cross"], r"$D_\mathrm{cross}$")):
                v = np.asarray(d[k]["value"]); e = np.asarray(d[k]["error"])
                ax.errorbar(fs, v, yerr=e, marker="o", ms=3, capsize=2, color=c, label=lab)
            ax.axhline(0, c=COLORS["reference"], lw=0.6)
            ax.set_xscale("log")
            ax.set_xlabel("de-rattle threshold (fs)")
            ax.set_ylabel(f"$D$ ({D_UNIT})")
            _textbox(ax, species_label(sp), loc="upper right")
            ax = axes[1, col]
            ax.loglog(fs, d["mean_hops_per_run"], "o-", color=COLORS["hop"], ms=3)
            ax.set_xlabel("de-rattle threshold (fs)")
            ax.set_ylabel("committed hops per run")
            ax.grid(alpha=0.3, which="both")
            _textbox(ax, species_label(sp), loc="upper right")
        _figure_legend(fig, axes[0, 0])
        _finish_panels(fig, axes, st, opts,
                       title="Hop / vehicular split vs the de-rattle threshold")
    return fig, axes


# ---------------------------------------------------------------------------
# Ensemble figures
# ---------------------------------------------------------------------------
def plot_ensemble_rdf(panels: Sequence[Mapping[str, Any]], *, style: StyleLike = None,
                      figsize: tuple[float, float] | None = None,
                      **opts) -> tuple[Figure, np.ndarray]:
    """Ensemble g(r) per pair type with the individual runs behind.

    Each panel: ``{"pair": "OO", "r", "g", "err", "runs": [(r, g), ...]}``; ``err`` is the
    across-run jackknife error (NaN = none).
    """
    with style_context(style) as st:
        fig, axes = _panels(st, figsize, 1, len(panels), aspect=0.36)
        ax = axes[0]
        for a, p in zip(ax, panels):
            r, g, e = p["r"], p["g"], p["err"]
            c = _rdf_color(p["pair"], 0)
            for i, (rr, gg) in enumerate(p.get("runs", ())):
                a.plot(rr, gg, lw=0.7, alpha=RUNS_ALPHA, color=COLORS["runs"],
                       label="individual runs" if i == 0 else None)
            a.plot(r, g, color=c, label="ensemble mean")
            if np.isfinite(e).any():
                a.fill_between(r, g - e, g + e, alpha=BAND_ALPHA, color=c, linewidth=0,
                               label="across-run jackknife")
            a.axhline(1.0, ls=":", c=COLORS["reference"], lw=0.8)
            a.set_xlabel(f"$r$ ({ANG})"); a.set_ylabel("$g(r)$")
            _textbox(a, f"{_pair_label(p['pair'])}\nfirst peak {r[np.argmax(g)]:.2f} {ANG}",
                     loc="upper right")
        _figure_legend(fig, ax[0])
        _finish_panels(fig, ax, st, opts, title="Ensemble radial distribution functions")
    return fig, ax


def plot_ensemble_msd(t: NDArray, msd: NDArray, err: NDArray, *,
                      runs: Sequence[tuple[NDArray, NDArray]] = (),
                      d_value: float | None = None, d_error: float | None = None,
                      style: StyleLike = None, figsize: tuple[float, float] | None = None,
                      **opts) -> tuple[Figure, np.ndarray]:
    """(a) ensemble oxygen MSD, runs behind, 6Dt line; (b) local log-log slope."""
    with style_context(style) as st:
        fig, axes = _panels(st, figsize, 1, 2, aspect=0.38)
        ax = axes[0]
        for i, (rt, rm) in enumerate(runs):
            ax[0].plot(rt, rm, lw=0.7, alpha=RUNS_ALPHA, color=COLORS["runs"],
                       label="individual runs" if i == 0 else None)
        ax[0].plot(t, msd, color=COLORS["water"], label="ensemble mean")
        if np.isfinite(err).any():
            ax[0].fill_between(t, msd - err, msd + err, alpha=BAND_ALPHA,
                               color=COLORS["water"], linewidth=0,
                               label="across-run jackknife")
        if d_value is not None:
            e = d_error if d_error and np.isfinite(d_error) else None
            ax[0].plot(t, 6.0 * d_value * t, "--", c=COLORS["reference"], lw=1.1,
                       label=f"$6Dt$, $D$ = {pm(d_value, e)} {D_UNIT}")
        ax[0].set_xlabel(LAG_PS); ax[0].set_ylabel(f"MSD ({ANG2})")
        ax[0].legend(loc="upper left")
        ok = (t > 0) & (msd > 0)
        ax[1].semilogx(t[ok], np.gradient(np.log(msd[ok]), np.log(t[ok])),
                       color=COLORS["water"], lw=1.2, label="local slope")
        ax[1].axhline(1.0, ls="--", c=COLORS["reference"], lw=1, label="diffusive (slope 1)")
        ax[1].set_ylim(0, 2.2)
        ax[1].set_xlabel(LAG_PS); ax[1].set_ylabel(r"$d\ln\mathrm{MSD}/d\ln\tau$")
        ax[1].legend(loc="lower right")
        _finish_panels(fig, ax, st, opts, title="Ensemble oxygen MSD")
    return fig, ax


def plot_recombination_survival(t: NDArray, survival: NDArray, names: Sequence[str],
                                times: Sequence[float | None], *, n_recombined: int,
                                n_runs: int, n_censored: int, style: StyleLike = None,
                                figsize: tuple[float, float] | None = None,
                                **opts) -> tuple[Figure, np.ndarray]:
    """(a) Kaplan-Meier S(t) = P(still ionised); (b) per-run times, censored runs marked."""
    with style_context(style) as st:
        fig, axes = _panels(st, figsize, 1, 2, aspect=0.38)
        ax = axes[0]
        ax[0].step(np.atleast_1d(t), np.atleast_1d(survival), where="post",
                   color=COLORS["water"], label="Kaplan-Meier estimate")
        ax[0].set_ylim(-0.05, 1.05)
        ax[0].set_xlabel(TIME_PS); ax[0].set_ylabel(r"$S(t)$ = P(still ionised)")
        _textbox(ax[0], f"{n_recombined}/{n_runs} recombined\n{n_censored} censored",
                 loc="upper right")
        y = np.arange(len(names))
        ax[1].barh(y, [v if v is not None else 0 for v in times],
                   color=[COLORS["runs"] if v is None else COLORS["water"] for v in times])
        for i, v in enumerate(times):
            ax[1].text(1, i, "  censored (never recombined)" if v is None
                       else f"  {v:.2f} ps", va="center",
                       color="black" if v is None else "white")
        ax[1].set_yticks(y); ax[1].set_yticklabels([n.replace("_", " ") for n in names])
        ax[1].set_xlabel("recombination time (ps)")
        ax[1].grid(False, axis="y")
        _finish_panels(fig, ax, st, opts, title="Recombination times")
    return fig, ax


# ---------------------------------------------------------------------------
# Pre-recombination wire geometry
# ---------------------------------------------------------------------------
_LINK_SET = (("max", COLORS["vehicular"]), ("mean", COLORS["total"]), ("min", COLORS["hop"]))


def plot_link_resolved_pooled(t: NDArray, pooled: Mapping[str, tuple[NDArray, NDArray]], *,
                              approach_ps: float, n_events: int, style: StyleLike = None,
                              figsize: tuple[float, float] | None = None,
                              **opts) -> tuple[Figure, np.ndarray]:
    """All wire lengths pooled through length-controlled per-link residuals.

    ``pooled`` keys: ``res_max``, ``res_mean``, ``res_min``, ``frac_compressed``,
    ``n_links``; each ``(mean, jackknife error)`` per time bin.
    """
    with style_context(style) as st:
        fig, axes = _panels(st, figsize, 3, 1, aspect=1.25, sharex=True,
                            gridspec_kw={"height_ratios": [1.6, 1, 1]})
        ax = axes[:, 0]
        for (k, colour), lab in zip(_LINK_SET, ("least compressed link", "mean over links",
                                                "most compressed link")):
            m, e = pooled[f"res_{k}"]
            ax[0].plot(t, m, color=colour, label=lab)
            _band(ax[0], t, m, e, colour)
        ax[0].fill_between([], [], [], color=COLORS["neutral"], alpha=BAND_ALPHA, lw=0,
                           label="jackknife over events")
        ax[0].axhline(0, c=COLORS["reference"], lw=0.8)
        ax[0].set_ylabel(f"link O-O minus same link in\nnon-reactive wires ({ANG})")
        ax[0].legend(loc="lower left")
        m, e = pooled["frac_compressed"]
        ax[1].plot(t, m, color=COLORS["wire"])
        _band(ax[1], t, m, e, COLORS["wire"], clip=(0, 1))
        ax[1].axhline(0.5, ls=":", c=COLORS["reference"], lw=1, label="no compression (0.5)")
        ax[1].legend(loc="lower left")
        ax[1].set_ylim(0, 1.05)
        ax[1].set_ylabel("fraction of links\nbelow reference")
        m, e = pooled["n_links"]
        ax[2].plot(t, m, color=COLORS["neutral"])
        _band(ax[2], t, m, e, COLORS["neutral"])
        ax[2].set_ylabel("links in the wire")
        ax[2].set_xlabel(FS_BEFORE)
        for a in ax:
            a.axvline(0, ls="--", c=COLORS["event"], lw=1.2)
            a.set_xlim(-approach_ps * 1000.0, 0)
        _textbox(ax[0], f"{n_events} events", loc="upper left")
        _finish_panels(fig, ax, st, opts,
                       title=f"Link-resolved compression, all wire lengths ({n_events} events)")
    return fig, ax


def plot_link_resolved_by_length(t: NDArray, panels: Sequence[tuple[int, Mapping]], *,
                                 approach_ps: float, n_events: int, style: StyleLike = None,
                                 figsize: tuple[float, float] | None = None,
                                 **opts) -> tuple[Figure, np.ndarray]:
    """Per wire length k: longest / mean / shortest link (top) and their spread (bottom).

    ``panels`` = ``[(k, {"max": (m, e), "mean": ..., "min": ..., "spread": ...}), ...]``.
    """
    with style_context(style) as st:
        fig, axes = _panels(st, figsize, 2, len(panels), aspect=0.75, sharex=True)
        for col, (k, c) in enumerate(panels):
            ax = axes[0, col]
            for (key, colour), lab in zip(_LINK_SET, ("longest link", "mean", "shortest link")):
                m, e = c[key]
                ax.plot(t, m, color=colour, label=lab)
                _band(ax, t, m, e, colour)
            ax.set_ylabel(f"O-O along wire ({ANG})")
            _textbox(ax, f"{k}-oxygen wire ({k - 1} links)", loc="upper left")
            ax.axvline(0, ls="--", c=COLORS["event"], lw=1.2)
            ax = axes[1, col]
            m, e = c["spread"]
            ax.plot(t, m, color=COLORS["total"])
            _band(ax, t, m, e, COLORS["total"])
            ax.set_ylabel(f"spread = longest $-$ shortest ({ANG})")
            ax.set_xlabel(FS_BEFORE)
            ax.axvline(0, ls="--", c=COLORS["event"], lw=1.2)
        for a in axes.ravel():
            a.set_xlim(-approach_ps * 1000.0, 0)
        axes[0, 0].fill_between([], [], [], color=COLORS["neutral"], alpha=BAND_ALPHA, lw=0,
                                label=f"jackknife over {n_events} events")
        _figure_legend(fig, axes[0, 0])
        _finish_panels(fig, axes, st, opts,
                       title=f"Link-resolved wire geometry ({n_events} events)")
    return fig, axes


def plot_compression_ensemble(t: NDArray, t2: NDArray, residuals: Sequence[NDArray],
                              r_mean: NDArray, r_err: NDArray, p_mean: NDArray,
                              p_err: NDArray, d_mean: NDArray, d_err: NDArray, *,
                              window_fs: float, style: StyleLike = None,
                              figsize: tuple[float, float] | None = None,
                              **opts) -> tuple[Figure, np.ndarray]:
    """(a) wire-length-controlled O-O residual per event and mean +/- jackknife, the
    stretch that stays > 2 sigma below 0 up to the event shaded; (b) P(wire); (c) ion separation."""
    n = len(residuals)
    with style_context(style) as st:
        fig, axes = _panels(st, figsize, 3, 1, aspect=1.15, sharex=True,
                            gridspec_kw={"height_ratios": [1.5, 1, 1]})
        ax = axes[:, 0]
        for i, res in enumerate(residuals):
            ax[0].plot(t, res, lw=0.8, alpha=RUNS_ALPHA, color=COLORS["runs"],
                       label="individual events" if i == 0 else None)
        ax[0].axhline(0, c=COLORS["reference"], lw=0.8)
        ax[0].plot(t, r_mean, color=COLORS["wire"], lw=st.line_width * 1.5, marker="o", ms=3,
                   label=f"mean of {n} events")          # markers: bins between two gaps
        _band(ax[0], t, r_mean, r_err, COLORS["wire"], label="jackknife over runs")
        ax[0].set_ylabel(f"wire O-O minus typical\nwire of same length ({ANG})")
        sig = (np.isfinite(r_mean) & np.isfinite(r_err) & (r_err > 0)
               & (r_mean < -2 * r_err))
        known = np.flatnonzero(np.isfinite(r_mean) & np.isfinite(r_err) & (r_err > 0))
        not_sig = known[~sig[known]]                 # same rule as the onset in the stats JSON
        if not_sig.size:
            sig[:not_sig.max() + 1] = False
        if sig.any():
            onset_t = float(t[np.flatnonzero(sig).min()])
            width = abs(onset_t) + (t[1] - t[0]) / 2
            ax[0].axvspan(onset_t - (t[1] - t[0]) / 2, 0, color=COLORS["wire"], alpha=0.10,
                          zorder=0, label=rf"$>2\sigma$ below 0 (last {width:.0f} fs)")
            deep = int(np.nanargmin(r_mean))
            ax[0].annotate(f"{r_mean[deep]:.3f} {PM} {r_err[deep]:.3f} {ANG}",
                           xy=(t[deep], r_mean[deep]), xytext=(-120, -28),
                           textcoords="offset points",
                           arrowprops=dict(arrowstyle="->", color=COLORS["reference"],
                                           lw=1.0))
        ax[0].legend(loc="lower left")
        ax[1].plot(t2, p_mean, color=COLORS["wire"])
        _band(ax[1], t2, p_mean, p_err, COLORS["wire"], clip=(0, 1))
        ax[1].set_ylabel(f"P(directed\n{H3O}$\\to${OH} wire)")
        ax[1].set_ylim(0, 1.02)
        ax[2].plot(t2, d_mean, color=COLORS["water"])
        _band(ax[2], t2, d_mean, d_err, COLORS["water"])
        ax[2].set_ylabel(f"{OH}$\\cdots${H3O}\nseparation ({ANG})")
        ax[2].set_xlabel(FS_BEFORE)
        for a in ax:
            a.axvline(0, ls="--", c=COLORS["event"], lw=1.2)
            a.set_xlim(-window_fs, 0)
        _finish_panels(fig, ax, st, opts,
                       title=f"Wire compression preceding recombination ({n} events)")
    return fig, ax


def _link_style(i: int) -> dict:
    """Colour + dash for link i; dashes start once the categorical cycle repeats."""
    return {"color": CYCLE[i % len(CYCLE)],
            "ls": ("-", "--", ":")[min(i // len(CYCLE), 2)]}


def plot_wire_compression_run(tau_fs: NDArray, n_oxygens: NDArray, links: Sequence[NDArray],
                              oo_mean: NDArray, ion_distance: NDArray,
                              lengths: Sequence[int], episode_min: NDArray, terminal: int, *,
                              hbond_cutoff: float, style: StyleLike = None,
                              figsize: tuple[float, float] | None = None,
                              **opts) -> tuple[Figure, np.ndarray]:
    """One run: (a) per-link O-O within constant-wire-length stretches; (b) wire length;
    (c) ion separation; (d) most-compressed residual per wire episode, terminal marked.

    ``links[i]`` is the per-link O-O array of sample i (link 1 starts at H3O+).
    """
    with style_context(style) as st:
        fig, axes = _panels(st, figsize, 4, 1, aspect=1.35,
                            gridspec_kw={"height_ratios": [1.6, 0.8, 0.8, 1.2]})
        ax = axes[:, 0]
        n_oxy = np.asarray(n_oxygens)
        for k in lengths:
            at_k = np.flatnonzero(n_oxy == k)
            if at_k.size == 0:
                continue
            for seg in np.split(at_k, np.flatnonzero(np.diff(at_k) > 1) + 1):
                if seg.size < 2:
                    continue
                for li in range(links[seg[0]].size):
                    ax[0].plot(tau_fs[seg], [links[i][li] for i in seg], lw=1.0,
                               **_link_style(li))
        for li in range(max((links[i].size for i in np.flatnonzero(n_oxy > 1)), default=0)):
            ax[0].plot([], [], label=f"link {li + 1}", **_link_style(li))
        ax[0].plot(tau_fs, oo_mean, color=COLORS["wire"], lw=st.line_width * 1.4, alpha=0.8,
                   label="mean")
        ax[0].axhline(hbond_cutoff, ls=":", c=COLORS["reference"], lw=1,
                      label=f"H-bond cutoff {hbond_cutoff} {ANG}")
        ax[0].set_ylabel(f"wire O-O ({ANG})")
        ax[0].legend(ncol=4, loc="upper left")
        ax[1].plot(tau_fs, n_oxy, c=COLORS["wire"], lw=1.2)
        ax[1].set_ylabel("oxygens\nin wire")
        ax[2].plot(tau_fs, ion_distance, c=COLORS["water"], lw=1.2)
        ax[2].set_ylabel(f"ion separation\n({ANG})")
        ax[2].set_xlabel("time relative to recombination (fs)")
        for a in ax[:3]:
            a.axvline(0, ls="--", c=COLORS["event"], lw=1)
        ax[1].sharex(ax[0]); ax[2].sharex(ax[0])
        others = np.delete(episode_min, terminal)
        ax[3].hist(others, bins=25, color=COLORS["runs"], edgecolor="white", linewidth=0.5,
                   label=f"{others.size} non-terminal wire episodes")
        ax[3].axvline(episode_min[terminal], c=COLORS["wire"], lw=2.5,
                      label=f"terminal episode ({episode_min[terminal]:+.3f} {ANG})")
        ax[3].set_xlabel(f"most compressed sample per episode,\n"
                         f"wire-length-controlled residual ({ANG})")
        ax[3].set_ylabel("episodes")
        ax[3].legend(loc="upper left")
        _finish_panels(fig, ax, st, opts, title="Wire compression before recombination")
    return fig, ax


def plot_proton_position(t: NDArray, curves: Mapping[str, tuple[NDArray, NDArray]],
                         delta: tuple[NDArray, NDArray], *,
                         reference: Mapping[str, Mapping[str, float]], approach_ps: float,
                         n_events: int, style: StyleLike = None,
                         figsize: tuple[float, float] | None = None,
                         **opts) -> tuple[Figure, np.ndarray]:
    """Proton position on the wire bonds: (a) covalent O-H and H...O; (b) O...O;
    (c) asymmetry delta = d_OH - d_HO. Dotted lines: literature reference values."""
    c_oh, c_ho = COLORS["proton"], COLORS["vehicular"]
    with style_context(style) as st:
        fig, axes = _panels(st, figsize, 3, 1, aspect=1.25, sharex=True,
                            gridspec_kw={"height_ratios": [1.7, 1.1, 1]})
        ax = axes[:, 0]
        for key, colour, lab in (("d_HO", c_ho, r"$d(\mathrm{H}\cdots\mathrm{O})$ H-bond"),
                                 ("d_OH", c_oh, r"$d(\mathrm{O-H})$ covalent")):
            m, e = curves[key]
            ax[0].plot(t, m, color=colour, label=lab)
            _band(ax[0], t, m, e, colour)
        for name, ref in reference.items():
            for k, colour in (("d_OH", c_oh), ("d_HO", c_ho)):
                ax[0].axhline(ref[k], ls=":", lw=1, color=colour, alpha=0.7)
            ax[0].annotate(name, xy=(t[0], ref["d_HO"]), color=COLORS["reference"],
                           va="bottom")
        ax[0].set_ylabel(f"distance ({ANG})")
        ax[0].fill_between([], [], [], color=COLORS["neutral"], alpha=BAND_ALPHA, lw=0,
                           label=f"jackknife over {n_events} events")
        m, e = curves["d_OO"]
        ax[1].plot(t, m, color=COLORS["water"])
        _band(ax[1], t, m, e, COLORS["water"])
        for name, ref in reference.items():
            ax[1].axhline(ref["d_OO"], ls=":", lw=1, color=COLORS["reference"], alpha=0.7)
            ax[1].annotate(name, xy=(t[0], ref["d_OO"]), color=COLORS["reference"],
                           va="bottom")
        ax[1].set_ylabel(rf"$d(\mathrm{{O}}\cdots\mathrm{{O}})$ ({ANG})")
        m, e = delta
        ax[2].plot(t, m, color=COLORS["proton"])
        _band(ax[2], t, m, e, COLORS["proton"])
        ax[2].axhline(0, c=COLORS["reference"], lw=0.8)
        ax[2].set_ylabel(rf"$\delta = d_\mathrm{{OH}} - d_\mathrm{{HO}}$ ({ANG})")
        ax[2].set_xlabel(FS_BEFORE)
        for a in ax:
            a.axvline(0, ls="--", c=COLORS["event"], lw=1.2)
            a.set_xlim(-approach_ps * 1000.0, 0)
        _figure_legend(fig, ax[0], ncol=3)
        _finish_panels(fig, ax, st, opts,
                       title=f"Proton position along the {H3O}$\\to${OH} wire")
    return fig, ax


def plot_approach_spacetime(panels: Sequence[tuple[str, Any]], *, timestep_ps: float,
                            recombination_frames: Sequence[int], style: StyleLike = None,
                            figsize: tuple[float, float] | None = None,
                            **opts) -> tuple[Figure, np.ndarray]:
    """Approach to recombination, one column per run.

    Top row: both ions' cumulative displacement projected on the H3O+ -> OH- axis at the
    window start (hops appear as steps, drift as slope). Bottom row: the change of the
    ion-ion distance split into H3O+/OH- x hop/vehicular (``ClosureSplit``); the four
    channels sum to the black total. ``panels``: (label, ClosureSplit) per run. The
    stretch from the window end to recombination (final transfer, not resolved by
    committed hops) is shaded. Inside proton excursions (raw pivot off the committed one,
    at most ``min_residence`` frames) each ion's curves are held at their last value, so
    rattles do not draw as spikes; all curves are exact outside excursions.
    """
    def hold(y, mask):
        y = np.asarray(y, dtype=float).copy()
        for i in np.flatnonzero(mask):
            if i > 0:
                y[i] = y[i - 1]
        return y

    n = len(panels)
    with style_context(style) as st:
        fig, axes = _panels(st, figsize, 2, n, aspect=0.62, sharex="col", sharey="row")
        for j, ((name, cs), rf) in enumerate(zip(panels, recombination_frames)):
            t = (cs.frames - rf) * timestep_ps
            a, b = axes[0, j], axes[1, j]
            eh, eo = cs.excursion_h3o, cs.excursion_oh
            a.plot(t, hold(cs.x_h3o, eh), color=COLORS["h3o"], label=H3O)
            a.plot(t, hold(cs.x_oh, eo), color=COLORS["oh"], label=OH)
            a.text(1.0, 1.02, name, transform=a.transAxes, ha="right", va="bottom")
            b.plot(t, hold(cs.distance - cs.distance[0], eh | eo), color=COLORS["total"],
                   lw=1.6, label=r"total $\Delta d$")
            for arr, m, colour, ls, lab in (
                    (cs.h3o_hop, eh, COLORS["h3o"], "-", f"{H3O} hop"),
                    (cs.h3o_veh, eh, COLORS["h3o"], "--", f"{H3O} vehicular"),
                    (cs.oh_hop, eo, COLORS["oh"], "-", f"{OH} hop"),
                    (cs.oh_veh, eo, COLORS["oh"], "--", f"{OH} vehicular")):
                b.plot(t, hold(arr, m), color=colour, ls=ls, lw=1.0, label=lab)
            b.axhline(0, color=COLORS["reference"], lw=0.6)
            for x in (a, b):
                x.axvline(0, ls=":", c=COLORS["event"], lw=1.0)
                x.axvspan(t[-1], 0, color=COLORS["runs"], alpha=0.5, lw=0)
            b.set_xlabel(r"$t - t_\mathrm{rec}$ (ps)")
        axes[0, 0].set_ylabel(f"position on axis ({ANG})")
        axes[1, 0].set_ylabel(rf"$\Delta d$ ({ANG})")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        h2, l2 = axes[1, 0].get_legend_handles_labels()
        fig.legend(handles + h2, labels + l2, loc="outside lower center", ncol=4)
        _finish_panels(fig, axes, st, opts,
                       title=f"Who closes the gap: {H3O} vs {OH} before recombination")
    return fig, axes


def plot_hop_activity_vs_distance(centres: NDArray, rate: Mapping[str, tuple[NDArray, NDArray]],
                                  toward: Mapping[str, tuple[NDArray, NDArray]],
                                  null: Mapping[str, NDArray], *, counts: Mapping[str, NDArray],
                                  n_runs: int, min_count: int = 5,
                                  style: StyleLike = None,
                                  figsize: tuple[float, float] | None = None,
                                  **opts) -> tuple[Figure, np.ndarray]:
    """(a) Committed hop rate per ion against the ion-ion distance before the hop;
    (b) fraction of hops that reduce the distance, with the isotropic-hop null (dotted).
    Error bars: delete-one-run jackknife. Hop counts per bin are printed along the bottom
    of (b); fractions from fewer than ``min_count`` hops are not drawn."""
    with style_context(style) as st:
        fig, axes = _panels(st, figsize, 2, 1, aspect=0.95, sharex=True)
        a, b = axes[0, 0], axes[1, 0]
        off = 0.08 * np.nanmin(np.diff(centres)) if len(centres) > 1 else 0.0
        for k, sp in enumerate(("H3O", "OH")):
            c, lab = species_color(sp), species_label(sp)
            x = np.asarray(centres) + (k - 0.5) * off
            m, e = rate[sp]
            a.errorbar(x, m, yerr=e, color=c, marker="o", ms=4, capsize=2, label=lab)
            enough = np.asarray(counts[sp]) >= min_count
            m, e = (np.where(enough, v, np.nan) for v in toward[sp])
            b.errorbar(x, m, yerr=e, color=c, marker="o", ms=4, capsize=2, label=lab)
            b.plot(x, np.where(enough, null[sp], np.nan), color=c, ls=":", lw=1.2,
                   label=f"{lab} isotropic null")
            for xi, ni in zip(centres, counts[sp]):
                b.text(xi, 0.03 + 0.06 * (1 - k), f"{int(ni)}", ha="center", va="bottom",
                       fontsize="x-small", color=c)
        a.set_ylabel("committed hops / ps")
        a.set_yscale("log")
        b.set_ylabel("fraction toward partner")
        b.axhline(0.5, color=COLORS["reference"], lw=0.6)
        b.set_ylim(0, 1)
        b.set_xlabel(f"ion-ion distance before the hop ({ANG})")
        a.errorbar([], [], yerr=[], color=COLORS["neutral"], label=f"jackknife over {n_runs} runs")
        handles, labels = a.get_legend_handles_labels()
        h2, l2 = b.get_legend_handles_labels()
        fig.legend(handles + [h for h, l in zip(h2, l2) if "null" in l],
                   labels + [l for l in l2 if "null" in l],
                   loc="outside lower center", ncol=3)
        _finish_panels(fig, axes, st, opts, title="Hop activity against ion distance")
    return fig, axes


def plot_final_transfer(events: Sequence[Mapping[str, Any]], *, delta0: float,
                        ncols: int = 2, style: StyleLike = None,
                        figsize: tuple[float, float] | None = None,
                        **opts) -> tuple[Figure, np.ndarray]:
    """Final proton transfer per event (frozen wire, no ion labels), events in a grid of
    ``ncols`` columns, each a delta panel above its charge ladder.

    delta panel: proton coordinate delta_k(t) per link (link 1 = H3O+ end), +/-delta0
    dotted, final flip times as ticks at the top, reference frame dotted. Ladder: excess
    charge n_H - 2 of every wire oxygen (H3O+ end at the bottom). Each event: ``name``,
    ``t`` (fs, relative to recombination), ``delta`` (T, n), ``charge`` (T, n+1), ``tau``
    (n,), optional ``t_ref`` and ``label``. Returns the (2*rows, ncols) axes array.
    """
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    n = len(events)
    nc = max(1, min(ncols, n))
    nr = -(-n // nc)
    cmap = ListedColormap([COLORS["oh"], "#FFFFFF", COLORS["h3o"]])
    norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], cmap.N)
    with style_context(style) as st:
        fig, axes = _panels(st, figsize, 2 * nr, nc, aspect=0.55 * nr + 0.15,
                            gridspec_kw={"height_ratios": [1.5, 1] * nr})
        for j, ev in enumerate(events):
            a, b = axes[2 * (j // nc), j % nc], axes[2 * (j // nc) + 1, j % nc]
            b.sharex(a)
            t = np.asarray(ev["t"])
            D = np.asarray(ev["delta"])
            for k in range(D.shape[1]):
                a.plot(t, D[:, k], lw=1.2, **_link_style(k))
                tk = ev["tau"][k]
                if np.isfinite(tk):
                    a.axvline(tk, ymin=0.88, ymax=1.0, lw=2.0, **_link_style(k))
            for y in (-delta0, delta0):
                a.axhline(y, ls=":", lw=0.8, color=COLORS["reference"])
            a.axhline(0, lw=0.6, color=COLORS["reference"])
            a.set_ylim(-1.0, 1.0)
            a.text(1.0, 1.02, ev["name"], transform=a.transAxes, ha="right", va="bottom")
            if ev.get("label"):
                a.text(0.03, 0.95, ev["label"], transform=a.transAxes, ha="left", va="top",
                       fontsize="small")
            a.tick_params(labelbottom=False)
            C = np.asarray(ev["charge"]).T
            dt = t[1] - t[0] if t.size > 1 else 1.0
            b.imshow(C, aspect="auto", origin="lower", cmap=cmap, norm=norm,
                     interpolation="nearest",
                     extent=(t[0] - dt / 2, t[-1] + dt / 2, -0.5, C.shape[0] - 0.5))
            b.set_yticks(range(C.shape[0]))
            b.set_yticklabels([H3O if i == 0 else OH if i == C.shape[0] - 1 else f"O{i}"
                               for i in range(C.shape[0])], fontsize="small")
            b.grid(False)
            for x in (a, b):
                x.axvline(0, ls="--", c=COLORS["event"], lw=1.0)
                if ev.get("t_ref") is not None:
                    x.axvline(ev["t_ref"], ls=":", c=COLORS["neutral"], lw=1.0)
            if j % nc == 0:
                a.set_ylabel(rf"$\delta_k$ ({ANG})")
            if j // nc == nr - 1 or j + nc >= n:
                b.set_xlabel(r"$t - t_\mathrm{rec}$ (fs)")
        for j in range(n, nr * nc):
            axes[2 * (j // nc), j % nc].set_visible(False)
            axes[2 * (j // nc) + 1, j % nc].set_visible(False)
        width = max(np.asarray(ev["delta"]).shape[1] for ev in events)
        handles = [plt.Line2D([], [], lw=1.2, label=f"link {k + 1}", **_link_style(k))
                   for k in range(width)]
        handles += [Patch(color=COLORS["h3o"], label="charge +1"),
                    Patch(color=COLORS["oh"], label="charge $-1$"),
                    plt.Line2D([], [], ls=":", c=COLORS["neutral"], label="reference wire")]
        fig.legend(handles=handles, loc="outside lower center", ncol=min(5, len(handles)))
        _finish_panels(fig, axes, st, opts, title="Order of the proton flips in the final transfer",
                       letters=False)
    return fig, axes


def plot_first_flip_position(observed: Mapping[str, tuple[float, float]],
                             null: Mapping[str, float],
                             commit: Mapping[str, tuple[float, float, int]],
                             *, n_episodes: int, n_runs: int,
                             final: Mapping[str, int] | None = None, style: StyleLike = None,
                             figsize: tuple[float, float] | None = None,
                             **opts) -> tuple[Figure, np.ndarray]:
    """Which link of a wire flips first. (a) fraction of first committed flips at the
    H3O+ end / middle / OH- end over transient episodes (jackknife over runs) against the
    uniform null, with the final (recombining) transfers as diamonds; (b) probability that
    an attempt (first zero crossing) at each end commits, ``commit[end] = (value, error,
    attempts)``; attempt counts printed under the bars."""
    pos = ("h3o_end", "middle", "oh_end")
    names = [f"{H3O} end", "middle", f"{OH} end"]
    colours = [COLORS["h3o"], COLORS["neutral"], COLORS["oh"]]
    with style_context(style) as st:
        fig, axes = _panels(st, figsize, 1, 2, aspect=0.45,
                            gridspec_kw={"width_ratios": [1.5, 1]})
        a, b = axes[0, 0], axes[0, 1]
        x = np.arange(3)
        v = [observed[p][0] for p in pos]
        e = [observed[p][1] for p in pos]
        a.bar(x - 0.18, v, width=0.34, color=colours, yerr=e, capsize=3)
        a.bar(x + 0.18, [null[p] for p in pos], width=0.34, facecolor="none",
              edgecolor=COLORS["reference"], hatch="//", lw=0.8, label="uniform null")
        if final and final.get("total"):
            a.plot(x, [final[p] / final["total"] for p in pos], "D", color=COLORS["total"],
                   ms=6, clip_on=False, zorder=5, label=f"final transfers (n = {final['total']})")
        a.set_xticks(x)
        a.set_xticklabels(names)
        a.set_ylabel("fraction of first flips")
        a.set_ylim(0, 1.05)
        ends = ("h3o_end", "oh_end")
        xb = np.arange(2)
        b.bar(xb, [commit[k][0] for k in ends], width=0.55,
              yerr=[commit[k][1] for k in ends], capsize=3,
              color=[COLORS["h3o"], COLORS["oh"]])
        for xi, k in zip(xb, ends):
            b.text(xi, 0.02, f"{commit[k][2]} attempts", ha="center", va="bottom",
                   fontsize="x-small", color="white" if np.nan_to_num(commit[k][0]) > 0.1
                   else COLORS["neutral"])
        b.set_xticks(xb)
        b.set_xticklabels([names[0], names[2]])
        b.set_ylabel("attempts that commit")
        b.set_ylim(0, 1)
        from matplotlib.patches import Patch
        h1, l1 = a.get_legend_handles_labels()
        h1 = [Patch(color=COLORS["neutral"])] + h1
        l1 = [f"transient episodes (n = {n_episodes}, jackknife over {n_runs} runs)"] + l1
        fig.legend(h1, l1, loc="outside lower center", ncol=2)
        _finish_panels(fig, axes, st, opts, title="Which link flips first")
    return fig, axes


# ---------------------------------------------------------------------------
# Ion solvation and presolvation (results/ion_solvation.py, Figures 5-8)
# ---------------------------------------------------------------------------
_SOLV_GROUPS = ("background", "hops", "new_hops", "back_hops", "attempts_committed", "attempts_failed")
_SOLV_GROUP_LABEL = {"background": "all frames", "hops": "committed hops",
                     "new_hops": "hops to a new host", "back_hops": "back-hops",
                     "attempts_committed": "wire attempts, committed",
                     "attempts_failed": "wire attempts, failed",
                     "final": "final transfers"}


def _solv_groups(present) -> list[str]:
    """Groups to draw; the pooled hops only when the new / back split is absent (F29)."""
    return [g for g in _SOLV_GROUPS if g in present
            and not (g == "hops" and "new_hops" in present)]


def _solv_bar(ax: Axes, x: float, w: float, v: float, e: float, colour: str,
              group: str, label: str | None) -> None:
    if group == "background":
        ax.bar(x, v, w, yerr=e, capsize=2, facecolor="none", edgecolor=COLORS["reference"],
               hatch="//", lw=0.8, label=label, error_kw={"ecolor": COLORS["reference"]})
    elif group == "attempts_failed":
        ax.bar(x, v, w, yerr=e, capsize=2, facecolor="white", edgecolor=colour, lw=1.0,
               label=label, error_kw={"ecolor": colour})
    else:
        alpha = {"hops": 0.55, "new_hops": 0.55, "back_hops": 0.25}.get(group, 1.0)
        ax.bar(x, v, w, yerr=e, capsize=2, color=colour, alpha=alpha, label=label,
               error_kw={"ecolor": colour})


def plot_shell_populations(populations: Mapping[str, Mapping[str, tuple]],
                           categories: Mapping[str, Sequence[str]], *,
                           hbond_label: str = "", style: StyleLike = None,
                           figsize: tuple[float, float] | None = None,
                           **opts) -> tuple[Figure, np.ndarray]:
    """Distribution of H-bonds accepted by (a) OH- and (b) H3O+, for all frames and at
    the start of committed hops and of committed / failed wire attempts.

    ``populations[ion][group] = (values (K,), errors (K,), n)`` with ion in ("oh", "h3o")
    and group in background / hops / attempts_committed / attempts_failed (missing
    groups are skipped); ``categories[ion]`` the K category labels."""
    with style_context(style) as st:
        fig, axes = _panels(st, figsize, 1, 2, aspect=0.45,
                            gridspec_kw={"width_ratios": [4, 3]})
        for ax, ion in zip(axes[0], ("oh", "h3o")):
            cats = list(categories[ion])
            groups = _solv_groups(populations.get(ion, {}))
            w = 0.8 / max(len(groups), 1)
            x = np.arange(len(cats))
            for k, g in enumerate(groups):
                v, e, n = populations[ion][g]
                _solv_bar(ax, x + (k - (len(groups) - 1) / 2) * w, w * 0.92, np.asarray(v),
                          np.asarray(e), COLORS[ion], g, f"{_SOLV_GROUP_LABEL[g]} (n = {n})")
            ax.set_xticks(x)
            ax.set_xticklabels([c.replace("<=", r"$\leq$").replace(">=", r"$\geq$")
                                for c in cats])
            ax.set_xlabel(f"H-bonds accepted by {species_label(ion)}")
            ax.set_ylabel("fraction")
            ax.set_ylim(0, 1)
            ax.legend(loc="upper right" if ion == "h3o" else "upper left", fontsize="x-small")
        _finish_panels(fig, axes, st, opts, title="Ion H-bond shells")
        if hbond_label:
            axes[0, 1].text(1.0, 1.02, hbond_label, transform=axes[0, 1].transAxes,
                            ha="right", va="bottom", fontsize="x-small", color=COLORS["neutral"])
    return fig, axes


def plot_sharing_delta(edges: NDArray, hist: Mapping[str, tuple[NDArray, NDArray]],
                       dist_edges: NDArray,
                       shared: Mapping[str, Mapping[float, tuple[NDArray, NDArray]]], *,
                       style: StyleLike = None, figsize: tuple[float, float] | None = None,
                       **opts) -> tuple[Figure, np.ndarray]:
    """Proton sharing. (a) probability density of |delta|, delta = d(O_ion,H) -
    d(O_other,H) of the most shared proton, per ion, mean +/- jackknife band; (b) fraction
    of frames with |delta| below each threshold of the sweep against the ion O-O distance.

    The ion is the oxygen that owns the proton (nearest O), so its delta never changes
    sign (H3O+ < 0, OH- > 0): the distribution ends at delta = 0 by definition, which is
    why |delta| is drawn. ``hist[ion] = (density, error)`` on bins ``edges`` (of |delta|);
    ``shared[ion][threshold] = (fraction, error)`` per distance bin ``dist_edges``."""
    styles = ("-", "--", ":", "-.")
    with style_context(style) as st:
        fig, axes = _panels(st, figsize, 1, 2, aspect=0.42)
        a, b = axes[0, 0], axes[0, 1]
        c = 0.5 * (np.asarray(edges)[1:] + np.asarray(edges)[:-1])
        for ion in ("h3o", "oh"):
            if ion not in hist:
                continue
            v, e = hist[ion]
            a.plot(c, v, color=COLORS[ion], label=species_label(ion))
            a.fill_between(c, v - e, v + e, color=COLORS[ion], alpha=BAND_ALPHA, lw=0)
        a.set_xlabel(rf"$|\delta|$ of the most shared proton ({ANG})")
        a.set_ylabel(rf"probability density ({ANG}$^{{-1}}$)")
        a.legend(loc="upper right", fontsize="x-small")
        dc = 0.5 * (np.asarray(dist_edges)[1:] + np.asarray(dist_edges)[:-1])
        for ion in ("h3o", "oh"):
            for k, (thr, (v, e)) in enumerate(sorted(shared.get(ion, {}).items())):
                b.errorbar(dc, v, yerr=e, color=COLORS[ion], ls=styles[k % len(styles)],
                           marker="o", ms=3, capsize=2,
                           label=rf"{species_label(ion)}, $|\delta| < {thr:g}$ {ANG}")
        b.set_xlabel(f"ion O-O distance ({ANG})")
        b.set_ylabel(r"fraction with $|\delta|$ below threshold")
        b.set_ylim(0, None)
        b.legend(loc="upper right", fontsize="x-small", ncol=2)
        _finish_panels(fig, axes, st, opts, title="Proton sharing")
    return fig, axes


_SIDE_LABEL = {("h3o", "water"): f"accepting water (accepts nothing else)",
               ("h3o", "ion"): f"{H3O} (accepts no H-bond)",
               ("oh", "water"): "donating water (donates nothing else)",
               ("oh", "ion"): f"{OH} (not hypercoordinated)"}


def plot_presolvation_aligned(tau_fs: NDArray,
                              curves: Mapping[tuple[str, str], tuple[NDArray, NDArray]],
                              background: Mapping[tuple[str, str], tuple[float, float]],
                              n_events: Mapping[str, int], *, style: StyleLike = None,
                              figsize: tuple[float, float] | None = None,
                              **opts) -> tuple[Figure, np.ndarray]:
    """Presolvation around committed hops: fraction of hops whose water partner / ion is
    in its product-like coordination against time relative to the hop start (tau = 0:
    last frame before the first hop step), (a) H3O+ hops, (b) OH- hops; dotted: the
    same fraction over all frames (background). ``curves[(ion, side)] = (v, e)``,
    side in ("water", "ion"). Only tau <= 0 is drawn: after the hop the roles swap
    (the old ion is a water), so later values do not mean what the labels say."""
    t = np.asarray(tau_fs, dtype=float)
    keep = t <= 0
    t = t[keep]
    curves = {k: (np.asarray(v)[keep], np.asarray(e)[keep]) for k, (v, e) in curves.items()}
    with style_context(style) as st:
        fig, axes = _panels(st, figsize, 1, 2, aspect=0.42, sharey=True)
        for ax, ion in zip(axes[0], ("h3o", "oh")):
            for side, ls in (("water", "-"), ("ion", "--")):
                key = (ion, side)
                if key not in curves:
                    continue
                v, e = curves[key]
                colour = COLORS[ion] if side == "water" else COLORS["neutral"]
                ax.plot(t, v, color=colour, ls=ls, label=_SIDE_LABEL[key])
                ax.fill_between(t, v - e, v + e, color=colour, alpha=BAND_ALPHA, lw=0)
                if key in background:
                    bv, _ = background[key]
                    ax.axhline(bv, color=colour, ls=":", lw=0.8)
            ax.axvline(0, color=COLORS["event"], lw=0.6)
            ax.set_xlabel("time relative to hop start (fs)")
            ax.set_ylim(0, 1)
            ax.legend(loc="lower left", fontsize="x-small",
                      title=f"{species_label(ion)} hops (n = {n_events.get(ion, 0)}); "
                            "dotted: all frames", title_fontsize="x-small")
        axes[0, 0].set_ylabel("fraction presolvated")
        _finish_panels(fig, axes, st, opts, title="Presolvation before committed hops")
    return fig, axes


def plot_attempt_presolvation(groups: Mapping[str, Mapping[str, Mapping[str, tuple]]], *,
                              style: StyleLike = None,
                              figsize: tuple[float, float] | None = None,
                              **opts) -> tuple[Figure, np.ndarray]:
    """Presolvation at the moment of a transfer, (a) H3O+ end / H3O+ hops, (b) OH- end /
    OH- hops: fraction presolvated for the water partner and the ion, per group
    (background, committed hops, committed and failed wire attempts; final transfers as
    diamonds). ``groups[ion][side][group] = (value, error, n)``."""
    sides = ("water", "ion")
    with style_context(style) as st:
        fig, axes = _panels(st, figsize, 1, 2, aspect=0.45, sharey=True)
        for ax, ion in zip(axes[0], ("h3o", "oh")):
            x = np.arange(len(sides))
            gl = _solv_groups({g for s in sides for g in groups.get(ion, {}).get(s, {})})
            w = 0.8 / max(len(gl), 1)
            for k, g in enumerate(gl):
                for j, s in enumerate(sides):
                    if g not in groups[ion].get(s, {}):
                        continue
                    v, e, n = groups[ion][s][g]
                    xx = x[j] + (k - (len(gl) - 1) / 2) * w
                    _solv_bar(ax, xx, w * 0.92, v, e, COLORS[ion], g,
                              _SOLV_GROUP_LABEL[g] if j == 0 else None)
                    ax.text(xx, 0.01, str(n), ha="center", va="bottom", fontsize="xx-small",
                            color=COLORS["neutral"] if g in ("background", "attempts_failed")
                            else "white")
            for j, s in enumerate(sides):
                f = groups.get(ion, {}).get(s, {}).get("final")
                if f is not None and f[2] > 0:
                    ax.plot(x[j], f[0], "D", color=COLORS["total"], ms=5, clip_on=False,
                            zorder=5, label=f"final transfers (n = {f[2]})" if j == 0 else None)
            ax.set_xticks(x)
            ax.set_xticklabels(["water partner", species_label(ion)])
            ax.set_xlabel(f"{species_label(ion)} end / {species_label(ion)} hops")
            ax.set_ylim(0, 1.05)
            ax.legend(loc="upper left", fontsize="xx-small")
        axes[0, 0].set_ylabel("fraction presolvated")
        _finish_panels(fig, axes, st, opts, title="Presolvation at the transfer")
    return fig, axes



def plot_capture_committor(links: Mapping[str, tuple], distance: Mapping[str, tuple], *,
                           hbond_cutoff: float | None = None, style: StyleLike = None,
                           figsize: tuple[float, float] | None = None,
                           **opts) -> tuple[Figure, np.ndarray]:
    """Capture radius: probability that a wire episode ends in recombination given that
    it got to (a) <= n links, (b) an ion O-O distance <= x; jackknife over runs.

    ``links[label] = distance[label] = (thresholds, p, err, n_reached, n_success)``, one
    entry per episode definition (gap tolerance); the first is the main result and is
    annotated with "successes/episodes" where p >= 0.1."""
    styles = ("-", "--", ":", "-.")
    with style_context(style) as st:
        fig, axes = _panels(st, figsize, 1, 2, aspect=0.42, sharey=True)
        for ax, data, xl in ((axes[0, 0], links, "fewest wire links in the episode"),
                             (axes[0, 1], distance, f"closest ion O-O distance ({ANG})")):
            for k, (lab, (x, p, e, nr, ns)) in enumerate(data.items()):
                x, p, e = (np.asarray(v, dtype=float) for v in (x, p, e))
                nr = np.asarray(nr)
                ok = nr > 0
                ax.errorbar(x[ok], p[ok], yerr=np.nan_to_num(e[ok]), color=COLORS["wire"],
                            ls=styles[k % len(styles)], marker="o" if k == 0 else None, ms=3,
                            capsize=2, alpha=1.0 if k == 0 else 0.7, label=lab)
                if k == 0:
                    for xi, pi, a_, b_ in zip(x[ok], p[ok], np.asarray(ns)[ok], nr[ok]):
                        if not pi >= 0.1:
                            continue
                        ax.annotate(f"{a_}/{b_}", (xi, pi), textcoords="offset points",
                                    xytext=(0, 6), ha="center", fontsize="xx-small",
                                    color=COLORS["neutral"])
            ax.set_xlabel(xl)
            ax.set_ylim(0, 1.1)
        axes[0, 0].set_ylabel("P(episode ends in recombination)")
        axes[0, 0].legend(loc="upper right", fontsize="x-small",
                          title=(f"wire episodes, O-O cutoff {hbond_cutoff:g} {ANG}"
                                 if hbond_cutoff else None), title_fontsize="x-small")
        _finish_panels(fig, axes, st, opts, title="Capture radius")
    return fig, axes

def plot_ion_orientation_tcf(panels: Mapping[str, Mapping[str, Any]], *,
                             residence_fs: float | None = None, style: StyleLike = None,
                             figsize: tuple[float, float] | None = None,
                             **opts) -> tuple[Figure, np.ndarray]:
    """Ion reorientation: one row per ion. (left) C_1, C_2 of the axis following the charge
    (solid) and restricted to one committed O* (dashed), with the extended-jump-model
    prediction exp(-t/tau_l) (dotted); (right) distribution of the jump angle between the old
    and new O* axes at committed hops.

    ``panels[label] = {"t", "follow": {1: c1, 2: c2}, "frame": {1:, 2:}, "tau_model":
    {1: (tau, err), 2: (tau, err)}, "angle_edges", "angle_counts", "n_hops"}``; the label
    (mathtext ion name) picks the reserved ion colour if it names H3O+ or OH-."""
    with style_context(style) as st:
        n = len(panels)
        fig, axes = _panels(st, figsize, n, 2, aspect=0.38 * n,
                            gridspec_kw={"width_ratios": (2.2, 1.0)})
        for row, (lab, d) in enumerate(panels.items()):
            col = COLORS["h3o"] if "H$_3$O" in lab else COLORS["oh"] if "OH" in lab \
                else COLORS["water"]
            ax, ah = axes[row, 0], axes[row, 1]
            t = np.asarray(d["t"], dtype=float)
            for l, ls_m in ((1, 1.0), (2, 0.55)):
                ax.plot(t, d["follow"][l], color=col, alpha=ls_m, label=f"$C_{l}$ follows the charge")
                ax.plot(t, d["frame"][l], color=col, alpha=ls_m, ls="--",
                        label=f"$C_{l}$ one O* (frame)")
                tau = d["tau_model"][l][0]
                if np.isfinite(tau) and tau > 0:
                    ax.plot(t, np.exp(-t / tau), color=COLORS["reference"], ls=":", alpha=ls_m,
                            label=f"jump model $\\tau_{l}$ = {tau:.2g} ps")
            ax.set_xscale("log")
            ax.set_xlim(left=max(t[1] if t.size > 1 else 1e-3, 1e-3))
            ax.set_ylim(-0.3, 1.05)
            ax.axhline(0, color=COLORS["neutral"], lw=0.5)
            ax.set_ylabel(f"{lab}  $C_l(t)$")
            ax.legend(loc="lower left", fontsize="xx-small", ncol=2)
            e = np.asarray(d["angle_edges"], dtype=float)
            c = np.asarray(d["angle_counts"], dtype=float)
            tot = c.sum()
            if tot > 0:
                ah.bar(0.5 * (e[1:] + e[:-1]), c / (tot * np.diff(e)), width=np.diff(e),
                       color=col, alpha=0.7, edgecolor="white", lw=0.5)
            ah.text(0.97, 0.95, f"{d['n_hops']} hops", transform=ah.transAxes, ha="right",
                    va="top", fontsize="x-small")
            ah.set_ylabel("density (1/deg)")
            ah.set_xlim(0, 180)
        axes[-1, 0].set_xlabel("t (ps)")
        axes[-1, 1].set_xlabel("jump angle (deg)")
        title = "Ion reorientation" + (f" (jump residence {residence_fs:g} fs)"
                                       if residence_fs is not None else "")
        _finish_panels(fig, axes, st, opts, title=title)
    return fig, axes


def plot_rotation_jump_scan(scan: Mapping[str, Mapping[str, Any]], *, l: int = 2,
                            style: StyleLike = None, figsize: tuple[float, float] | None = None,
                            **opts) -> tuple[Figure, np.ndarray]:
    """Extended jump model vs the jump definition: (a) tau_l of the charge-following axis
    (direct), the jump + frame prediction and the jump-only time against the residence
    threshold that defines a committed hop; (b) fraction of committed hops that go straight
    back to the previous host.

    ``scan[label] = {"residence_fs", "tau_follow": (v, e), "tau_model": (v, e),
    "tau_jump_only": (v, e), "back_fraction": (v, e)}``."""
    with style_context(style) as st:
        fig, axes = _panels(st, figsize, 1, 2, aspect=0.42)
        a, b = axes[0, 0], axes[0, 1]
        for lab, d in scan.items():
            col = COLORS["h3o"] if "H$_3$O" in lab else COLORS["oh"] if "OH" in lab \
                else COLORS["water"]
            x = np.asarray(d["residence_fs"], dtype=float)
            for key, ls, mk, name in (("tau_follow", "-", "o", "direct"),
                                      ("tau_model", "--", "s", "jump + frame model"),
                                      ("tau_jump_only", ":", "^", "jump only")):
                v, e = (np.asarray(z, dtype=float) for z in d[key])
                ok = np.isfinite(v)
                a.errorbar(x[ok], v[ok], yerr=np.nan_to_num(e[ok]), color=col, ls=ls, marker=mk,
                           ms=3, capsize=2, label=f"{lab} {name}")
            v, e = (np.asarray(z, dtype=float) for z in d["back_fraction"])
            ok = np.isfinite(v)
            b.errorbar(x[ok], v[ok], yerr=np.nan_to_num(e[ok]), color=col, marker="o", ms=3,
                       capsize=2, label=lab)
        for ax in (a, b):
            ax.set_xscale("log")
            ax.set_xlabel("jump residence threshold (fs)")
        a.set_yscale("log")
        lo, hi = a.get_ylim()
        a.set_ylim(lo / 8, hi)                                     # room for the legend
        a.set_ylabel(f"$\\tau_{l}$ (ps)")
        a.legend(loc="lower right", fontsize="xx-small", ncol=2)
        b.set_ylabel("back-hop fraction")
        b.set_ylim(0, 1)
        b.legend(loc="upper right", fontsize="x-small")
        _finish_panels(fig, axes, st, opts, title="Jump model vs jump definition")
    return fig, axes

__all__ = [
    "hull_moving_average",
    "plot_compression_ensemble",
    "plot_approach_spacetime",
    "plot_capture_committor",
    "plot_attempt_presolvation",
    "plot_cutoff_scan",
    "plot_ensemble_msd",
    "plot_ensemble_rdf",
    "plot_final_transfer",
    "plot_first_flip_position",
    "plot_hbond_count_timeseries",
    "plot_hbond_ratio",
    "plot_ion_cluster_size",
    "plot_ion_counts",
    "plot_ion_distance",
    "plot_ion_orientation_tcf",
    "plot_ion_pair_distance",
    "plot_hop_activity_vs_distance",
    "plot_ion_speed",
    "plot_link_resolved_by_length",
    "plot_link_resolved_pooled",
    "plot_min_residence_scan",
    "plot_msd",
    "plot_msd_decomposition",
    "plot_orientation_correlation",
    "plot_presolvation_aligned",
    "plot_proton_jump_summary",
    "plot_proton_position",
    "plot_rdf",
    "plot_rdf_grid",
    "plot_recombination_survival",
    "plot_rotation_jump_scan",
    "plot_rotational_msd",
    "plot_sharing_delta",
    "plot_shell_populations",
    "plot_wire_compression_run",
    "plot_wire_length_histogram",
    "plot_wire_length_timeseries",
    "plot_wire_oo_distance",
]
