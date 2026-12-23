"""Plot presets, colours, label strings and the save helper (VIZ_SPEC §4.1).

One frozen :class:`PlotStyle` per output medium. A style is applied only through
:func:`style_context`, a ``matplotlib.rc_context``, so global ``rcParams`` are never left
modified. Every plotting function in :mod:`mdwater.viz.plots` creates its figure inside
that context, and :func:`save_figure` re-enters it, because some settings (tick
formatting, minus sign) are read when the figure is drawn.

All labels are ASCII plus matplotlib mathtext (``H$_3$O$^+$``, ``$\\mathrm{\\AA}$``), so
the same string renders in Computer Modern (thesis) and sans-serif (slides) without
missing glyphs.

This module does not import matplotlib at import time.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterator, Union

# ---------------------------------------------------------------------------
# Colours. Okabe-Ito based (colour-blind safe). Species, wire and transferring proton
# are reserved: they mean the same thing in every figure and are used for nothing else.
# The remaining hues are reused between figures that never share an axis.
# ---------------------------------------------------------------------------
COLORS: dict[str, str] = {
    # reserved
    "h3o": "#D55E00",        # vermilion
    "oh": "#0072B2",         # blue
    "wire": "#CC79A7",       # reddish purple
    "proton": "#E69F00",     # orange-gold
    # mechanism decomposition
    "total": "#000000",
    "vehicular": "#56B4E9",  # sky blue
    "hop": "#009E73",        # bluish green
    "cross": "#737373",      # grey
    # generic
    "water": "#000000",      # bulk water / oxygen observables, single-series lines
    "runs": "#BDBDBD",       # individual runs behind an ensemble mean
    "reference": "#525252",  # reference / literature lines
    "event": "#000000",      # recombination marker
    "neutral": "#737373",
}
# Categorical order for unnamed series (links of a wire, extra RDF pairs): never the
# reserved hues, so a link line can never be mistaken for an ion.
CYCLE: tuple[str, ...] = ("#000000", "#56B4E9", "#009E73", "#737373", "#F0E442")

# Band opacity for uncertainty shading and for individual-run lines.
BAND_ALPHA = 0.25
RUNS_ALPHA = 0.8

# ---------------------------------------------------------------------------
# Label strings (mathtext; render in both presets)
# ---------------------------------------------------------------------------
ANG = r"$\mathrm{\AA}$"
ANG2 = r"$\mathrm{\AA}^2$"
D_UNIT = r"$\mathrm{\AA}^2$/ps"
H3O = r"H$_3$O$^+$"
OH = r"OH$^-$"
PM = r"$\pm$"
_SPECIES = {"H3O": H3O, "H3O+": H3O, "h3o": H3O, "OH": OH, "OH-": OH, "oh": OH}


def species_label(name: str) -> str:
    """'H3O', 'H3O+', 'OH', 'OH-' -> mathtext; anything else unchanged."""
    return _SPECIES.get(name, name)


def species_color(name: str) -> str:
    """Reserved colour for 'H3O'/'OH' (any spelling); raises for anything else."""
    key = {"H3O": "h3o", "H3O+": "h3o", "h3o": "h3o",
           "OH": "oh", "OH-": "oh", "oh": "oh"}.get(name)
    if key is None:
        raise KeyError(f"not an ion species: {name!r}")
    return COLORS[key]


def pm(value: float, error: float | None, fmt: str = ".4f") -> str:
    """'v ± e' in mathtext-safe form; just 'v' when the error is None or not finite."""
    import math
    if error is None or not math.isfinite(error):
        return f"{value:{fmt}}"
    return f"{value:{fmt}}{PM}{error:{fmt}}"


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PlotStyle:
    """One output medium. Sizes in inches and points.

    ``width_in`` is the full figure width; functions ask for :meth:`size` with a width
    fraction and an aspect ratio. Thesis: 6.5 in (165 mm, A4 with 25/20 mm margins);
    if the document's ``\\textwidth`` differs, scale in LaTeX or use
    ``dataclasses.replace(THESIS, width_in=...)``.
    """

    name: str
    width_in: float
    aspect: float            # default height / width of a single-panel figure
    label_pt: float
    tick_pt: float
    legend_pt: float
    title_pt: float
    font: str                # "cm" (Computer Modern) or "sans"
    titles: bool             # draw axes titles / suptitles
    formats: tuple[str, ...]
    dpi: int
    line_width: float

    def size(self, width_fraction: float = 1.0,
             aspect: float | None = None) -> tuple[float, float]:
        w = self.width_in * width_fraction
        return (w, w * (self.aspect if aspect is None else aspect))

    def rc(self) -> dict:
        from cycler import cycler
        rc = {
            "font.size": self.label_pt,
            "axes.labelsize": self.label_pt,
            "axes.titlesize": self.title_pt,
            "figure.titlesize": self.title_pt,
            "xtick.labelsize": self.tick_pt,
            "ytick.labelsize": self.tick_pt,
            "legend.fontsize": self.legend_pt,
            "legend.frameon": False,
            "lines.linewidth": self.line_width,
            "lines.markersize": 4.0,
            "axes.prop_cycle": cycler(color=list(CYCLE)),
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linewidth": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.formatter.use_mathtext": True,
            "figure.constrained_layout.use": True,
            "savefig.dpi": self.dpi,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "image.cmap": "viridis",
        }
        if self.font == "cm":
            rc.update({"font.family": "serif", "font.serif": ["cmr10"],
                       "mathtext.fontset": "cm", "axes.unicode_minus": False})
        else:
            rc.update({"font.family": "sans-serif", "mathtext.fontset": "dejavusans"})
        return rc


THESIS = PlotStyle(name="thesis", width_in=6.5, aspect=0.5, label_pt=10, tick_pt=9,
                   legend_pt=9, title_pt=10, font="cm", titles=False,
                   formats=("pdf", "png"), dpi=300, line_width=1.4)
SLIDES = PlotStyle(name="slides", width_in=10.0, aspect=0.5, label_pt=18, tick_pt=16,
                   legend_pt=16, title_pt=20, font="sans", titles=True,
                   formats=("png",), dpi=200, line_width=2.2)
STYLES: dict[str, PlotStyle] = {"thesis": THESIS, "slides": SLIDES}
DEFAULT_STYLE = THESIS

StyleLike = Union[PlotStyle, str, None]


def get_style(style: StyleLike = None) -> PlotStyle:
    """``None`` -> the default (thesis); a name -> that preset; a PlotStyle unchanged."""
    if style is None:
        return DEFAULT_STYLE
    if isinstance(style, PlotStyle):
        return style
    try:
        return STYLES[style]
    except KeyError:
        raise ValueError(f"unknown plot style {style!r}; choose from {sorted(STYLES)}") from None


@contextmanager
def style_context(style: StyleLike = None) -> Iterator[PlotStyle]:
    """Apply a preset for the duration of the block; rcParams are restored afterwards."""
    import matplotlib as mpl
    st = get_style(style)
    with mpl.rc_context(st.rc()):
        yield st


def save_figure(fig, path: str | Path, style: StyleLike = None, *,
                close: bool = False) -> list[Path]:
    """Write ``fig`` in every format of the style; returns the written paths.

    ``path``'s suffix is replaced by each format (``x.png`` with the thesis preset ->
    ``x.pdf`` and ``x.png``). The PNG keeps the requested name, so existing readers of
    ``*.png`` outputs keep working.
    """
    st = get_style(style)
    path = Path(path)
    written = []
    with style_context(st):
        for fmt in st.formats:
            p = path.with_suffix(f".{fmt}")
            fig.savefig(p, dpi=st.dpi)
            written.append(p)
    if close:
        import matplotlib.pyplot as plt
        plt.close(fig)
    return written


__all__ = [
    "ANG", "ANG2", "BAND_ALPHA", "COLORS", "CYCLE", "DEFAULT_STYLE", "D_UNIT", "H3O",
    "OH", "PM", "PlotStyle", "RUNS_ALPHA", "SLIDES", "STYLES", "StyleLike", "THESIS",
    "get_style", "pm", "replace", "save_figure", "species_color", "species_label",
    "style_context",
]


def hbond_angle_label(tag: str) -> str:
    """Mathtext label of an H-bond criterion tag (``HBondConfig.tag``)."""
    deg = f"{float(tag[3:]):g}$^\\circ$"
    if tag.startswith("hoo"):
        return r"H-O$_\mathrm{d}\cdots$O$_\mathrm{a}$ $\leq$ " + deg
    return r"D-H$\cdots$A $\geq$ " + deg
