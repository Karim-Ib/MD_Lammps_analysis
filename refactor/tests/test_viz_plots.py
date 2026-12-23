"""mdwater.viz: style presets and 2D figures (VIZ_SPEC §4, §11).

Geometry and data are tested, not pixels: every figure must render in both presets
without missing glyphs, leave global rcParams untouched, honour the common options and
draw exactly the arrays it was given.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
import sys
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from mdwater.observables.hbond_network import ProtonJumpResult  # noqa: E402
from mdwater.observables.ion_msd import IonMSDAccumulator  # noqa: E402
from mdwater.observables.msd import MSDResult  # noqa: E402
from mdwater.observables.rdf import RDFResult  # noqa: E402
from mdwater.viz import plots, style  # noqa: E402


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _rdf(pair):
    r = np.linspace(0.5, 8, 60)
    return RDFResult(r=r, gr=1 + np.exp(-(r - 2.8) ** 2), n_frames=10, pair_type=pair)


def _acc():
    t = np.arange(20, dtype=float)
    return IonMSDAccumulator(dt=0.1, n=np.full(20, 5.0), s_tot=5 * 3 * t, s_hop=5 * 2.2 * t,
                             s_veh=5 * 1.0 * t, species="H3O", n_runs=2)


def _pj():
    return ProtonJumpResult(committed_index=np.zeros(50, int), jump_frames=np.array([10, 30]),
                            jump_displacements=np.array([2.4, 2.6]), n_jumps=2, n_steps=49,
                            R_total=np.array([4.5, 0, 0]), R_jump=np.array([4.0, 0, 0]))


def _closure():
    from mdwater.observables.recombination_approach import closure_split
    n = 60
    hp = np.column_stack([np.linspace(0, 3, n), np.zeros(n), np.zeros(n)]) + 5.0
    hp[30:, 0] += 2.5
    op = np.tile([15.0, 5.0, 5.0], (n, 1))
    hi = np.zeros(n, int); hi[30:] = 1; hi[30:33] = 2         # one 3-frame rattle
    return closure_split(hi, hp, np.ones(n, int) * 9, op, np.array([30.0] * 3), 0, n, 5)


T = np.linspace(-1000, 0, 21)
ME = (np.linspace(0, -0.1, 21), np.full(21, 0.02))
def _tcf_panel():
    t = np.r_[0.0, np.geomspace(1e-3, 5, 40)]
    return {"t": t, "follow": {1: np.exp(-t), 2: np.exp(-t / 2)},
            "frame": {1: np.exp(-t / 5), 2: np.exp(-t / 3)},
            "tau_model": {1: (1.2, 0.1), 2: (np.nan, np.nan)},
            "angle_edges": np.arange(0, 181, 10.0), "angle_counts": np.arange(18.0),
            "n_hops": 153}


def _scan_panel():
    x = np.array([10.0, 50, 100, 250, 500])
    one = lambda v: (np.asarray(v, float), np.full(5, 0.1))  # noqa: E731
    return {"residence_fs": x, "tau_follow": one([3, 3, 3, 3, 3]),
            "tau_model": one([0.1, 0.7, 1.0, 1.8, np.nan]), "tau_jump_only": one([0.1, .8, 1.1, 2, 4]),
            "back_fraction": one([0.8, 0.4, 0.3, 0.1, 0.0])}


CASES = {
    "rdf": lambda **k: plots.plot_rdf([_rdf("OO"), _rdf("OH_ion")],
                                      sems=[np.full(60, .05), None], **k),
    "rdf_grid": lambda **k: plots.plot_rdf_grid([_rdf("OO"), _rdf("H3O_ion")], **k),
    "msd": lambda **k: plots.plot_msd(MSDResult(t=np.arange(10.), msd=np.arange(10.) * 2,
                                                n_molecules=4, n_origins=None),
                                      diffusion_coefficient=0.33, diffusion_error=0.01,
                                      fit_range=(1, 5), **k),
    "rot_msd": lambda **k: plots.plot_rotational_msd(np.arange(5.), np.arange(5.), d_rot=.1, **k),
    "orient": lambda **k: plots.plot_orientation_correlation(np.arange(5.), c1=np.ones(5),
                                                             c2=np.ones(5), **k),
    "ion_distance": lambda **k: plots.plot_ion_distance(np.ones(10), recombination_frame=5, **k),
    "ion_speed": lambda **k: plots.plot_ion_speed(np.ones(5), np.ones(5), **k),
    "ion_counts": lambda **k: plots.plot_ion_counts(np.arange(10.), np.ones(10), np.ones(10),
                                                    recombination_time=5.0, **k),
    "ion_pair": lambda **k: plots.plot_ion_pair_distance(np.arange(5.), np.ones(5), **k),
    "hb_count": lambda **k: plots.plot_hbond_count_timeseries(np.ones(40), n_water=8,
                                                              smooth_window=5, **k),
    "hb_ratio": lambda **k: plots.plot_hbond_ratio(np.ones(40), np.ones(40), 8,
                                                   smooth_window=5, **k),
    "cluster": lambda **k: plots.plot_ion_cluster_size(np.arange(40.), np.ones(40), np.ones(40),
                                                       smooth_window=5, depth=3,
                                                       recombination_x=20, **k),
    "wire_hist": lambda **k: plots.plot_wire_length_histogram(np.array([1, 2, 2, 3]), **k),
    "wire_len": lambda **k: plots.plot_wire_length_timeseries(np.array([0, 2, 3, 0] * 10),
                                                              smooth_window=5,
                                                              recombination_x=20, **k),
    "wire_oo": lambda **k: plots.plot_wire_oo_distance(np.array([np.nan, 2.7, 2.6]),
                                                       recombination_x=1, **k),
    "cutoff": lambda **k: plots.plot_cutoff_scan([2.6, 2.85, 3.5], [1, 5, 20], [3, 4, 6],
                                                 [5, 6, 9], [4, 5, 8], **k),
    "jumps": lambda **k: plots.plot_proton_jump_summary(_pj(), timestep_ps=0.5, **k),
    "decomp": lambda **k: plots.plot_msd_decomposition(
        _acc(), fit={"D_total": (0.5, 0.1), "D_vehicular": 0.1, "D_hop": 0.4, "D_cross": -0.01},
        bands=(np.arange(20) * 0.1, {"tot": (3 * np.arange(20) * .1, np.full(20, .1))}),
        run_coverage=(2, 0.3, 0.6), **k),
    "min_res": lambda **k: plots.plot_min_residence_scan(
        [1, 10, 100], {sp: {**{d: {"value": [1, 2, 3], "error": [.1, .1, .1]}
                               for d in ("D_total", "D_vehicular", "D_hop", "D_cross")},
                            "mean_hops_per_run": [100, 50, 10]} for sp in ("H3O", "OH")}, **k),
    "ens_rdf": lambda **k: plots.plot_ensemble_rdf(
        [{"pair": "OO", "r": _rdf("OO").r, "g": _rdf("OO").gr, "err": np.full(60, .02),
          "runs": [(_rdf("OO").r, _rdf("OO").gr)]}], **k),
    "ens_msd": lambda **k: plots.plot_ensemble_msd(np.arange(1., 10), np.arange(1., 10),
                                                   np.full(9, .1), runs=[(np.arange(1., 10),
                                                                          np.arange(1., 10))],
                                                   d_value=0.3, d_error=0.01, **k),
    "survival": lambda **k: plots.plot_recombination_survival(
        np.array([0, 20, 40]), np.array([1, .5, .5]), ["run_1", "run_2"], [20.0, None],
        n_recombined=1, n_runs=2, n_censored=1, **k),
    "link_pooled": lambda **k: plots.plot_link_resolved_pooled(
        T, {k_: ME for k_ in ("res_max", "res_mean", "res_min", "frac_compressed", "n_links")},
        approach_ps=1.0, n_events=4, **k),
    "link_len": lambda **k: plots.plot_link_resolved_by_length(
        T, [(3, {k_: ME for k_ in ("max", "mean", "min", "spread")})],
        approach_ps=1.0, n_events=4, **k),
    "compression": lambda **k: plots.plot_compression_ensemble(
        T, T, [ME[0], ME[0]], ME[0] - 0.1, ME[1], np.full(21, .5), ME[1], np.full(21, 3.),
        ME[1], window_fs=1000, **k),
    "wire_run": lambda **k: plots.plot_wire_compression_run(
        np.arange(-10., 0), np.array([3] * 10), [np.array([2.6, 2.7])] * 10, np.full(10, 2.65),
        np.full(10, 4.0), [3], np.array([-0.1, -0.05, 0.0]), 0, hbond_cutoff=2.85, **k),
    "spacetime": lambda **k: plots.plot_approach_spacetime(
        [("run 0", _closure()), ("run 1", _closure())], timestep_ps=5e-4,
        recombination_frames=[62, 62], **k),
    "hop_activity": lambda **k: plots.plot_hop_activity_vs_distance(
        np.array([4.5, 5.5, 7.0]), {sp: (np.array([9., 8., 7.]), np.full(3, .5))
                                     for sp in ("H3O", "OH")},
        {sp: (np.array([.3, .4, .5]), np.full(3, .05)) for sp in ("H3O", "OH")},
        {sp: np.array([.37, .39, .41]) for sp in ("H3O", "OH")},
        counts={"H3O": np.array([11, 37, 140]), "OH": np.array([1, 3, 33])}, n_runs=5, **k),
    "final_transfer": lambda **k: plots.plot_final_transfer(
        [{"name": "run 0", "t": np.arange(-20., 10.), "delta": np.tile(np.linspace(-.5, .5, 30),
                                                                         (2, 1)).T,
          "charge": np.tile([1, 0, -1], (30, 1)), "tau": np.array([0.0, -1.0]),
          "t_ref": -15.0, "label": "backward"},
         {"name": "run 2", "t": np.arange(-20., 10.), "delta": np.linspace(-.5, .5, 30)[:, None],
          "charge": np.tile([1, -1], (30, 1)), "tau": np.array([0.0])}], delta0=0.25, **k),
    "first_flip": lambda **k: plots.plot_first_flip_position(
        {"h3o_end": (0.6, 0.1), "middle": (0.1, 0.05), "oh_end": (0.3, 0.1)},
        {"h3o_end": 0.3, "middle": 0.4, "oh_end": 0.3},
        {"h3o_end": (0.15, 0.07, 55), "oh_end": (0.46, 0.11, 13)},
        n_episodes=9, n_runs=5, final={"h3o_end": 0, "middle": 0, "oh_end": 3, "total": 3}, **k),
    "shell_populations": lambda **k: plots.plot_shell_populations(
        {"oh": {"background": (np.array([.1, .3, .5, .1]), np.full(4, .02), 900),
                "hops": (np.array([.1, .7, .2, 0.]), np.full(4, .05), 30),
                "attempts_failed": (np.array([0., .5, .5, 0.]), np.full(4, np.nan), 2)},
         "h3o": {"background": (np.array([.9, .1, 0.]), np.full(3, .01), 900)}},
        {"oh": ("<=2", "3", "4", ">=5"), "h3o": ("0", "1", ">=2")},
        hbond_label=r"H-bond: O-O $\leq$ 3.5, D-H$\cdots$A $\geq$ 150$^\circ$", **k),
    "sharing_delta": lambda **k: plots.plot_sharing_delta(
        np.linspace(-1, 1, 41), {"h3o": (np.ones(40), np.full(40, .1)),
                                 "oh": (np.ones(40) * .5, np.full(40, .1))},
        np.array([2., 3, 4, 6]), {"h3o": {0.1: (np.array([.2, .1, .05]), np.full(3, .02))},
                                  "oh": {0.1: (np.array([.1, .05, 0.]), np.full(3, .02))}}, **k),
    "presolvation_aligned": lambda **k: plots.plot_presolvation_aligned(
        np.arange(-10., 3.), {("h3o", "water"): (np.linspace(.5, .9, 13), np.full(13, .05)),
                              ("oh", "ion"): (np.linspace(.2, .8, 13), np.full(13, .05))},
        {("h3o", "water"): (0.4, 0.01)}, {"h3o": 20, "oh": 5}, **k),
    "attempt_presolvation": lambda **k: plots.plot_attempt_presolvation(
        {"oh": {"water": {"background": (.3, .01, 900), "attempts_committed": (.8, .1, 6),
                          "attempts_failed": (.4, .2, 7), "final": (1.0, np.nan, 3)},
                "ion": {"background": (.2, .01, 900)}},
         "h3o": {"water": {"hops": (.9, .02, 400)}}}, **k),
    "ion_tcf": lambda **k: plots.plot_ion_orientation_tcf(
        {r"H$_3$O$^+$": _tcf_panel(), r"OH$^-$": _tcf_panel()}, residence_fs=250, **k),
    "jump_scan": lambda **k: plots.plot_rotation_jump_scan(
        {r"H$_3$O$^+$": _scan_panel(), r"OH$^-$": _scan_panel()}, **k),
    "capture": lambda **k: plots.plot_capture_committor(
        {"main": (np.array([1., 2, 3]), np.array([.8, .3, .05]), np.array([.2, .1, .05]),
                  np.array([5, 12, 98]), np.array([4, 4, 4])),
         "merged": (np.array([1., 2, 3]), np.array([1., .6, .1]), np.array([0., .2, .1]),
                    np.array([4, 7, 40]), np.array([4, 4, 4]))},
        {"main": (np.array([3., 4, 5]), np.array([.8, .5, .2]), np.array([.2, .1, .1]),
                  np.array([5, 9, 16]), np.array([4, 4, 4]))}, hbond_cutoff=2.85, **k),
    "proton": lambda **k: plots.plot_proton_position(
        T, {"d_OH": ME, "d_HO": ME, "d_OO": ME}, ME,
        reference={"Zundel": {"d_OH": 1.2, "d_HO": 1.2, "d_OO": 2.4}},
        approach_ps=1.0, n_events=4, **k),
}


@pytest.mark.parametrize("preset", ["thesis", "slides"])
@pytest.mark.parametrize("name", sorted(CASES))
def test_renders_without_missing_glyphs_and_restores_rcparams(name, preset):
    before = dict(mpl.rcParams)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*[Gg]lyph.*")
        warnings.filterwarnings("error", message=".*findfont.*")
        fig, _ = CASES[name](style=preset)
        with style.style_context(preset):
            fig.canvas.draw()
    assert dict(mpl.rcParams) == before


def test_thesis_has_no_titles_slides_do():
    fig, ax = plots.plot_ion_speed(np.ones(3), np.ones(3), style="thesis", title="T")
    assert ax.get_title() == ""
    fig, ax = plots.plot_ion_speed(np.ones(3), np.ones(3), style="slides", title="T")
    assert ax.get_title() == "T"
    fig, ax = plots.plot_ion_speed(np.ones(3), np.ones(3), style="slides", title="")
    assert ax.get_title() == ""


def test_common_options_apply():
    fig, ax = plots.plot_ion_speed(np.ones(5), np.ones(5), xlabel="x", ylabel="y",
                                   xlim=(0, 2), ylim=(0.1, 3), yscale="log", legend_loc="none")
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("x", "y")
    assert ax.get_xlim() == (0, 2) and ax.get_ylim() == (0.1, 3)
    assert ax.get_yscale() == "log" and ax.get_legend() is None
    fig, ax = plots.plot_ion_speed(np.ones(5), np.ones(5), legend_loc="outside")
    assert ax.get_legend() is not None
    fig, ax = plots.plot_ion_speed(np.ones(5), np.ones(5), legend_loc="below")
    assert ax.get_legend() is None and len(fig.legends) == 1
    with pytest.raises(TypeError):
        plots.plot_ion_speed(np.ones(5), np.ones(5), colour="red")


def test_plotted_data_are_the_inputs():
    t = np.arange(50000.0); n = np.arange(50000.0) % 3
    fig, ax = plots.plot_ion_counts(t, n, n)
    ds = max(1, t.size // 20000)
    assert np.array_equal(ax.lines[0].get_xdata(), t[::ds])
    fig, ax = plots.plot_msd(MSDResult(t=np.arange(4.), msd=np.arange(4.) ** 2, n_molecules=1,
                                       n_origins=None), diffusion_coefficient=0.5)
    assert np.allclose(ax.lines[1].get_ydata(), 6 * 0.5 * np.arange(4.))


def test_species_colours_are_reserved():
    assert style.species_color("H3O+") == style.COLORS["h3o"] != style.COLORS["oh"]
    assert not {style.COLORS["h3o"], style.COLORS["oh"], style.COLORS["wire"],
                style.COLORS["proton"]} & set(style.CYCLE)
    with pytest.raises(KeyError):
        style.species_color("Na+")


@pytest.mark.parametrize("preset,suffixes", [("thesis", [".pdf", ".png"]), ("slides", [".png"])])
def test_save_figure_writes_style_formats(tmp_path, preset, suffixes):
    before = dict(mpl.rcParams)
    fig, _ = plots.plot_ion_speed(np.ones(3), np.ones(3), style=preset)
    paths = style.save_figure(fig, tmp_path / "x.png", preset, close=True)
    assert [p.suffix for p in paths] == suffixes
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
    assert dict(mpl.rcParams) == before


def test_get_style():
    assert style.get_style(None) is style.THESIS
    assert style.get_style("slides") is style.SLIDES
    with pytest.raises(ValueError):
        style.get_style("poster")
    assert style.THESIS.size(0.5, 1.0) == (3.25, 3.25)


def test_import_mdwater_does_not_import_matplotlib():
    code = ("import sys, mdwater, mdwater.viz, mdwater.viz.style; "
            "assert 'matplotlib' not in sys.modules, 'matplotlib imported'")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_plotting_shim_reexports_viz():
    from mdwater import plotting
    assert plotting.plot_msd is plots.plot_msd
    assert plotting.hull_moving_average is plots.hull_moving_average


def test_rdf_grid_accepts_any_r_gr_object():
    obj = SimpleNamespace(r=np.arange(5.), gr=np.ones(5), pair_type="custom_pair")
    fig, axes = plots.plot_rdf_grid([obj])
    assert np.array_equal(axes[0, 0].lines[0].get_ydata(), np.ones(5))


def test_replot_run_draws_the_saved_data(tmp_path):
    """results.replot_run redraws a run folder from its files alone; the plotted
    O-O g(r) and ion-pair distance are exactly the saved columns."""
    import json
    from matplotlib.figure import Figure
    from results import replot_run

    r = np.linspace(0.05, 8.0, 50)
    g = 1.0 + np.exp(-((r - 2.8) / 0.2) ** 2)
    np.savetxt(tmp_path / "rdf_OO.csv", np.column_stack([r, g, np.full_like(g, np.nan)]),
               delimiter=",", header="r_ang,g_r,g_r_sem", comments="")
    t = np.arange(10) * 0.0005
    np.savetxt(tmp_path / "msd_oxygen.csv", np.column_stack([t, 6 * 0.3 * t]),
               delimiter=",", header="t_ps,msd_ang2", comments="")
    np.savetxt(tmp_path / "ion_counts.csv",
               np.column_stack([np.arange(10), t, np.ones(10), np.ones(10)]),
               delimiter=",", header="frame,t_ps,n_OH,n_H3O", comments="")
    dist = np.linspace(9.0, 2.6, 10)
    np.savetxt(tmp_path / "ion_pair_distance.csv", np.column_stack([np.arange(10), t, dist]),
               delimiter=",", header="frame,t_ps,oh_h3o_distance_ang", comments="")
    (tmp_path / "summary.json").write_text(json.dumps({
        "timestep_ps": 0.0005, "n_oxygen": 4, "rdf_pair_types": ["OO"],
        "diffusion_coefficient_ang2_per_ps": 0.3,
        "diffusion_coefficient_ang2_per_ps_sem": 0.01,
        "recombination": {"recombined": True, "frame": 9}}))

    drawn = {}
    orig = Figure.savefig

    def spy(self, fname, *a, **k):
        drawn.setdefault(Path(fname).stem, [l.get_xydata() for ax in self.axes
                                            for l in ax.get_lines()])
        return orig(self, fname, *a, **k)

    Figure.savefig = spy
    try:
        names = replot_run.replot(tmp_path)
    finally:
        Figure.savefig = orig
    assert names == ["msd_oxygen.png", "ion_counts.png", "ion_pair_distance.png", "rdf.png"]
    assert any(np.array_equal(xy, np.column_stack([r, g])) for xy in drawn["rdf"])
    assert any(np.array_equal(xy, np.column_stack([t, dist])) for xy in drawn["ion_pair_distance"])
    assert (tmp_path / "rdf.pdf").exists()          # thesis preset writes PDF too


def test_approach_spacetime_draws_the_split_and_holds_rattles():
    cs = _closure()
    fig, axes = plots.plot_approach_spacetime([("run 0", cs)], timestep_ps=5e-4,
                                              recombination_frames=[62])
    total = axes[1, 0].lines[0].get_ydata()
    exact = cs.distance - cs.distance[0]
    outside = ~(cs.excursion_h3o | cs.excursion_oh)
    np.testing.assert_allclose(total[outside], exact[outside])
    assert np.flatnonzero(~outside).tolist() == [30, 31, 32]
    np.testing.assert_allclose(total[30:33], exact[29])          # held through the rattle
    np.testing.assert_allclose(axes[0, 0].lines[0].get_ydata()[outside], cs.x_h3o[outside])


def test_hop_activity_hides_fractions_from_too_few_hops():
    fig, axes = plots.plot_hop_activity_vs_distance(
        np.array([4.5, 5.5]), {sp: (np.ones(2), np.zeros(2)) for sp in ("H3O", "OH")},
        {sp: (np.array([.3, .4]), np.zeros(2)) for sp in ("H3O", "OH")},
        {sp: np.array([.37, .39]) for sp in ("H3O", "OH")},
        counts={"H3O": np.array([11, 37]), "OH": np.array([1, 3])}, n_runs=5)
    from matplotlib.colors import same_color
    data = [ln for ln in axes[1, 0].lines if ln.get_marker() == "o"]
    oh = [ln for ln in data if same_color(ln.get_color(), style.COLORS["oh"])]
    h3o = [ln for ln in data if same_color(ln.get_color(), style.COLORS["h3o"])]
    assert np.all(np.isnan(oh[0].get_ydata()))
    np.testing.assert_allclose(h3o[0].get_ydata(), [.3, .4])


def test_final_transfer_draws_the_given_delta_and_charges():
    t = np.arange(-20., 10.)
    d = np.column_stack([np.linspace(-.5, .5, 30), np.linspace(-.6, .4, 30)])
    ch = np.tile([1, 0, -1], (30, 1))
    fig, axes = plots.plot_final_transfer(
        [{"name": "run 0", "t": t, "delta": d, "charge": ch, "tau": np.array([0., -1.])}],
        delta0=0.25)
    np.testing.assert_allclose(axes[0, 0].lines[0].get_ydata(), d[:, 0])
    np.testing.assert_allclose(axes[0, 0].lines[2].get_ydata(), d[:, 1])   # after tau tick
    np.testing.assert_array_equal(axes[1, 0].images[0].get_array(), ch.T)


def test_first_flip_position_draws_observed_null_and_final():
    obs = {"h3o_end": (0.6, 0.1), "middle": (0.1, 0.05), "oh_end": (0.3, 0.1)}
    null = {"h3o_end": 0.3, "middle": 0.4, "oh_end": 0.3}
    fig, axes = plots.plot_first_flip_position(
        obs, null, {"h3o_end": (0.15, 0.07, 55), "oh_end": (0.46, 0.11, 13)},
        n_episodes=9, n_runs=5, final={"h3o_end": 0, "middle": 1, "oh_end": 3, "total": 4})
    bars = axes[0, 0].patches
    np.testing.assert_allclose([b.get_height() for b in bars[:3]], [0.6, 0.1, 0.3])
    np.testing.assert_allclose([b.get_height() for b in bars[3:6]], [0.3, 0.4, 0.3])
    diamonds = [ln for ln in axes[0, 0].lines if ln.get_marker() == "D"][0]
    np.testing.assert_allclose(diamonds.get_ydata(), [0, 0.25, 0.75])
    np.testing.assert_allclose([b.get_height() for b in axes[0, 1].patches], [0.15, 0.46])


def test_attempt_presolvation_draws_bar_heights_and_final_diamond():
    g = {"oh": {"water": {"background": (.3, .01, 900), "attempts_committed": (.8, .1, 6),
                          "attempts_failed": (.4, .2, 7), "final": (1.0, np.nan, 3)},
                "ion": {"background": (.2, .01, 900), "attempts_committed": (.5, .1, 6),
                        "attempts_failed": (.1, .1, 7)}},
         "h3o": {"water": {"background": (.6, .01, 900)}, "ion": {"background": (.9, .01, 900)}}}
    fig, axes = plots.plot_attempt_presolvation(g)
    hb = sorted(round(b.get_height(), 6) for b in axes[0, 1].patches)
    assert hb == [0.1, 0.2, 0.3, 0.4, 0.5, 0.8]
    d = [ln for ln in axes[0, 1].lines if ln.get_marker() == "D"][0]
    np.testing.assert_allclose(d.get_ydata(), [1.0])
    assert sorted(round(b.get_height(), 6) for b in axes[0, 0].patches) == [0.6, 0.9]


def test_shell_populations_bars_follow_categories():
    pops = {"oh": {"background": (np.array([.1, .3, .5, .1]), np.zeros(4), 10)},
            "h3o": {"background": (np.array([.9, .1, 0.]), np.zeros(3), 10)}}
    fig, axes = plots.plot_shell_populations(
        pops, {"oh": ("<=2", "3", "4", ">=5"), "h3o": ("0", "1", ">=2")})
    np.testing.assert_allclose([b.get_height() for b in axes[0, 0].patches], [.1, .3, .5, .1])
    assert [t.get_text() for t in axes[0, 1].get_xticklabels()] == ["0", "1", r"$\geq$2"]


def test_capture_committor_skips_unreached_thresholds():
    fig, axes = plots.plot_capture_committor(
        {"main": (np.array([1., 2, 3]), np.array([np.nan, .5, .1]), np.array([np.nan, .1, .05]),
                  np.array([0, 4, 20]), np.array([0, 2, 2]))}, {})
    line = axes[0, 0].lines[0]
    np.testing.assert_allclose(line.get_xdata(), [2, 3])
    np.testing.assert_allclose(line.get_ydata(), [.5, .1])
    assert [t.get_text() for t in axes[0, 0].texts if "/" in t.get_text()] == ["2/4", "2/20"]


def test_ion_orientation_tcf_draws_curves_model_and_normalised_angles():
    fig, axes = plots.plot_ion_orientation_tcf({r"H$_3$O$^+$": _tcf_panel()})
    ax, ah = axes[0, 0], axes[0, 1]
    # C1/C2 follow + frame = 4 lines, one model line (tau_2 is NaN -> skipped)
    labels = [ln.get_label() for ln in ax.lines if not ln.get_label().startswith("_")]
    assert sum("jump model" in x for x in labels) == 1
    model = next(ln for ln in ax.lines if "jump model" in ln.get_label())
    t = model.get_xdata()
    np.testing.assert_allclose(model.get_ydata(), np.exp(-t / 1.2))
    heights = np.array([p.get_height() for p in ah.patches])
    assert np.sum(heights * 10.0) == pytest.approx(1.0)        # density over 10-deg bins


def test_compression_band_breaks_at_gaps_and_shades_only_up_to_the_event():
    """No band across bins without data; an early dip that recovers is not an onset."""
    t = np.arange(-950.0, 0, 100.0)
    mean = np.array([-.1, .0, .0, np.nan, np.nan, .0, .0, .0, .0, -.05])
    err = np.where(np.isfinite(mean), 0.04, np.nan)
    args = (t, t, [mean], mean, err, np.full(10, .5), np.full(10, .1), np.full(10, 5.), np.full(10, .1))
    fig, ax = plots.plot_compression_ensemble(*args, window_fs=1000)
    band = ax[0].collections[0]
    assert len(band.get_paths()) == 2
    for path in band.get_paths():
        x = path.vertices[:, 0]
        assert x.max() <= -750 or x.min() >= -450
    assert not any("sigma" in lab for lab in ax[0].get_legend_handles_labels()[1])
    plt.close(fig)
    mean[-1] = -.1                                      # now significant in the last bin only
    fig, ax = plots.plot_compression_ensemble(*args, window_fs=1000)
    assert any("last 100 fs" in lab for lab in ax[0].get_legend_handles_labels()[1])
    plt.close(fig)


def test_rotation_jump_scan_skips_missing_points():
    fig, axes = plots.plot_rotation_jump_scan({"x": _scan_panel()})
    model = [c for c in axes[0, 0].containers if "model" in c.get_label()][0]
    assert len(model.lines[0].get_xdata()) == 4                 # NaN at 500 fs left out
