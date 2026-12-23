VIZ_SPEC: visualization sub-package mdwater.viz

Status: requirements agreed 2026-12-19, not implemented. Written against main 5f1dbef. Scope: refactor/ only. src/, hist/ and testing/ are frozen and out of scope.

Markers: [agreed] confirmed by Leon. [default] proposed, use unless overruled.

1. Goals
Consistent, thesis-ready 2D graphs from one style config.
High-resolution molecular snapshot of any stored frame.
Animation of the approach and recombination over the last N wire episodes.

Non-goals: new physics observables, interactive GUI, interpolated frames, edits to legacy code.

2. Decisions
ID	Decision	Status
D1	matplotlib for graphs, PyVista for previews and default animation, Blender Cycles for final stills; Blender animation optional	agreed
D2	Rendering is a separate step. run_full_analysis.py writes data and 2D plots, no 3D figures or HTML	agreed
D3	Every 3D render goes through a scene file on disk (section 5)	agreed
D4	Ion identity comes from ion_trace.npz; the viz layer never re-identifies ions	agreed
D5	Old 3D functions are deleted once replaced (section 8)	agreed
D6	Stored frames only, no interpolation	agreed
D7	"Last N wires" = last N wire episodes, flicker merged	agreed
D8	Animation runs about 50 fs (100 frames) past recombination	agreed
D9	Titles off in the thesis preset, on in slides	agreed
D10	Look: matte materials, soft shadows	agreed
D11	O-H stick radius varies smoothly with O-H distance (section 6.3)	default
D12	Wire H-bonds use the production criterion, 2.85 A and (since 2026-12-23, F23) H-O_d...O_a <= 30 deg (section 6.4)	default
D13	Fixed atom set and set-centred camera per clip (section 6.2)	default
D14	Gaps between episodes are hard cuts, N = 1 by default (section 7.2)	default
3. Package layout and dependencies
mdwater/viz/
  style.py        presets, colours, sizes, save helper
  plots.py        all 2D figures
  scene.py        Scene dataclass, builder, save/load
  backends/
    pyvista.py    scene -> PNG / MP4
    blender.py    scene -> PNG; runs inside Blender's Python, imports nothing from mdwater
results/
  build_scene.py  HDF5 + ion_trace.npz + summary.json -> scene file
  render_scene.py scene file -> image / video (chooses backend)
Layering: viz -> observables dataclasses, pbc, config, constants. Never trajectory or io. Reading files and computing H-bonds is the driver's job.
mdwater.plotting stays as a thin re-export of the 2D functions, so existing imports work.
import mdwater must not import matplotlib or PyVista.
Add mdwater.viz and mdwater.viz.backends to packages in pyproject.toml.
Optional extras: plot (matplotlib, existing) and viz3d (PyVista plus an ffmpeg-capable video writer).

Python versions. The analysis venv is 3.9. On PyPI (checked 2026-12-19), PyVista 0.46.5 is the last release for 3.9, because 0.47+ needs a newer Python. bpy has no 3.9 build, and the current 5.3.1 requires 3.13. Blender therefore runs as a separate process (installed Blender in background mode, or a 3.13 venv). The scene file is the only interface between the two.

4. 2D graphs
4.1 Style

One frozen PlotStyle dataclass, applied through a context manager so global rcParams are never left modified.

Field	thesis	slides
Full width	6.50 in (165 mm)	10 in
Axis label / tick / legend size	10 / 9 / 9 pt	18 / 16 / 16 pt
Font	Computer Modern	sans-serif
Titles	off	on
Output	PDF, plus PNG at 300 dpi	PNG at 200 dpi

165 mm is A4 (210 mm) minus the thesis margins, \newgeometry{left=25mm,right=20mm,...}. This assumes that geometry covers the body text: a later \restoregeometry would change the width. Check: \the\textwidth in a normal chapter should print about 469.5 pt. Include figures in LaTeX without rescaling.

4.2 Requirements
Every function accepts ax, style, title, legend_loc (including outside and none), axis labels, limits and linear/log scale, and returns (fig, ax).
Units in proper notation (Å, Å²/ps, ps, fs) and species as H₃O⁺ / OH⁻. Replace ASCII A^2/ps, OH-.
Numerical results such as fitted D go into the legend or a text box, not only the title, because thesis removes titles.
Error bands whenever an uncertainty is supplied. The band's meaning (SEM, jackknife) must be stated in the label or caption.
One colour per quantity everywhere, colour-blind safe: H₃O⁺ vermilion, OH⁻ blue, wire purple, transferring proton gold. H₃O⁺ is currently orange in some plots and red in others.
MSD: optional log-log view and a marked fit range.
4.3 Work list
Restyle 15 functions from plotting.py: RDF (3), MSD, rotational MSD, orientation correlation, ion distance, ion speed, H-bond count, H-bond ratio, wire-length histogram, wire-length series, wire O-O distance, proton-jump summary, MSD decomposition.
Move 13 inline figures from 8 drivers into viz/plots.py: run_full_analysis (3), ensemble_aggregate (3), link_resolved_compression (2), and one each in ensemble_compression, analyze_wire_compression, proton_position, scan_hbond_cutoff, scan_min_residence.
Moving a figure must not change the plotted data.
5. Scene file

<name>.npz (arrays, no pickled objects) plus <name>.json (metadata). F = frames, nO / nH = displayed atoms only.

Array	Shape	Meaning
o_pos, h_pos	(F, nO, 3), (F, nH, 3)	Unwrapped drawing positions, Å
o_src, h_src	(nO,), (nH,)	Per-species source indices
box	(F, 3)	Per-frame box lengths, Å
frame	(F,)	Global frame number
h3o, oh	(F,)	Displayed-oxygen index, -1 = absent
hbonds, hbond_offsets	(B, 3), (F+1,)	(donor O, H, acceptor O), flattened with per-frame offsets
hbond_geom	(B, 2)	O-O distance in Å, D-H...A angle in degrees
wire, wire_offsets	(W,), (F+1,)	Ordered oxygens H₃O⁺ → OH⁻, empty if none
segment	(F,)	Episode number, for cuts

JSON: format_version, units, timestep_ps, recombination frame, H-bond cutoff and angle, wire_definition, gap_merge, pad, display-set rule, source file names, git commit, creation time.

Style, camera and resolution are not in the scene. They live in a render config, so one scene can be rendered in several looks and the same camera works in both backends.

6. Physics and drawing conventions
6.1 Periodic boundaries
The box is about 27 Å wide at the production density (~0.90 g/cm³), so half a box is ~13.6 Å. A long wire can exceed that, and wrapping all atoms around the ion midpoint is not sufficient.
First frame: place wire oxygens link by link with minimum-image steps, each remaining oxygen relative to a placed neighbour, and each H relative to its owner oxygen.
Later frames: place each atom by minimum image relative to its own previous drawn position.
Always use that frame's box (NPT).
Invariant: drawn minus stored position is an integer multiple of that frame's box length, per axis.
A drawn H₃O⁺–OH⁻ separation can exceed the minimum-image distance. Any distance label must say which one it shows.
6.2 Displayed atoms and camera
The set is fixed for the whole clip: all oxygens that belong to a wire in the selected episodes, both ions, and their H-bonded neighbours, plus every H owned by one of these oxygens at any time.
shells adds further neighbours. Surrounding waters are drawn faded.
The camera follows the centre of the displayed oxygens, lightly smoothed. It does not follow the ions, which jump at each hop and vanish at recombination. Smoothing applies to the camera only, never to atoms.
6.3 O-H bonds during transfer
Nearest-oxygen assignment switches a bond within one frame. Instead, draw a stick from H to each nearby oxygen with a radius that depends on distance: full below 1.10 Å, zero above 1.45 Å, smooth between. Both limits are configurable.
This is a drawing convention, not a bond order. State it in the caption.
Ion highlighting still follows the discrete trace.
6.4 Hydrogen bonds
Use HBOND_OO_HOPREADY_ANGSTROM (2.85 Å) and the default angle criterion (hoo30; 150° D–H…A before 2026-12-23). Pass it explicitly: the HBondConfig default is 3.5 Å.
Consequence: 2.85 Å is the hop-ready criterion, so many ordinary liquid H-bonds will not be drawn. The caption must say so. Faint background bonds at 3.5 Å are an option, off by default.
Wire: directed donor → acceptor path (F2).
Drawn as a tapered or beaded tube from H to acceptor O. Opacity may fade to zero at the cutoffs to avoid popping. It encodes geometry, not energy.
During a merged flicker gap the wire is not drawn. Merging only selects frames.
6.5 Ions
A missing ion (-1) gets no highlight. Never fill gaps.
The loader rejects an ion_trace.npz without tracking = "continuous", since older traces use lowest-index identity.
The trace ends at the recombination frame, so all later frames have no ions.
6.6 Materials
Atom spheres are scaled van der Waals radii, with one scale factor for all elements. O red and H white for ordinary water; ions are marked by their colour from 4.2 and a label or halo.
Matte, soft key light, ambient occlusion or soft shadows, white or transparent background.
Blender: use the "Standard" view transform. The default tone mapping shifts colours away from the 2D palette.
7. 3D outputs
7.1 Snapshot
Select by frame or time. Time maps to the nearest stored frame, and the actual time is reported.
Works for any frame, including those without ions or a wire. Then the user supplies a centre oxygen or the whole box.
Output size is given as width in inches plus dpi. Full width at 600 dpi is about 3900 px.
Workflow: choose the camera in PyVista, save it to the render config, render in Blender.
7.2 Animation
Window: start of the Nth-last merged episode minus the pad, to recombination plus 100 frames. Defaults: N = 1, gap_merge = 50 frames, pad = 100 frames.
Needs a function returning all merged episodes; last_wire_episode becomes a wrapper around it.
H-bonds and wires are computed at stride 1. Production data uses stride 5.
Lookback grows until N episodes are found, or fails with a clear message stating how many exist.
Wires are present in only about 5 % of the ion lifetime, so episodes may be picoseconds apart. At 30 fps, 1 ps of every stored frame is 67 s of video. Episodes are therefore joined by hard cuts with a visible time jump. A continuous window is an option.
At 0.5 fs per frame and 30 fps, one second of video shows 15 fs. Frame stride is configurable and stated in the metadata.
Overlay: time relative to recombination, in fs. Optional: wire length and ion separation.
Output: MP4, 1920×1080, 30 fps. Frames are written as PNGs first, so an interrupted render can resume.
Blender animation only after timing one representative frame on the local NVIDIA GPU. Otherwise PyVista is the deliverable.
8. Migration of the old 3D functions
Old function	Replacement	Used by
plot_hbond_network_3d, plot_hbond_wire_3d, plot_oxygen_positions_3d	snapshot	notebook builder, tests
animate_hbond_network_3d	animation	notebook builder, tests
plot_ion_hbond_network_3d, plot_transition_structure_3d	snapshot	run_full_analysis
animate_ion_network_3d, animate_transition_structure_3d	animation	run_full_analysis
animate_recombination_approach, RecombinationScene	animation, Scene	visualize_recombination, tests

results/visualize_recombination.py is replaced by build_scene.py and render_scene.py. Edit the _build_*.py notebook builders, then regenerate the notebooks.

9. Defects found during the audit

Add to FINDINGS.md; the next free number is F20.

ID	Defect	Status	Action
F20	hull_moving_average returns false low values at the start. Constant input 1.0 gives a minimum of 0.13 at window 201 and 0.25 at window 51. Values are valid only from index (window-1) + (root-1)	reproduced	Fix now, affects production plots
F21	3D centring averages the ion positions without minimum image. Two ions 2 Å apart across a boundary are drawn 24 Å apart in a 26 Å box	reproduced	Solved by 6.1
F22	visualize_recombination.py takes the first ion by index instead of the tracked ion	suspected, from reading the code	Solved by D4

F21 and F22 sit in code that will be deleted, so they are not patched there. Their regression tests come with scene.py.

10. Phases and acceptance
Phase	Content	Done when
0	F20 fix, FINDINGS entries	Constant input returns NaN or exactly the constant; repro script in docs/repro/
1	style, plots, shim, inline figures moved	All drivers run; plotted data identical to before; no inline figures left in results/
2	scene, build_scene	Tests in section 11 pass; scene built from one real run
3	PyVista snapshot and animation	Snapshot and N = 1 clip of a real recombination, reviewed by eye
4	Remove old 3D code and 3D output from the production driver	No remaining references; notebooks rebuild; full test suite passes
5	Blender stills, timing test, optional animation	Same scene and camera give a matching view in both backends
11. Tests

Test geometry and data, not pixels. Renderers get one offscreen smoke test each, skipped if the library is missing.

Cluster across a boundary: drawn O-H and wire O-O distances equal the minimum-image distances.
Wire longer than half a box: every link keeps its minimum-image length.
Integer box-shift invariant (6.1) with a box that changes per frame.
No atom moves more than half a box between drawn frames.
F22 case: a spurious second H₃O⁺ with a lower index does not change the highlighted ion.
A trace without tracking = "continuous" is rejected.
Frames after recombination have no ions and no wire.
Episodes: merging, order and fewer than N found, on hand-checkable masks.
A merged gap frame contains no wire.
Scene save and load gives identical arrays.
Applying a style leaves global rcParams unchanged.
12. Open points
Confirm defaults D11 to D14.
Confirm that \the\textwidth is about 469.5 pt in the body text, and confirm the thesis font.
Smoothing: the Hull average uses negative weights and can overshoot, and it lags because it only uses past points. For thesis figures a centred moving average or block average with error bars is easier to defend. Proposal: make that the default and keep Hull as an option.
Choose the run and frame for the first hero figure.