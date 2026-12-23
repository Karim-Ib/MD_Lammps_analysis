# mdwater — MD analysis for water autoionization

A Python package for analysing LAMMPS molecular-dynamics trajectories of
liquid water and its ionic species (OH⁻, H₃O⁺). Built for
neural-network-potential (n2p2 / HDNN) simulations of water autoionization
and ion recombination via the Grotthuss mechanism, but usable for any
orthorhombic LAMMPS water trajectory.

This README describes every public entry point of the package, the physics
conventions it implements (§9) and the production pipeline under `results/` (§10).
On-disk formats are specified in `../docs/ARCHITECTURE.md` §5.

**New here?** Read §4 (units), run `notebooks/01_tutorial.ipynb`, then
`notebooks/04_mechanism_and_pipeline.ipynb` (the thesis analysis: ion tracking,
hop/vehicular decomposition, Grotthuss wires, the pipeline), then §10.

---

## Table of contents

1. [Overview](#1-overview)
2. [Installation](#2-installation)
3. [Quick start](#3-quick-start)
4. [Coordinate & unit conventions](#4-coordinate--unit-conventions)
5. [Project layout](#5-project-layout)
6. Module reference
   - 6.1 [`mdwater.constants`](#61-mdwaterconstants)
   - 6.2 [`mdwater.errors`](#62-mdwatererrors)
   - 6.3 [`mdwater.logging_utils`](#63-mdwaterlogging_utils)
   - 6.4 [`mdwater.config`](#64-mdwaterconfig)
   - 6.5 [`mdwater.pbc`](#65-mdwaterpbc)
   - 6.6 [`mdwater.species`](#66-mdwaterspecies)
   - 6.7 [`mdwater.geometry`](#67-mdwatergeometry)
   - 6.8 [`mdwater.io`](#68-mdwaterio)
   - 6.9 [`mdwater.observables`](#69-mdwaterobservables)
   - 6.10 [`mdwater.ions`](#610-mdwaterions)
   - 6.11 [`mdwater.water_box`](#611-mdwaterwater_box)
   - 6.12 [`mdwater.plotting`](#612-mdwaterplotting)
   - 6.13 [`mdwater.trajectory`](#613-mdwatertrajectory)
   - 6.14 [`mdwater.stats`](#614-mdwaterstats)
7. [Notebook tour](#7-notebook-tour)
8. [Testing](#8-testing)
9. [Physics conventions](#9-physics-conventions)
10. [Production pipeline (`results/`)](#10-production-pipeline-results)

---

## 1. Overview

`mdwater` is organised as small, focused modules around a few design
principles:

- **Physics correctness first.** Circular-mean centre of mass,
  Luzar–Chandler H-bond geometry, PBC-unwrapped MSD, minimum-image
  distance with the per-frame box everywhere. No hardcoded atom counts,
  atom-type IDs, or box sizes. Every average carries an error bar.
- **Single source of truth.** One `pbc` module implements minimum image /
  wrap / unwrap / circular mean; every geometry, observable and ion
  module calls into it. Defaults live in `constants.py` / `config.py`.
- **Thin trajectory container.** The `Trajectory` façade holds only arrays and
  configuration. All physics lives in `mdwater.observables`,
  `mdwater.ions`, `mdwater.geometry`. Every observable is a plain function
  that takes numpy arrays and returns a dataclass result.
- **Streaming-friendly IO.** Large trajectories are converted once to
  compressed HDF5 with configurable batch size and never materialised in
  RAM. Partial loads via `snapshot_range` let you interactively work with
  huge runs.
- **Presentation-layer separation.** `mdwater.plotting` never depends on
  `Trajectory`; it takes result dataclasses or plain numpy arrays and
  returns `(fig, ax)`.

---

## 2. Installation

From this directory (`refactor/`):

```bash
pip install -e .
pip install -e '.[plot]'   # add matplotlib for mdwater.plotting
pip install -e '.[test]'   # add pytest for the regression suite
pip install -e '.[dev]'    # test + plot + ruff + mypy
```

`pyproject.toml` requires Python ≥ 3.9. Runtime dependencies:

- `numpy >= 1.24`
- `scipy >= 1.10`
- `h5py >= 3.8`

Optional:

- `matplotlib >= 3.7` for the plotting module
- `pytest >= 7.4` for the regression suite

The package is `mdwater` (installed under a proper src-layout). Nothing
outside this directory is required at import time.

---

## 3. Quick start

```python
from pathlib import Path
import numpy as np
from mdwater import Trajectory, RDFConfig, HBondConfig, MSDConfig

# Small trajectory: eager load.
trj = Trajectory.from_lammpstrj("path/to/small.lammpstrj")

# Large trajectory: convert to HDF5 once (streaming) and partial-load.
trj = Trajectory.from_lammpstrj_streamed(
    "path/to/big.lammpstrj",
    "path/to/big.h5",
    mode="lazy",
    batch_size=1000,
    snapshot_range=(0, 500),   # only load first 500 frames
)

# --- Observables ---------------------------------------------------------
rdf_oo = trj.rdf("OO", RDFConfig(n_bins=200))            # RDFResult
bonds  = trj.hydrogen_bonds(frame=100, config=HBondConfig())
msd    = trj.msd_oxygen(MSDConfig(timestep_ps=0.0005))   # MSDResult
D      = trj.translational_diffusion(msd)                 # Å²/ps

# --- Ion tracking --------------------------------------------------------
ion_traj = trj.ion_trajectory()                          # all ions per frame
recomb   = trj.recombination()                           # dwell-time based

# --- Plotting ------------------------------------------------------------
from mdwater.viz import plots
from mdwater.viz.style import save_figure
fig, ax = plots.plot_rdf([rdf_oo])                      # thesis preset by default
fig, ax = plots.plot_msd(msd, diffusion_coefficient=D, style="slides")
save_figure(fig, "msd.png", "thesis")                   # -> msd.pdf + msd.png
# 3D: build a scene (mdwater.viz.scene) and render it (mdwater.viz.backends.pyvista), §6.12
```

---

## 4. Coordinate & unit conventions

Every public function expects **unscaled Angstrom** positions except where
noted. Concretely:

| Quantity | Unit | Where enforced |
|---|---|---|
| Atom positions on the wire | Å | all observables, `pbc.minimum_image`, `find_hydrogen_bonds` |
| Box lengths | Å | `Trajectory.box_size`, RDF cutoffs |
| Fractional / "scaled" positions | dimensionless | only `com_water`, `com_dynamic`, `polarization_vector` |
| Time | ps | all MSD / diffusion / correlation functions |
| Diffusion coefficient | Å² / ps | `translational_diffusion`, `rotational_diffusion` |
| Angle | degrees | `HBond.dha_angle_deg`, `HBond.hoo_angle_deg`, `HBondConfig` |
| Mass | atomic mass units (u = g/mol) | `constants.M_H`, `M_O` |

**PBC.** Boxes must be **orthorhombic**. LAMMPS dumps with
`ITEM: BOX BOUNDS xy xz yz` are accepted when all tilts are exactly zero
(common LAMMPS quirk); any nonzero tilt raises
`TriclinicNotSupportedError`.

**Trajectory representation.** The `Trajectory.atoms` array has shape
`(T, N, 5)` with columns `(id, type, x, y, z)`. Row order is guaranteed
stable across frames: parsers sort every frame by atom id on load, so
`atoms[t, i]` always refers to the same physical atom across `t`.

**Species split.** `atoms[t, :, 1] == atom_types.hydrogen` selects H rows,
similarly for O. Defaults are H = type 1, O = type 2; override via
`AtomTypes(hydrogen=..., oxygen=...)`.

---

## 5. Project layout

```
refactor/
├── pyproject.toml          # package metadata & build config
├── README.md               # this file
├── mdwater/                # the package (src-layout)
│   ├── __init__.py         # top-level re-exports
│   ├── constants.py        # physical constants, water geometry defaults
│   ├── errors.py           # package-specific exception classes
│   ├── logging_utils.py    # single logger factory
│   ├── config.py           # validated configuration dataclasses
│   ├── pbc.py              # SINGLE source of PBC helpers
│   ├── species.py          # trajectory -> per-species arrays
│   ├── geometry/
│   │   ├── com.py          # circular-mean CoM under PBC
│   │   ├── distances.py    # vectorised pairwise distances
│   │   └── neighbors.py    # KDTree wrappers with sane leafsize
│   ├── io/
│   │   ├── lammps_data.py       # LAMMPS `data` file reader
│   │   ├── lammpstrj.py         # eager LAMMPS dump reader
│   │   ├── lammpstrj_stream.py  # streaming LAMMPS -> HDF5
│   │   ├── hdf5_backend.py      # lazy/full HDF5 loader
│   │   └── writers.py           # LAMMPS dump / data writers
│   ├── stats.py            # block averages, blocking curve, jackknife
│   ├── ions/
│   │   ├── tracker.py           # ion identification + continuity tracking
│   │   ├── recombination.py     # linear-scan + dwell-time detector
│   │   └── displacement.py      # Grotthuss-style ion-pair seeding
│   ├── observables/
│   │   ├── rdf.py               # radial distribution functions
│   │   ├── hbond.py             # Luzar–Chandler H-bond geometry
│   │   ├── msd.py               # PBC-unwrapped MSD + Einstein D
│   │   ├── rotational.py        # rotational MSD + P₁/P₂
│   │   ├── ion_distance.py      # minimum-image ion pair distance
│   │   ├── hbond_network.py     # ion H-bond network, Grotthuss wires, hops
│   │   └── ion_msd.py           # vehicular/hop MSD decomposition + errors
│   ├── water_box/
│   │   └── generator.py    # random pure-water box + LAMMPS data writer
│   ├── plotting.py         # compatibility shim: re-exports the 2D figures
│   ├── viz/                # style.py, plots.py (all 2D figures), scene.py (3D scene files), render_*.py, backends/pyvista.py
│   └── trajectory.py       # the Trajectory façade
├── results/                # production drivers (python -m results.<name>, §10)
├── tests/                  # pytest suite (408 tests, ~50 s)
└── notebooks/
    ├── _build_*.py                     # notebook generators (edit these, not the .ipynb)
    ├── 01_tutorial.ipynb               # building blocks, synthetic + real data
    ├── 02_test_suite_walkthrough.ipynb # narrated core checks
    ├── 03_ensemble_evaluation.ipynb    # pooled n=608 results
    └── 04_mechanism_and_pipeline.ipynb # ion transport mechanism + pipeline
```

---

## 6. Module reference

Everything below is documented in the order of the `mdwater` package.
Signatures use `X | None` (PEP 604) purely as annotation hints; the code
uses `from __future__ import annotations` so it runs on Python 3.9+.

### 6.1 `mdwater.constants`

Central set of physical constants and default parameters. Everything
elsewhere imports from here, so a value is defined exactly once.

**Fundamental constants (CODATA-2018 / SI-2019).**

| Name | Value | Comment |
|---|---|---|
| `AVOGADRO_NUMBER` | `6.02214076e23` mol⁻¹ | exact, post-2019 SI redefinition |
| `BOLTZMANN_J_PER_K` | `1.380649e-23` J/K | exact |
| `ELEMENTARY_CHARGE_C` | `1.602176634e-19` C | exact |

**Atomic masses (u = g/mol).**

| Name | Value |
|---|---|
| `M_H` | `1.00784` |
| `M_O` | `15.999` |
| `M_H2O` | `2·M_H + M_O` |

**Rigid water geometry.**

| Name | Value | Reference |
|---|---|---|
| `R_OH_ANGSTROM`, alias `R_OH` | `0.9572` Å | SPC/E and TIP3P canonical |
| `HOH_ANGLE_DEG` | `104.52` degrees | canonical |
| `R_OH_H3O_ANGSTROM` | `0.98` Å | mean of common H₃O⁺ ab-initio / classical values |
| `H3O_HOH_ANGLE_DEG` | `113.0` degrees | pyramidal hydronium |

**Bulk properties.**

| Name | Value |
|---|---|
| `WATER_DENSITY_G_PER_CM3` | `0.9970` |
| `MAX_PACKING_FRACTION` | `0.7405` (Kepler / FCC limit) |

**Default observable parameters.**

| Name | Value | Meaning |
|---|---|---|
| `HBOND_OO_CUTOFF_ANGSTROM` | `3.5` Å | Luzar–Chandler 1996 O-O cutoff |
| `HBOND_MAX_HOO_ANGLE_DEG` | `30.0` degrees | Luzar–Chandler H–O_d⋯O_a maximum (default) |
| `HBOND_MIN_ANGLE_DEG` | `150.0` degrees | alternative D–H⋯A minimum, sensitivity only (~19 % fewer bonds) |
| `LEGACY_HBOND_OO_CUTOFF_ANGSTROM` | `3.0` Å | tighter alternative O-O cutoff (not used by the analysis) |
| `RDF_DEFAULT_NBINS` | `200` | |
| `RDF_DEFAULT_START_ANGSTROM` | `0.01` | RDF bin start |

**Helper functions.**

- `water_density_to_number_density(rho_g_per_cm3: float = WATER_DENSITY_G_PER_CM3) -> float`
  Converts mass density (g/cm³) to number density (molecules per Å³):

  ```
  n = ρ · N_A / M_H2O · 10⁻²⁴
  ```

  Ambient water gives `n ≈ 0.03334` mol/Å³.

- `volume_for_n_molecules(n: int, rho_g_per_cm3: float = WATER_DENSITY_G_PER_CM3) -> float`
  Returns the box volume in Å³ that holds `n` water molecules at density `ρ`.

---

### 6.2 `mdwater.errors`

Package-specific exception hierarchy. Every custom exception inherits from
`MDWaterError`, so callers can `except MDWaterError` to catch anything the
library raises.

| Class | Base | Raised when |
|---|---|---|
| `MDWaterError` | `Exception` | root of all package errors |
| `ParseError` | `MDWaterError` | any trajectory / data-file parse failure |
| `TriclinicNotSupportedError` | `ParseError` | LAMMPS dump has non-zero xy/xz/yz tilts (zero tilts are accepted) |
| `InconsistentTrajectoryError` | `MDWaterError` | atom-type indexing shifts across frames, `n_atoms` changes mid-run, or scaled coords fall outside `[0, 1)` |
| `IonIdentificationError` | `MDWaterError` | ion tracker or displacement algorithm fails to identify a valid ion |
| `ConfigError(MDWaterError, ValueError)` | `MDWaterError`, `ValueError` | invalid user config (negative cutoff, bad fit range, …) |

`ConfigError` multiply-inherits `ValueError` so idiomatic
`try: HBondConfig(...) except ValueError:` keeps working.

---

### 6.3 `mdwater.logging_utils`

Package logging, honouring the `Verbosity` setting (nothing is printed
in `verbosity="silent"`).

- `get_logger(name: str | None = None) -> logging.Logger`
  Returns the package logger, or a submodule child if `name` is provided.
  The root logger has a `NullHandler` attached so unconfigured use is
  silent.

- `enable_stderr_logging(level: int = logging.INFO) -> None`
  Attaches a stderr `StreamHandler` at the given level. Intended for
  interactive use in notebooks; applications should configure logging
  themselves.

Module-private constant `_LOGGER_NAME = "mdwater"` — child loggers are
named `mdwater.<submodule>`.

---

### 6.4 `mdwater.config`

Frozen dataclasses that carry defaults for every observable. Validation
happens in `__post_init__` so bad values fail fast.

#### `AtomTypes`

```python
@dataclass(frozen=True)
class AtomTypes:
    hydrogen: int = 1
    oxygen: int = 2
```

Maps species roles to LAMMPS atom-type IDs. Raises `ConfigError` if the
two IDs collide.

Every module takes atom types from here, so trajectories from other force
fields work by passing a different `AtomTypes`.

#### `HBondConfig`

```python
@dataclass(frozen=True)
class HBondConfig:
    oo_cutoff_angstrom: float = 3.5        # Luzar–Chandler default
    min_angle_degrees: float | None = None      # D-H...A minimum (alternative)
    max_hoo_angle_degrees: float | None = None  # H-O_d...O_a maximum; 30 if neither is set
    dfs_k_neighbours: int = 32             # BFS candidate expansion
```

Validation: cutoff must be positive; at most one of the two angles may be given. `cfg.tag` (`hoo30`,
`dha150`) is written to every H-bond output as `hbond_criterion`; drivers take `--hbond-criterion`.

The production pipeline uses a tighter 2.85 Å O–O cutoff
(`HBOND_OO_HOPREADY_ANGSTROM`) for proton-transfer-ready bonds; wire
statistics depend strongly on this choice (`results/scan_hbond_cutoff.py`).

#### `RDFConfig`

```python
@dataclass(frozen=True)
class RDFConfig:
    n_bins: int = 200
    r_min_angstrom: float = 0.01
    r_max_angstrom: float | None = None   # None ⇒ min(box)/2 per frame
```

Validation: `n_bins ≥ 2`; `r_min ≥ 0`; `r_max > r_min`. If `r_max` is
`None`, the cutoff is `min(box)/2` computed per frame — safe for NPT.

#### `MSDConfig`

```python
@dataclass(frozen=True)
class MSDConfig:
    timestep_ps: float = 5e-4               # 0.5 fs default
    fit_range: tuple[float, float] = (0.2, 0.8)  # fraction of lag range
    dimension: int = 3                      # 3 → 6·D·t
```

Validation: timestep positive; `0 ≤ lo < hi ≤ 1`; `dimension ∈ {1, 2, 3}`.

#### `RecombinationConfig`

```python
@dataclass(frozen=True)
class RecombinationConfig:
    min_dwell_frames: int = 5
    ho_coord_h2o: int = 2
    ho_coord_oh_minus: int = 1
    ho_coord_h3o_plus: int = 3
```

`min_dwell_frames` — the *sustained* ion-free window that counts as
recombination. Set larger than the typical Grotthuss hop time
(~100–200 fs at 300 K) so transient reformation of an ion pair does not
falsely trigger acceptance.

#### `Verbosity`

Type alias `Literal["silent", "loud"]`.

---

### 6.5 `mdwater.pbc`

The single source of truth for periodic-boundary geometry. Every distance,
CoM, MSD, and neighbour-search call in the package delegates here.

**Physics.** All functions take an orthorhombic box `L = (Lx, Ly, Lz)` and
apply the minimum-image convention on Cartesian displacements. Boxes are
never checked for triclinic tilt here — that's the parser's job.

- `minimum_image(vec, box) -> vec`

  Fold a displacement into `(-L/2, L/2]` per axis:

  ```
  vec' = vec - L · round(vec / L)
  ```

  Works for arrays of any shape whose last axis is Cartesian (3). Because
  `round(x/L)` is exact for any `|x|`, the caller does **not** need to
  pre-wrap: even a displacement of many box lengths is folded correctly.

- `pairwise_distance(a, b, box) -> distance`

  Euclidean distance between paired points under minimum image. `a` and
  `b` must have matching `(..., 3)` shape.

- `all_pairs_distance(a, b, box) -> matrix`

  Full `N × M` pairwise distance matrix from `a: (N, 3)` and `b: (M, 3)`.
  Vectorised via broadcasting; O(N·M) memory.

- `wrap_into_box(positions, box) -> positions`

  Wrap positions into `[0, L)` per axis via `np.mod`.

- `wrap_scaled(positions) -> positions`

  Wrap scaled (fractional) coordinates into `[0, 1)`.

- `clip_for_ckdtree(positions, box) -> positions`

  Wraps into `[0, L)`, then nudges any coordinate that landed exactly at
  `L` (a rare float-rounding artifact of `np.mod`) onto the previous
  representable float. `scipy.spatial.cKDTree(boxsize=box)` rejects
  `coord == L`, so this is required before every KDTree construction.

- `unwrap_trajectory(positions, box) -> positions`

  Given wrapped positions of shape `(T, N, 3)`, return continuous
  positions where each atom trajectory has no `L`-sized jumps. Uses
  integer-image accumulation:

  ```
  Δ_t = round((r_t - r_{t-1}) / L)                # per-step image count
  shift_t = Σ_{s<t} Δ_s · L
  r_unwrapped_t = r_t - shift_t
  ```

  Required before differencing to compute an MSD: otherwise every crossing
  of a box face would add a spurious jump of one box length.

  `box` may be `(3,)` (constant box) or `(T, 3)` (NPT with per-frame
  box).

- `circular_mean(scaled_coords, weights) -> com`

  Mass-weighted circular mean on the unit torus. Given `M` points in
  fractional coordinates `[0, 1)` and per-point weights (masses), map
  each coordinate onto the unit circle:

  ```
  θ_i = 2π · x_i                    per point, per axis
  ξ  = Σ w_i cos θ_i / Σ w_i        weighted circular mean, cosine part
  ζ  = Σ w_i sin θ_i / Σ w_i        sine part
  θ_avg = atan2(-ζ, -ξ) + π         land in (0, 2π]
  x_com = θ_avg / (2π) mod 1
  ```

  This is the Bai–Breen algorithm; it gives the correct CoM of a
  molecule straddling a box face (e.g. an O at 0.98 with two H at 0.02
  should have CoM at ≈0 or ≈1, not 0.5).

---

### 6.6 `mdwater.species`

Partitions a full trajectory into per-species arrays with stable atom
identity.

#### `SpeciesArrays`

```python
class SpeciesArrays(NamedTuple):
    hydrogen: NDArray[np.floating]        # (T, nH, 5)
    oxygen:   NDArray[np.floating]        # (T, nO, 5)
    hydrogen_ids: NDArray[np.int64]       # (nH,) atom IDs
    oxygen_ids:   NDArray[np.int64]       # (nO,) atom IDs
```

The 3D arrays are contiguous views of the source trajectory: subsequent
observables can slice them by frame without copying.

#### `split_species`

```python
def split_species(
    trajectory: NDArray[np.floating],       # (T, N, 5)
    atom_types: AtomTypes = AtomTypes(),
    verify_stable: bool = True,
) -> SpeciesArrays
```

Selects H rows by `type == atom_types.hydrogen` in the first frame, then
carves the same row indices out of every frame. If `verify_stable=True`
(default), it also samples frames `0`, `T//2`, `T-1` and asserts the same
row-set of hydrogens (and oxygens); a mismatch raises
`InconsistentTrajectoryError`. The check catches parser bugs where atom
rows drift across frames without the load-time id sort catching it.

The split returns array views, so it adds no memory on top of the
trajectory itself.

---

### 6.7 `mdwater.geometry`

Three submodules: `com`, `distances`, `neighbors`. Every function is
vectorised, has an explicit `box` argument, and delegates PBC handling to
`mdwater.pbc`.

#### 6.7.1 `mdwater.geometry.com`

Mass-weighted centre of mass under PBC. Both variants use
`pbc.circular_mean`, so molecules straddling a box face are handled exactly.

- `com_water(hydrogen_scaled, oxygen_scaled) -> com`

  ```
  hydrogen_scaled : (N, 2, 3)   fractional coords of the two H
  oxygen_scaled   : (N, 3)      fractional coord of each O
  → com           : (N, 3)      fractional coord in [0, 1)
  ```

  Handles arbitrarily many H₂O molecules in one call. Weights fixed at
  `[M_H, M_H, M_O]`.

- `com_dynamic(molecules, hydrogen_scaled, oxygen_scaled) -> com`

  ```
  molecules : sequence of [h_1, ..., h_k, o_idx] lists (oxygen last!)
              k ∈ {1, 2, 3} for OH⁻ / H₂O / H₃O⁺
  hydrogen_scaled : (nH, 3) or (nH, 5) fractional H coords
  oxygen_scaled   : (nO, 3) or (nO, 5) fractional O coords
  → com : (len(molecules), 3) fractional CoM per molecule
  ```

  Handles heterogeneous molecule sizes. `(nH, 5)` inputs are accepted so
  callers can pass slices of the LAMMPS `(id, type, x, y, z)` layout
  directly. Any molecule with `k ∉ {1, 2, 3}` raises `ValueError`.

- `polarization_vector(h1_scaled, h2_scaled, com_scaled) -> unit_vec`

  Unit vector from the molecule's CoM to the midpoint between the two
  hydrogens. All three inputs are 3-vectors in scaled coords. Fully
  PBC-aware: `h2` is first brought close to `h1` under minimum image,
  then `com` is brought close to the midpoint; the resulting real-space
  displacement is normalised. Raises `ValueError` if the result has zero
  magnitude.

  Used for rotational MSD and orientation-correlation functions.

- `delta_phi(p_t, p_t_plus) -> phi_increment`

  Rotational-MSD increment between two consecutive frames' polarization
  vectors:

  ```
  φ = arccos(clip(p · q, -1, 1)) · (p × q) / |p × q|
  ```

  With numerical guards:
  - `arccos` domain clipped to `[-1, 1]` (no NaN on floating overshoot).
  - `|p × q| < 1e-12` short-circuits to zero (no NaN when the vectors
    coincide).

Internal helpers `_atom_masses(k)` and `_slice_coords(arr)` are private.

#### 6.7.2 `mdwater.geometry.distances`

Vectorised distance calculations under minimum image.

- `minimum_image_distance(a, b, box) -> float`
  Scalar distance between two 3-vectors. Wrapper around
  `pbc.minimum_image`.

- `self_pairwise_distances(positions, box) -> (N, N)`
  Full symmetric N-by-N distance matrix (diagonal zero). Vectorised via
  broadcasting.

- `cross_pairwise_distances(a, b, box) -> (N, M)`
  Cross-species N-by-M distance matrix.

Not the fastest tool for very large N (use `neighbors.build_kdtree` +
`query_pairs`), but exact for pedagogy and small-system tests.

#### 6.7.3 `mdwater.geometry.neighbors`

Sensible KDTree defaults.

- `build_kdtree(positions, box, leafsize=16) -> cKDTree`

  Constructs `scipy.spatial.cKDTree` with `boxsize=box` for PBC-aware
  neighbour queries. Applies `clip_for_ckdtree` before construction so
  positions land strictly inside `[0, L)`. Default `leafsize=16` keeps
  queries logarithmic.

- `nearest_species(source, target, box, leafsize=16) -> (distances, indices)`

  For each `source` point, returns the distance and index of its nearest
  neighbour in `target`. Both arrays shaped `(N,)`.

---

### 6.8 `mdwater.io`

Everything that reads or writes trajectory / data files.

#### 6.8.1 `mdwater.io.lammps_data`

LAMMPS `data` file (single-frame configuration + box).

- `LammpsDataFile` dataclass:

  ```
  atoms       : (1, N, 5)     leading axis 1 for shape parity with multi-frame trajectories
  box_dim     : (1, 3, 2)     per-axis (lo, hi)
  n_atoms     : int
  atom_style  : "atomic" | "charge" | "full"
  charges     : (N,) or None  present when atom_style carries charge
  ```

- `read_lammps_data(path, atom_style: str = "atomic") -> LammpsDataFile`

  Parses the file. Supported atom styles:

  | style | column layout |
  |---|---|
  | `atomic` | `id type x y z` |
  | `charge` | `id type q x y z` |
  | `full` | `id mol type q x y z` |

  Header parsing uses regex for `"<N> atoms"`, `"<lo> <hi> xlo xhi"` (and
  y, z), and the optional triclinic tilt line `"<xy> <xz> <yz> xy xz yz"`.
  If any tilt is non-zero, raises `TriclinicNotSupportedError`.

  The atom count is always taken from the file header.

#### 6.8.2 `mdwater.io.lammpstrj`

Eager (in-memory) LAMMPS `.lammpstrj` reader.

- `LammpstrjMeta` dataclass:

  ```
  n_atoms             : int
  box_bounds_type     : "orthogonal" | "triclinic"
  atom_columns        : list[str]     from the ITEM: ATOMS header
  scaled_in_file      : bool          True if any of xs/ys/zs is present
  lines_per_snapshot  : int
  ```

- `read_lammpstrj_meta(path) -> LammpstrjMeta`

  Reads only the first snapshot's header. Fast — used by parsers that
  need dimensions before allocating buffers.

- `count_snapshots(path) -> int`

  Chunked binary read that counts `"ITEM: TIMESTEP"` markers.

- `read_lammpstrj(path, scale: str = "as_is", sort_by_id: bool = True) -> (atoms, box_dim, meta)`

  Reads the whole file into a single `(T, N, 5)` numpy array.

  Parameters:
  - `scale`: `"as_is"` returns coordinates verbatim; `"to_scaled"` divides
    by box length; `"to_unscaled"` multiplies by box length. The
    conversion respects `scaled_in_file` and is a no-op if the file is
    already in the requested representation.
  - `sort_by_id`: sort atoms within each frame by column 0 (atom id).
    LAMMPS `dump custom` does not guarantee stable row order across
    frames; the sort makes row `i` refer to the same physical atom in
    every frame. Cost is O(T · N log N) — sub-second for a 10³-frame,
    10³-atom trajectory.

  Returns `atoms: (T, N, 5)`, `box_dim: (T, 3, 2)` (per-axis lo/hi), and
  the parsed `meta`.

- `sort_atoms_by_id(atoms: (T, N, 5)) -> atoms`

  Standalone per-frame stable sort on column 0. Exported so callers can
  apply it to any trajectory buffer.

  ```
  order = np.argsort(atoms[:, :, 0], axis=1, kind="stable")
  out   = atoms[frame_index[:, None], order, :]
  ```

**Zero-tilt triclinic handling.** LAMMPS often writes
`"ITEM: BOX BOUNDS xy xz yz pp pp pp"` even for orthogonal boxes.
`_read_meta` peeks the third value on each box line during header scan;
if all three tilts are exactly zero the file is silently reclassified as
orthogonal. Any nonzero tilt still raises `TriclinicNotSupportedError`.

**Column mapping.** `_column_index_map` accepts these aliases for each
role:

| Role | Column-name candidates |
|---|---|
| id | `id` |
| type | `type`, `element` |
| x | `xs`, `x`, `xu` |
| y | `ys`, `y`, `yu` |
| z | `zs`, `z`, `zu` |

Missing roles raise `ParseError`.

Private helpers `_column_index_map`, `_consume_snapshot`, and
`_apply_scale` are shared with the streaming path so the two parsers
cannot diverge.

#### 6.8.3 `mdwater.io.lammpstrj_stream`

Streaming conversion of a LAMMPS dump to a compressed HDF5 mirror.

- `stream_lammpstrj_to_hdf5(source, output, batch_size: int = 1000, compression: str | None = "gzip", compression_opts: int = 4, overwrite: bool = False, sort_by_id: bool = True) -> Path`

  Reads `source` in `batch_size`-frame chunks and writes into an HDF5
  file with two datasets:

  - `atoms` (shape `(T, N, 5)`, chunked, optional gzip level 4 with
    shuffle) — the same layout as the eager parser produces.
  - `box` (shape `(T, 3, 2)`, chunked identically).

  Attributes stored on the file:

  | Attribute | Meaning |
  |---|---|
  | `n_atoms` | Atoms per frame. |
  | `n_snapshots` | Number of frames. |
  | `columns` | Original `ITEM: ATOMS` column names. |
  | `scaled_in_file` | Whether the source was in `xs ys zs`. |
  | `source_file` | Original path as a string. |
  | `format_version` | `1`. |

  Chunking strategy: `max(1, min(100, batch_size // 10, n_snapshots))`
  frames per HDF5 chunk. This lands well below `batch_size` so
  compression stays fast while giving good sequential-read locality.

  Idempotent: if `output` exists and `overwrite=False`, returns
  immediately without touching disk. If the source file is scaled, the
  HDF5 stores scaled coords (space-efficient); `Trajectory.from_hdf5`
  unscales on load using the stored `scaled_in_file` attribute.

  Shares `_read_meta`, `count_snapshots`, `_column_index_map`,
  `_consume_snapshot`, and `sort_atoms_by_id` with the eager parser —
  the two paths cannot silently disagree on column layout, triclinic
  detection, or atom-id sort.

#### 6.8.4 `mdwater.io.hdf5_backend`

Lifecycle-managed HDF5 loader used by `Trajectory.from_hdf5`.

- `HDF5Trajectory` dataclass:

  ```
  atoms          : np.ndarray  or  h5py.Dataset  or  _RangeView
  box            : np.ndarray  or  h5py.Dataset  or  _RangeView
  n_atoms        : int
  n_snapshots    : int
  columns        : list[str]
  scaled_in_file : bool
  _file          : h5py.File | None  (kept open in lazy mode)
  ```

  Supports `with` (context manager) and `.close()`.

- `load_hdf5_trajectory(path, mode: str = "lazy", snapshot_range: tuple[int, int] | None = None) -> HDF5Trajectory`

  - `mode="full"`: materialises the requested slice into RAM up front,
    then closes the HDF5 file before returning.
  - `mode="lazy"`: keeps the HDF5 file handle open. `atoms` and `box`
    are h5py `Dataset` handles (or `_RangeView` slices) — slicing them
    reads only the requested frames from disk.
  - `snapshot_range=(start, end)`: half-open frame window applied on top.

- Internal `_RangeView` — a thin wrapper around an h5py Dataset that
  restricts visible range without materialising. Supports `.shape`,
  `.ndim`, `.dtype`, `len()`, integer indexing, slice indexing, and
  `__array__` (for `np.asarray(...)`).

- `_decode_columns(attr) -> list[str]` — decodes HDF5-stored column
  names, which are typically bytes.

#### 6.8.5 `mdwater.io.writers`

Simple, deduplicated writers.

- `write_lammpstrj(path, atoms, box_dim, timestep_dt: int = 5000, scaled: bool = True) -> None`

  Writes a LAMMPS dump with `ITEM: ATOMS id type xs ys zs` (if `scaled`)
  or `id type x y z` header. Signals orthogonal box (`pp pp pp`). Any
  existing file is overwritten.

- `write_lammps_data_snapshot(path, atoms, box, atom_type_masses) -> None`

  Writes a single-frame LAMMPS `data` file with `atom_style atomic`.
  `atom_type_masses` is a sequence of masses indexed by type (1-based).


---

### 6.9 `mdwater.observables`

Physical observables. Every function takes plain numpy arrays and returns
a dataclass result. No `Trajectory` dependency — the façade merely feeds
these functions the correct slices.

#### 6.9.1 `mdwater.observables.rdf`

Radial distribution functions with correct normalisation.

- `RDFResult` dataclass:

  ```
  r          : (K,)    bin centres in Å
  gr         : (K,)    g(r) values
  n_frames   : int     frames averaged
  pair_type  : str     "OO", "OH", "HH", "OH_ion", "H3O_ion", ...
  ```

- `compute_rdf(hydrogen_pos, oxygen_pos, box, pair_type: "OO" | "OH" | "HH", config: RDFConfig | None = None, frame_indices: (F,) | None = None) -> RDFResult`

  Trajectory-averaged partial RDF for a homogeneous pair type.

  Input shapes:
  ```
  hydrogen_pos : (T, nH, 3)  unscaled Å
  oxygen_pos   : (T, nO, 3)  unscaled Å
  box          : (T, 3)      per-frame box lengths
  frame_indices: (F,) or None — subset to average over
  ```

  **Normalisation.** The cutoff is `r_max = min(config.r_max_angstrom, min(L)/2)` **per frame** so no atom pair is double-counted through a PBC image. Bin edges are linearly spaced from `r_min` to `r_max` giving `n_bins + 1` edges (`n_bins` intervals). Shell volume per bin uses the exact spherical shell:

  ```
  V_shell(r_i, r_{i+1}) = 4/3 · π · (r_{i+1}³ - r_i³)
  ```

  Per-frame RDFs sum, then divide by `len(frame_indices)`:

  - **Self correlation** (`OO`, `HH`, positions `P`, count `N`, density `ρ = N / V_box`):

    ```
    counts_ij = histogram of |p_i - p_j|_min for unordered pairs (i < j)
    g(r_bin) = 2 · counts / (N · V_shell · ρ)
                        ↑ factor 2 because each unordered pair contributes to two ordered pairs
    ```

    Pair extraction uses `cKDTree.query_pairs(r=cutoff)`; distances are
    then recomputed with the explicit `minimum_image` for correctness
    across periodic images.

  - **Cross correlation** (`OH`, reference `A` with count `N_A`, target `B` with density `ρ_B = N_B / V_box`):

    ```
    counts = Σ_i |{b ∈ B : |a_i - b|_min ≤ r}|   histogrammed
    g(r_bin) = counts / (N_A · V_shell · ρ_B)
    ```

    Pair extraction uses `cKDTree.query_ball_tree(other, r)`.

  Returns `RDFResult` with `r` = bin centres, `gr` = averaged g(r).

- `compute_ion_rdf(ion_positions: (T, 3), oxygen_pos: (T, nO, 3), ion_indices: (T,), box: (T, 3), config: RDFConfig | None = None, frame_indices: (F,) | None = None, pair_label: str = "ion_O") -> RDFResult`

  RDF of oxygens around a moving ion (OH⁻ or H₃O⁺ tracer).

  ```
  ion_positions : (T, 3)      Å per frame
  ion_indices   : (T,)        index of the ion in oxygen_pos for each
                              frame; use -1 to mark "ion unknown" (skipped)
  ```

  Density excludes the ion itself: `ρ = (N_O - 1) / V_box`. Because there
  is only one reference, no factor of 2 appears:

  ```
  counts = histogram of |r_ion - r_O|_min over neighbouring oxygens ≠ ion
  g(r_bin) = counts / (V_shell · ρ)
  ```

  Frames with `ion_indices[t] == -1` are skipped. The averaging divisor
  is the number of *actually counted* frames.

**NPT safety.** If the box fluctuates enough between frames to change the
cutoff, per-frame RDFs are `np.interp`-ed onto the first frame's bin
centres before averaging.

Private helpers `_resolve_cutoff`, `_shell_volumes`, `_bin_centres`,
`_self_histogram`, `_cross_histogram`.

#### 6.9.2 `mdwater.observables.hbond`

Luzar–Chandler geometric H-bond criterion, correctly implemented.

- `HBond` dataclass (frozen):

  ```
  donor_o_idx     : int   index of donor O in oxygen_positions
  hydrogen_idx    : int   index of the bridging H in hydrogen_positions
  acceptor_o_idx  : int   index of acceptor O
  oo_distance     : float Å
  dha_angle_deg   : float degrees, 180 = perfectly linear D–H⋯A
  hoo_angle_deg   : float degrees, H–O_d⋯O_a at the donor oxygen, 0 = linear
  ```

- `find_hydrogen_bonds(hydrogen_positions: (nH, 3), oxygen_positions: (nO, 3), hydrogen_to_oxygen: (nH,), box: (3,), config: HBondConfig | None = None) -> list[HBond]`

  Returns every hydrogen bond present in a single frame.

  For each hydrogen `h`:
  1. Identify its donor `D` from `hydrogen_to_oxygen[h]`.
  2. Look up acceptor candidates `A` within `oo_cutoff` of `D` using a
     periodic `cKDTree` on the oxygens.
  3. Reject any candidate whose actual minimum-image `|D–A|` exceeds
     `oo_cutoff` (guards against KDTree images that lie farther under
     minimum image).
  4. Compute the D–H⋯A angle using vectors that both point **from H**:

     ```
     r_hd = min_img(OD - H)     from H toward donor
     r_ha = min_img(OA - H)     from H toward acceptor
     cos θ = clip(r_hd · r_ha / (|r_hd| · |r_ha|), -1, 1)
     θ = degrees(arccos(cos θ))
     ```

     For a perfectly linear D–H⋯A geometry, `r_hd` and `r_ha` are
     antiparallel, so `cos θ = -1` and `θ = 180°`.

  5. Compute `β`, the angle at the donor oxygen between D→H and D→A.
  6. Accept if `β ≤ 30°` (Luzar–Chandler, default) or, for a `dha<deg>` criterion, if
     `θ ≥ config.min_angle_degrees`.

  Returns a list of `HBond` records. Bonds are reported once from the
  donor side.

  Angle convention: both vectors point *from* the hydrogen (H→D and H→A),
  so a perfectly linear D–H⋯A bond has θ = 180°, and the bonding hydrogen
  is reported by its global index.

- `build_hbond_wire(seed_oxygen: int, bonds: Sequence[HBond], max_depth: int = 8) -> list[list[int]]`

  BFS the H-bond graph outward from a seed oxygen, enumerating all
  paths (as lists of oxygen indices) up to `max_depth` **edges** (so a
  path of length `k` has `k + 1` nodes). Used for Grotthuss-wire studies
  around an ion.

#### 6.9.3 `mdwater.observables.msd`

Mean squared displacement + Einstein-relation diffusion.

- `MSDResult` dataclass:

  ```
  t          : (T,)   lag times in ps
  msd        : (T,)   MSD in Å²
  n_molecules: int
  ```

- `compute_msd(positions_wrapped: (T, N, 3), box: (3,) or (T, 3), config: MSDConfig | None = None) -> MSDResult`

  Single-origin ensemble MSD in Å²:

  ```
  r_unw = unwrap_trajectory(positions_wrapped, box)
  Δr_t = r_unw_t - r_unw_0
  MSD(t) = < Σ_dim (Δr_t)² >_N            average over N atoms
  ```

  The trajectory is **unwrapped across PBC first** so a molecule crossing
  a box face does not produce a spurious L²-sized displacement. Angstrom
  in, Å² out.

- `translational_diffusion(msd: MSDResult, config: MSDConfig | None = None) -> D`

  Linear least-squares fit of MSD in the diffusive regime:

  ```
  slope = polyfit(t[lo:hi], msd[lo:hi], deg=1)
  D = slope / (2 · config.dimension)          # Einstein relation
  ```

  `lo`, `hi` are `int(lo_frac · T)`, `int(hi_frac · T)` from
  `MSDConfig.fit_range`. In 3D, slope = 6·D. Returns D in Å²/ps.

#### 6.9.4 `mdwater.observables.rotational`

Rotational diffusion and reorientation correlation functions of the
water dipole (polarization) vector.

- `rotational_msd(p_series: (T, N, 3), timestep_ps: float) -> (t, msd)`

  Cumulative rotational MSD:

  ```
  δφ_s = arccos(clip(p_s · p_{s+1}, -1, 1)) · (p_s × p_{s+1}) / |p_s × p_{s+1}|
  Φ_t = Σ_{s < t} δφ_s              cumulative rotation vector per molecule
  R(t) = < |Φ_t|² >_N
  ```

  Uses `geometry.com.delta_phi` internally, so `arccos` is clipped and
  `|cross|` is zero-guarded. Returns `t` in ps, `msd` in rad².

- `rotational_diffusion(t, msd, fit_range: tuple[float, float] = (0.2, 0.8)) -> D_r`

  Linear fit of R(t) = 4 D_r t (isotropic 3D rotation):

  ```
  slope = polyfit(t[lo:hi], msd[lo:hi], 1)
  D_r = slope / 4
  ```

  Returns D_r in rad²/ps.

- `orientation_correlation(p_series: (T, N, 3), legendre: int = 2) -> C_l(t)`

  Legendre-polynomial reorientation correlation function:

  ```
  cos θ_t = < p_t · p_0 >
  C_1(t) = < cos θ_t >_N
  C_2(t) = < ½ (3 cos² θ_t - 1) >_N
  ```

  Normalised so `C_l(0) = 1`. `legendre` must be `1` or `2`.

#### 6.9.5 `mdwater.observables.ion_distance`

- `ion_pair_distance(oh_positions: (T, 3), h3o_positions: (T, 3), box: (3,) or (T, 3)) -> (T,)`

  Minimum-image OH⁻ to H₃O⁺ distance per frame. Returns Å. Under NPT pass the
  per-frame box `(T, 3)` — a single box mis-images pairs near a face.

#### 6.9.6 `mdwater.observables.hbond_network`

Ion-centric H-bond graph, Grotthuss wires and proton hopping. All functions
take a list of `HBond` (from `find_hydrogen_bonds`) or index/position arrays.

- `ion_hbond_network(bonds, ion_o_idx, max_depth=None) -> IonNetwork` — BFS
  cluster reachable from the ion (depth-limited: the full H-bond graph
  percolates). `IonNetwork.n_bonds`, `.n_oxygens`, `.edges`.
- `connecting_wire(bonds, source_o, target_o, directed=True) -> list[int] | None`
  — shortest **directed** donor→acceptor path, oxygen indices from source to
  target. Call it as `connecting_wire(bonds, h3o_idx, oh_idx)`: a proton relay
  needs every link to point from H₃O⁺ towards OH⁻. `directed=False` returns
  the undirected shortest path, for comparison. Constants
  `WIRE_DEFINITION_DIRECTED/UNDIRECTED` are written into outputs as provenance.
- `build_adjacency(bonds, directed=False)` — the graph the BFS walks.
- `wire_bond_distances(wire, O, box)` / `wire_oo_distance(...)` — per-link /
  mean O–O distance along a wire (compression measure).
- `wire_lifetimes(has_wire, frames=None, stride=1) -> (mean, lifetimes)` — length
  of each contiguous wire episode. Pass the sampled `frames` and `stride` so a
  gap in the sampled series ends an episode and lengths come out in frames.
- `last_wire_episode(has_wire, gap_merge=50, pad=100, end_limit=None)` — the
  final wire episode before recombination, `[start, end)`.
- `committed_identity(idx, min_residence=1)` / `committed_identity_flags(...)` —
  **de-rattling**: a new pivot oxygen is accepted only after it has held the ion
  for `min_residence` consecutive frames (default 20 = 10 fs in the pipeline);
  shorter visits are rattling, not hops.
- `hop_step_labels(committed, raw) -> bool (T,)` — **retro labelling**: every step `i-1→i` is booked once, as hop or vehicular. Steps of
  an excursion away from the committed pivot are hop if the excursion ends in a
  commit, vehicular if it returns to the pivot (or is still open at the end).
  Hence `r_hop + r_veh` is exactly the raw path.
- `proton_jump_analysis(idx, pos, box, min_residence=1) -> ProtonJumpResult` —
  per-run hop statistics: `n_jumps`, `jump_frames`, `jump_displacements`,
  `mean_jump_distance`, `R_total`, `R_jump`, `R_vehicular`, `jump_rate_per_frame`.
  `jump_contribution` (projection of `R_jump` on `R_total`) is a **diagnostic**
  that is ill-conditioned for short net displacement; for the mechanism use
  `hop_fraction` from `ion_msd.jackknife_diffusion`.
- `transition_state_structure(bonds, ion_o_idx, hydrogen_to_oxygen)` — first
  H-bond shell and protons around the ion, for figures/animations.

#### 6.9.7 `mdwater.observables.ion_msd`

Exact decomposition of the ion MSD into vehicular and Grotthuss parts:

```
r_tot(t) = r_veh(t) + r_hop(t)          (retro labels, per step, in place)
MSD_tot  = MSD_veh + MSD_hop + 2 C_cross
D_total  = D_veh + D_hop + D_cross      (Einstein slopes / 2d; linear in MSD)
```

`D_cross` (negative in water: hops and drift anti-correlate) is part of the
answer, not noise. `D_total` is **independent of `min_residence`** (tested
exactly); only the split between channels depends on it.

- `ion_msd_decomposition(idx, pos, box, timestep_ps, min_residence=1, dimension=3, species="ion") -> IonMSDAccumulator`
  — FFT MSD sums per contiguous ion-present segment (gaps are never bridged).
  `box` may be `(3,)` or per-frame `(T, 3)`.
- `IonMSDAccumulator` — additive: `acc_a + acc_b` pools runs/blocks
  count-weighted per lag. Properties `lag_times, msd_tot, msd_veh, msd_hop,
  msd_cross, n`; `fit_diffusion(fit_lag_ps=(lo, hi))` returns D_total/D_vehicular/
  D_hop/D_cross in Å²/ps; `save/load`.
- `block_decomposition(..., n_blocks=8)` — independent per-block accumulators
  for a within-run error (mildly correlated; prefer across-run errors).
- `jackknife_diffusion(samples, fit_lag_ps=None, point=None) -> dict` —
  `{key: (value, error)}` for `D_total, D_vehicular, D_hop, D_cross` and the
  mechanism fractions `hop_fraction, vehicular_fraction, cross_fraction`
  (= D_x / D_total, sum to 1, jackknifed jointly). The fit window is fixed
  once in absolute ps from `point` and reused for every leave-one-out sample.
- `block_msd_sem(blocks)` — per-lag error bands for plots.
- `save_decomposition / load_decomposition` — `msd_decomp_*.npz` (full + blocks).
- `HOP_LABELLING = "retro"` — written to outputs as provenance.

#### `recombination_approach` — who closes the gap before recombination

From the tracked ion series only (arrays in, dataclasses out):

- `closure_split(h3o_index, h3o_pos, oh_index, oh_pos, box, start, stop, min_residence) -> ClosureSplit`
  — d(t) − d(t0) over a window split into H3O+ hop / H3O+ vehicular / OH- hop / OH- vehicular.
  Per step both ions move; each ion's share is the two-player Shapley value (mean of "moves
  first" and "moves second"), so the channels sum to Δd exactly and a still ion gets exactly 0.
  Hop vs vehicular from the retro labels of the whole series (`step_hop_labels`). Also the
  ions' displacements projected on the initial H3O+→OH- axis (`x_h3o`, `x_oh`) and the
  excursion masks (raw pivot off the committed one).
- `hop_events(ion_index, ion_pos, partner_pos, box, min_residence, species) -> HopEvents` —
  every committed hop with the ion distance before it and after the ion's own relocation
  (partner fixed), its length, and `tail_committed` (accepted on the shortened window at the
  series end: in a trace cut at recombination, the final transfer itself).
- `isotropic_toward_probability(l, d)` = (1 − l/2d)/2: chance that an isotropic hop of length
  l lands closer to a partner at distance d (exact while d + l < L/2).

Committed hops need `min_residence` frames (10 fs by default), so the final proton transfer of
a wire is not resolved by these observables; see `results/recombination_direction.py`.

#### `proton_transfer` — order of the proton flips in a frozen wire

No ion labels: a directed wire O_0 (H3O+) … O_n (OH-) with bridging protons H_1 … H_n is
frozen at a reference frame and only distances between those atoms are used.

- `link_delta(o_pos, h_pos, box, oxygens, protons)` — δ_k = d(O_{k−1}–H_k) − d(O_k–H_k), (T, n);
  < 0 on the donor, 0 shared, > 0 transferred.
- `flip_times(delta, t, delta0, hold, initial_state=None) -> FlipTimes` — committed flips per
  link: beyond ±delta0 and held for `hold` frames; time = interpolated zero crossing just
  before. `tau` = last flip to the acceptor if the link ends there.
- `charge_ladder(owner, oxygens) -> ChargeLadder` — n_H − 2 per wire oxygen from nearest-O
  ownership; `leaked` where the set's total charge is not 0 (a proton left the set).
- `classify_order(tau, concerted) -> TransferOrder` — forward (H3O+ end first), backward
  (OH- end first), mixed, single, incomplete; `concerted` if the final flips span less than
  `concerted`; intermediate lifetimes.
- `clean_reference_wire(h_pos, o_pos, h_owner, box, h3o, oh, config, delta0)` — the frame's
  directed wire and bridging protons if every proton is on its donor (δ < −delta0), else None.
- `first_flip(ft)`, `first_link_position(link, n)`, `uniform_first_link_null(n_links)` — the
  earliest committed flip, its position (H3O+ end / middle / OH- end) and the expected
  fractions if every link were equally likely to go first.

#### `solvation` — ion shells, proton sharing and presolvation

- `hydrogen_bonds_of(h_pos, o_pos, h_owner, box, oxygens, config)` — every H-bond whose donor
  or acceptor is one of `oxygens`; same criterion as `find_hydrogen_bonds`, ~15× faster for
  a few oxygens.
- `shell_counts(bonds, oxygens, exclude=()) -> ShellCounts` — accepted / donated per oxygen
  (−1 if absent), optionally without given (donor, acceptor) bonds.
- `most_shared_proton(o_pos, h_pos, box, ion_o) -> SharedProton` — δ = d(O_ion,H) −
  d(O_other,H) of the proton with the smallest |δ| (< 0 own proton, > 0 donated to the
  ion); pure geometry, no ion identity. No Zundel threshold is built in: report a sweep.
- `transfer_shells(bonds, donor_o, acceptor_o)`, `presolvated(ts, kind)` — product-like
  coordination of both sides of one transfer: "from_h3o" (the receiving water accepts
  nothing else; Marx et al., Nature 397, 601 (1999)), "to_oh" (the donating water donates
  nothing else; the OH⁻ accepts ≤ 3, i.e. is not hypercoordinated; Tuckerman et al.,
  Nature 417, 925 (2002)).
- `event_aligned(series, events, before, after)` — windows around event frames.

References for proton sharing: Markovitch et al., J. Phys. Chem. B 112, 9456 (2008)
("special pair dance"); Calio, Li & Voth, arXiv:2101.01782; the ZundEig study,
arXiv:2308.15319 (Eigen and Zundel populations overlap, no sharp boundary).

`recombination_approach.committor_by_minimum(minimum, success, thresholds, run_index)
-> Committor` — P(success | a segment's progress coordinate got to ≤ x), jackknife over
runs; used for the capture radius.

#### `ion_rotation` — reorientation of OH⁻ and H3O⁺

- `ion_axis(o_pos, h_pos, box)` — body axis: OH⁻ the O→H bond, H3O⁺ the threefold axis
  (normalised sum of the three O→H unit vectors), minimum-imaged.
- `orientation_tcf(axis, segment_id, dt, max_lag) -> TCFAccumulator` — C₁, C₂ =
  ⟨P_l(u(0)·u(t))⟩ over origin pairs inside one segment (FFT, additive over runs). Segment =
  ion present (the axis follows the charge across hops) or one committed O* (frame only).
- `tcf_time(t, c, window)` — exponential time on a window after the libration drop.
- `d_r_from_times(tau1, tau2)` — D_r = 1/(τ₁ + 3τ₂) (exact for small-step diffusion;
  frame term of the extended jump model); `d_r_from_times(tau1)` = 1/(2τ₁).
- `jump_angles(committed, axis)`, `back_hop_fraction(committed)`,
  `jump_frame_tau(l, k, alphas, d_r_frame)` — extended jump model with the committed hop as the
  jump: 1/τ_l = k(1 − ⟨P_l(cos α)⟩) + l(l+1) D_r^frame.
- `ion_rotational_msd` / `rotation_split` — frame/hop rotational MSD of the unbounded rotation
  vector. **Diagnostic only**: for a jittering axis its slope depends on the sampling interval
  (FINDINGS F24), so D_r is taken from correlation times.

References (cite in the thesis):
- body axes and ion C₂ times: R. Liu, C. Zhang, X. Liang, J. Liu, X. Wu, M. Chen,
  J. Chem. Phys. 157, 024503 (2022), DOI 10.1063/5.0094944, arXiv:2110.04470;
- rotational MSD: S. Kämmerer, W. Kob, R. Schilling, Phys. Rev. E 56, 5450 (1997);
- jump mechanism / extended jump model: D. Laage, J. T. Hynes, Science 311, 832 (2006) and
  J. Phys. Chem. B 112, 14230 (2008); E. N. Ivanov, Sov. Phys. JETP 18, 1041 (1964); the EJM
  equation and frame term 1/D_r = τ₁ + 3τ₂ as in D. M. Wilkins, D. E. Manolopoulos, S. Pipolo,
  D. Laage, J. T. Hynes, J. Phys. Chem. Lett. 8, 2602 (2017), DOI 10.1021/acs.jpclett.7b00979;
  review: D. Laage et al., Annu. Rev. Phys. Chem. 62, 395 (2011);
- charge-following vector and rattling: P. B. Calio, C. Li, G. A. Voth, J. Phys. Chem. B 124,
  8868 (2020), DOI 10.1021/acs.jpcb.0c06223; C. Arntsen, C. Chen, P. B. Calio, C. Li,
  G. A. Voth, J. Chem. Phys. 154, 194506 (2021), DOI 10.1063/5.0040758;
- experiment: W. B. Carpenter, J. A. Fournier, N. H. C. Lewis, A. Tokmakoff, J. Phys. Chem. B
  122 (2018), DOI 10.1021/acs.jpcb.8b00118 (H⁺ bend anisotropy ≈ 2.5 ps); J. Thøgersen,
  S. K. Jensen, C. Petersen, S. R. Keiding, Chem. Phys. Lett. 466 (2008) (OH⁻ reorientation).

---

### 6.10 `mdwater.ions`

Ion identification, tracking, recombination, and Grotthuss-style ion
seeding.

#### 6.10.1 `mdwater.ions.tracker`

- `IonFrame` dataclass — ion state at a single frame:

  ```
  oh_indices   : (K1,)   indices of OH⁻ oxygens
  h3o_indices  : (K2,)   indices of H₃O⁺ oxygens
  coordination : (nO,)   number of H nearest to each O
  ```

- `IonTrajectory` dataclass — a list of `IonFrame` plus convenience:

  ```
  per_frame  : list[IonFrame]

  @property has_any_ion : (T,) bool — True where any ion exists
  first_oh()  -> (T,) int64   lowest-index OH⁻ per frame, or -1  (DIAGNOSTIC ONLY)
  first_h3o() -> (T,) int64   lowest-index H₃O⁺ per frame, or -1 (DIAGNOSTIC ONLY)
  track_continuous(oxygen_positions, box, max_hop_ang=3.5, species="h3o",
                   seed_position=None) -> (idx (T,), pos (T, 3))
  ```

  **Use `track_continuous` for anything time-differenced** (MSD, hops,
  ion distance). `first_*` picks the lowest array index, so when a transient
  extra ion appears the "ion" teleports across the box. `track_continuous`
  follows one ion: each frame it takes the candidate nearest (minimum image,
  per-frame box) to the previous frame's position, and accepts it only within
  `max_hop_ang` (one O–O shell, 3.5 Å); otherwise the frame is a gap (`-1`,
  NaN position) rather than a jump. `seed_position` carries the track across
  chunk boundaries (`run_full_analysis` passes the last tracked position of the
  previous chunk), so chunking cannot break continuity.

- `assign_hydrogen_to_oxygen(hydrogen_pos, oxygen_pos, box) -> (nH,)`

  For each H, returns the index of the nearest O under PBC via a periodic
  cKDTree. Row-per-H integer array.

- `identify_ions(hydrogen_pos: (nH, 3), oxygen_pos: (nO, 3), box: (3,), config: RecombinationConfig | None = None) -> IonFrame`

  Assigns every H to its nearest O, then classifies each O by its H
  coordination number:

  ```
  bincount over ownership → coord[i] = number of H around O_i
  OH⁻   if coord == 1
  H₂O   if coord == 2
  H₃O⁺  if coord == 3
  ```

  Returns *all* matching indices, so transient extra ions during a proton
  transfer are kept. Coordination thresholds are configurable via
  `RecombinationConfig.ho_coord_*`.

- `track_ions(hydrogen_series: (T, nH, 3), oxygen_series: (T, nO, 3), box_series: (T, 3), config: RecombinationConfig | None = None) -> IonTrajectory`

  Runs `identify_ions` on every frame. Returns the aggregate.

#### 6.10.2 `mdwater.ions.recombination`

- `RecombinationResult` dataclass (frozen):

  ```
  recombined   : bool
  frame        : int    index of first frame of the accepted dwell window
  dwell_frames : int    length of the accepted window
  ```

- `detect_recombination(ion_trajectory: IonTrajectory, config: RecombinationConfig | None = None) -> RecombinationResult`

  Linear scan: increments a `streak` counter each ion-free frame,
  resetting on every ionised frame. When `streak ≥ min_dwell_frames`,
  reports the earliest frame of the streak as the recombination time.

  If the trajectory never sustains such a window, returns
  `recombined=False, frame=n_snapshots`.

  If frame 0 is already ion-free (pure water), the dwell window starts
  there and `frame=0` is returned when the counter first crosses the
  threshold.

  The dwell requirement matters because proton shuttling produces many
  transient ion-free frames before the ions are really gone; a single
  ion-free frame is not a recombination.

#### 6.10.3 `mdwater.ions.displacement`

- `DisplacementResult` dataclass:

  ```
  donor_o_idx     : int     becomes OH⁻
  acceptor_o_idx  : int     becomes H₃O⁺
  moved_h_idx     : int     hydrogen that was transferred
  new_h_position  : (3,)    Å, wrapped into [0, L)
  oo_distance     : float   Å, minimum image
  ```

- `displace_hydrogen_to_neighbour(hydrogen_pos: (nH, 3), oxygen_pos: (nO, 3), hydrogen_to_oxygen: (nH,), box: (3,), target_oo_distance: float, eps: float = 0.05, rng: np.random.Generator | None = None) -> DisplacementResult`

  Seeds a Grotthuss-style ion pair by moving one H from a donor water
  onto an acceptor neighbour:

  1. Randomly permute donor oxygen indices (using `rng`).
  2. For each donor, look up acceptor candidates within
     `target_oo_distance + eps` via the periodic `cKDTree`.
  3. Pick the first (donor, acceptor) pair whose minimum-image O-O
     distance is within `±eps` of the target.
  4. Pick one of the donor's H atoms (currently the first).
  5. Place the moved H at `R_OH_H3O_ANGSTROM` from the acceptor along the
     unit vector `(donor - acceptor) / |donor - acceptor|` under minimum
     image. Wrap the new position back into `[0, L)`.

  Raises `IonIdentificationError` if no pair matches the requested
  target distance within `eps`.

  The refinement of the H₃O⁺ pyramidal geometry (proper 113° HOH angle
  with the acceptor's existing hydrogens) is deferred to downstream MD
  equilibration.

Private `_place_hydronium_h(acceptor_o_pos, donor_o_pos, acceptor_h_positions, box, rng)` — the actual coordinate placement.

---

### 6.11 `mdwater.water_box`

Randomised pure-water configuration builder for MD seeding.

**Physics.** Rigid TIP-like water molecules with configurable
`r_OH` and HOH angle. Oxygen sites are placed on a Gaussian-perturbed
3D grid; overlaps below a caller-specified `min_OO` are relaxed with a
soft-repulsive scheme. Hydrogens are then placed relative to each O with
uniform SO(3) orientation (via `scipy.spatial.transform.Rotation.random`,
which samples quaternion-uniform on SO(3)). Target number density
follows from `V = N · M_H2O / (ρ · N_A)`.

Public API (`mdwater.water_box.__init__` re-exports these):

- `WaterBoxSpec` dataclass:

  ```
  n_molecules       : int
  box_length        : scalar | (3,) | (3, 3) | None
  number_density    : float | None       molecules/Å³
  r_OH              : float = R_OH       Å
  hoh_angle_deg     : float = 104.52
  min_OO            : float = 2.4        Å hard-sphere floor
  seed              : int | None
  ```

  Exactly one of `box_length` or `number_density` must be given (both
  scalars give a cubic box).

- `WaterBox` dataclass:

  ```
  O_positions : (N, 3)     Å
  H_positions : (2N, 3)    Å, interleaved [H1_0, H2_0, H1_1, H2_1, ...]
  box         : (3,)       Å, orthogonal edge lengths
  tilts       : (3,) | None   for triclinic (unused by mdwater consumers)
  ```

- `generate_water_box(spec: WaterBoxSpec, verbose: bool = False) -> WaterBox`

  Full pipeline. Steps:

  1. Resolve box edges from either `box_length` or `number_density`.
  2. Verify effective packing fraction is below `MAX_PACKING_FRACTION`
     (else raises `ValueError`).
  3. Place oxygens on a jittered 3D grid.
  4. Relax overlaps with a soft repulsion whose displacement per
     step is `overlap · (1 + overlap / min_OO)` per violating pair,
     accumulated with `np.add.at`. Vectorised — no Python-level pair
     loop.
  5. Place two H atoms per O with a random SO(3) rotation of the rigid
     `(O, H1, H2)` frame around the O.

  Idempotent with respect to `spec.seed`: identical seeds give
  identical outputs.

- `write_lammps_data(box: WaterBox, path: str) -> None`

  Writes a LAMMPS `data` file, `atom_style atomic`. For orthogonal
  boxes the `xy xz yz` tilt line is omitted; for triclinic (present
  `tilts`) the computed tilts are written.

- `mass_density_to_number_density(rho_kg_m3: float) -> float`

  Convert SI mass density to molecules per Å³:
  ```
  n = ρ · N_A / (M_H2O · 10³) · 10⁻³⁰
  ```

- `cubic_length_from_density(n_molecules: int, number_density: float) -> float`

  Return the cubic edge length `L = (N / n)^{1/3}` in Å.

- `build_molecule_frame(r_OH: float, hoh_angle_deg: float) -> (3, 3)`

  Reference `(O, H1, H2)` positions in the xz-plane. O at origin, H1
  and H2 symmetric around the z-axis.

Private helpers `_resolve_box`, `_clip_into_box`, `_generate_grid_positions`,
`_resolve_overlaps`, `_pair_repulsion_vectorized`, `_place_hydrogens`.

#### Generating net-neutral ion-pair inputs — `results/generate_ion_inputs_n608.py`

`water_box` alone builds *pure* water. To produce MD starting configurations
for an autoionization study you need one OH⁻ / H₃O⁺ pair per box — a
**net-neutral** system (total charge 0), which is what the `n_608` "neutral"
runs actually are. The driver `results/generate_ion_inputs_n608.py` chains three
building blocks:

```
generate_water_box(...)                    # neutral 608-water box (0.90 g/cm³)
  -> assign_hydrogen_to_oxygen(...)        # H -> nearest O ownership
  -> displace_hydrogen_to_neighbour(...)   # Grotthuss move -> OH- / H3O+ pair
  -> identify_ions(...)                     # assert exactly 1 OH- and 1 H3O+
  -> write_lammps_data_snapshot(...)        # atom_style atomic .data file
```

Run it with:

```
python -m results.generate_ion_inputs_n608 --out-dir <DIR> [--n-runs 10] [--master-seed 20250720] \
    [--target-oo 8 9.75 11.5 13.25 15] [--density 0.90]   # the defaults
```

`--target-oo` lists the initial OH⁻⋯H₃O⁺ O–O distances (Å); they are cycled over the runs, so
use a multiple of five runs for equal numbers per distance. The default density is the one this
NNP settles at under NPT, not the literature value in `constants` (0.997).

It writes `n608_ionpair_NN.data` files plus a `manifest.json` recording every
seed and the ion-pair placement.

**Seeding — how the runs stay independent *and* reproducible.** The box
generator funnels *all* randomness (grid-site choice, Gaussian jitter,
overlap-resolution nudges, SO(3) orientations) through a single
`np.random.default_rng(spec.seed)`, so a fixed seed gives a byte-identical box.
Reusing one seed across the loop would therefore yield 10 *identical*
trajectories; `seed=None` would give distinct but *irreproducible* ones. The
driver instead spawns from one master:

```
master   = np.random.SeedSequence(master_seed)
children = master.spawn(n_runs)            # one decorrelated stream per run
box_seed, ion_seed = child.spawn(2)        # box RNG and ion RNG independent
```

`SeedSequence` spawning yields statistically independent streams (safer than
`master + i`, which can be weakly correlated), and recording `master_seed` +
run index regenerates any box exactly. The `.data` files use `atom_style
atomic`, 2 types (1 = H, 2 = O), no bonds/charges — suited to reactive / HDNN
runs where bonding is dynamic.

---

### 6.12 `mdwater.viz` and `mdwater.plotting`

Presentation layer (design: `docs/VIZ_SPEC.md`). `mdwater.viz.plots` holds every 2D
figure; `mdwater.viz.style` holds the presets, colours and the save helper;
`mdwater.plotting` re-exports the 2D functions (so `from mdwater import plotting` keeps
working). 3D pictures come from scenes (below). matplotlib is a soft
dependency (`pip install mdwater[plot]`); `import mdwater` and `import mdwater.viz.style`
do not import it.

#### Styles (`mdwater.viz.style`)

| preset | width | label / tick / legend | font | titles | output |
|---|---|---|---|---|---|
| `"thesis"` (default) | 6.5 in (165 mm) | 10 / 9 / 9 pt | Computer Modern (matplotlib's `cmr10` + `cm` mathtext) | off | PDF + PNG at 300 dpi |
| `"slides"` | 10 in | 18 / 16 / 16 pt | sans-serif | on | PNG at 200 dpi |

- `PlotStyle` (frozen dataclass): `width_in`, `aspect`, font sizes, `font`, `titles`,
  `formats`, `dpi`, `line_width`; `.size(width_fraction, aspect)` gives a figsize.
  Derive variants with `dataclasses.replace(THESIS, width_in=4.8)`.
- `style_context(style)`: a `matplotlib.rc_context`; global `rcParams` are restored on
  exit. Every plot function draws inside it.
- `save_figure(fig, path, style, close=False) -> [paths]`: writes every format of the
  style; `x.png` with the thesis preset gives `x.pdf` and `x.png`.
- `COLORS`: Okabe-Ito based, colour-blind safe. Reserved, same meaning in every figure:
  H₃O⁺ vermilion `#D55E00`, OH⁻ blue `#0072B2`, wire purple `#CC79A7`, transferring
  proton orange-gold `#E69F00`. Mechanism split: total black, vehicular sky blue, hop
  bluish green, cross grey. `CYCLE` (unnamed series such as wire links) never uses a
  reserved hue.
- Label strings are ASCII + mathtext (`H3O`, `OH`, `ANG`, `ANG2`, `D_UNIT`, `pm(v, e)`),
  so they render without missing glyphs in both fonts.

#### Common behaviour of every function in `mdwater.viz.plots`

- Inputs are arrays or result dataclasses, never a `Trajectory`, never a file.
  Returns `(fig, ax)`, or `(fig, axes)` for multi-panel figures.
- Keyword options: `style`, `figsize`, `ax` (single-panel functions) and `title`,
  `legend_loc` (any matplotlib location, `"outside"`, `"none"`), `xlabel`, `ylabel`,
  `xlim`, `ylim`, `xscale`, `yscale`. An unknown option raises `TypeError`.
- Titles are drawn only when the style has `titles=True`; numbers such as a fitted D
  are always in the legend or a text box. Multi-panel figures get `(a)`, `(b)`, … labels.
- Error bands are drawn whenever an uncertainty is passed; the legend names it
  (block SEM, jackknife over runs/events).

#### Smoothing

- `hull_moving_average(x: (T,), window: int) -> (T,)` — Hull (2005):
  `HMA(n) = WMA(2·WMA(x, n/2) − WMA(x, n), √n)` with linear weights `1..n`.
  The first `(window − 1) + (round(√window) − 1)` outputs are NaN (incomplete input);
  every other output is exact (a constant stays that constant; a line comes out shifted
  by a fixed lag). It uses past points only, so it lags the data, and its negative
  weights can overshoot a step.

#### Observable figures

| function | draws |
|---|---|
| `plot_rdf(results, *, labels=None, sems=None, sem_label="block SEM")` | one or several g(r) with optional bands; colour by pair (O-O black, O around OH⁻ blue, O around H₃O⁺ vermilion) |
| `plot_rdf_grid(results, *, ncols=3, labels=None)` | one panel per g(r); items need `.r`, `.gr`, `.pair_type` |
| `plot_msd(result, *, diffusion_coefficient=None, diffusion_error=None, dimension=3, fit_range=None, loglog=False, sem=None)` | MSD with optional `2dDt` line, shaded fit range, log-log view, SEM band |
| `plot_rotational_msd(t, msd, *, d_rot=None)` | rotational MSD with optional `4D_r t` |
| `plot_orientation_correlation(t, *, c1=None, c2=None)` | C₁ and/or C₂ |
| `plot_ion_distance(distance, *, time=None, recombination_frame=None)` | ion separation with optional recombination marker |
| `plot_ion_speed(oh_speed, h3o_speed, *, dt_ps=1.0)` | ion speeds |
| `plot_ion_counts(t, n_oh, n_h3o, *, recombination_time=None, max_points=20000)` | instantaneous ion counts, down-sampled to ≤ `max_points` |
| `plot_ion_pair_distance(t, distance)` | separation for the frames where both ions exist |
| `plot_hbond_count_timeseries(counts, *, frame_indices=None, n_water=None, smooth_window=None)` | H-bonds per frame or participation `2·N_HB/N_water`, optional Hull MA |
| `plot_hbond_ratio(oh_counts, h3o_counts, n_water, *, smooth_window=None)` | ion H-bond counts / N_water |
| `plot_ion_cluster_size(t, oh_bonds, h3o_bonds, *, smooth_window, depth, recombination_x=None)` | H-bonds within `depth` of each ion, raw and Hull MA |
| `plot_wire_length_histogram(wire_lengths, *, bins=10)` | wire-length histogram |
| `plot_wire_length_timeseries(n_oxygens, *, time=None, recombination_x=None, smooth_window=None)` | oxygens in the directed wire, wire frames shaded |
| `plot_wire_oo_distance(oo_distance, *, time=None, recombination_x=None)` | mean O-O along the wire (NaN = no wire, gaps) |
| `plot_cutoff_scan(cutoff, wire_percent, mean_wire_oxygens, oh_bonds, h3o_bonds, *, hop_ready, structural)` | wire statistics vs H-bond cutoff |
| `plot_proton_jump_summary(result, *, timestep_ps=1.0)` | cumulative committed hops; hop / vehicular / net vector magnitudes of one realisation |
| `plot_msd_decomposition(acc, *, fit=None, bands=None, band_label="block SEM", max_lag_fraction=0.5, run_coverage=None)` | total / vehicular / hop / 2×cross and their sum; D values in a text box; `run_coverage=(n_runs, tau_all, tau_one)` shades lags carried by fewer runs or one run |
| `plot_min_residence_scan(threshold_fs, species)` | D components and surviving hops vs the de-rattle threshold |

#### Ensemble and pre-recombination figures

| function | draws |
|---|---|
| `plot_ensemble_rdf(panels)` | ensemble g(r) per pair type, runs behind, jackknife band, first-peak position in the legend |
| `plot_ensemble_msd(t, msd, err, *, runs=(), d_value=None, d_error=None)` | ensemble oxygen MSD with `6Dt`; local log-log slope |
| `plot_recombination_survival(t, survival, names, times, *, n_recombined, n_runs, n_censored)` | Kaplan–Meier S(t); per-run times, censored runs marked |
| `plot_compression_ensemble(t, t2, residuals, r_mean, r_err, p_mean, p_err, d_mean, d_err, *, window_fs)` | length-controlled wire O-O residual per event and mean (> 2σ stretch shaded); P(wire); ion separation |
| `plot_link_resolved_pooled(t, pooled, *, approach_ps, n_events)` | least / mean / most compressed link residual; fraction of compressed links; link count |
| `plot_link_resolved_by_length(t, panels, *, approach_ps, n_events)` | per wire length: longest / mean / shortest link and their spread |
| `plot_wire_compression_run(tau_fs, n_oxygens, links, oo_mean, ion_distance, lengths, episode_min, terminal, *, hbond_cutoff)` | one run: per-link O-O, wire length, ion separation, residual per wire episode |
| `plot_proton_position(t, curves, delta, *, reference, approach_ps, n_events)` | covalent O-H and H…O, O…O, asymmetry δ, literature reference lines |
| `plot_approach_spacetime(panels, *, timestep_ps, recombination_frames)` | per recombining run: both ions projected on the initial H3O+→OH- axis; Δd split into H3O+/OH- × hop/vehicular (sums to the total); rattles held, final event shaded |
| `plot_first_flip_position(observed, null, commit, *, n_episodes, n_runs, final=None)` | which link of a transient wire flips first vs the uniform null (final transfers overlaid); probability that an attempt at each end commits |
| `plot_final_transfer(events, *, delta0, ncols=2)` | per event: proton coordinate δ_k(t) per link of the frozen wire with final flip times, and the charge ladder (n_H − 2 per wire oxygen) |
| `plot_hop_activity_vs_distance(centres, rate, toward, null, *, counts, n_runs, min_count=5)` | committed hop rate per ion vs ion distance; fraction of hops toward the partner vs the isotropic null; hop counts per bin |
| `plot_shell_populations(populations, categories, *, hbond_label='')` | H-bonds accepted by OH⁻ / H3O⁺: all frames, at committed hops, at committed / failed wire attempts |
| `plot_sharing_delta(edges, hist, dist_edges, shared)` | density of \|δ\| of the most shared proton per ion; fraction below each sweep threshold vs ion distance |
| `plot_presolvation_aligned(tau_fs, curves, background, n_events)` | fraction presolvated (water partner, ion) before committed H3O⁺ / OH⁻ hops vs time, all-frames level dotted; τ ≤ 0 only |
| `plot_attempt_presolvation(groups)` | fraction presolvated at the transfer: all frames, hops, committed / failed wire attempts, final transfers (diamonds) |
| `plot_capture_committor(links, distance, *, hbond_cutoff=None)` | P(wire episode ends in recombination \| it got to ≤ n links / ≤ x Å), one line per gap tolerance |
| `plot_ion_orientation_tcf(panels, *, residence_fs=None)` | per ion: C₁, C₂ following the charge and on one O*, jump-model prediction; jump-angle distribution |
| `plot_rotation_jump_scan(scan, *, l=2)` | direct τ_l vs jump + frame model and jump-only time against the jump residence threshold; back-hop fraction |

`mdwater.plotting.plot_rdf_grid_from_directory(directory, *, ncols=3, suffix="_RDF_averaged.csv")`
reads RDF CSVs (two rows g(r), r or two columns r, g(r)) and draws them with `plot_rdf_grid`.

#### 3D pictures

3D structure pictures and animations are not matplotlib figures: build a scene with
`mdwater.viz.scene` (driver `results/build_scene.py`) and render it with
`mdwater.viz.backends.pyvista` (driver `results/render_scene.py`), see §6.12.

#### CSV grid loader

- `plot_rdf_grid_from_directory(directory: str | Path, *, ncols: int = 3, suffix: str = "_RDF_averaged.csv", figsize=(float, float) | None = None) -> (fig, axes)`

  Load every `*<suffix>` CSV under `directory`, one per panel. Accepts
  both row-major (row 0 = g, row 1 = r) and column-major (col 0 = r,
  col 1 = g) layouts.

Private helper `_get_axes(ax, figsize)` returns `(fig, ax)` for a fresh
figure or reuses the passed-in axes.

---

#### Scenes for 3D rendering (`mdwater.viz.scene`)

A *scene* is everything a 3D renderer needs to draw stored frames, written once and
rendered as often as needed: `<name>.npz` (plain arrays) + `<name>.json` (metadata;
format in `docs/ARCHITECTURE.md` §5.5). Renderers (PyVista, Blender) are added in
VIZ_SPEC phase 3; style, camera and resolution are not part of a scene.

- **Atoms.** A fixed set per clip: every oxygen that is H₃O⁺, OH⁻ or on the wire in any
  frame (`shell` 0), plus `shells` layers of H-bonded neighbours (default 1, meant to be
  drawn faded), plus every H whose nearest oxygen is displayed in any frame.
- **Ions** come from `ion_trace.npz` only (traces without `tracking="continuous"` are
  rejected); −1 = absent, never filled. The trace ends at recombination, so later frames
  have no ions and no wire.
- **H-bonds** use the hop-ready criterion 2.85 Å / H–O_d⋯O_a ≤ 30° (not the 3.5 Å liquid criterion),
  so many ordinary H-bonds are not drawn; the wire is the directed H₃O⁺ → OH⁻ path.
- **Positions** are drawing positions, unwrapped so bonded atoms sit at their
  minimum-image distance even across the box boundary and for wires longer than half a
  box. Each atom differs from its stored position by whole box lengths of that frame
  (NPT). Distances between atoms that are not bonded can exceed the minimum image.
- **Clips** cover the last N merged wire episodes (default N = 1, flicker gaps up to 50
  frames merged, 100 frames padding), running on 100 frames past recombination; separate
  episodes are joined by hard cuts (`segment`), and atom placement restarts at each cut.

```python
from mdwater.viz.scene import load_scene
s = load_scene("scenes/run0_clip")
f = s.n_frames - 101                      # last frame before recombination
s.o_pos[f], s.wire_at(f), s.hbonds_at(f), s.o_src[s.h3o[f]]
```

#### Rendering scenes (`mdwater.viz.backends.pyvista`, extra `viz3d`)

`pip install mdwater[viz3d]` (PyVista 0.46.x, the last line for Python 3.9, plus imageio
with a bundled ffmpeg). A *render config* (JSON, `mdwater.viz.render_config.RenderConfig`)
holds the look, the camera and the output size; the scene is not changed by rendering.

| what you see | convention |
|---|---|
| red / white spheres | water O / H; radius = 0.3 × Bondi van der Waals radius |
| vermilion / blue sphere + halo | tracked H₃O⁺ / OH⁻ oxygen (from the trace) |
| faded molecules | H-bond shells 1, 2, … around the ions and the wire |
| O–H sticks | radius full below 1.10 Å, zero above 1.45 Å, smooth between (drawing convention, not a bond order); drawn from atom surface to atom surface |
| thin grey tubes | H-bonds (H → acceptor O) at 2.85 Å / H–O_d⋯O_a ≤ 30°, fading at the edges of the criterion (wire links never fade) |
| thick purple tubes, gold H | the directed H₃O⁺ → OH⁻ wire and its transferring protons |

The camera follows the smoothed centre of the displayed oxygens (atoms are never
smoothed); without a saved camera it looks perpendicular to the wire. Video frames carry the time
relative to recombination and a colour key (dot = atom, thin line = H-bond, thick line = wire,
in the drawing colour; black label); turn the key off with `output.legend = false`. With
matplotlib installed, labels use the same mathtext as the 2D figures (H₃O⁺, Å, DejaVu Sans);
without it they fall back to ASCII. `output.font_size` is in pixels at 1080 p and scales with
the image height.

Stills (`--png`): `output.snapshot_width_in` × `snapshot_dpi` pixels wide (default 6.5 in at
300 dpi; use 600 for print). With `output.snapshot_trim` (default on) the image is cropped to
the drawing plus `snapshot_margin_in` and rendered again larger, so the trimmed PNG still
has the requested width with no resampling; the PNG carries the dpi, and `.render.json`
records the final size. Sphere and tube resolution follows the image height
(`output.mesh_resolution` overrides it), so print stills have round outlines.
`camera.projection = "orthographic"` removes perspective (equal lengths look equal at any
depth), framed like the perspective view at the focal point; useful when O–O distances
along the wire are compared by eye. Screen-space ambient occlusion (`look.ssao`) is off by
default: it darkens atoms inside the translucent ion halos. Every output gets a
`<output>.render.json` with the config, the scene metadata and these caption notes.
Video frames are kept as PNGs next to the MP4 and reused on the next run (resume); delete
that folder after changing the look.

### 6.13 `mdwater.trajectory`

The `Trajectory` façade. Holds only data + configuration; delegates every
physical computation to the observable / ion / geometry modules.

#### `Trajectory` dataclass

```python
@dataclass
class Trajectory:
    atoms: NDArray[np.float64]     # (T, N, 5) — id, type, x, y, z, all Å
    box_dim: NDArray[np.float64]   # (T, 3, 2) — per-axis (lo, hi)
    atom_types: AtomTypes = AtomTypes()
```

Internal (init=False) fields cache derived data:
`_species`, `_hydrogen_to_oxygen`, `_ion_trajectory`, `_recombination`,
`_hdf5_backend`.

#### Constructors

- `Trajectory.from_lammpstrj(path, atom_types=AtomTypes()) -> Trajectory`

  Eager. Uses `read_lammpstrj(path, scale="to_unscaled")` — coordinates
  returned in Å.

- `Trajectory.from_lammps_data(path, atom_types=AtomTypes(), atom_style="atomic") -> Trajectory`

  Single-frame LAMMPS `data` file.

- `Trajectory.from_hdf5(path, mode: str = "lazy", atom_types=AtomTypes(), snapshot_range: tuple[int, int] | None = None) -> Trajectory`

  Load an HDF5 mirror created by `stream_lammpstrj_to_hdf5`.

  - `mode="full"` materialises the requested slice into RAM and closes
    the file.
  - `mode="lazy"` keeps the HDF5 file handle open (via
    `HDF5Trajectory._file`); the loaded `atoms` array is still
    materialised for downstream observables, but only for the requested
    `snapshot_range` slice.
  - `snapshot_range=(start, end)` half-open frame window. Essential for
    partial loads of large trajectories.

  > **Memory:** `mode` does not bound memory — `snapshot_range` does.
  > Omitting `snapshot_range` reads every frame under either mode. To
  > analyse a trajectory larger than RAM, walk it in windows the way
  > `results/run_full_analysis.py` does with `--chunk`.

  **Scale conversion.** The HDF5 file preserves whatever coordinate
  representation the source `.lammpstrj` used (stored on the
  `scaled_in_file` attribute by the streamer). On load, `from_hdf5`
  applies `atoms[..., 2:5] *= (hi - lo)` per frame if the source was
  scaled, so the returned `atoms` is always in Å — bit-identical to the
  eager path.

- `Trajectory.from_lammpstrj_streamed(path, hdf5_path, atom_types=AtomTypes(), mode: str = "lazy", overwrite: bool = False, snapshot_range: tuple[int, int] | None = None, batch_size: int = 1000) -> Trajectory`

  Convenience wrapper: run the streaming converter (once, idempotent),
  then load from HDF5. The conversion step reads the source file in
  `batch_size`-frame chunks and never materialises the full source in
  RAM — the correct entry point for trajectories that do not fit.

  **Idempotency.** If `hdf5_path` already exists and `overwrite=False`
  (the default), the streamer is skipped and the HDF5 file loaded
  directly.

#### Lifecycle

- `close() -> None` — release the HDF5 handle if present.
- `__enter__`, `__exit__` — usable as `with Trajectory.from_hdf5(...) as trj: ...`.

#### Properties (all lazy)

| Name | Type | Meaning |
|---|---|---|
| `n_snapshots` | `int` | number of frames |
| `n_atoms` | `int` | total atoms per frame |
| `box_size` | `(T, 3)` | edge lengths, `\|hi - lo\|` per axis |
| `species` | `SpeciesArrays` | H and O slices (cached) |
| `hydrogen_positions` | `(T, nH, 3)` | Å |
| `oxygen_positions` | `(T, nO, 3)` | Å |
| `hydrogen_to_oxygen` | `(T, nH)` | H → donor O index per frame (cached) |

`hydrogen_to_oxygen` is computed lazily by calling
`assign_hydrogen_to_oxygen` per frame.

#### Cached observables

- `ion_trajectory(config: RecombinationConfig | None = None) -> IonTrajectory`

  Runs `track_ions` on the whole trajectory. Cached — second call
  returns the previous result.

- `recombination(config: RecombinationConfig | None = None) -> RecombinationResult`

  Runs `detect_recombination` on the cached `ion_trajectory`. Cached.

#### On-demand observables

- `rdf(pair_type: str = "OO", config: RDFConfig | None = None, frame_indices: Iterable[int] | None = None) -> RDFResult`

  Dispatches to `compute_rdf` for `"OO" | "HH" | "OH"` and to
  `compute_ion_rdf` for `"OH_ion" | "H3O_ion"` (using
  `ion_trajectory().first_oh()` or `first_h3o()` for the ion index per
  frame; frames where no matching ion exists are skipped).

- `hydrogen_bonds(frame: int, config: HBondConfig | None = None) -> list[HBond]`

  Wraps `find_hydrogen_bonds` with the frame's H positions, O positions,
  `hydrogen_to_oxygen[frame]`, and `box_size[frame]`.

- `msd_oxygen(config: MSDConfig | None = None) -> MSDResult`

  Wraps `compute_msd` on the oxygen positions and per-frame box.

- `translational_diffusion(msd: MSDResult | None = None, config: MSDConfig | None = None) -> D`

  Wraps `translational_diffusion` on `msd_oxygen()` (computed lazily if
  not passed).

- `ion_distance() -> (T,)`

  Wraps `ion_pair_distance` on the first OH⁻ and first H₃O⁺ per frame
  from the cached ion trajectory. Frames missing an ion produce NaN.
  This is a quick look; for time series that must follow one ion, use the
  continuity-tracked positions (`IonTrajectory.track_continuous`, as the
  production pipeline does).

### 6.14 `mdwater.stats`

Error estimation for correlated MD data. A trajectory is one correlated sample,
so naive frame-to-frame scatter underestimates errors badly.

- `block_average(values, n_blocks=8, axis=0) -> (mean, sem)` — split the series
  into contiguous blocks and use the scatter of block means.
- `blocking_curve(values, max_blocks=64, axis=0) -> (block_lengths, n_blocks, sem)` —
  SEM as a function of block size; it should plateau once blocks are longer
  than the correlation time. Use it to check that `n_blocks` is sensible.
- `jackknife(samples, statistic) -> (estimate, error)` — delete-one jackknife
  over independent samples (runs, or blocks), for any statistic.
- `format_pm(value, err, sig=2) -> str` — compact `value ± err` formatting.

---

## 7. Notebook tour

Four Jupyter notebooks under `notebooks/`, each generated by a `_build_*.py`
script (01/02: `_build_notebooks.py`) — edit the script and rerun rather than
hand-editing the JSON. Suggested order: 01 → 04 → 03 (02 is reference).

- **`01_tutorial.ipynb`** (85 cells) — comprehensive tour with synthetic
  and real data. Sections:
  1. Install & imports
  2. Constants and configuration dataclasses
  3. Periodic-boundary primitives (`pbc.*`)
  4. Geometry helpers: CoM, distances, neighbours
  5. Species splitting
  6. Generating a water box
  7. Loading trajectories (LAMMPS data, `.lammpstrj`, streaming HDF5)
  8. Ion tracking, recombination, displacement
  9. Observables — RDF, H-bonds, MSD & diffusion, rotational, ion
     distance
  10. Writers
  11. Plotting helpers (single, overlaid, grid RDFs; MSD + Einstein
     overlay; ion distance with recombination marker; H-bond timeseries
     with HMA smoothing; a hand-built scene across the box boundary, rendered with PyVista)
  12. Real trajectory (`n_608`) end-to-end analysis using the streaming
     lazy-load path with `snapshot_range=(0, 150)`; whole-box 3D snapshot,
     three partial RDFs (single + overlaid + grid), H-bond timeseries +
     3D network around one oxygen (snapshot scene), MSD + Einstein fit, rotational MSD + orientation
     correlations, ion tracking, ion-pair seeding, HDF5 compression
     report

- **`02_test_suite_walkthrough.ipynb`** (46 cells) — a
  narrated executable version of the core `pytest` checks. Every check is
  printed as `[PASS] <description>` or `[FAIL] ...` for quick visual
  scanning. Sections mirror the pytest layout plus a real-trajectory
  section that runs sanity checks against `n_608`. (The full suite is
  `tests/`, §8.)

- **`04_mechanism_and_pipeline.ipynb`** (generated by
  `_build_mechanism_notebook.py`) — the thesis analysis on hand-checkable
  synthetic data, then on real output:
  continuity tracking (`track_continuous`) vs lowest-index; de-rattling and
  retro hop/vehicular labels; `proton_jump_analysis`; directed vs undirected
  Grotthuss wire; wire lifetimes with sampling gaps; MSD decomposition with
  jackknife errors and the hop fraction; `D_total` invariance under
  `min_residence`; how to run the production pipeline (§10) and read
  `summary.json`, `ion_trace.npz` and the ensemble files. §8 is a figure gallery:
  every `mdwater.viz.plots` function not shown in 01 (24 of 31), redrawn from saved
  driver outputs (Figures 1–4 included); the three that need per-frame HDF5 data
  (link-resolved and single-run compression) on a stamped synthetic input next to
  the saved real figure. §9: ion shells, proton sharing, presolvation and the capture
  radius — the building blocks on hand-built geometries (Zundel δ = 0, OH⁻ with 3 / 4
  donors, a toy committor), then Figures 5–9 redrawn from `ion_solvation.json` and
  `capture_radius.json`. Drivers switch matplotlib to Agg on import, so the notebook
  re-enables `%matplotlib inline` after importing one. Executes in ~4.5 min (live
  cutoff scan on 20 HDF5 frames; skipped if the HDF5 is not reachable).

- **`03_ensemble_evaluation.ipynb`** (generated by
  `_build_ensemble_notebook.py`) — reads `results/outputs_ensemble/` and
  presents the pooled n=608 results: RDFs, oxygen D, Kaplan–Meier
  recombination survival, H-bond/wire statistics, the ion MSD
  decomposition, pre-recombination wire compression. Run it after the
  pipeline.

---

## 8. Testing

Run:

```bash
pip install -e '.[test]'
pytest
```

Current status: **408 tests collected** (parametrised cases counted), ~50 s.
Use `python -m pytest -q` from `refactor/` in the Python 3.9 venv. The physics
tests check conserved quantities or hand-checkable cases rather than stored
reference output.

| Test file | test functions | What it pins |
|---|---|---|
| `test_com.py` | 5 | Centre of mass under PBC. |
| `test_displacement.py` | 7 | Grotthuss-style ion-pair seeding geometry. |
| `test_hbond.py` | 6 | Hydrogen-bond geometric criterion. |
| `test_hbond_network.py` | 31 | ion network BFS, directed/undirected wire, de-rattling, retro hop labels, proton jumps, wire lifetimes incl. sampling gaps |
| `test_hbond_window.py` | 2 | ion-lifetime window and sample-gap episodes in run_full_analysis |
| `test_hdf5_partial_load.py` | 5 | Partial HDF5 loading through ``Trajectory.from_hdf5`` and the streamed path. |
| `test_integration.py` | 3 | End-to-end: generate a water box, write it, read it back, run observables. |
| `test_ion_distance.py` | 2 | per-frame NPT box in ion-pair distance, driver helper |
| `test_ion_msd.py` | 11 | FFT MSD vs brute force, cross-term algebra, rattle telescoping, D_total + total displacement invariant under min_residence on a PBC shell walk, hop through intermediate |
| `test_ion_trace_written.py` | 1 | end-to-end synthetic run without H-bond stage still writes ion_trace.npz |
| `test_ion_tracker.py` | 8 | Ion identification. |
| `test_lammps_data.py` | 3 | LAMMPS data-file parser: no hardcoded n_atoms. |
| `test_msd.py` | 9 | Mean-squared displacement and translational diffusion. |
| `test_pbc.py` | 12 | Periodic boundary condition primitives. |
| `test_plotting.py` | 23 | 2D plotting smoke tests via the `plotting` shim; exact HMA checks (constant, linear lag). |
| `test_viz_plots.py` | 96 | Every 2D figure renders in both presets without missing glyphs and restores rcParams; common options, titles, save formats, reserved colours; `import mdwater` stays matplotlib-free; `replot_run` draws exactly the saved columns. |
| `test_viz_scene.py` | 17 | Scene geometry (VIZ_SPEC §11): bonded distances stay minimum-image across the boundary and for wires longer than half a box, whole-box shifts with a per-frame box, no jumps, re-seeding at cuts; ions only from a continuous trace (F21, F22 cases); none after recombination; episode merging and clip windows; save/load round trip. |
| `test_viz_render.py` | 18 | Renderer conventions on numbers: legend colours and mark types = drawing, mathtext labels = 2D figure labels, mesh resolution and font scale with image height, orthographic framing = perspective at the focal plane, crop box (colour and alpha), wire links never faded, stick strength (full/zero/monotone, shared proton), gold = wire-bond H, H-bond fading, camera smoothing never moves atoms and resets at cuts, auto view perpendicular to the wire, overlay times, resume, config round trip; `import mdwater` loads no VTK; off-screen PyVista smoke test (skipped without PyVista). |
| `test_proton_transfer.py` | 13 | Flip order in a frozen wire: δ = −asymmetry on the donor, + after transfer, minimum-imaged; exact interpolated crossings and forward order on a synthetic relay; backward / mixed / single / incomplete / concerted classification; a shared proton that falls back is no flip; failed-then-final transfer; hysteresis edge and unfinished hold; known starting side; charge ladder conserves charge through the relay and flags a proton leaving the set; clean reference wire found (and rejected mid-transfer or without an ion); first flip, end positions and the uniform null. |
| `test_rdf.py` | 7 | Radial distribution function normalization checks. |
| `test_recombination.py` | 6 | Ion tracking and recombination detection. |
| `test_recombination_approach.py` | 11 | Gap-closing split: four channels sum exactly to Δd (PBC, NPT box, wrapped input); a still ion gets exactly 0; mirror-symmetric approach shares ½/½; a pure hop lands in the hop channel; retro labels keep context before the window; hop toward/away and tail-commit flag; isotropic null (1 − l/2d)/2 = Monte Carlo. |
| `test_rotational.py` | 6 | Rotational MSD / reorientation correlation. |
| `test_species.py` | 3 | Species split: no magic ints, indexing stable across frames. |
| `test_stats.py` | 16 | block averaging, jackknife D errors, hop/veh/cross fractions sum to 1, save/load; pooled-ratio jackknife by hand, runs without counts left out |
| `test_solvation.py` | 16 | Ion shells and presolvation: H-bonds of selected oxygens = full search (random boxes); every bond counted once as accepted and once as donated; OH⁻ with 3 / 4 donors; transferring bond left out and counted only if present; flags by hand; δ = 0 for a symmetric proton, sign own vs donated, unchanged across the boundary, pruned = unpruned search, absent ion, per-frame box; event windows and edge exclusion. |
| `test_ion_solvation_driver.py` | 5 | Hop donor/acceptor follow the proton (H3O⁺ and OH⁻); attempts use the end link and the Phase B counting rule; final-transfer frame; categories; flags read at the last frame before the transfer. |
| `test_capture_radius.py` | 3 | Episode outcomes (success / failure / censored), minima inside the episode, time before recombination; censored episodes dropped; merging across missed samples. |
| `test_ion_rotation_driver.py` | 2 | Committed-pivot axis keeps the H set of its last clean frame during an excursion (undefined before any clean frame); ensemble summary of a synthetic jump process: hop rate, jump-only and direct τ₂ = 1/(1.5k), frozen frame ⇒ D_r^frame = 0, jackknife errors finite. |
| `test_ion_rotation.py` | 15 | Ion axes (bond across the boundary, threefold axis invariant to H labels); constant angular velocity gives φ = ωt; small-step walk recovers D_r (MSD) and the Debye ratio τ₁/τ₂ = 3 and D_r (times); frame + hop = total, total independent of min_residence, rattle cancels; segments split at absent ion / NaN axis; FFT C_l = brute force within segments; exact exponential time; Poisson jumps of fixed angle follow the jump model; rates add; F24 regression (bounded jitter: MSD 'D_r' depends on stride, D_r from times ≈ 0); back-hop fraction by hand. |
| `test_streaming_parity.py` | 2 | Eager parser vs streaming HDF5 parser must produce identical data. |
| `test_triclinic_headers.py` | 2 | LAMMPS dumps often use `BOX BOUNDS xy xz yz` even for orthogonal boxes. |
| `test_water_box.py` | 7 | Water-box generator physics. |

---

## 9. Physics conventions

The definitions below are what every number produced by `mdwater` rests on.
Each is pinned by tests (§8), most of them by a conserved quantity or a case
that can be checked by hand.

**Geometry and periodic boundaries**

1. **Minimum image with the per-frame box.** All distances go through
   `pbc.minimum_image`; under NPT the box of *that* frame is used (ion-pair
   distance, wire geometry, MSD unwrapping, RDF cutoff).
2. **Centre of mass by circular mean** (`pbc.circular_mean`), so a molecule
   straddling a box face has its CoM next to the face, not in the middle of
   the box.
3. **Unwrapped trajectories for anything time-differenced** (`unwrap_trajectory`);
   MSD is in Å², D in Å²/ps.
4. **Stable atom identity.** Parsers sort every frame by atom id, so row `i`
   is the same atom in every frame.
5. **Orthorhombic boxes only.** Zero-tilt triclinic headers are read as
   orthogonal; non-zero tilt raises `TriclinicNotSupportedError`.
6. **Coordinates** are `xs · L` (relative to the box origin); HDF5 mirrors
   record whether the source was scaled (`scaled_in_file`) and are converted
   identically to the eager path.

**Structure**

7. **H-bonds** follow Luzar–Chandler: O–O cutoff and angle H–O_d⋯O_a ≤ 30° at the donor
   oxygen (linear bond = 0°).
8. **RDFs** use a per-frame cutoff of L/2 and average over explicitly chosen
   frames; structural pairs use the whole trajectory, ion-centred RDFs the ion
   lifetime.

**Ions**

9. **Ion identification** assigns every H to its nearest O and classifies by
   H count (1 = OH⁻, 3 = H₃O⁺); *all* ions in a frame are kept.
10. **Continuity tracking.** One ion is followed through time by
    nearest-to-previous position within one O–O shell (`track_continuous`);
    an unmatched frame is a gap, never a jump.
11. **Recombination** requires an ion to have existed and then an ion-free
    stretch of at least `min_dwell_frames`; transient ion-free frames during
    proton shuttling do not count.

**Transport mechanism**

12. **De-rattling.** A new pivot oxygen is committed only after holding the
    ion for `min_residence` frames.
13. **Retro step labelling.** Every step is booked once, as hop or vehicular
    (an excursion is a hop if it ends in a commit, vehicular if it returns),
    so `r_hop + r_veh` equals the raw path and D_total is independent of
    `min_residence`.
14. **Exact MSD decomposition** D_total = D_veh + D_hop + D_cross from one
    linear fit window; the mechanism is reported as `hop_fraction` =
    D_hop / D_total with a jackknife error.
15. **Grotthuss wire** = shortest directed donor→acceptor H-bond path from
    H₃O⁺ to OH⁻; statistics are taken over the ion lifetime, and wire
    lifetimes are measured in frames with sampling gaps respected.

**Statistics**

16. **Every average carries an error bar**: block averages within a run,
    delete-one-run jackknife across independent runs (§10).
17. **Defaults come from the literature** (`constants.py`), never tuned on the
    simulation output being analysed.

---

## 10. Production pipeline (`results/`)

The drivers in `results/` turn raw LAMMPS dumps into every number in the thesis.
Run them **from `refactor/`** as modules (`python -m results.<name>`). Each is
self-documenting: `python -m results.<name> --help` prints the method and options.
All outputs go under `results/outputs*/` (git-ignored). 2D figures are drawn by
`mdwater.viz.plots`; every driver that draws them takes `--plot-style thesis|slides` (default `thesis`:
each `x.png` is written together with a vector `x.pdf`). No analysis driver writes 3D output:
3D pictures and videos are made separately with `build_scene` + `render_scene`.

### 10.1 Stages and data flow

```
trjwater.lammpstrj ──(1) stream_lammpstrj_to_hdf5──► trjwater.h5          (once, ~12 GB)
trjwater.h5 ──(2) run_full_analysis──► <run>/summary.json, ion_trace.npz, *.csv, *.png
<run>/ion_trace.npz ──(3) decompose_ion_msd──► <run>/msd_decomp_{H3O,OH}.npz, msd_decomposition_summary.json
<run>/hbond_network_timeseries.csv + h5 ──(4) analyze_wire_compression──► <run>/compression/
           (1)–(4) per run are orchestrated by run_ensemble
all runs ──(5) ensemble_aggregate────────────► ensemble/ensemble_overview.json, ensemble_*.csv
all runs ──(6) aggregate_msd_decomposition──► ensemble/ensemble_summary.json, ensemble_msd_decomp_*
all runs ──(7) scan_min_residence───────────► ensemble/min_residence_scan.*
recombining runs ──(8) ensemble_compression, link_resolved_compression, proton_position
all runs ──(9) recombination_direction───────► ensemble/recombination_direction.*, hop_activity_vs_distance.*
recombining runs ──(10) final_transfer_order──► ensemble/final_transfer_order.*
all runs ──(11) transient_transfer_order──────► ensemble/transient_transfer_order.*
all runs ──(12) ion_solvation (runs, ensemble)─► <run>/solvation.npz, ensemble/ion_solvation.*
all runs ──(13) capture_radius────────────────► ensemble/capture_radius.*
all runs ──(14) ion_rotation (runs, ensemble)──► <run>/rotation.npz, ensemble/ion_rotation.*
```

`run_full_analysis` streams the HDF5 in chunks (default 5000 frames) so a
200 001-frame run fits in RAM. Per run it writes: oxygen MSD + D (with jackknife
error), RDFs (O–O, ion-centred) with block SEM, ion counts, continuity-tracked ion
trace, recombination (dwell-time criterion), ion-pair distance, ion H-bond
cluster sizes, directed Grotthuss wire statistics (sampled every `--hbond-stride`
= 5 frames because H-bond detection is the cost), proton-jump statistics and the
2D figures (no 3D output; see `build_scene` / `render_scene`). A full n=608 run takes ~50 min.

### 10.2 Commands (as used for the n=608 ensemble)

```bash
cd refactor
SRC=Z:/cluster_runs/n_608/run_20251210_n608_neutral/results
E=results/outputs_ensemble

# per-run stages (1)-(4) for runs 1-4; skip ensemble aggregation here
python -u -m results.run_ensemble --source-root $SRC \
    --runs neutral_run_1 neutral_run_2 neutral_run_3 neutral_run_4 \
    --out $E --skip-aggregate --reference-runs results/outputs/neutral_run_0

# ensemble stages
python -m results.ensemble_aggregate --root $E --out $E/ensemble
python results/aggregate_msd_decomposition.py --root $E --out $E/ensemble --fit-lag-ps 1.0 5.0
python results/scan_min_residence.py --runs results/outputs/neutral_run_0 $E/neutral_run_{1,2,3,4} \
    --out $E/ensemble --values 1 5 10 20 40 80 160 320 640 1200 --fit-lag-ps 1.0 5.0

# pre-recombination analyses: recombining runs only (run_4 never recombines)
python -m results.ensemble_compression --runs results/outputs/neutral_run_0 $E/neutral_run_{1,2,3,4} --out $E/ensemble
R="results/outputs/neutral_run_0=$SRC/neutral_run_0/trjwater.h5 $E/neutral_run_1=$SRC/neutral_run_1/trjwater.h5 \
   $E/neutral_run_2=$SRC/neutral_run_2/trjwater.h5 $E/neutral_run_3=$SRC/neutral_run_3/trjwater.h5"
python -m results.link_resolved_compression --runs $R $E/neutral_run_4=$SRC/neutral_run_4/trjwater.h5 --out $E/ensemble --approach-ps 1.5
python -m results.proton_position          --runs $R --out $E/ensemble --approach-ps 1.0

# who closes the gap (recombining runs) + hop activity vs ion distance (all runs); ion_trace only
python -m results.recombination_direction --runs results/outputs/neutral_run_0 $E/neutral_run_{1,2,3,4} \
    --out $E/ensemble --window-ps 5.0

# order of the proton flips in each final transfer (recombining runs; reads the HDF5)
python -m results.final_transfer_order --runs $R --out $E/ensemble
# the same for every transient wire episode of all runs (statistics; ~8 min)
python -m results.transient_transfer_order --runs $R $E/neutral_run_4=$SRC/neutral_run_4/trjwater.h5 \
    --out $E/ensemble

# ion shells / presolvation (reads the HDF5 every frame; one process per run in parallel,
# ~40 min for a 200k-frame run), then the ensemble figures (needs Phase A/B JSON above)
python -m results.ion_solvation --runs <RUNDIR>=<HDF5> --out $E/ensemble --stage runs   # per run
python -m results.ion_solvation --runs $R $E/neutral_run_4=$SRC/neutral_run_4/trjwater.h5 \
    --out $E/ensemble --stage ensemble
# ion reorientation (reads the HDF5 every frame; one process per run in parallel, ~30 min for
# run 4), then the ensemble (C_l, D_r from times, jump-model scan)
python -m results.ion_rotation --runs <RUNDIR>=<HDF5> --out $E/ensemble --stage runs   # per run
python -m results.ion_rotation --runs results/outputs/neutral_run_0 $E/neutral_run_{1,2,3,4} \
    --out $E/ensemble --stage ensemble
# capture radius: committor over wire episodes (needs final_transfer_order.json, seconds)
python -m results.capture_radius --runs results/outputs/neutral_run_0 $E/neutral_run_{1,2,3,4} \
    --out $E/ensemble
```

A single run without the orchestrator:

```bash
python -m results.run_full_analysis --hdf5 <run>/trjwater.h5 --out <outdir>   # add --source to convert first
python -m results.decompose_ion_msd --trace <outdir>/ion_trace.npz --out <outdir>
```

Restyle a run's 2D figures without re-reading the trajectory (after a plotting change only;
a change to an observable needs the full analysis):

```bash
python -m results.replot_run --run <outdir> [<outdir> ...] [--plot-style slides]
```

It redraws `msd_oxygen`, `ion_counts`, `ion_pair_distance`, `rdf`, the four H-bond/wire time
series and `proton_jumps_h3o` from the CSVs, `summary.json` and `ion_trace.npz`, and refuses to
draw if the hop count recomputed from the trace disagrees with `summary.json`.
`msd_decomp_*` come from `decompose_ion_msd`, `compression/` from `analyze_wire_compression`.

Build a scene file for 3D rendering (§6.12; reads the HDF5 read-only, a few minutes per clip).
Rendering is not part of `run_full_analysis` / `run_ensemble`: build scenes **after** a run's
analysis (the scene reads that run's `ion_trace.npz` and `summary.json`, so a scene built before
a re-analysis is stale). Every path is given on the command line; nothing has a default output
location. A practical convention is a `scenes/` folder inside the run folder (git-ignored with
the rest of `results/outputs*/`):

```bash
R=results/outputs_ensemble/neutral_run_1                                       # one analysed run
python -m results.build_scene --run $R --out $R/scenes/clip                    # last wire episode
python -m results.build_scene --run $R --out $R/scenes/clip3 --n-episodes 3
python -m results.build_scene --run $R --out $R/scenes/snap_20ps --snapshot --time 20.0
python -m results.build_scene --run $R --out $R/scenes/o17 --snapshot --frame 60000 --centre-o 17
python -m results.build_scene --run $R --out $R/scenes/box --snapshot --frame 60000 --whole-box
```

Render it (PNG width = `snapshot_width_in` × `snapshot_dpi`; MP4 1920×1080 at 30 fps, one
stored frame per video frame = 15 fs of simulation per second of video). Outputs go where
`--png` / `--mp4` point; each gets `<output>.render.json`, an MP4 also a `<name>_frames/` folder:

```bash
python -m results.render_scene --scene $R/scenes/clip --mp4 $R/scenes/clip.mp4 --stride 2
python -m results.render_scene --scene $R/scenes/clip --png $R/scenes/clip_m50fs.png --time-fs -50
python -m results.render_scene --scene $R/scenes/clip --pick-camera --config $R/scenes/print.json  # interactive
python -m results.render_scene --scene $R/scenes/clip --png $R/scenes/clip_m50fs.png --config $R/scenes/print.json
```

A render config is plain JSON; any subset of keys works, e.g. a print still:

```json
{"output": {"snapshot_dpi": 600}, "camera": {"projection": "orthographic"}}
```

Other drivers: `scan_hbond_cutoff` (wire statistics vs H-bond cutoff — they are
strongly cutoff-dependent), `generate_ion_inputs_n608` (seeded net-neutral ion-pair
LAMMPS inputs; defaults 0.90 g/cm³ and ions 8–15 Å apart), `make_subset` (small test cuts).

### 10.3 Things that bite

- **Stages skip if their output exists.** After a code change the existing outputs
  are reused as they are. `--force` redoes *every* stage including the 12 GB HDF5
  conversion; instead move/delete the affected stage outputs (e.g.
  `summary.json` to redo analysis, `msd_decomposition_summary.json` to redo the
  decomposition) and rerun.
- **Aggregators glob recursively** under `--root`: keep copies of earlier outputs
  *outside* `outputs_ensemble/` or they get pooled as extra runs.
- **Ensemble errors are delete-one-run jackknife** over independent runs. With
  n = 4 runs the error itself is ~50 % uncertain; treat it as an order of magnitude.
- **Recombination-aligned analyses** need recombining runs; censored runs enter
  only the Kaplan–Meier survival curve.
- **Every output carries provenance keys** (`wire_definition`, `hop_labelling`,
  `tracking`, ...), so a file states which definitions produced it
  (`../docs/ARCHITECTURE.md` §5 lists them).
- **Check for duplicate runs** (checksum `ion.data`) before pooling a new batch.

### 10.4 Reading the outputs

```python
import json, numpy as np
s  = json.load(open("results/outputs_ensemble/neutral_run_1/summary.json"))
s["diffusion_coefficient_ang2_per_ps"], s["recombination"]["time_ps"]
s["hbond_network"]["wire_present_fraction"]          # directed wires, ion lifetime only

z  = np.load("results/outputs_ensemble/neutral_run_1/ion_trace.npz")
z["first_h3o"], z["h3o_pos"], z["box"]               # continuity-tracked, per-frame box

ens = json.load(open("results/outputs_ensemble/ensemble/ensemble_summary.json"))
ens["H3O"]["D_hop"], ens["H3O"]["hop_fraction"]      # {"value": ..., "error": ...}
```

`notebooks/03_ensemble_evaluation.ipynb` presents all ensemble files;
`notebooks/04_mechanism_and_pipeline.ipynb` explains what each quantity means.
