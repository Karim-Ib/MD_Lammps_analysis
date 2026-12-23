"""Physical constants and default parameters for the water MD analysis package.

Values follow CODATA-2018 / SI-2019 unless a specific force-field convention
is required. Where a hardcoded value in the legacy codebase disagreed with
CODATA, the CODATA value is used here and the legacy value is noted.
"""
from __future__ import annotations

# --- Fundamental constants (CODATA-2018 / SI-2019 redefinition) -------------
AVOGADRO_NUMBER: float = 6.02214076e23       # mol^-1 (exact, SI-2019)
BOLTZMANN_J_PER_K: float = 1.380649e-23      # J/K   (exact, SI-2019)
ELEMENTARY_CHARGE_C: float = 1.602176634e-19 # C     (exact, SI-2019)

# --- Atomic masses (u = g/mol) ----------------------------------------------
# Legacy code used 1.00784 and 15.999 in several places, plus a stray
# 1.00794005 (2011 IUPAC value) in one writer. 1.00784 is the lower end of the IUPAC
# interval for H (conventional value 1.008): 2e-5 relative in M_H2O, so left as is.
# The LAMMPS inputs of runs 0-4 use 1.00794 / 15.9994.
M_H: float = 1.00784
M_O: float = 15.999
M_H2O: float = 2.0 * M_H + M_O

# --- Rigid water molecule geometry ------------------------------------------
# TIP3P / gas-phase geometry (SPC/E would be 1.0 A, 109.47 deg).
R_OH_ANGSTROM: float = 0.9572
HOH_ANGLE_DEG: float = 104.52
# Short alias used by the water_box generator.
R_OH: float = R_OH_ANGSTROM

# H3O+ pyramidal geometry (mean of common ab-initio / classical values).
R_OH_H3O_ANGSTROM: float = 0.98
H3O_HOH_ANGLE_DEG: float = 113.0

# --- Density and packing ----------------------------------------------------
# Ambient liquid water reference density.
WATER_DENSITY_G_PER_CM3: float = 0.9970
# Hard sphere packing limit (Kepler / face-centered cubic).
MAX_PACKING_FRACTION: float = 0.7405

# --- Default hydrogen-bond criteria (Luzar-Chandler 1996) -------------------
# Structural criterion: the first minimum of g_OO. Use this to ask "are these
# two molecules hydrogen bonded?".
HBOND_OO_CUTOFF_ANGSTROM: float = 3.5
# Luzar & Chandler, Nature 379, 55 (1996). Definition checked in A. Luzar, J. Chem. Phys.
# 113, 10663 (2000): O-O < 3.5 A, angle between the O...O axis and the covalent O-H bond
# <= 30 deg (vertex at the donor oxygen). That paper also uses O_a...H < 2.45 A as a
# further condition; it is always met at the 2.85 A wire cutoff and not applied at 3.5 A.
HBOND_MAX_HOO_ANGLE_DEG: float = 30.0
# Alternative criterion, angle D-H...A at the hydrogen; stricter than Luzar-Chandler
# (~19 % fewer H-bonds, FINDINGS F23). Default before 2026-12-23, now sensitivity only.
HBOND_MIN_ANGLE_DEG: float = 150.0

# Hop-ready ("compressed") criterion. Proton transfer proceeds through a
# contracted O-O contact well inside the first g_OO peak, so a Grotthuss wire
# -- a connected path of bonds a proton could actually traverse -- is a much
# more restrictive object than a path of structural H-bonds. This is a
# *different question* from HBOND_OO_CUTOFF_ANGSTROM, not a re-tuning of it,
# and is kept separate so the two cannot be confused. Wire statistics are
# steeply cutoff-dependent: report them with a sweep (see
# results/scan_hbond_cutoff.py) rather than a single value.
HBOND_OO_HOPREADY_ANGSTROM: float = 2.85

# --- Ion solvation / presolvation (mdwater.observables.solvation) ----------
# Hydroxide: the hypercoordinated state accepts 4 H-bonds and is transfer-
# inactive; transfer proceeds from the 3-acceptor (water-like) state
# (Tuckerman, Marx & Parrinello, Nature 417, 925 (2002)). "Presolvated" OH-
# = accepts at most this many H-bonds, the transferring bond included.
OH_ACTIVE_MAX_ACCEPTED: int = 3
# Numerical pruning radius for the shared-proton search, not a physical
# parameter: a proton farther than this from the ion oxygen sits ~1 A from
# another oxygen, so |delta| >= ~1.5 A and it can never be the most shared
# proton. Tests check the pruned result against the unpruned search.
SHARED_PROTON_SEARCH_ANGSTROM: float = 2.5
# Proton-sharing thresholds |delta| < x reported as a *sweep*: no agreed
# literature value for a Zundel/Eigen boundary was found, and the two
# populations overlap (arXiv:2308.15319). Analysis choice, not physics.
ZUNDEL_DELTA_SWEEP_ANGSTROM: tuple = (0.05, 0.10, 0.20)

# --- Default RDF parameters -------------------------------------------------
RDF_DEFAULT_NBINS: int = 200
RDF_DEFAULT_START_ANGSTROM: float = 0.01

# --- Van der Waals radii (Bondi, J. Phys. Chem. 68, 441 (1964)) -------------
# Used only to size atoms in 3D renderings (one common scale factor), never in
# an observable.
VDW_RADIUS_O_ANGSTROM: float = 1.52
VDW_RADIUS_H_ANGSTROM: float = 1.20

# --- Legacy compatibility ---------------------------------------------------
# Old code used 3.0 A as the O-O H-bond cutoff and 3.6 A in another entry
# point; both are exposed for tests that pin against the pre-refactor result.
LEGACY_HBOND_OO_CUTOFF_ANGSTROM: float = 3.0


def water_density_to_number_density(rho_g_per_cm3: float = WATER_DENSITY_G_PER_CM3) -> float:
    """Convert mass density (g/cm^3) to number density (molecules / Angstrom^3).

    n = rho [g/cm^3] * (N_A / M_H2O) [molecules/g] * (1e-24 cm^3 / A^3)
    """
    return rho_g_per_cm3 * AVOGADRO_NUMBER / M_H2O * 1.0e-24


def volume_for_n_molecules(n: int, rho_g_per_cm3: float = WATER_DENSITY_G_PER_CM3) -> float:
    """Return the box volume in A^3 that yields `n` water molecules at density `rho`."""
    return n / water_density_to_number_density(rho_g_per_cm3)

# --- Diffusion fits ---------------------------------------------------------
# One lag window (ps) for water and ions, so their D are comparable (FINDINGS F30):
# past the ballistic/cage regime (< 1 ps), short against every ion lifetime.
MSD_FIT_LAG_PS: tuple[float, float] = (1.0, 5.0)
