"""F8 -- io.lammps_data._parse_atoms_block: a blank line inside the Atoms block
does 'i -= 1; continue' inside a for-range loop, which does not retry: the atom
slot stays all-zero (id 0, type 0, origin) and the last atom is never read.

Run from the repo root: python docs/repro/F8_lammps_data_blank_line.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "refactor"))
import tempfile, os  # noqa: E402
from mdwater.io.lammps_data import read_lammps_data  # noqa: E402

txt = """test\n\n3 atoms\n2 atom types\n\n0 10 xlo xhi\n0 10 ylo yhi\n0 10 zlo zhi\n\nAtoms # atomic\n\n1 2 1.0 1.0 1.0\n\n2 1 2.0 2.0 2.0\n3 1 3.0 3.0 3.0\n"""
with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "d.data"); open(p, "w").write(txt)
    print(read_lammps_data(p).atoms[0])
print("expected ids 1,2,3; got a zero row and atom 3 missing")
