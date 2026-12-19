verified against f7e76dd, 2026-12-19

# docs/ — read this first

Orient from these files; do not scan the repository. Read in this order, stop when answered.

| file | answers | read when |
|---|---|---|
| `STATUS.md` | what is done, what is open (in order), which results are stale | every session start |
| `SESSION_LOG.md` | what happened in recent sessions | every session start (last entry) |
| `ARCHITECTURE.md` | layout, layering, array/units/index conventions, production pipeline, on-disk contracts (HDF5, ion_trace.npz, summary.json), where each algorithm lives | before touching data flow, I/O or a driver |
| `MODULES.md` | per module: purpose, real entry points, pitfalls (→ finding IDs) | before editing a module |
| `FINDINGS.md` | audit findings F1… with severity, evidence, fix spec, regression test; list of things checked and correct | before fixing anything / when a number looks off |
| `repro/` | `F<n>_<slug>.py` minimal reproductions (+ `.out` captured output) | to confirm a finding or verify a fix |
| `generated/API_INDEX.md` | every module/class/function: signature, file:line, summary | instead of opening files to find a symbol |
| `generated/CALL_GRAPH.md` | package-internal callers/callees (`~` = heuristic edge) | impact analysis before a change |
| `generated/IMPORTS.md` | import graph, subpackage mermaid, test-coverage map, external deps | layering / "which tests cover X" |
| `generated/manifest.json` | source hashes + fingerprint | used by `gen_index.py --check` |
| `tools/gen_index.py` | the generator (stdlib only, never imports mdwater) | `python docs/tools/gen_index.py [--check|--quiet]` |

Curated files carry a "verified against <commit>, <date>" first line; `generated/` is
rebuilt by the tool and must not be hand-edited. If `gen_index.py --check` lists changed
files, the curated statements about those files may be stale — re-verify before relying on them.
