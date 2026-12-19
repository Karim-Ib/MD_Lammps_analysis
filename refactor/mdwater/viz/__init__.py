"""Visualisation for mdwater results (``docs/VIZ_SPEC.md``).

- :mod:`mdwater.viz.style` -- the two presets (thesis, slides), colours, label strings
  and the save helper. Importing it does not import matplotlib.
- :mod:`mdwater.viz.plots` -- every 2D figure. Each function takes arrays or
  ``mdwater.observables`` dataclasses and returns ``(fig, ax)``.

Layering: viz depends on observables dataclasses, ``pbc``, ``config`` and ``constants``
only; never on ``trajectory`` or ``io``. Reading files is the drivers' job.
"""
