"""Scenes for the winter holidays, 24 December to 7 January, each in a technique of its own.
A file is called after its scene and has ``motion``, ``ground``, ``paint`` and perhaps
``finish``, like the files in ``own``; its pendulums are computed in ``ground``."""

from importlib import import_module

NAMES = ("fir", "lights", "jumper", "globe", "koliada", "new_year")

_FILES = {name: import_module("." + name, __name__) for name in NAMES}
MOTION = {name: m.motion for name, m in _FILES.items()}
FESTIVE = {name: (m.ground, m.paint, getattr(m, "finish", None)) for name, m in _FILES.items()}
