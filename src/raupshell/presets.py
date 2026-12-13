"""Approximate W, D, T, S values for familiar shell forms, read off Raup's
(1966) morphospace. They are illustrative, not measurements of species."""

from .model import ShellParams

PRESETS = {
    "ammonite": ShellParams(W=2.0, D=0.35, T=0.0, S=1.0),
    "nautilus": ShellParams(W=3.0, D=0.0, T=0.0, S=1.3),
    "evolute-ammonite": ShellParams(W=1.6, D=0.55, T=0.0, S=0.9),
    "gastropod": ShellParams(W=2.0, D=0.1, T=2.5, S=1.0),
    "turritella": ShellParams(W=1.25, D=0.05, T=7.0, S=1.1, whorls=12),
    "snail": ShellParams(W=2.8, D=0.0, T=1.2, S=1.1),
    "bivalve": ShellParams(W=1000.0, D=0.0, T=0.25, S=0.7, whorls=0.6),
    "brachiopod": ShellParams(W=200.0, D=0.0, T=0.0, S=0.35, whorls=0.55),
    "open-coil": ShellParams(W=1.8, D=0.7, T=0.6, S=1.0),
}


def get_preset(name):
    try:
        return PRESETS[name]
    except KeyError:
        raise KeyError(f"unknown preset {name!r}; choose from {', '.join(PRESETS)}") from None
