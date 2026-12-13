# SPDX-License-Identifier: GPL-3.0-or-later
"""Shells from Raup's (1966) morphospace of coiled shells, exportable as STL."""

from .mesh import Mesh, build_mesh, whorls_overlap
from .model import ShellParams, generating_curve, surface_points
from .presets import PRESETS, get_preset
from .stl import stl_bytes, write_stl

__version__ = "0.1.0"

__all__ = [
    "Mesh", "ShellParams", "PRESETS", "build_mesh", "generating_curve", "get_preset",
    "stl_bytes", "surface_points", "whorls_overlap", "write_stl",
]
