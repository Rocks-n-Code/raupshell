"""Raup's (1966) geometric model of coiled shells.

A shell is the surface swept by a *generating curve* (the aperture outline)
that revolves around a fixed coiling axis while it grows and slides along it.
Raup described every form with four parameters:

W  whorl expansion rate: the factor by which the generating curve grows,
   and moves away from the axis, in one revolution (W > 1).
D  distance of the generating curve from the axis: ratio of the inner
   margin's distance to the outer margin's distance (0 <= D < 1).
   D = 0 means the whorls touch the axis (no umbilicus).
T  translation rate: how far the curve slides along the axis per unit of
   movement away from it. T = 0 gives a planispiral (ammonite, nautilus);
   large T gives a high-spired gastropod.
S  shape of the generating curve: height / width of the elliptical aperture
   (S = 1 is a circle).

Coordinates: the coiling axis is z, the apex points to +z, and the final
aperture's outer margin is 1 unit from the axis (models are scaled on export).

Raup, D. M. (1966). Geometric analysis of shell coiling: general problems.
Journal of Paleontology 40(5), 1178-1190.
"""

from dataclasses import asdict, dataclass, replace
import math

import numpy as np

# Size of the apex relative to the final aperture when ``whorls`` is automatic.
_AUTO_APEX_SCALE = 1e-3
_MAX_AUTO_WHORLS = 12.0


@dataclass(frozen=True)
class ShellParams:
    """Parameters for one shell. Only W, D, T and S are Raup's; the rest
    control how the surface is drawn."""

    W: float = 2.0
    D: float = 0.0
    T: float = 0.0
    S: float = 1.0
    whorls: float = None  # number of revolutions; None picks a sensible value
    dextral: bool = True  # right-handed coiling, like most gastropods
    thickness: float = 0.08  # wall thickness as a fraction of the aperture half-width; 0 = solid

    def __post_init__(self):
        if not self.W > 1:
            raise ValueError("W (whorl expansion rate) must be greater than 1")
        if not 0 <= self.D < 1:
            raise ValueError("D (distance from axis) must be in [0, 1)")
        if not self.S > 0:
            raise ValueError("S (aperture shape) must be positive")
        if self.whorls is not None and not self.whorls > 0:
            raise ValueError("whorls must be positive")
        if not 0 <= self.thickness < 1:
            raise ValueError("thickness must be in [0, 1)")

    @property
    def n_whorls(self):
        """Revolutions drawn: explicit ``whorls``, or enough for the apex to
        shrink to ~1/1000 of the aperture (capped at 12)."""
        if self.whorls is not None:
            return float(self.whorls)
        auto = math.log(1 / _AUTO_APEX_SCALE) / math.log(self.W)
        return min(auto, _MAX_AUTO_WHORLS)

    def with_(self, **changes):
        return replace(self, **changes)

    def to_dict(self):
        return asdict(self)


def generating_curve(params):
    """Semi-axes and centre of the final generating curve.

    Returns (a, b, c): horizontal semi-axis, vertical semi-axis and the
    centre's distance from the axis, with the outer margin at 1, so that
    D = (c - a) / (c + a).
    """
    a = (1 - params.D) / 2
    c = (1 + params.D) / 2
    b = a * params.S
    return a, b, c


def surface_points(params, theta, phi, inset=0.0):
    """Points on the shell surface.

    theta: coiling angle(s) in radians, 0 at the final aperture, negative
        toward the apex.
    phi: angle(s) around the generating curve, 0 at the outer margin.
    inset: shrink the generating curve by this fraction of its size (used
        for the inner wall of a hollow shell).

    theta and phi broadcast together; the result has shape (..., 3).
    """
    theta = np.asarray(theta, dtype=float)
    phi = np.asarray(phi, dtype=float)
    a, b, c = generating_curve(params)
    a, b = a * (1 - inset), b * (1 - inset)

    growth = params.W ** (theta / (2 * np.pi))
    radial = growth * (c + a * np.cos(phi))  # distance from the coiling axis
    # The centre slides down the axis by T per unit it moves away from it,
    # which puts the apex (growth -> 0) at z = 0 and the aperture below it.
    z = growth * (-params.T * c + b * np.sin(phi))
    spin = theta if params.dextral else -theta
    return np.stack([radial * np.cos(spin), radial * np.sin(spin), z], axis=-1)
