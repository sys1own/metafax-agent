"""LATTICE_MECHANICS_CLOSURE: analytical truss/shell scaling with Euler-buckling and yield envelopes."""

from __future__ import annotations

import math
from dataclasses import dataclass

DESIGN_STRAIN = 0.01
MIN_BUCKLING_MARGIN = 1.5
MAX_SLENDERNESS = 0.15
"""Strut radius / length above which slender-beam closures are outside their validity range."""
SYMMETRY = {
    "PYRAMIDAL": "DIRECTIONAL",
    "REENTRANT": "DIRECTIONAL",
    "COLUMNAR": "DIRECTIONAL",
    "OCTET": "CUBIC",
    "GYROID_TPMS": "CUBIC",
    "ISOTROPIC_FOAM": "ISOTROPIC",
    "PLANAR_ISOTROPIC": "IN_PLANE_ISOTROPIC",
}
"""Declared elastic symmetry class of every mechanical topology."""


def isotropy_eligible(topology: str, planar: bool = False) -> bool:
    """Whether a topology may answer a lock that requires isotropic stiffness.

    Cubic cells are admitted with a reported regime flag; a directional cell never is, and an in-plane isotropic
    cell answers only a planar lock.
    """
    kind = SYMMETRY.get(topology, "DIRECTIONAL")
    return kind in ("CUBIC", "ISOTROPIC") or (planar and kind == "IN_PLANE_ISOTROPIC")


@dataclass(frozen=True)
class LatticeResult:
    e_rel: float
    buckling_margin: float
    poisson: float
    slenderness: float
    strut_strain_factor: float

    def yield_margin(self, yield_mpa: float, e_gpa: float, design_strain: float = DESIGN_STRAIN) -> float:
        return yield_mpa / (e_gpa * 1000 * design_strain * max(self.strut_strain_factor, 1e-9))


def evaluate_lattice(topology: str, rho: float, inclination_deg: float, design_strain: float = DESIGN_STRAIN) -> LatticeResult:
    w = math.radians(inclination_deg)
    pi = math.pi
    strain_factor = 1.0
    if topology == "PYRAMIDAL":  # Deshpande-Fleck stretch-dominated core
        e = rho * math.sin(w) ** 4
        r_l = math.sqrt(rho / (2 * pi / (math.cos(w) ** 2 * math.sin(w))))
        nu, strain_factor = 0.0, math.sin(w) ** 2
    elif topology == "OCTET":  # Deshpande-Fleck-Ashby
        e, nu = rho / 9, 1 / 3
        r_l = math.sqrt(rho / (6 * math.sqrt(2) * pi))
        strain_factor = 1 / 3
    elif topology == "REENTRANT":  # Gibson-Ashby re-entrant honeycomb, h/l = 2
        th = -math.radians(90 - inclination_deg)
        asp = 2.0
        nu = -abs(math.sin(th) * (asp + math.sin(th)) / math.cos(th) ** 2)
        e = rho**2 * math.cos(th) / max(asp + math.sin(th), 1e-9)
        r_l = math.sqrt(rho / (3 * pi))
    elif topology == "GYROID_TPMS":
        e, nu = 0.38 * rho**1.8 + 0.1 * rho, 0.3
        r_l = rho / 3
    elif topology == "ISOTROPIC_FOAM":  # Gibson-Ashby open cell, bending dominated
        e, nu = rho**2, 0.3
        r_l = math.sqrt(rho / (3 * pi))
    else:
        raise ValueError(f"no lattice closure for topology {topology}")
    return LatticeResult(e, pi**2 * r_l**2 / design_strain, nu, r_l, strain_factor)
