"""EFFECTIVE_MEDIUM_HOMOGENIZATION: mixing rules, rigorous bounds, JCA equivalent fluid, layered thermal media."""

from __future__ import annotations

import cmath
import math

RHO_AIR, C_AIR, ETA_AIR, GAMMA, P0, PR = 1.204, 343.0, 1.81e-5, 1.4, 101325.0, 0.71


def maxwell_garnett(eps_i: complex, eps_h: complex, f: float) -> complex:
    d = eps_i - eps_h
    return eps_h * (eps_i + 2 * eps_h + 2 * f * d) / (eps_i + 2 * eps_h - f * d)


def bruggeman_roots(e1: complex, e2: complex, f1: float) -> tuple[complex, complex]:
    b = (3 * f1 - 1) * e1 + (2 - 3 * f1) * e2
    s = cmath.sqrt(b * b + 8 * e1 * e2)
    return (b + s) / 4, (b - s) / 4


def bruggeman(e1: complex, e2: complex, f1: float) -> complex:
    """The passive root (Im >= 0) with the larger real part."""
    p, m = bruggeman_roots(e1, e2, f1)
    passive = [z for z in (p, m) if z.imag >= -1e-12]
    return max(passive or [p, m], key=lambda z: z.real)


def bruggeman_is_ambiguous(e1: complex, e2: complex, f1: float) -> bool:
    """Both branches passive with positive real part: a unique effective medium is not enclosed."""
    return all(z.imag >= -1e-12 and z.real > 0 for z in bruggeman_roots(e1, e2, f1))


def wiener_bounds(e1: float, e2: float, f1: float) -> tuple[float, float]:
    lo = 1.0 / (f1 / e1 + (1 - f1) / e2)
    return lo, f1 * e1 + (1 - f1) * e2


def bergman_milton_arcs(e1: complex, e2: complex, f1: float, n: int = 64) -> list[complex]:
    """Closed boundary of the Bergman-Milton region for an isotropic two-phase composite (3D).

    Spectral form eps = e2 (1 - F(s)), s = e2/(e2 - e1), with sum of residues f1 and first moment f1 f2 / 3.
    """
    f2 = 1 - f1
    if e1 == e2:
        return [e1]
    s = e2 / (e2 - e1)
    moment = f1 * f2 / 3
    out: list[complex] = []
    for i in range(n + 1):  # one pole fixed at 0
        z1 = f2 / 3 + (1 - f2 / 3) * i / n
        a1 = moment / z1
        out.append(e2 * (1 - ((f1 - a1) / s + a1 / (s - z1))))
    for i in range(n + 1):  # one pole fixed at 1
        a0 = moment * (n - i) / n
        rest = f1 - a0
        z1 = (moment - a0) / rest
        out.append(e2 * (1 - (a0 / (s - 1) + rest / (s - z1))))
    return out


def point_in_polygon(z: complex, poly: list[complex], tol: float = 1e-9) -> bool:
    inside = False
    for a, b in zip(poly, poly[1:] + poly[:1]):
        ab = b - a
        if abs(ab) > 0:
            t = max(0.0, min(1.0, ((z - a) * ab.conjugate()).real / abs(ab) ** 2))
            if abs(z - a - t * ab) <= tol:
                return True
        if (a.imag > z.imag) != (b.imag > z.imag):
            x = a.real + (z.imag - a.imag) / (b.imag - a.imag) * (b.real - a.real)
            if z.real < x:
                inside = not inside
    return inside


def young(k: float, g: float) -> float:
    return 0.0 if 3 * k + g <= 0 else 9 * k * g / (3 * k + g)


def bulk_shear(e: float, nu: float) -> tuple[float, float]:
    return e / (3 * (1 - 2 * nu)), e / (2 * (1 + nu))


def hashin_shtrikman(k1: float, g1: float, k2: float, g2: float, f: float) -> dict[str, float]:
    """3D bounds; phase 1 (volume fraction f) is the stiffer one, phase 2 may be void."""
    void = k2 == 0 and g2 == 0
    if void:
        k_hi = 4 * g1 * k1 * f / (4 * g1 + 3 * k1 * (1 - f))
        a = 9 * k1 + 8 * g1
        g_hi = f * g1 * a / (a + 6 * (1 - f) * (k1 + 2 * g1))
        k_lo = g_lo = 0.0
    else:
        k_hi = k1 + (1 - f) / (1 / (k2 - k1) + 3 * f / (3 * k1 + 4 * g1))
        g_hi = g1 + (1 - f) / (1 / (g2 - g1) + 6 * f * (k1 + 2 * g1) / (5 * g1 * (3 * k1 + 4 * g1)))
        fb = 1 - f
        k_lo = k2 + f / (1 / (k1 - k2) + 3 * fb / (3 * k2 + 4 * g2))
        g_lo = g2 + f / (1 / (g1 - g2) + 6 * fb * (k2 + 2 * g2) / (5 * g2 * (3 * k2 + 4 * g2)))
    return {"K_lo": k_lo, "K_hi": k_hi, "G_lo": g_lo, "G_hi": g_hi, "E_lo": young(k_lo, g_lo), "E_hi": young(k_hi, g_hi)}


def planar_bounds(e_solid: float, nu_solid: float, f: float) -> dict[str, float]:
    """2D (plane-stress) Hashin-Shtrikman upper bounds for a void-solid planar composite."""
    k = e_solid / (2 * (1 - nu_solid))
    g = e_solid / (2 * (1 + nu_solid))
    k_hi = f * k * g / ((1 - f) * k + g)
    g_hi = f * k * g / ((2 - f) * k + 2 * (1 - f) * g)
    return {"K_hi": k_hi, "G_hi": g_hi, "E_hi": 4 * k_hi * g_hi / (k_hi + g_hi)}


def clm_shift(k: float, g: float, lam: float) -> tuple[float, float]:
    """Cherkaev-Lurie-Milton planar shift: 1/K' = 1/K - lam, 1/G' = 1/G + lam."""
    return 1 / (1 / k - lam), 1 / (1 / g + lam)


def jca(porosity: float, sigma: float, alpha_inf: float, lv_m: float, lt_m: float, freq_hz: float) -> tuple[complex, complex]:
    """Johnson-Champoux-Allard effective density and bulk modulus, exp(+iwt) convention."""
    w = 2 * math.pi * freq_hz
    visc = cmath.sqrt(1 + 4j * alpha_inf**2 * ETA_AIR * RHO_AIR * w / (sigma**2 * lv_m**2 * porosity**2))
    rho = alpha_inf * RHO_AIR / porosity * (1 + sigma * porosity / (1j * w * RHO_AIR * alpha_inf) * visc)
    therm = cmath.sqrt(1 + 1j * RHO_AIR * w * PR * lt_m**2 / (16 * ETA_AIR))
    inner = 1 - 8j * ETA_AIR / (lt_m**2 * PR * w * RHO_AIR) * therm
    bulk = (GAMMA * P0 / porosity) / (GAMMA - (GAMMA - 1) / inner)
    return rho, bulk


def jca_layer_constants(rec: dict[str, float], freq_hz: float) -> tuple[complex, complex]:
    """(eta, k) for the exp(-iwt) S-matrix: conjugates of the JCA characteristic admittance and wavenumber."""
    rho, bulk = jca(rec["porosity"], rec["sigma"], rec["alpha_inf"], rec["lambda_um"] * 1e-6, rec["lambda_p_um"] * 1e-6, freq_hz)
    zc = cmath.sqrt(rho * bulk)
    kc = 2 * math.pi * freq_hz * cmath.sqrt(rho / bulk)
    return 1 / zc.conjugate(), kc.conjugate()


def laminate_conductivity(conductivities: list[float], fractions: list[float]) -> tuple[float, float]:
    """(k_parallel, k_perpendicular) of a fine planar laminate."""
    total = sum(fractions)
    f = [x / total for x in fractions]
    return sum(a * b for a, b in zip(f, conductivities)), 1.0 / sum(a / b for a, b in zip(f, conductivities))


def drude_lorentz(omega: float, eps_inf: float, oscillators: list[tuple[float, float, float]]) -> complex:
    """eps(w) = eps_inf + sum f/(w0^2 - w^2 - i gamma w); gamma < 0 is an active (non-passive) fit."""
    return eps_inf + sum(f / (w0**2 - omega**2 - 1j * gamma * omega) for f, w0, gamma in oscillators)
