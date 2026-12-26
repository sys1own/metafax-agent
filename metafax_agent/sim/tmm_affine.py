"""Balanced-tree Redheffer S-matrix with Hansen-Rump centered affine arithmetic (Python reference).

This mirrors sim/rust_runtime operation for operation so the 32-point parity gate compares two independent
builds of the same enclosure; point values are additionally cross-checked against a characteristic-matrix
oracle that shares no code with the S-matrix.

Units: layer phase = k * nu * d. Optics uses k = 2*pi*n*cos(theta), nu = 1/wavelength_nm, d in nm.
Acoustics uses k = conj(k_JCA) in 1/m, nu = 1, d in m, and admittance eta = 1/conj(Zc).
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass, replace

WAVE_SPLITS = 3
MAX_BOXES = 20_000
DEEP_LAYERS = 24
"""Above this many layers the Taylor model is slow and loose, so a lossless stack is proved by `polar_bounds`."""
POLAR_SPLITS = 10
POLAR_PAD = 1e-12
TAU = 2 * math.pi


@dataclass(frozen=True)
class Layer:
    eta: complex
    k: complex
    d: float
    h: float = 0.0
    sigma: float = 0.0


@dataclass(frozen=True)
class Stack:
    eta0: complex
    eta_s: complex
    layers: tuple[Layer, ...]

    @property
    def t_factor(self) -> float:
        return complex(self.eta_s).real / complex(self.eta0).real

    def encode(self) -> str:
        """Token form of the stack for the native line protocol."""
        out = [str(len(self.layers))]
        for z in (complex(self.eta0), complex(self.eta_s)):
            out += [repr(z.real), repr(z.imag)]
        for lay in self.layers:
            eta, k = complex(lay.eta), complex(lay.k)
            out += [repr(float(v)) for v in (eta.real, eta.imag, k.real, k.imag, lay.d, lay.h, lay.sigma)]
        return " ".join(out)


class Straddle(Exception):
    """A denominator enclosure contains zero."""


def _tri(n: int, i: int, j: int) -> int:
    return i * n - i * (i + 1) // 2 + j


class Point:
    __slots__ = ("c",)

    def __init__(self, c: complex) -> None:
        self.c = complex(c)

    @classmethod
    def constant(cls, nsym: int, c: complex) -> Point:
        return cls(c)

    def add(self, o: Point) -> Point:
        return Point(self.c + o.c)

    def mul(self, o: Point) -> Point:
        return Point(self.c * o.c)

    def scale(self, k: complex) -> Point:
        return Point(self.c * k)

    def plus_one(self) -> Point:
        return Point(self.c + 1)

    def div(self, d: Point) -> Point:
        if d.c == 0:
            raise Straddle
        return Point(self.c / d.c)

    @classmethod
    def expi(cls, nsym: int, phase0: complex, linear: list, cross: tuple | None) -> Point:
        return cls(cmath.exp(1j * phase0))

    def widen(self, radius: float) -> Point:
        return self

    def power(self) -> tuple[float, float, list[float]]:
        p = self.c.real**2 + self.c.imag**2
        return p, p, []


def _sum_abs(v: list[complex]) -> float:
    return sum(map(abs, v))


class Affine:
    """c + sum a_i eps_i + disk(r)."""

    __slots__ = ("c", "a", "r")

    def __init__(self, c: complex, a: list[complex], r: float = 0.0) -> None:
        self.c, self.a, self.r = c, a, r

    @classmethod
    def constant(cls, nsym: int, c: complex) -> Affine:
        return cls(complex(c), [0j] * nsym)

    def rad(self) -> float:
        return _sum_abs(self.a) + self.r

    def add(self, o: Affine) -> Affine:
        return Affine(self.c + o.c, [x + y for x, y in zip(self.a, o.a)], self.r + o.r)

    def mul(self, o: Affine) -> Affine:
        a = [x * o.c + y * self.c for x, y in zip(self.a, o.a)]
        sa, oa = _sum_abs(self.a), _sum_abs(o.a)
        shift, diag = 0j, 0.0
        for x, y in zip(self.a, o.a):
            p = x * y
            shift += p * 0.5
            diag += abs(p)
        r = abs(self.c) * o.r + abs(o.c) * self.r + sa * oa - diag / 2 + self.r * oa + o.r * sa + self.r * o.r
        return Affine(self.c * o.c + shift, a, r)

    def scale(self, k: complex) -> Affine:
        return Affine(self.c * k, [x * k for x in self.a], self.r * abs(k))

    def plus_one(self) -> Affine:
        return Affine(self.c + 1, list(self.a), self.r)

    def div(self, d: Affine) -> Affine:
        """Hansen-Rump centered division: u/d = q0 + (u - q0 d)/d."""
        drad = d.rad()
        mig = abs(d.c) - drad
        if mig <= 0:
            raise Straddle
        q0 = self.c / d.c
        e = self.add(d.scale(-q0))
        lin = e.scale(1 / d.c)
        rem = (abs(e.c) + e.rad()) * drad / (mig * abs(d.c))
        return Affine(q0 + lin.c, lin.a, lin.r + rem)

    @classmethod
    def expi(cls, nsym: int, phase0: complex, linear: list, cross: tuple | None) -> Affine:
        out = cls.constant(nsym, 1)
        for k, t in linear:
            f = cls.constant(nsym, 1)
            t = complex(t)
            if t.imag == 0:
                x = abs(t.real)
                if x <= math.pi:
                    h = (1 - math.cos(t.real)) / 2
                    f.c = complex(1 - h)
                    f.a[k] = complex(0, t.real)
                    f.r = math.hypot(h, x - math.sin(x))
                else:
                    f.c, f.r = 0j, 1.0
            else:
                z = 1j * t
                f.a[k] = z
                f.r = abs(z) ** 2 / 2 * math.exp(abs(z))
            out = out.mul(f)
        if cross is not None:
            f = cls.constant(nsym, 1)
            f.r = abs(cross[2]) * math.exp(abs(cross[2]))
            out = out.mul(f)
        return out.scale(cmath.exp(1j * phase0))

    def widen(self, radius: float) -> Affine:
        return Affine(self.c, list(self.a), self.r + radius)

    def power(self) -> tuple[float, float, list[float]]:
        aa = _sum_abs(self.a)
        sens = [2 * (self.c.conjugate() * v).real for v in self.a]
        lin = sum(map(abs, sens))
        m = abs(self.c)
        lo = m * m - lin - 2 * self.r * (m + aa)
        hi = m * m + lin + aa * aa + 2 * self.r * (m + aa) + self.r * self.r
        circle_lo = max(m - aa - self.r, 0.0)
        circle_hi = m + aa + self.r
        return max(lo, circle_lo**2), min(hi, circle_hi**2), sens


class Taylor:
    """Second-order Taylor model: c + l.eps + eps.q.eps + disk(r)."""

    __slots__ = ("c", "l", "q", "r")

    def __init__(self, c: complex, lin: list[complex], q: list[complex], r: float = 0.0) -> None:
        self.c, self.l, self.q, self.r = c, lin, q, r

    @classmethod
    def constant(cls, nsym: int, c: complex) -> Taylor:
        return cls(complex(c), [0j] * nsym, [0j] * (nsym * (nsym + 1) // 2))

    def rad(self) -> float:
        return _sum_abs(self.l) + _sum_abs(self.q) + self.r

    def add(self, o: Taylor) -> Taylor:
        return Taylor(self.c + o.c, [x + y for x, y in zip(self.l, o.l)], [x + y for x, y in zip(self.q, o.q)], self.r + o.r)

    def mul(self, o: Taylor) -> Taylor:
        n = len(self.l)
        lin = [x * o.c + y * self.c for x, y in zip(self.l, o.l)]
        q = [x * o.c + y * self.c for x, y in zip(self.q, o.q)]
        right = [(j, b) for j, b in enumerate(o.l) if b]
        for i, a in enumerate(self.l):
            if not a:
                continue
            for j, b in right:
                k = _tri(n, i, j) if i <= j else _tri(n, j, i)
                q[k] += a * b
        sl, ol, sq, oq = _sum_abs(self.l), _sum_abs(o.l), _sum_abs(self.q), _sum_abs(o.q)
        r = (
            abs(self.c) * o.r + abs(o.c) * self.r + sl * oq + ol * sq + sq * oq + self.r * (ol + oq)
            + o.r * (sl + sq) + self.r * o.r
        )
        return Taylor(self.c * o.c, lin, q, r)

    def scale(self, k: complex) -> Taylor:
        return Taylor(self.c * k, [x * k for x in self.l], [x * k for x in self.q], self.r * abs(k))

    def plus_one(self) -> Taylor:
        return Taylor(self.c + 1, list(self.l), list(self.q), self.r)

    def div(self, d: Taylor) -> Taylor:
        """Centered division: 1/d = (1/dc)(1 - x + x^2 - x^3/(1+x)), x = (d - dc)/dc."""
        if abs(d.c) - d.rad() <= 0:
            raise Straddle
        x = d.scale(1 / d.c)
        x.c = 0j
        xm = x.rad()
        inv = Taylor.constant(len(d.l), 1).add(x.scale(-1)).add(x.mul(x)).scale(1 / d.c)
        inv.r += xm**3 / (1 - xm) / abs(d.c)
        return self.mul(inv)

    @classmethod
    def expi(cls, nsym: int, phase0: complex, linear: list, cross: tuple | None) -> Taylor:
        out = cls.constant(nsym, 1)
        for k, t in linear:
            f = cls.constant(nsym, 1)
            t = complex(t)
            z = 1j * t
            f.l[k] = z
            f.q[_tri(nsym, k, k)] = z * z * 0.5
            x = abs(z)
            f.r = x**3 / 6 * (1.0 if t.imag == 0 else math.exp(x))
            out = out.mul(f)
        if cross is not None:
            j, w, t = cross
            f = cls.constant(nsym, 1)
            f.q[_tri(nsym, min(j, w), max(j, w))] = 1j * t
            x = abs(t)
            f.r = x * x / 2 * math.exp(x)
            out = out.mul(f)
        return out.scale(cmath.exp(1j * phase0))

    def widen(self, radius: float) -> Taylor:
        return Taylor(self.c, list(self.l), list(self.q), self.r + radius)

    def power(self) -> tuple[float, float, list[float]]:
        n = len(self.l)
        conj = Taylor(self.c.conjugate(), [v.conjugate() for v in self.l], [v.conjugate() for v in self.q], self.r)
        p = self.mul(conj)
        sens = [v.real for v in p.l]
        lo = hi = p.c.real
        for v in sens:
            lo -= abs(v)
            hi += abs(v)
        for i in range(n):
            for j in range(i, n):
                v = p.q[_tri(n, i, j)].real
                if i == j:
                    lo += min(v, 0.0)
                    hi += max(v, 0.0)
                else:
                    lo -= abs(v)
                    hi += abs(v)
        m, rad = abs(self.c), self.rad()
        circle_lo = max(m - rad, 0.0)
        return max(lo - p.r, circle_lo**2), min(hi + p.r, (m + rad) ** 2), sens


def _star(p: tuple, q: tuple) -> tuple:
    a11, a12, a21, a22 = p
    b11, b12, b21, b22 = q
    d = a22.mul(b11).scale(-1).plus_one()
    x = a21.div(d)
    y = b12.div(d)
    return (a11.add(a12.mul(b11).mul(x)), a12.mul(y), b21.mul(x), b22.add(b21.mul(a22).mul(y)))


def _tree(els: list[tuple]) -> tuple:
    if len(els) == 1:
        return els[0]
    m = len(els) // 2
    return _star(_tree(els[:m]), _tree(els[m:]))


def interface(a: complex, b: complex, ka: complex, kb: complex, sigma: float, nu0: float, dnu: float) -> tuple:
    """(r, t_forward, t_backward, widening) with Debye-Waller roughness damping.

    Only reflection is damped: the specular S-matrix then stays a contraction (power lost to diffuse scatter).
    """
    r = (a - b) / (a + b)
    tab = a * 2 / (a + b)
    tba = b * 2 / (a + b)
    widen = 0.0
    if sigma > 0:
        def f(nu: float) -> complex:
            return cmath.exp(ka * kb * (-2 * sigma * sigma * nu * nu))

        widen = abs(r) * max(abs(f(nu0 - dnu) - f(nu0)), abs(f(nu0 + dnu) - f(nu0)))
        r *= f(nu0)
    return r, tab, tba, widen


def solve(kind: type, st: Stack, nu0: float, dnu: float = 0.0) -> tuple:
    """Global (S11, S12, S21, S22) as enclosures of the chosen kind."""
    n = len(st.layers)
    nsym, w = n + 1, n
    first_eta = st.layers[0].eta if n else st.eta_s
    first_k = st.layers[0].k if n else 0j
    r, tab, tba, wd = interface(st.eta0, first_eta, first_k, first_k, 0.0, nu0, dnu)

    def c(v: complex):
        return kind.constant(nsym, v)

    els = [(c(r).widen(wd), c(tba), c(tab), c(-r).widen(wd))]
    for j, lay in enumerate(st.layers):
        nxt = st.layers[j + 1] if j + 1 < n else None
        next_eta, next_k = (nxt.eta, nxt.k) if nxt else (st.eta_s, lay.k)
        linear = []
        if lay.h > 0:
            linear.append((j, lay.k * (lay.h * nu0)))
        if dnu > 0:
            linear.append((w, lay.k * (lay.d * dnu)))
        cross = (j, w, lay.k * (lay.h * dnu)) if lay.h > 0 and dnu > 0 else None
        p = kind.expi(nsym, lay.k * (lay.d * nu0), linear, cross)
        r, tab, tba, wd = interface(lay.eta, next_eta, lay.k, next_k, lay.sigma, nu0, dnu)
        rr = c(r).widen(wd)
        # S_prop(j) * S_int(j, j+1) fused analytically: no division because S22 of propagation is zero
        els.append((p.mul(p).mul(rr), p.scale(tba), p.scale(tab), rr.scale(-1)))
    return _tree(els)


def smatrix_rt(st: Stack, nu: float) -> tuple[float, float]:
    """Point (R, T) from the S-matrix."""
    s = solve(Point, replace(st, layers=tuple(replace(x, h=0.0) for x in st.layers)), nu)
    return s[0].power()[0], s[2].power()[0] * st.t_factor


def oracle_rt(st: Stack, nu: float, offsets: tuple[float, ...] | list[float] = ()) -> tuple[float, float]:
    """Independent point oracle: characteristic matrix (transfer matrix when rough interfaces exist)."""
    ds = [lay.d + (offsets[i] if offsets else 0.0) for i, lay in enumerate(st.layers)]
    eta0, eta_s = complex(st.eta0), complex(st.eta_s)
    if all(lay.sigma == 0 for lay in st.layers):
        m00, m01, m10, m11 = 1 + 0j, 0j, 0j, 1 + 0j
        for lay, d in zip(st.layers, ds):
            phi = lay.k * nu * d
            cs, sn = cmath.cos(phi), cmath.sin(phi)
            l00, l01, l10, l11 = cs, -1j * sn / lay.eta, -1j * lay.eta * sn, cs
            m00, m01, m10, m11 = (
                m00 * l00 + m01 * l10, m00 * l01 + m01 * l11,
                m10 * l00 + m11 * l10, m10 * l01 + m11 * l11,
            )
        b, c = m00 + m01 * eta_s, m10 + m11 * eta_s
        den = eta0 * b + c
        return abs((eta0 * b - c) / den) ** 2, abs(2 * eta0 / den) ** 2 * st.t_factor
    etas = [eta0] + [lay.eta for lay in st.layers] + [eta_s]
    ks = [0j] + [lay.k for lay in st.layers] + [0j]
    n = len(st.layers)
    if n:
        ks[0], ks[-1] = ks[1], ks[-2]
    m = [[1 + 0j, 0j], [0j, 1 + 0j]]

    def mm(x: list, y: list) -> list:
        return [[sum(x[i][t] * y[t][j] for t in range(2)) for j in range(2)] for i in range(2)]

    for j in range(n + 1):
        sigma = st.layers[j - 1].sigma if j else 0.0
        r, tab, tba, _ = interface(etas[j], etas[j + 1], ks[j], ks[j + 1], sigma, nu, 0.0)
        m = mm(m, [[1 / tab, r / tab], [r / tab, (tab * tba + r * r) / tab]])
        if j < n:
            phi = st.layers[j].k * nu * ds[j]
            m = mm(m, [[cmath.exp(-1j * phi), 0j], [0j, cmath.exp(1j * phi)]])
    return abs(m[1][0] / m[0][0]) ** 2, abs(1 / m[0][0]) ** 2 * st.t_factor


def polar_applicable(st: Stack) -> bool:
    """Real indices, real phases and smooth interfaces: every reflection coefficient is then real."""
    eta0, eta_s = complex(st.eta0), complex(st.eta_s)
    if eta0.imag or eta_s.imag or eta0.real <= 0 or eta_s.real < 0:
        return False
    for lay in st.layers:
        eta, k = complex(lay.eta), complex(lay.k)
        if eta.imag or k.imag or eta.real <= 0 or k.real <= 0 or lay.sigma:
            return False
    return True


def _wrap(angle: float) -> float:
    return angle - TAU * math.floor(angle / TAU + 0.5)


def _holds(lo: float, hi: float, point: float) -> bool:
    """Is some `point + 2 pi k` inside [lo, hi]?"""
    return point + TAU * math.ceil((lo - point) / TAU) <= hi


def _mobius(a: float, b: float, mid: float, half: float, r: float) -> tuple[float, float, float, float]:
    """Image of the annular sector |z| in [a, b], arg z in mid +- half under w = (r + z) / (1 + r z), real |r| <= 1.

    The modulus range is exact. The argument is harmonic on the sector, so its range is reached at the corners and at
    the stationary points of the two arcs (it is monotone along the radial edges).
    """
    s = abs(r)
    if s < 1e-15:
        return a, b, mid, half
    full = half >= math.pi
    lo, hi = mid - half, mid + half
    cmax = 1.0 if full or _holds(lo, hi, 0.0) else max(math.cos(lo), math.cos(hi))
    cmin = -1.0 if full or _holds(lo, hi, math.pi) else min(math.cos(lo), math.cos(hi))
    low, high = (r * cmin, r * cmax) if r >= 0 else (r * cmax, r * cmin)

    def square(rho: float, rc: float) -> float:
        den = 1 + r * r * rho * rho + 2 * rho * rc
        return (r * r + rho * rho + 2 * rho * rc) / den if den > 0 else 1.0

    values = [square(a, low), square(b, low)]
    if low < 0:  # |w| first falls, then rises, as |z| grows
        t = -low
        turn = (1 + r * r - math.sqrt(max((1 + r * r) ** 2 - 4 * t * t, 0.0))) / (2 * t)
        if a < turn < b:
            values.append(square(turn, low))
    new_a = max(math.sqrt(max(min(values), 0.0)) - POLAR_PAD, 0.0)
    new_b = min(math.sqrt(max(square(a, high), square(b, high), 0.0)) + POLAR_PAD, 1.0)

    base = 0.0 if r > 0 else math.pi
    psi = _wrap(mid - base)
    small = b < s  # |z| < |r|: the argument of r + z stays near that of r for every arg z
    inside = not full and psi - half > -math.pi and psi + half < math.pi  # z cannot point towards -r
    if not (small or inside or (a > s and not full)):
        return new_a, new_b, 0.0, math.pi
    if small and full:
        first, last = base - math.pi, base + math.pi
    elif inside:
        first, last = psi - half + base, psi + half + base
    else:
        first, last = lo, hi
    inside = inside or small
    args = []
    for rho in (a, b):
        angles = [first, last]
        den = r * (1 + rho * rho)
        turn = -rho * (1 + r * r) / den if den != 0 else 2.0
        if -1 <= turn <= 1:
            for root in (math.acos(turn), -math.acos(turn)):
                at = root + TAU * math.ceil((first - root) / TAU)
                if at <= last:
                    angles.append(at)
        for theta in angles:
            if inside:
                p = theta - base
                top = base + math.atan2(rho / s * math.sin(p), 1 + rho / s * math.cos(p))
            else:
                top = theta + math.atan2(-r / rho * math.sin(theta), 1 + r / rho * math.cos(theta))
            args.append(top - math.atan2(r * rho * math.sin(theta), 1 + r * rho * math.cos(theta)))
    low_arg, high_arg = min(args), max(args)
    return new_a, new_b, _wrap((low_arg + high_arg) / 2), (high_arg - low_arg) / 2 + POLAR_PAD


def polar_bounds(st: Stack, nu_lo: float, nu_hi: float) -> tuple[float, float]:
    """Rigorous range of R over the wavenumber interval and the thickness box of a lossless stack.

    The input reflection coefficient is carried from the substrate up as modulus and argument intervals. Each layer
    thickness enters exactly once, so depth does not compound the dependency error.
    """
    etas = [complex(st.eta0).real] + [complex(x.eta).real for x in st.layers] + [complex(st.eta_s).real]
    n = len(st.layers)
    r = (etas[n] - etas[n + 1]) / (etas[n] + etas[n + 1])
    a = b = abs(r)
    mid, half = (0.0 if r >= 0 else math.pi), 0.0
    for j in range(n, 0, -1):
        lay = st.layers[j - 1]
        k = complex(lay.k).real
        thin, thick = 2 * k * (lay.d - lay.h), 2 * k * (lay.d + lay.h)
        # bilinear in (nu, d), so the corners bound it; a box wider than a very thin layer may dip below zero
        low, high = min(thin * nu_lo, thin * nu_hi), max(thick * nu_lo, thick * nu_hi)
        mid = _wrap(mid + (low + high) / 2)
        half += (high - low) / 2
        a, b, mid, half = _mobius(a, b, mid, half, (etas[j - 1] - etas[j]) / (etas[j - 1] + etas[j]))
    return a * a, b * b


@dataclass(frozen=True)
class Bounds:
    r: tuple[float, float]
    t: tuple[float, float]
    sens: list[float]


def enclose(kind: type, st: Stack, nu0: float, dnu: float = 0.0, prop: str = "R") -> Bounds:
    """Raw (unclipped) enclosure of R and T over the tolerance box; raises Straddle on a singular denominator."""
    s = solve(kind, st, nu0, dnu)
    rlo, rhi, rs = s[0].power()
    tlo, thi, ts = s[2].power()
    k = st.t_factor
    n = len(st.layers)
    if prop == "R":
        sens = rs[:n]
    elif prop == "T":
        sens = [v * k for v in ts[:n]]
    else:
        sens = [-(a + b * k) for a, b in zip(rs[:n], ts[:n])]
    return Bounds((rlo, rhi), (tlo * k, thi * k), sens)


def clip_property(prop: str, b: Bounds) -> tuple[float, float]:
    """Intersect an enclosure with the passivity range of a passive stack."""
    if prop == "R":
        return max(b.r[0], 0.0), min(b.r[1], 1.0)
    if prop == "T":
        return max(b.t[0], 0.0), min(b.t[1], 1.0)
    return max(1 - min(b.r[1], 1) - min(b.t[1], 1), 0.0), min(1 - max(b.r[0], 0) - max(b.t[0], 0), 1.0)


@dataclass(frozen=True)
class CertResult:
    status: str
    """CERTIFIED | REFUTED (concrete counterexample) | INCONCLUSIVE"""
    bound: float
    nominal_worst: float
    depth_used: int
    boxes: int
    ce_nu: float
    ce_value: float
    ce_offsets: tuple[float, ...]
    sens: tuple[float, ...]


def certify(
    st: Stack, nu_lo: float, nu_hi: float, nsub: int, prop: str, at_least: bool, threshold: float, max_depth: int = 2
) -> CertResult:
    """Certify `prop` against `threshold` over the whole band and thickness box, or return a counterexample."""
    n = len(st.layers)
    zero = [0.0] * n

    def margin(v: float) -> float:
        return v - threshold if at_least else threshold - v

    def value(nu: float, off: list[float]) -> float:
        r, t = smatrix_rt_offsets(st, nu, off)
        return r if prop == "R" else t if prop == "T" else 1 - r - t

    ce_nu, ce_value, ce_off, ce_sens = nu_lo, math.nan, list(zero), list(zero)
    lossless = polar_applicable(st)
    deep = n > DEEP_LAYERS
    nominal_worst, worst_nom_m, worst_m = math.inf, math.inf, math.inf
    samples = 4 * max(nsub, 1) if nu_hi > nu_lo else 0
    for s in range(samples + 1):
        nu = nu_lo if samples == 0 else nu_lo + (nu_hi - nu_lo) * s / samples
        v = value(nu, zero)
        if margin(v) < worst_nom_m:
            worst_nom_m, nominal_worst = margin(v), v
        if deep:  # central differences over the tolerance box: the same first-order sensitivities, far cheaper
            sens = []
            for i, lay in enumerate(st.layers):
                trial = list(zero)
                if lay.h == 0:
                    sens.append(0.0)
                    continue
                trial[i] = lay.h
                up = value(nu, trial)
                trial[i] = -lay.h
                sens.append((up - value(nu, trial)) / 2)
        else:
            try:
                sens = enclose(Taylor, st, nu, 0.0, prop).sens
            except Straddle:
                continue
        sign = -1.0 if at_least else 1.0
        off = [0.0 if g == 0 else sign * math.copysign(1.0, g) * lay.h for lay, g in zip(st.layers, sens)]
        for trial in (list(off), list(zero)):
            val = value(nu, trial)
            if margin(val) < worst_m:
                worst_m, ce_nu, ce_value, ce_off, ce_sens = margin(val), nu, val, trial, list(sens)
        if margin(ce_value) < 0.05:
            for i in range(n):
                if st.layers[i].h == 0:
                    continue
                for cand in (-st.layers[i].h, st.layers[i].h):
                    keep = off[i]
                    off[i] = cand
                    val = value(nu, off)
                    if margin(val) < worst_m:
                        worst_m, ce_nu, ce_value, ce_off = margin(val), nu, val, list(off)
                    else:
                        off[i] = keep
    if worst_m < 0:
        return CertResult("REFUTED", math.nan, nominal_worst, 0, 0, ce_nu, ce_value, tuple(ce_off), tuple(ce_sens))

    stats = {"boxes": 0, "depth": 0, "margin": math.inf}

    def prove(lo: float, hi: float, box: list[tuple[float, float]], wave: int, depth: int) -> bool:
        sub = replace(st, layers=tuple(replace(x, d=x.d + c, h=h) for x, (c, h) in zip(st.layers, box)))
        stats["boxes"] += 1
        if stats["boxes"] > MAX_BOXES:
            return False
        nu0, dnu = (lo + hi) / 2, (hi - lo) / 2
        order = [i for i, x in enumerate(sub.layers) if x.h > 0]
        try:
            b = enclose(Taylor, sub, nu0, dnu, prop)
            plo, phi = clip_property(prop, b)
            m = margin(plo if at_least else phi)
            if m >= 0:
                stats["margin"] = min(stats["margin"], m)
                stats["depth"] = max(stats["depth"], depth)
                return True
            order.sort(key=lambda i: -abs(b.sens[i]))
        except Straddle:
            pass
        if dnu > 0 and wave < WAVE_SPLITS:
            return prove(lo, nu0, box, wave + 1, depth) and prove(nu0, hi, box, wave + 1, depth)
        if depth >= max_depth or not order:
            return False
        top = order[:2]
        for mask in range(1 << len(top)):
            child = list(box)
            for bit, i in enumerate(top):
                half = child[i][1] / 2
                child[i] = (child[i][0] + (half if mask & (1 << bit) else -half), half)
            if not prove(lo, hi, child, wave, depth + 1):
                return False
        return True

    def prove_polar(lo: float, hi: float, split: int) -> bool:
        stats["boxes"] += 1
        if stats["boxes"] > MAX_BOXES:
            return False
        rlo, rhi = polar_bounds(st, lo, hi)
        r, t = (rlo, rhi), (1 - rhi, 1 - rlo)
        plo, phi = clip_property(prop, Bounds(r, t, [])) if prop != "A" else (0.0, 0.0)
        m = margin(plo if at_least else phi)
        if m >= 0:
            stats["margin"] = min(stats["margin"], m)
            return True
        if hi > lo and split < POLAR_SPLITS:
            mid = (lo + hi) / 2
            return prove_polar(lo, mid, split + 1) and prove_polar(mid, hi, split + 1)
        return False

    def proven(lo: float, hi: float) -> bool:
        if lossless and deep:
            return prove_polar(lo, hi, 0)
        kept = stats["margin"], stats["depth"]
        if prove(lo, hi, start, 0, 0):
            return True
        if not lossless:
            return False
        stats["margin"], stats["depth"] = kept
        return prove_polar(lo, hi, 0)

    start = [(0.0, lay.h) for lay in st.layers]
    pieces = max(nsub, 1) if nu_hi > nu_lo else 1
    status = "CERTIFIED"
    for s in range(pieces):
        lo = nu_lo + (nu_hi - nu_lo) * s / pieces
        hi = nu_lo + (nu_hi - nu_lo) * (s + 1) / pieces
        if not proven(lo, hi):
            status = "INCONCLUSIVE"
            break
    bound = math.nan
    if status == "CERTIFIED":
        bound = threshold + stats["margin"] if at_least else threshold - stats["margin"]
    return CertResult(status, bound, nominal_worst, stats["depth"], stats["boxes"], ce_nu, ce_value, tuple(ce_off), tuple(ce_sens))


def smatrix_rt_offsets(st: Stack, nu: float, offsets: list[float]) -> tuple[float, float]:
    moved = replace(st, layers=tuple(replace(x, d=x.d + o) for x, o in zip(st.layers, offsets)))
    return smatrix_rt(moved, nu)


def interval_characteristic_width(st: Stack, nu: float) -> tuple[float, float]:
    """Naive rectangular interval arithmetic on the characteristic matrix (Gate N-AFFINE baseline).

    Returns bounds on R; (0, inf) when the denominator box contains zero.
    """

    def iv(a: float, b: float) -> tuple[float, float]:
        return (min(a, b), max(a, b))

    def add(x, y):
        return (x[0] + y[0], x[1] + y[1])

    def neg(x):
        return (-x[1], -x[0])

    def mul(x, y):
        p = [a * b for a in x for b in y]
        return (min(p), max(p))

    def cadd(x, y):
        return (add(x[0], y[0]), add(x[1], y[1]))

    def cmul(x, y):
        return (add(mul(x[0], y[0]), neg(mul(x[1], y[1]))), add(mul(x[0], y[1]), mul(x[1], y[0])))

    def point(z: complex):
        return ((z.real, z.real), (z.imag, z.imag))

    def trig_range(fn, lo: float, hi: float, peak: float) -> tuple[float, float]:
        out = [fn(lo), fn(hi)]
        for base, val in ((peak, 1.0), (peak + math.pi, -1.0)):
            x = base + math.ceil((lo - base) / (2 * math.pi)) * 2 * math.pi
            if x <= hi:
                out.append(val)
        return iv(min(out), max(out))

    one, zero = point(1), point(0)
    m = [[one, zero], [zero, one]]
    for lay in st.layers:
        k = complex(lay.k)
        if k.imag != 0:
            raise ValueError("naive interval baseline supports lossless layers only")
        lo, hi = k.real * nu * (lay.d - lay.h), k.real * nu * (lay.d + lay.h)
        cs = (trig_range(math.cos, lo, hi, 0.0), (0.0, 0.0))
        sn = (trig_range(math.sin, lo, hi, math.pi / 2), (0.0, 0.0))
        el = [[cs, cmul(point(-1j / lay.eta), sn)], [cmul(point(-1j * lay.eta), sn), cs]]
        m = [[cadd(cmul(m[i][0], el[0][j]), cmul(m[i][1], el[1][j])) for j in range(2)] for i in range(2)]
    eta_s, eta0 = point(complex(st.eta_s)), point(complex(st.eta0))
    b = cadd(m[0][0], cmul(m[0][1], eta_s))
    c = cadd(m[1][0], cmul(m[1][1], eta_s))
    num = cadd(cmul(eta0, b), (neg(c[0]), neg(c[1])))
    den = cadd(cmul(eta0, b), c)

    def abs2(z):
        def sq(x):
            lo = 0.0 if x[0] <= 0 <= x[1] else min(x[0] ** 2, x[1] ** 2)
            return lo, max(x[0] ** 2, x[1] ** 2)

        return add(sq(z[0]), sq(z[1]))

    n2, d2 = abs2(num), abs2(den)
    if d2[0] <= 0:
        return 0.0, math.inf
    return n2[0] / d2[1], n2[1] / d2[0]
