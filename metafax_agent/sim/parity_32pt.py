"""32-point differential gate: native kernel against the independent Python reference.

Point values are compared with the characteristic-matrix oracle (no shared code with the S-matrix); enclosures
and closures with their Python counterparts. Any difference above 1e-11 is an integrity fault (exit 6).
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass

from metafax_agent.schemas.errors import ParityError
from metafax_agent.sim import homogenization as hom
from metafax_agent.sim import runtime_bridge as native
from metafax_agent.sim import tmm_affine as tmm
from metafax_agent.sim.lattice_mechanics import evaluate_lattice
from metafax_agent.storage.sealing import SealTag, seal_jcs

TOLERANCE = 1e-11
MASK = (1 << 64) - 1


class SplitMix64:
    def __init__(self, seed: int) -> None:
        self.state = seed & MASK

    def unit(self) -> float:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return ((z ^ (z >> 31)) >> 11) / (1 << 53)

    def uniform(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * self.unit()


@dataclass(frozen=True)
class ParityReport:
    points: int
    max_delta: float
    worst_case: str
    digest: str


def _stack(rng: SplitMix64, n_layers: int, *, loss: float = 0.0, rough: float = 0.0, rigid: bool = False,
           tol: float = 0.0) -> tmm.Stack:
    layers = []
    for _ in range(n_layers):
        n = complex(rng.uniform(1.3, 2.6), rng.uniform(0.0, loss) if loss else 0.0)
        layers.append(tmm.Layer(eta=n, k=2 * math.pi * n, d=rng.uniform(60, 320), h=tol, sigma=rough))
    return tmm.Stack(1.0, 0.0 if rigid else complex(rng.uniform(1.4, 1.6)), tuple(layers))


def _evanescent_stack(rng: SplitMix64) -> tmm.Stack:
    """Frustrated total internal reflection: an air gap seen from a dense medium beyond the critical angle."""
    n0, theta = 2.3, math.radians(rng.uniform(40, 60))
    layers = []
    for n in (1.0, 2.3, 1.0):
        cos = cmath.sqrt(1 - (n0 * math.sin(theta) / n) ** 2)
        cos = -cos if (n * cos).imag < 0 else cos
        layers.append(tmm.Layer(eta=n * cos, k=2 * math.pi * n * cos, d=rng.uniform(80, 250)))
    return tmm.Stack(n0 * math.cos(theta), n0 * math.cos(theta), tuple(layers))


def _bounds_values(b) -> list[float]:
    return [b[0][0], b[0][1], b[1][0], b[1][1]]


def _cases() -> list[tuple[str, str, list[float]]]:
    """(label, native request, Python reference values)."""
    rng = SplitMix64(0x4D45544146415821)
    out: list[tuple[str, str, list[float]]] = []

    def point(label: str, st: tmm.Stack) -> None:
        nu = 1 / rng.uniform(1300, 1800)
        out.append((label, f"NOM {st.encode()} {nu!r}", list(tmm.oracle_rt(st, nu))))

    for i in range(6):
        point(f"lossless_{i}", _stack(rng, 3 + i))
    for i in range(3):
        point(f"lossy_{i}", _stack(rng, 4 + i, loss=0.05))
    for i in range(3):
        point(f"evanescent_{i}", _evanescent_stack(rng))
    for i in range(2):
        point(f"rough_{i}", _stack(rng, 4, rough=4.0))
    for i in range(2):
        point(f"rigid_backed_{i}", _stack(rng, 3, loss=0.2, rigid=True))
    for kind, tag in ((tmm.Affine, "AFF"), (tmm.Taylor, "TAY")):
        for i, dnu in enumerate((0.0, 0.0, 2e-7, 1e-6)):
            st = _stack(rng, 4 + i, tol=2.0, loss=0.01 if i == 1 else 0.0)
            nu = 1 / rng.uniform(1400, 1700)
            b = tmm.enclose(kind, st, nu, dnu)
            out.append((f"{tag.lower()}_bounds_{i}", f"{tag} {st.encode()} {nu!r} {dnu!r}",
                        _bounds_values((b.r, b.t)) + b.sens))
    for i, void in enumerate((True, False)):
        k1, g1 = rng.uniform(20, 80), rng.uniform(10, 40)
        k2, g2 = (0.0, 0.0) if void else (rng.uniform(1, 10), rng.uniform(0.5, 8))
        f = rng.uniform(0.1, 0.9)
        b = hom.hashin_shtrikman(k1, g1, k2, g2, f)
        out.append((f"hashin_shtrikman_{i}", f"HS {k1!r} {g1!r} {k2!r} {g2!r} {f!r}",
                    [b[k] for k in ("K_lo", "K_hi", "G_lo", "G_hi", "E_lo", "E_hi")]))
    e1, e2, f = complex(rng.uniform(3, 8), rng.uniform(0, 1)), complex(rng.uniform(1, 2)), rng.uniform(0.2, 0.8)
    args = f"{e1.real!r} {e1.imag!r} {e2.real!r} {e2.imag!r} {f!r}"
    for label, cmd, z in (("maxwell_garnett", "MG", hom.maxwell_garnett(e1, e2, f)),
                          ("bruggeman", "BRUGG", hom.bruggeman(e1, e2, f))):
        out.append((label, f"{cmd} {args}", [z.real, z.imag]))
    for i in range(2):
        rec = (rng.uniform(0.8, 0.99), rng.uniform(3e3, 4e4), rng.uniform(1.0, 3.0), rng.uniform(5e-5, 3e-4),
               rng.uniform(2e-4, 6e-4), rng.uniform(200, 3000))
        rho, bulk = hom.jca(*rec)
        out.append((f"jca_{i}", "JCA " + " ".join(repr(v) for v in rec), [rho.real, rho.imag, bulk.real, bulk.imag]))
    for i, topo in enumerate(("PYRAMIDAL", "OCTET")):
        rho, ang = rng.uniform(0.05, 0.3), rng.uniform(40, 70)
        r = evaluate_lattice(topo, rho, ang)
        out.append((f"lattice_{i}", f"LAT {topo} {rho!r} {ang!r} 0.01", [r.e_rel, r.buckling_margin, r.poisson]))
    return out


def _compare(label: str, line: str, ref: list[float]) -> float:
    if line == "STRADDLE":
        raise ParityError(f"parity point {label} straddles zero")
    got = [float(x) for x in line.split()]
    if len(got) != len(ref):
        raise ParityError(f"parity point {label}: {len(got)} values from the kernel, {len(ref)} expected")
    return max(abs(a - b) / max(1.0, abs(b)) for a, b in zip(got, ref))


def run_parity(design_points: tuple[tuple[tmm.Stack, float], ...] = ()) -> ParityReport:
    """The 32 fixed points plus any design-specific stacks; raises ParityError above tolerance."""
    cases = _cases()
    if len(cases) != 32:
        raise ParityError(f"parity suite has {len(cases)} points, expected 32")
    for i, (st, nu) in enumerate(design_points):
        cases.append((f"design_{i}", f"NOM {st.encode()} {nu!r}", list(tmm.oracle_rt(st, nu))))
    lines = native.run([c[1] for c in cases])
    deltas = [(_compare(label, line, ref), label) for (label, _, ref), line in zip(cases, lines)]
    worst, label = max(deltas)
    if worst > TOLERANCE:
        raise ParityError(f"Rust/Python parity violated at {label}: |delta|={worst:.3e} > {TOLERANCE:g}")
    digest = seal_jcs(SealTag.PARITY_REPORT, [[lab, ref] for lab, _, ref in cases])
    return ParityReport(len(cases), worst, label, digest)
