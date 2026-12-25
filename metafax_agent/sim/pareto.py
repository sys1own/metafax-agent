"""NSGA-II frontier from the native engine, re-verified point by point in Python."""

from __future__ import annotations

import math
from dataclasses import dataclass

from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.schemas.errors import ParityError
from metafax_agent.sim import runtime_bridge as native
from metafax_agent.sim import tmm_affine as tmm


@dataclass(frozen=True)
class ParetoPoint:
    n_pairs: int
    scale_high: float
    scale_low: float
    tool: str
    worst_reflectance: float
    steps: int
    t_peak_k: float
    tolerance_sensitivity: float

    def objectives(self) -> tuple[float, float, float, float]:
        return (-self.worst_reflectance, float(self.steps), self.t_peak_k, self.tolerance_sensitivity)


def quarter_wave_stack(point: ParetoPoint, lam0: float, n_high: float, n_low: float, n_sub: float) -> tmm.Stack:
    layers = []
    for _ in range(point.n_pairs):
        for n, s in ((n_high, point.scale_high), (n_low, point.scale_low)):
            layers.append(tmm.Layer(eta=n, k=2 * math.pi * n, d=s * lam0 / (4 * n)))
    return tmm.Stack(1.0, n_sub, tuple(layers))


def dominates(a: tuple, b: tuple) -> bool:
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def bragg_frontier(
    packs: DataPacks, band: tuple[float, float], tools: list[str], *, seed: int = 1, size: int = 32,
    generations: int = 20, max_pairs: int = 8,
) -> list[ParetoPoint]:
    lo, hi = band
    lam0 = (lo + hi) / 2
    n_high, n_low = packs.nk("TiO2", lam0).real, packs.nk("SiO2", lam0).real
    n_sub = packs.nk("FUSED_SILICA", lam0).real
    ops = [packs.operator(t) for t in tools]
    head = f"NSGA {seed} {size} {generations} {lo!r} {hi!r} 1.0 {n_sub!r} {n_high!r} {n_low!r} {max_pairs} {len(ops)} "
    line = native.run([head + " ".join(f"{o.thickness_tol_nm!r} {o.t_process_k!r}" for o in ops)])[0]
    values = [float(x) for x in line.split()]
    points = []
    for i in range(int(values[0])):
        g = values[1 + 8 * i : 9 + 8 * i]
        pairs, tool = max(1, min(max_pairs, round(g[0]))), max(0, min(len(ops) - 1, round(g[3])))
        points.append(ParetoPoint(pairs, g[1], g[2], tools[tool], -g[4], int(g[5]), g[6], g[7]))
    for p in points:
        st = quarter_wave_stack(p, lam0, n_high, n_low, n_sub)
        worst = min(tmm.oracle_rt(st, 1 / (lo + (hi - lo) * s / 8))[0] for s in range(9))
        if abs(worst - p.worst_reflectance) > 1e-9:
            raise ParityError(f"Pareto point fails the Python re-check by {abs(worst - p.worst_reflectance):.2e}")
    if any(dominates(a.objectives(), b.objectives()) for a in points for b in points if a is not b):
        raise ParityError("native frontier contains a dominated point")
    return points


def bragg_grid(packs: DataPacks, band: tuple[float, float], tools: list[str], max_pairs: int = 8) -> list[dict]:
    """Every (pairs, tool) quarter-wave design with a `dominated` flag, for plotting against the frontier."""
    lo, hi = band
    lam0 = (lo + hi) / 2
    n_high, n_low = packs.nk("TiO2", lam0).real, packs.nk("SiO2", lam0).real
    n_sub = packs.nk("FUSED_SILICA", lam0).real
    points = []
    for tool in tools:
        op = packs.operator(tool)
        for pairs in range(1, max_pairs + 1):
            probe = ParetoPoint(pairs, 1.0, 1.0, tool, 0.0, 2 * pairs, op.t_process_k, op.thickness_tol_nm)
            st = quarter_wave_stack(probe, lam0, n_high, n_low, n_sub)
            worst = min(tmm.oracle_rt(st, 1 / (lo + (hi - lo) * s / 8))[0] for s in range(9))
            points.append(ParetoPoint(pairs, 1.0, 1.0, tool, worst, 2 * pairs, op.t_process_k, op.thickness_tol_nm))
    return [{"n_pairs": p.n_pairs, "tool": p.tool, "worst_reflectance": p.worst_reflectance, "steps": p.steps,
             "t_peak_k": p.t_peak_k, "tolerance_sensitivity": p.tolerance_sensitivity,
             "dominated": any(dominates(q.objectives(), p.objectives()) for q in points)} for p in points]
