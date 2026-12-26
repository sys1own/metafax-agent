"""Certified non-dominated designs for a `pareto` lock: objectives, hypervolume, refinement moves and convergence.

Every member has already passed the full certificate, so the frontier never mixes proofs with nominal estimates.
Objectives are scaled to [0.05, 1] against anchors fixed when the run starts, which makes the dominated hypervolume
comparable from one refinement round to the next. All of it is deterministic and spends no tokens.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.governance.design_space import SchemaFriction, apply_proposal, tunable_parameters
from metafax_agent.schemas.metair import InitLock, MetaIR
from metafax_agent.schemas.search import LocalProbeProposal

FLOOR = 0.05
STEPS_ANCHOR = 64.0
TEMPERATURE_ANCHOR_K = 1400.0
ROOM_K = 293.0
SIZE_ANCHOR_FACTOR = 3.0
NEAR = 0.03
CONVERGED_ROUNDS = 4
CONVERGED_GAIN = 0.005
MIN_MEMBERS = 3
MAX_ROUNDS = 24
PARENTS_PER_ROUND = 4
CANDIDATES_PER_PARENT = 24
DEPOSITS = ("DEPOSITION", "COATING", "PATTERNING")
FRACTIONAL = ("reflectance", "transmittance", "absorption")
STEPS = {
    "n_pairs": (-1, 1, -2, 2), "thickness_mm": (-5.0, 5.0, -10.0, 10.0), "fraction_a": (-0.05, 0.05, -0.1, 0.1),
    "relative_density": (-0.01, 0.01, -0.02, 0.02), "strut_angle_deg": (-5.0, 5.0), "cell_period_mm": (-2.0, 2.0),
}
SCALES = (0.98, 1.02, 0.95, 1.05, 0.9, 1.1)


def size_of(ir: MetaIR) -> tuple[float, str]:
    """What the design costs in material: relative density, or the total deposited thickness."""
    if ir.lattice is not None:
        return ir.lattice.relative_density, "relative density"
    total = sum(x.thickness_nm for x in ir.layers if x.role != "EXISTING")
    if ir.physics_domain == "ACOUSTIC":
        return total * 1e-6, "mm"
    return total, "nm"


def size_anchor(lock: InitLock, seeds: list[MetaIR]) -> float:
    if lock.relative_density_max is not None and seeds and seeds[0].lattice is not None:
        return lock.relative_density_max
    if lock.total_thickness_max_mm is not None:
        per_mm = 1.0 if seeds and seeds[0].physics_domain == "ACOUSTIC" else 1e6
        return lock.total_thickness_max_mm * per_mm
    return SIZE_ANCHOR_FACTOR * max((size_of(ir)[0] for ir in seeds), default=1.0) or 1.0


def margins(results: list[dict[str, Any]]) -> list[float]:
    """Signed certified margin of each target, as a fraction of the room there is beyond the threshold."""
    out = []
    for r in results:
        bound = r["certified_bound"] if r["certified_bound"] is not None else r["nominal"]
        at_least = r["comparator"] == ">="
        over = bound - r["threshold"] if at_least else r["threshold"] - bound
        if r["name"] in FRACTIONAL:
            room = 1 - r["threshold"] if at_least else r["threshold"]
        else:
            room = abs(r["threshold"])
        out.append(over / max(room, 1e-9))
    return out


def goodness(record: dict[str, Any], size: float, lock: InitLock, anchor: float) -> tuple[float, float, float, float]:
    """(certified margin, fewer steps, cooler process, less material), each larger-is-better."""
    def scaled(x: float) -> float:
        return FLOOR + (1 - FLOOR) * min(max(x, 0.0), 1.0)

    hottest = lock.process_t_max_k or TEMPERATURE_ANCHOR_K
    steps = len(record["ir"]["process"])
    return (
        scaled(min(margins(record["results"]), default=0.0)), scaled(1 - steps / STEPS_ANCHOR),
        scaled((hottest - record["t_peak_k"]) / max(hottest - ROOM_K, 1.0)), scaled(1 - size / anchor),
    )


def dominates(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return all(x >= y for x, y in zip(a, b)) and a != b


def hypervolume(points: list[tuple[float, ...]]) -> float:
    """Exact volume dominated by the points above the origin (sweep over the last coordinate)."""
    if not points:
        return 0.0
    if len(points[0]) == 1:
        return max(p[0] for p in points)
    ordered = sorted(points, key=lambda p: p[-1], reverse=True)
    volume, below = 0.0, []
    for i, p in enumerate(ordered):
        below.append(p[:-1])
        floor = ordered[i + 1][-1] if i + 1 < len(ordered) else 0.0
        if p[-1] > floor:
            volume += (p[-1] - floor) * hypervolume([q for q in below if not any(dominates(r, q) for r in below)])
    return volume


def _edit(ir: MetaIR, operation: str, lock: InitLock, packs: DataPacks, **fields: Any) -> MetaIR | None:
    proposal = LocalProbeProposal(
        proposal_id="pareto", target_kind="BRIDGE_EDGE", target_id="pareto", edit_operation=operation,
        expected_gap_axis_closed="EFFECTIVE_PROPERTY_GAP", falsifiable_prediction="frontier refinement", **fields)
    try:
        return apply_proposal(ir, proposal, lock, packs)
    except (SchemaFriction, ValidationError):
        return None


def neighbours(ir: MetaIR, lock: InitLock, packs: DataPacks) -> list[MetaIR]:
    """Single edits around one design: parameter steps, uniform thickness scales and tool substitutions."""
    tunable = tunable_parameters(ir, lock)
    moves: list[dict[str, float]] = [{name: d} for name, deltas in STEPS.items() if name in tunable for d in deltas]
    if "d_H_nm" in tunable:
        pair = ("d_H_nm", "d_L_nm")
        moves += [{k: tunable[k] * (s - 1) for k in pair} for s in SCALES]
    out = [_edit(ir, "TUNE_UNIT_CELL_PARAMS", lock, packs, parameter_deltas=m) for m in moves]
    used = {s.operator_id for s in ir.process}
    printed = {op.deposits_material for o in sorted(used) if (op := packs.operators[o]).op_class in DEPOSITS}
    for material in sorted(m for m in printed if m):
        for oid, op in sorted(packs.operators.items()):
            if oid not in used and op.deposits_material == material and op.op_class in DEPOSITS:
                out.append(_edit(ir, "SUBSTITUTE_OPERATOR", lock, packs, new_operator_ids=(oid,)))
    return [x for x in out if x is not None][:CANDIDATES_PER_PARENT]


class ParetoFront:
    """The certified frontier and the hypervolume after each refinement round."""

    def __init__(self, state: dict[str, Any] | None = None) -> None:
        state = state or {}
        self.members: list[dict[str, Any]] = state.get("members", [])
        self.history: list[float] = state.get("history", [])
        self.expanded: set[str] = set(state.get("expanded", []))
        self.seen: set[str] = set(state.get("seen", []))
        self.anchor: float = state.get("anchor", 0.0)

    def state(self) -> dict[str, Any]:
        return {"members": self.members, "history": self.history, "expanded": sorted(self.expanded),
                "seen": sorted(self.seen), "anchor": self.anchor}

    def rejects(self, point: tuple[float, ...]) -> bool:
        """Dominated, or the same operating point as a member for every practical purpose."""
        for m in self.members:
            other = tuple(m["goodness"])
            if dominates(other, point):
                return True
            if all(abs(a - b) <= NEAR for a, b in zip(other, point)) and not dominates(point, other):
                return True
        return False

    def add(self, member: dict[str, Any]) -> None:
        point = tuple(member["goodness"])
        self.members = [m for m in self.members if not dominates(point, tuple(m["goodness"]))] + [member]

    def volume(self) -> float:
        return hypervolume([tuple(m["goodness"]) for m in self.members])

    def next_parents(self) -> list[dict[str, Any]]:
        """Unexplored members, those holding the most volume on their own first."""
        total = self.volume()

        def own(m: dict[str, Any]) -> float:
            return total - hypervolume([tuple(o["goodness"]) for o in self.members if o is not m])

        fresh = [m for m in self.members if m["ir_seal"] not in self.expanded]
        return sorted(fresh, key=lambda m: (-own(m), m["ir_seal"]))[:PARENTS_PER_ROUND]

    def converged(self) -> bool:
        """At least three members, and under 0.5% volume gained in each of the last four rounds."""
        h = self.history
        if len(self.members) < MIN_MEMBERS or len(h) <= CONVERGED_ROUNDS:
            return False
        return all((h[i] - h[i - 1]) / max(h[i], 1e-9) < CONVERGED_GAIN for i in range(len(h) - CONVERGED_ROUNDS, len(h)))
