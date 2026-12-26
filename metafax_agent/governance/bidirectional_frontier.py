"""Dual-frontier search: compatibility distance, Reverse Engines A/B, F2A matching, PUCT-EIG and MOME CVT-MAP-Elites.

Forward states are what the substrate and the tools tried so far can realize; reverse states are what a family's
target architecture requires. d(s_F, s_R) in [0, 1] is zero exactly when no constraint axis is violated.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from metafax_agent.composition.process_wiring import forward_state
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.governance.design_space import design_signature, instantiate
from metafax_agent.schemas.metair import InitLock, MetaIR
from metafax_agent.schemas.process_state import IntervalF64, MaterialProcessState
from metafax_agent.sim.evaluate import MAX_CTE_STRAIN, PhysicsReport, evaluate_physics, thickness_excess
from metafax_agent.sim.lattice_mechanics import MIN_BUCKLING_MARGIN
from metafax_agent.sim.parity_32pt import SplitMix64
from metafax_agent.sim.process_dag import ProcessReport, material_id, verify_process
from metafax_agent.storage.sealing import SealTag, seal_jcs

WEIGHTS = {"thermal": 0.22, "res": 0.16, "geo": 0.10, "chem": 0.14, "dim": 0.10, "prop": 0.16, "tol": 0.06, "int": 0.06,
           "cte": 0.16, "aniso": 0.12, "margin": 0.12}
"""Per-axis weights; the last three are property walls of their own, and the total is capped at 1."""
SIGMA = {"thermal": 150.0, "res": 0.5, "overhang": 15.0, "aspect": 5.0, "dim": 0.25, "prop": 0.20, "tol": 0.10,
         "cte": 0.5, "aniso": 0.25, "margin": 0.25}
TAU_BRIDGE = 0.55
F2A_TOP_ATTRACTORS = 3
CVT_CELLS = 32
CELL_ELITES = 3
FAMILY_CLASSES = ("PLANAR_STACK", "TRUSS_LATTICE", "TPMS_SHELL", "RESONATOR_ARRAY", "GRADED_POROUS", "HYBRID_COMPOSITE")


def phi(u: float) -> float:
    u = max(0.0, u)
    return u / (1.0 + u)


def interval_violation(inner: IntervalF64, outer: IntervalF64) -> float:
    return max(0.0, outer.lo - inner.lo) + max(0.0, inner.hi - outer.hi)


@dataclass(frozen=True)
class Evaluation:
    signature: str
    process: ProcessReport
    physics: PhysicsReport
    distance: float
    breakdown: dict[str, float]

    @property
    def certified(self) -> bool:
        return self.process.status == "FEASIBLE" and self.physics.status == "CERTIFIED"

    @property
    def violations(self) -> int:
        return len({c.kind for c in self.process.conflicts}) + sum(r.status != "CERTIFIED" for r in self.physics.results)


def distance_breakdown(ir: MetaIR, lock: InitLock, packs: DataPacks, process: ProcessReport, physics: PhysicsReport) -> dict[str, float]:
    """Weighted per-axis contributions of the eight-term bounded pseudo-metric."""
    conflicts = process.conflicts
    out = dict.fromkeys(WEIGHTS, 0.0)
    thermal = max((c.required - c.achievable for c in conflicts if c.kind == "thermal"), default=0.0)
    out["thermal"] = WEIGHTS["thermal"] * phi(thermal / SIGMA["thermal"])
    res = max((math.log10(c.achievable / c.required) for c in conflicts if c.kind == "feature"), default=0.0)
    out["res"] = WEIGHTS["res"] * phi(res / SIGMA["res"])
    overhang = max((c.required - c.achievable for c in conflicts if c.kind == "overhang"), default=0.0)
    aspect = max((c.required - c.achievable for c in conflicts if c.kind == "aspect"), default=0.0)
    out["geo"] = WEIGHTS["geo"] * phi(overhang / SIGMA["overhang"] + aspect / SIGMA["aspect"])
    etchants = {e for s in ir.process for e in packs.operator(s.operator_id).etchants}
    attacked = {c.etchant for c in conflicts if c.kind == "chemistry"}
    out["chem"] = WEIGHTS["chem"] * len(attacked) / max(1, len(etchants))
    lat = ir.lattice
    sizing = [c for c in conflicts if c.kind in ("feature", "tolerance")]
    if lat is not None and sizing:
        tool = packs.operator(sizing[0].operator_id)
        required, tol = lat.feature_um * 1000, lat.feature_tol_um * 1000
        centre = max(required, tool.d_min_nm or 0.0)
        have = IntervalF64(lo=max(centre - tool.feature_tol_nm, 0.0), hi=centre + tool.feature_tol_nm)
        want = IntervalF64(lo=max(required - tol, 0.0), hi=required + tol)
        scale = 2 * want.width if want.width > 0 else required
        out["dim"] = WEIGHTS["dim"] * phi(interval_violation(have, want) / (SIGMA["dim"] * scale))
    if excess := thickness_excess(ir, lock, packs):
        out["dim"] = WEIGHTS["dim"] * phi(excess / SIGMA["dim"])
    worst_prop = 0.0
    for r in physics.results:
        if r.status != "CERTIFIED":
            value = r.certified_bound if r.certified_bound is not None else r.nominal
            gap = r.threshold - value if r.comparator == ">=" else value - r.threshold
            worst_prop = max(worst_prop, max(gap, 0.0) / max(abs(r.threshold), 1e-9))
    cert = physics.certificate
    if cert is not None and hasattr(cert, "counterexample_value"):
        worst_prop = max(worst_prop, abs(cert.threshold - cert.counterexample_value) / max(abs(cert.threshold), 1e-9))
    if physics.status == "REFUTED" and not physics.results:
        worst_prop = 1.0
    out["prop"] = WEIGHTS["prop"] * phi(worst_prop / SIGMA["prop"])
    if physics.status != "CERTIFIED":
        margin = min((r.margin_rel for r in physics.results), default=-1.0)
        if cert is not None and hasattr(cert, "counterexample_value"):
            margin = -abs(cert.threshold - cert.counterexample_value) / max(abs(cert.threshold), 1e-9)
        # an undecided claim is measured by how far the enclosure itself falls short, so tightening it lowers d
        open_gaps = [max(r.threshold - r.enclosure_bound if r.comparator == ">=" else r.enclosure_bound - r.threshold, 0.0)
                     / max(abs(r.threshold), 1e-9) for r in physics.results if r.enclosure_bound is not None]
        shortfall = max([-margin, 1e-6 if open_gaps else 1e-3, *open_gaps])
        out["tol"] = WEIGHTS["tol"] * phi(shortfall / SIGMA["tol"])
    details = physics.details
    if (strain := details.get("cte_strain", 0.0)) > MAX_CTE_STRAIN:
        out["cte"] = WEIGHTS["cte"] * phi((strain / MAX_CTE_STRAIN - 1) / SIGMA["cte"])
    ratio, wanted = details.get("anisotropy_worst"), lock.anisotropy_ratio_min
    if ratio is not None and wanted is not None and ratio < wanted:
        out["aniso"] = WEIGHTS["aniso"] * phi((wanted - ratio) / max(wanted, 1e-9) / SIGMA["aniso"])
    short = 0.0
    for name, floor in (("buckling_margin", MIN_BUCKLING_MARGIN), ("yield_margin", 1.0)):
        if (value := details.get(name)) is not None:
            short = max(short, (floor - value) / floor)
    if short > 0:
        out["margin"] = WEIGHTS["margin"] * phi(short / SIGMA["margin"])
    substrate_hit = any(c.kind == "chemistry" and c.element_id == "substrate" for c in conflicts)
    out["int"] = WEIGHTS["int"] * (0.5 if substrate_hit else 0.0)
    return {k: v for k, v in out.items()}


class Evaluator:
    """Deterministic oracle wrapper with a design-signature cache (shared safely across runs of one lock)."""

    def __init__(self, lock: InitLock, packs: DataPacks, cache: dict[str, Evaluation] | None = None) -> None:
        self.lock = lock
        self.packs = packs
        self.cache = cache if cache is not None else {}
        self.calls = 0

    def __call__(self, ir: MetaIR) -> Evaluation:
        key = seal_jcs(SealTag.METAIR, ir)
        hit = self.cache.get(key)
        if hit is None:
            self.calls += 1
            process = verify_process(ir, self.packs, process_t_max_k=self.lock.process_t_max_k)
            physics = evaluate_physics(ir, self.lock, self.packs)
            parts = distance_breakdown(ir, self.lock, self.packs, process, physics)
            total = min(sum(parts.values()), 1.0)
            if process.status != "FEASIBLE" or physics.status != "CERTIFIED":
                total = max(total, 1e-6)
            hit = self.cache[key] = Evaluation(design_signature(ir), process, physics, total, parts)
        return hit


# ----------------------------------------------------------------------------------- states
def forward_node_state(ir: MetaIR, packs: DataPacks) -> MaterialProcessState:
    return forward_state(ir, packs)[0]


def reverse_node_state(ir: MetaIR, lock: InitLock, packs: DataPacks, evaluation: Evaluation) -> MaterialProcessState:
    """Preconditions the target architecture imposes on whatever realizes it."""
    ops = [packs.operator(s.operator_id) for s in ir.process]
    lat = ir.lattice
    if lat is not None:
        size, tol = lat.feature_um * 1000, lat.feature_tol_um * 1000
        box, d_min, overhang = IntervalF64(lo=max(size - tol, 0.0), hi=size + tol), size, lat.inclination_deg
        stack: tuple[str, ...] = (lat.material,)
    else:
        total = sum(x.thickness_nm for x in ir.layers)
        box, d_min, overhang = IntervalF64(lo=total, hi=total), 1.0, 0.0
        stack = tuple(x.material for x in ir.layers) or tuple(ir.laminate.materials if ir.laminate else ())
    targets = {
        t.name: IntervalF64(lo=t.threshold, hi=max(t.threshold, 1.0e12)) if t.comparator == ">="
        else IntervalF64(lo=min(t.threshold, 0.0), hi=t.threshold)
        for t in lock.targets
    }
    substrate = material_id(ir.substrate)
    cls = packs.surface_class.get(substrate, substrate)
    return MaterialProcessState(
        physics_domain=ir.physics_domain, morphology_class=ir.morphology_class, layer_or_phase_stack=stack,
        top_surface_class=cls, accepted_base_classes=frozenset({cls}),
        t_ceiling_k=max((o.t_process_k for o in ops), default=300.0), d_min_feature_nm=d_min,
        overhang_angle_deg=overhang, aspect_ratio_limit=1.0,
        chemical_immunity_mask=frozenset(e for o in ops for e in o.etchants), thickness_or_pitch_nm=box,
        effective_property_box=targets, worst_case_tol_margin_rel=max(min(evaluation.physics.tol_margin_rel, 1e6), -1e6),
        regime_validity_flags=frozenset(evaluation.physics.regime_flags),
    )


# ----------------------------------------------------------------------------- reverse engines
def _labels(ops: Iterable[tuple[str, str]]) -> list[str]:
    return [f"{cls}:{mat}" for cls, mat in ops]


def wl_fingerprint(labels: list[str], iterations: int = 3) -> dict[str, int]:
    """Weisfeiler-Lehman subtree hash counts of a linear process DAG (edges point to the next step)."""
    counts: dict[str, int] = {}
    current = labels[:]
    for _ in range(iterations + 1):
        for label in current:
            counts[label] = counts.get(label, 0) + 1
        current = [seal_jcs(SealTag.METAIR, [current[i - 1] if i else "^", x])[:16] for i, x in enumerate(current)]
    return counts


def cosine(a: dict[str, int], b: dict[str, int]) -> float:
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    norm = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return dot / norm if norm else 0.0


def sequence_edit_distance(a: list[str], b: list[str]) -> int:
    """Exact graph edit distance for linear DAGs (node insert, delete, relabel)."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def _dag_labels(ir: MetaIR, packs: DataPacks) -> list[str]:
    return _labels((packs.operator(s.operator_id).op_class, packs.operator(s.operator_id).deposits_material or "-")
                   for s in ir.process)


def _domain_entries(lock: InitLock, packs: DataPacks) -> list[dict[str, Any]]:
    names = {t.name for t in lock.targets}
    compatible = {"e_star_gpa": "e_star_rel", "k_perp": "k_par"}
    wanted = names | {compatible.get(n, n) for n in names}
    if lock.physics_domain == "THERMAL" and lock.anisotropy_ratio_min is not None:
        wanted.add("k_par")
    is_ar = any((t.name == "reflectance" and t.comparator == "<=") or (t.name == "transmittance" and t.comparator == ">=")
                for t in lock.targets)
    if lock.physics_domain == "OPTICAL" and is_ar:
        wanted |= {"transmittance", "reflectance"}
    entries = [d for d in packs.dags if d["physics_domain"] == lock.physics_domain and d["property_name"] in wanted]
    if lock.physics_domain == "OPTICAL" and is_ar:
        if lock.stack_materials and "Al" not in lock.stack_materials:
            entries = [d for d in entries if d["template"]["kind"] != "airgap_al"]
        entries.sort(key=lambda d: (d["template"]["kind"] != "antireflection", d["family_id"]))
    return entries


def reverse_engine_a(lock: InitLock, packs: DataPacks, k: int = 5) -> list[tuple[dict[str, Any], int, float]]:
    """Named architecture -> nearest verified reference DAGs: typed predicate, WL fingerprint, exact GED re-rank."""
    if not (lock.named_architecture or lock.stack_materials):
        return []
    query_kind = lock.named_architecture or "bragg"
    candidates = [d for d in _domain_entries(lock, packs)
                  if d["template"]["kind"] == query_kind and set(lock.stack_materials) <= set(d["materials"])]
    if not candidates:
        return []
    query_entry = next((d for d in candidates if d["template"].get("order", 1) == 1), candidates[0])
    query = _dag_labels(instantiate(query_entry, lock, packs), packs)
    query_wl = wl_fingerprint(query)
    scored = []
    for entry in candidates:
        labels = _dag_labels(instantiate(entry, lock, packs), packs)
        scored.append((entry, sequence_edit_distance(query, labels), cosine(query_wl, wl_fingerprint(labels))))
    order = sorted(scored, key=lambda s: (s[1], -s[2], s[0]["template"].get("order", 1), s[0]["family_id"]))
    return order[:k]


def reverse_engine_b(lock: InitLock, packs: DataPacks) -> list[dict[str, Any]]:
    """Stage 1B: stratified seeding, at most two reference families per morphology class."""
    taken: dict[str, int] = {}
    out = []
    for entry in _domain_entries(lock, packs):
        if taken.get(entry["morphology_class"], 0) < 2:
            taken[entry["morphology_class"]] = taken.get(entry["morphology_class"], 0) + 1
            out.append(entry)
    return out


def seed_families(lock: InitLock, packs: DataPacks) -> list[dict[str, Any]]:
    """A named architecture is retrieved by Engine A; a pure property box is inverted by Engine B."""
    if lock.named_architecture:
        hits = reverse_engine_a(lock, packs, k=1)
        if hits:
            return [hits[0][0]]
    return reverse_engine_b(lock, packs)


# ---------------------------------------------------------------------------------- frontier
@dataclass
class Branch:
    family_id: str
    label: str
    ir: MetaIR
    status: str = "UNEXPLORED_SEED"
    """UNEXPLORED_SEED | ACTIVE_BRIDGE | CERTIFIED | PRUNED_SUBSPACE | EXHAUSTED"""
    distance: float = 1.0
    breakdown: dict[str, float] = field(default_factory=dict)
    visits: int = 0
    q_value: float = 0.0
    probe_attempts: int = 0
    stale_probes: int = 0
    depth: int = 1
    tol_margin: float = -1.0
    exclusion: str = ""
    """The proof that removed a PRUNED_SUBSPACE family; empty for every other status."""

    def to_json(self) -> dict[str, Any]:
        data = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "ir"}
        data["ir"] = self.ir.model_dump(mode="json")
        return data

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Branch:
        return cls(**{**data, "ir": MetaIR.model_validate(data["ir"])})

    @property
    def open(self) -> bool:
        return self.status in ("UNEXPLORED_SEED", "ACTIVE_BRIDGE")


def f2a_match(
    forward: dict[str, MetaIR], reverse: dict[str, Branch], top_k: int = F2A_TOP_ATTRACTORS
) -> list[tuple[str, str, float]]:
    """Front-to-Attractors: each forward node is paired only with its top-k compatible reverse attractors."""
    edges = []
    for node_id, ir in sorted(forward.items()):
        scored = [
            (branch.distance, family) for family, branch in reverse.items()
            if branch.status != "PRUNED_SUBSPACE" and family == ir.family_id and branch.distance <= TAU_BRIDGE
        ]
        edges.extend((node_id, family, d) for d, family in sorted(scored)[:top_k])
    return edges


def behavior_descriptor(ir: MetaIR, evaluation: Evaluation, packs: DataPacks) -> tuple[float, ...]:
    cls = FAMILY_CLASSES.index(ir.morphology_class) if ir.morphology_class in FAMILY_CLASSES else 0
    d_min = ir.lattice.feature_um * 1000 if ir.lattice else min((x.thickness_nm for x in ir.layers), default=100.0)
    sens = max((abs(s.local_gradient) for s in evaluation.physics.sensitivities), default=0.0)

    def clip(v: float) -> float:
        return min(max(v, 0.0), 1.0)

    return (
        cls / (len(FAMILY_CLASSES) - 1), clip((evaluation.process.t_peak_k - 300.0) / 900.0),
        clip(len(ir.process) / 30.0), clip((math.log10(max(d_min, 1.0)) - 1.0) / 5.0), clip(sens * 100.0),
    )


class MomeArchive:
    """CVT-MAP-Elites over five behaviour descriptors, up to three Pareto elites per cell."""

    def __init__(self, cells: int = CVT_CELLS, seed: int = 7) -> None:
        rng = SplitMix64(seed)
        samples = [[rng.uniform(0.0, 1.0) for _ in range(5)] for _ in range(512)]
        centroids = [s[:] for s in samples[:cells]]
        for _ in range(8):
            groups: list[list[list[float]]] = [[] for _ in range(cells)]
            for s in samples:
                groups[self._nearest(centroids, s)].append(s)
            centroids = [[sum(c) / len(g) for c in zip(*g)] if g else centroids[i] for i, g in enumerate(groups)]
        self.centroids = centroids
        self.cells: dict[int, list[dict[str, Any]]] = {}

    @staticmethod
    def _nearest(centroids: list[list[float]], point: Iterable[float]) -> int:
        point = list(point)
        return min(range(len(centroids)), key=lambda i: sum((a - b) ** 2 for a, b in zip(centroids[i], point)))

    def cell_of(self, descriptor: Iterable[float]) -> int:
        return self._nearest(self.centroids, descriptor)

    def novelty(self, descriptor: Iterable[float]) -> float:
        return 1.0 / (1.0 + len(self.cells.get(self.cell_of(descriptor), [])))

    def insert(self, node_id: str, descriptor: Iterable[float], distance: float, margin: float, steps: int) -> int | None:
        cell = self.cell_of(descriptor)
        new = {"node_id": node_id, "objectives": [1.0 - distance, max(min(margin, 1.0), -1.0), -float(steps)]}
        members = [m for m in self.cells.get(cell, []) if m["node_id"] != node_id]

        def dominates(a: list[float], b: list[float]) -> bool:
            return all(x >= y for x, y in zip(a, b)) and a != b

        if any(dominates(m["objectives"], new["objectives"]) for m in members):
            return None
        members = [m for m in members if not dominates(new["objectives"], m["objectives"])] + [new]
        self.cells[cell] = sorted(members, key=lambda m: m["objectives"], reverse=True)[:CELL_ELITES]
        return cell

    def hypervolume(self) -> float:
        """Dominated area of certified elites over (closure, tolerance margin), both in [0, 1]."""
        points = [(m["objectives"][0], max(m["objectives"][1], 0.0)) for ms in self.cells.values() for m in ms
                  if m["objectives"][0] >= 1.0 - 1e-9]
        area, best_y = 0.0, 0.0
        for x, y in sorted(points, reverse=True):
            if y > best_y:
                area += x * (y - best_y)
                best_y = y
        return area

    def to_json(self) -> dict[str, Any]:
        return {str(k): v for k, v in self.cells.items()}

    def load(self, data: dict[str, Any]) -> None:
        self.cells = {int(k): v for k, v in data.items()}


def puct_scores(
    branches: dict[str, Branch], archive: MomeArchive, descriptors: dict[str, tuple[float, ...]], *, diversity: bool,
) -> list[tuple[float, str]]:
    """U = Q + 1.40 P_eig sqrt(N_parent+1)/(1+N) + 0.35 I_bridge (1-d) + w_qd N_QD - 0.30 Lambda_dir."""
    parent = sum(b.visits for b in branches.values())
    scored = []
    open_forward = sum(1 for b in branches.values() if b.open and b.distance <= TAU_BRIDGE)
    open_reverse = sum(1 for b in branches.values() if b.open)
    for family, b in branches.items():
        if not b.open:
            continue
        bridge = b.distance <= TAU_BRIDGE
        eig = (1.0 - min(b.distance, 1.0)) / (1.0 + b.stale_probes)
        score = b.q_value + 1.40 * eig * math.sqrt(parent + 1.0) / (1.0 + b.visits)
        score += 0.35 * (1.0 - b.distance) if bridge else 0.0
        score += (0.50 if diversity else 0.25) * archive.novelty(descriptors.get(family, (0.0,) * 5))
        if not bridge:
            score -= 0.30 * max(0, open_reverse - open_forward) / (open_reverse + open_forward + 1)
        scored.append((score, family))
    return sorted(scored, key=lambda p: (-p[0], p[1]))
