"""Deterministic verifier feedback: allow-listed levers, FrontierGapWitness compilation, Duhem-Quine routing.

Path A (malformed probe) earns nothing and never reaches the ledger; path B (numerically inconclusive) never
prunes; only path C, a sealed certificate, becomes a negative constraint.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from pydantic import ValidationError

from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.governance.bidirectional_frontier import TAU_BRIDGE, Branch, Evaluation
from metafax_agent.governance.continuous_optimizer import optimize_optical_stack
from metafax_agent.governance.design_space import (
    DEPOSITS,
    SchemaFriction,
    apply_proposal,
    coating_operators,
    domain_materials,
    locked_materials,
    tunable_parameters,
)
from metafax_agent.schemas.metair import InitLock, MetaIR, ProcessOperatorSpec, ProcessStep
from metafax_agent.schemas.search import (
    CandidateBridgeLever,
    DirectionalSensitivity,
    FrontierGapWitness,
    LocalProbeProposal,
)
from metafax_agent.sim import runtime_bridge as native
from metafax_agent.sim.evaluate import MAX_CTE_STRAIN, evaluate_physics, optical_stack
from metafax_agent.sim.lattice_materials import annealed, lattice_material_class, patterning_operators
from metafax_agent.sim.lattice_mechanics import (
    MAX_SLENDERNESS,
    MIN_BUCKLING_MARGIN,
    evaluate_lattice,
    isotropy_eligible,
)
from metafax_agent.sim.process_dag import Conflict, find_conflicts, material_id

AXIS_GAP = {
    "thermal": "THERMAL_CEILING_GAP", "res": "FEATURE_RESOLUTION_GAP", "geo": "FEATURE_RESOLUTION_GAP",
    "dim": "FEATURE_RESOLUTION_GAP", "chem": "MATERIAL_INTERFACE_GAP", "int": "MATERIAL_INTERFACE_GAP",
    "prop": "EFFECTIVE_PROPERTY_GAP", "tol": "TOLERANCE_MARGIN_GAP", "cte": "EFFECTIVE_PROPERTY_GAP",
    "aniso": "EFFECTIVE_PROPERTY_GAP", "margin": "EFFECTIVE_PROPERTY_GAP",
}
PARAMETER_STEPS = {"n_pairs": (1, 2, 3, -1, -2, 6, 10), "relative_density": (0.01, 0.02, -0.01),
                   "strut_angle_deg": (-5.0, 5.0), "thickness_mm": (10.0, 25.0),
                   "cell_period_mm": (-2.0, -4.0), "fraction_a": (-0.2, 0.2)}


VERIFIED = " [verified: certifies every locked constraint]"
"""Suffix of a lever whose edits were checked to pass both the process rules and the physics closure."""
ANGLE_STEP_DEG = 0.05
ANGLE_TOPOLOGIES = ("PYRAMIDAL", "REENTRANT")
RHO_FLOOR, RHO_CEILING = 0.005, 0.95


def route(evaluation: Evaluation) -> str:
    """CERTIFIED | PATH_B (inconclusive) | PATH_C (certified falsification)."""
    if evaluation.certified:
        return "CERTIFIED"
    if evaluation.process.status == "FEASIBLE" and evaluation.physics.status == "INCONCLUSIVE":
        return "PATH_B"
    return "PATH_C"


def _keys(conflicts: list[Conflict]) -> set[tuple[str, str]]:
    return {(c.kind, c.material) for c in conflicts}


def _probe(edit: str, **fields: Any) -> LocalProbeProposal:
    return LocalProbeProposal(
        proposal_id="lever", target_kind="BRIDGE_EDGE", target_id="lever", edit_operation=edit,
        expected_gap_axis_closed="THERMAL_CEILING_GAP", falsifiable_prediction="lever screen", **fields)


def _clears(ir: MetaIR, lock: InitLock, packs: DataPacks, probe: LocalProbeProposal, kind: str) -> bool:
    try:
        edited = apply_proposal(ir, probe, lock, packs)
    except (SchemaFriction, ValidationError):
        return False
    after = find_conflicts(edited, packs, process_t_max_k=lock.process_t_max_k)
    if ir.lattice is not None and any(c.kind == "thermal" for c in after):  # e.g. a swap that brings an anneal
        before = find_conflicts(ir, packs, process_t_max_k=lock.process_t_max_k)
        if not any(c.kind == "thermal" for c in before):
            return False
    return not any(c.kind == kind for c in after)


def process_levers(ir: MetaIR, lock: InitLock, packs: DataPacks) -> list[CandidateBridgeLever]:
    """Allow-listed single edits that were checked (zero tokens) to remove a whole class of conflict."""
    conflicts = find_conflicts(ir, packs, process_t_max_k=lock.process_t_max_k)
    levers: list[CandidateBridgeLever] = []
    for kind in sorted({c.kind for c in conflicts}):
        of_kind = [c for c in conflicts if c.kind == kind]
        if kind == "thermal":
            ceiling = min(c.achievable for c in of_kind)
            materials = []
            for c in of_kind:
                mat = packs.operator(c.operator_id).deposits_material
                if mat and mat not in materials:
                    materials.append(mat)
            options = {m: [o.operator_id for o in sorted(packs.operators.values(), key=lambda o: (o.t_process_k, o.operator_id))
                           if o.deposits_material == m and o.op_class in DEPOSITS and o.t_process_k <= ceiling]
                       for m in materials}
            if materials and all(options.values()) and _clears(
                    ir, lock, packs, _probe("SUBSTITUTE_OPERATOR", new_operator_ids=tuple(options[m][0] for m in materials[:2])),
                    kind):
                levers.append(CandidateBridgeLever(
                    lever_kind="OPERATOR_SUBSTITUTION",
                    allow_listed_candidates=tuple(o for m in materials for o in options[m]),
                    quantitative_requirement=f"one operator per material ({', '.join(materials)}) running at <= {ceiling:g} K"))
            coats = coating_operators(lock, packs)
            ops = [s.operator_id for s in ir.process]
            for coat in sorted(coats & set(ops)):
                other = next((o for o in ops if o not in coats), None)
                if other and _clears(ir, lock, packs, _probe("INVERT_PROCESS_ORDER", order_swap_pair=(coat, other)), kind):
                    levers.append(CandidateBridgeLever(
                        lever_kind="PROCESS_ORDER_INVERSION", allow_listed_candidates=(coat, other),
                        quantitative_requirement=f"exchange the order of {coat} and the stack deposited with {other}"))
                    break
        elif kind in ("feature", "overhang", "tolerance", "aspect"):
            found = []
            for o in sorted(packs.operators.values(), key=lambda o: o.operator_id):
                if o.op_class != "PATTERNING" or o.deposits_material is None:
                    continue
                if _clears(ir, lock, packs, _probe("SUBSTITUTE_OPERATOR", new_operator_ids=(o.operator_id,)), kind):
                    found.append(o.operator_id)
            if found and not any(x.allow_listed_candidates == tuple(found) for x in levers):
                lat = ir.lattice
                levers.append(CandidateBridgeLever(
                    lever_kind="OPERATOR_SUBSTITUTION", allow_listed_candidates=tuple(found),
                    quantitative_requirement=(f"d_min <= {lat.feature_um:g} um within +/-{lat.feature_tol_um:g} um and "
                                              f"overhang >= {lat.inclination_deg:g} deg")))
        else:
            found = [o.operator_id for o in sorted(packs.operators.values(), key=lambda o: o.operator_id)
                     if o.op_class in ("ETCH", "RELEASE")
                     and _clears(ir, lock, packs, _probe("SUBSTITUTE_OPERATOR", new_operator_ids=(o.operator_id,)), kind)]
            if found:
                levers.append(CandidateBridgeLever(
                    lever_kind="OPERATOR_SUBSTITUTION", allow_listed_candidates=tuple(found),
                    quantitative_requirement="release chemistry selective to every exposed material"))
            for mat in ("Al2O3", "SiO2", "TiO2"):
                op = next((o.operator_id for o in sorted(packs.operators.values(), key=lambda o: o.t_process_k)
                           if o.deposits_material == mat and o.conformal), None)
                if op and _clears(ir, lock, packs, _probe("INSERT_PROCESS_BRIDGE", new_operator_ids=(op,)), kind):
                    levers.append(CandidateBridgeLever(
                        lever_kind="INTERLAYER_PASSIVATION", allow_listed_candidates=(op,),
                        quantitative_requirement="passivate every material the etchant reaches"))
                    break
    return levers


_REACH_CACHE: dict[tuple[str, str, str], CandidateBridgeLever | None] = {}
_JOINT_CACHE: dict[tuple[str, str, str], list[CandidateBridgeLever]] = {}
_LATTICE_CACHE: dict[tuple[str, str, str], tuple[CandidateBridgeLever, ...] | None] = {}
_LEVERS_CACHE: dict[tuple[str, str, str], tuple[CandidateBridgeLever, ...]] = {}


def _smallest(passes: Callable[[float], bool], lo: float, hi: float) -> float | None:
    """Smallest value in [lo, hi] satisfying a predicate that only turns from false to true as the value grows."""
    if not passes(hi):
        return None
    if passes(lo):
        return lo
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if passes(mid) else (mid, hi)
    return hi


def _lattice_point(
    ir: MetaIR, lock: InitLock, packs: DataPacks, op: ProcessOperatorSpec, angle: float,
) -> float | None:
    """A relative density at which `op` and `angle` certify every locked constraint, or None.

    Stiffness, buckling margin and slenderness all rise with density, so the lightest density meeting the first two
    is the only one that can also meet the third.
    """
    record = packs.solids[op.deposits_material]
    e_s = lock.solid_e_gpa or record["e_gpa"]
    keep = 1 - ir.lattice.density_tol_rel

    def stiff_enough(rho: float) -> bool:
        low = evaluate_lattice(ir.lattice.topology, rho * keep, angle)
        nominal = evaluate_lattice(ir.lattice.topology, rho, angle)
        return nominal.buckling_margin >= MIN_BUCKLING_MARGIN and all(
            low.e_rel * (e_s if t.name == "e_star_gpa" else 1.0) >= t.threshold
            for t in lock.targets if t.comparator == ">=")

    if evaluate_lattice(ir.lattice.topology, RHO_FLOOR, angle).yield_margin(record["yield_mpa"], e_s) < 1.0:
        return None  # the strut strain factor does not depend on density
    if lock.relative_density is not None:
        candidates = [lock.relative_density]
    else:
        ceiling = min(lock.relative_density_max or RHO_CEILING, RHO_CEILING)
        lightest = _smallest(stiff_enough, RHO_FLOOR, ceiling)
        if lightest is None:
            return None
        candidates = [ir.lattice.relative_density, min(lightest * 1.02, ceiling), lightest, RHO_FLOOR, ceiling]
    for rho in candidates:
        if not stiff_enough(rho):
            continue
        if evaluate_lattice(ir.lattice.topology, rho * keep, angle).slenderness <= MAX_SLENDERNESS:
            return rho
    return None


def _with_lattice(ir: MetaIR, op: ProcessOperatorSpec, rho: float, angle: float, feature: float) -> MetaIR:
    data = ir.model_dump()
    data["lattice"].update(material=op.deposits_material, relative_density=rho, inclination_deg=angle, feature_um=feature)
    for step in data["process"]:
        if step["target"] == "lattice" and step["operator_id"] == ir.process[0].operator_id:
            step["operator_id"] = op.operator_id
    data["process"] = [s.model_dump() for s in annealed(ProcessStep.model_validate(x) for x in data["process"])]
    return MetaIR.model_validate(data)


def _angles(ir: MetaIR, lock: InitLock, op: ProcessOperatorSpec) -> list[float]:
    """Strut angles this tool can print for this topology, nearest to the current one first."""
    limit = 90.0 if op.overhang_deg is None else op.overhang_deg
    current = ir.lattice.inclination_deg
    if lock.inclination_deg is not None:
        return [lock.inclination_deg] if lock.inclination_deg <= limit else []
    start = min(current, limit)
    if ir.lattice.topology not in ANGLE_TOPOLOGIES:
        return [start]
    top = min(limit, 89.9)
    grid = [5.0 + i * ANGLE_STEP_DEG for i in range(int((top - 5.0) / ANGLE_STEP_DEG) + 1)]
    return [start, *sorted([*grid, top], key=lambda a: (abs(a - current), a))]


def _lattice_solution(ir: MetaIR, lock: InitLock, packs: DataPacks, op: ProcessOperatorSpec) -> MetaIR | None:
    """The certifying design nearest the current one that `op` can print, searched over every unlocked parameter."""
    if op.deposits_material not in packs.solids:
        return None
    feature = lock.feature_um or max(ir.lattice.feature_um, (op.d_min_nm or 0.0) / 1000)
    for angle in _angles(ir, lock, op):
        rho = _lattice_point(ir, lock, packs, op, angle)
        if rho is None:
            continue
        if lock.inclination_deg is None and ir.lattice.topology in ANGLE_TOPOLOGIES:
            step = 0.25 if angle >= ir.lattice.inclination_deg else -0.25  # keep the target off the boundary
            roomier = angle + step
            limit = 90.0 if op.overhang_deg is None else op.overhang_deg
            if 5.0 <= roomier <= limit and (other := _lattice_point(ir, lock, packs, op, roomier)) is not None:
                angle, rho = roomier, other
        try:
            out = _with_lattice(ir, op, rho, round(angle, 4), feature)
        except ValidationError:
            continue
        if find_conflicts(out, packs, process_t_max_k=lock.process_t_max_k):
            return None  # what remains (tool envelope, temperature) does not depend on angle or density
        if evaluate_physics(out, lock, packs).status == "CERTIFIED":
            return out
    return None


def lattice_reach(ir: MetaIR, lock: InitLock, packs: DataPacks) -> tuple[CandidateBridgeLever, ...] | None:
    """Levers to a certifying lattice of this topology, or None when no compatible process and geometry has one.

    Exhaustive over every allow-listed patterning process that prints a permitted solid and over every unlocked
    geometric parameter, so None is grounds to exclude the family and anything else keeps it open.
    """
    if lock.isotropic and not isotropy_eligible(ir.lattice.topology, lock.planar):
        return None  # no process or geometry changes a topology's symmetry class
    key = (ir.seal(), lock.seal(), packs.lock_digest)
    if key in _LATTICE_CACHE:
        return _LATTICE_CACHE[key]
    current = ir.process[0].operator_id
    ops = patterning_operators(packs, lattice_material_class(lock, packs))
    ops.sort(key=lambda o: o.operator_id != current)
    found = [(op, out) for op in ops if (out := _lattice_solution(ir, lock, packs, op)) is not None]
    levers: list[CandidateBridgeLever] = []
    if found:
        best_op, best = found[0]
        if best_op.operator_id != current:
            names = tuple(op.operator_id for op, _ in found)
            levers.append(CandidateBridgeLever(
                lever_kind="OPERATOR_SUBSTITUTION", allow_listed_candidates=names,
                quantitative_requirement=(f"print {best.lattice.material} with {best_op.operator_id}" + VERIFIED)))
        tunable = tunable_parameters(ir, lock)
        target = {"relative_density": best.lattice.relative_density, "strut_angle_deg": best.lattice.inclination_deg,
                  "feature_um": best.lattice.feature_um}
        moves = {k: (v, v - tunable[k]) for k, v in target.items() if k in tunable and abs(v - tunable[k]) > 1e-6}
        if moves:
            text = ", ".join(f"{k} to {v:.4g} (delta {d:+.4g})" for k, (v, d) in sorted(moves.items()))
            levers.append(CandidateBridgeLever(
                lever_kind="UNIT_CELL_REPARAMETERIZE", allow_listed_candidates=tuple(sorted(moves)),
                quantitative_requirement=f"set {text}" + VERIFIED))
    result = tuple(levers) if found else None
    _LATTICE_CACHE[key] = result
    return result


def closure_excludes(ir: MetaIR, lock: InitLock) -> bool:
    """Whether this topology misses the stiffness target under any process: ideal angle, densest admissible lattice.

    Uses only the analytical closure and values the lock states, so no data-pack prior bears on a True answer.
    """
    if ir.lattice is None:
        return False
    if lock.isotropic and not isotropy_eligible(ir.lattice.topology, lock.planar):
        return True
    if lock.solid_e_gpa is None and any(t.name == "e_star_gpa" for t in lock.targets):
        return False
    rho = lock.relative_density or min(lock.relative_density_max or RHO_CEILING, RHO_CEILING)
    if lock.inclination_deg is not None:
        angles = [lock.inclination_deg]
    else:
        angles = [5.0 + i * ANGLE_STEP_DEG for i in range(int(85.0 / ANGLE_STEP_DEG) + 1)]
    best = max(evaluate_lattice(ir.lattice.topology, rho, a).e_rel for a in angles)
    return any(t.comparator == ">=" and best * (lock.solid_e_gpa if t.name == "e_star_gpa" else 1.0) < t.threshold
               for t in lock.targets)


def _dense_moves(ir: MetaIR, lock: InitLock, tunable: dict[str, float]) -> list[dict[str, float]]:
    """Fine sweeps of the one-dimensional or uniform-scale parameters the coarse steps could jump over."""
    moves: list[dict[str, float]] = []
    if "fraction_a" in tunable:
        moves += [{"fraction_a": i / 1000 - tunable["fraction_a"]} for i in range(1, 1000)]
    if "thickness_mm" in tunable:
        values = [float(t) for t in range(10, 201, 5)]
        if lock.total_thickness_max_mm is not None:  # the tolerance box must still fit under the cap
            room = lock.total_thickness_max_mm - max(lock.tol_abs_nm / 1e6, 0.0)
            room = min(room, lock.total_thickness_max_mm / (1 + lock.tol_rel))
            values = [room * (1 - i / 40) - 1e-9 for i in range(36)] + values
        moves += [{"thickness_mm": t - tunable["thickness_mm"]} for t in values]
    if "d_H_nm" in tunable:
        for factor in (0.95, 1.05, 0.9, 1.1, 0.85, 1.15):
            moves.append({k: tunable[k] * (factor - 1) for k in ("d_H_nm", "d_L_nm")})
    return moves


def _domain_extremes(name: str, current: float, lock: InitLock) -> list[tuple[float, float]]:
    """(probe_target, step_hint) pairs spanning bracketed geometric headroom up to the legal domain boundary."""
    if name == "n_pairs":
        targets: list[tuple[float, float]] = []
        seen: set[float] = {current}
        for cand in (min(30.0, current + 6.0), min(30.0, current + 12.0), 30.0):
            if cand > current and cand not in seen:
                seen.add(cand)
                targets.append((cand, min(6.0, cand - current)))
        if current > 5.0:
            lo = max(1.0, current - 4.0)
            if lo not in seen:
                targets.append((lo, max(-3.0, lo - current)))
        return targets
    if name == "relative_density":
        hi = lock.relative_density_max or 0.95
        return [(hi, min(0.03, hi - current))] if current < hi - 1e-6 else []
    if name == "thickness_mm":
        return [(200.0, min(25.0, 200.0 - current))] if current < 200.0 else []
    if name == "fraction_a":
        out = []
        if current > 0.05:
            out.append((0.05, -min(0.2, current - 0.05)))
        if current < 0.95:
            out.append((0.95, min(0.2, 0.95 - current)))
        return out
    return []


def _with_tightest_tools(ir: MetaIR, lock: InitLock, packs: DataPacks) -> MetaIR:
    """Substitute tighter-tolerance allow-listed deposition tools for reachability screening."""
    if not ir.layers:
        return ir
    current_ops = {s.operator_id for s in ir.process if s.layer_index is not None}
    better: list[str] = []
    for oid in sorted(current_ops):
        cur = packs.operator(oid)
        if not cur.deposits_material or cur.op_class not in DEPOSITS:
            continue
        for cand in sorted(packs.operators.values(), key=lambda o: (o.thickness_tol_nm, o.t_process_k, o.operator_id)):
            if (cand.deposits_material == cur.deposits_material and cand.op_class in DEPOSITS
                    and cand.thickness_tol_nm < cur.thickness_tol_nm - 1e-9
                    and (lock.process_t_max_k is None or cand.t_process_k <= lock.process_t_max_k)):
                better.append(cand.operator_id)
                break
    if not better:
        return ir
    try:
        return apply_proposal(ir, _probe("SUBSTITUTE_OPERATOR", new_operator_ids=tuple(better[:2])), lock, packs)
    except (SchemaFriction, ValidationError):
        return ir


JOINT_SAMPLES = 13
JOINT_CERTIFY_LIMIT = 6


def _scale_factors(lock: InitLock) -> list[float]:
    """Uniform thickness scales, including those that move the design wavelength to the band's other means."""
    lo, hi = lock.band_lo, lock.band_hi or lock.band_lo
    centre = (lo + hi) / 2
    factors = {round(0.9 + 0.0125 * i, 4) for i in range(17)} | {0.85, 1.15, 2 * lo * hi / (lo + hi) / centre,
                                                               (lo * hi) ** 0.5 / centre}
    return sorted(factors, key=lambda f: (abs(f - 1), f))


def _meets_nominally(rows: list[tuple[float, float]], lock: InitLock) -> bool:
    for target in lock.targets:
        values = [r if target.name == "reflectance" else t if target.name == "transmittance" else 1 - r - t
                  for r, t in rows]
        ok = min(values) >= target.threshold if target.comparator == ">=" else max(values) <= target.threshold
        if not ok:
            return False
    return True


def _joint_search(ir: MetaIR, lock: InitLock, packs: DataPacks) -> tuple[dict[str, float], MetaIR] | None:
    """A certifying pair count and uniform/non-periodic thickness move, searched together (zero tokens).

    For antireflection / upper-bound reflectance or transmittance targets, runs the deterministic bounded
    continuous optimizer first. For periodic Bragg mirrors, pre-screens pair counts and uniform scales on
    the nominal spectrum, then certifies survivors via exact affine TMM.
    """
    tunable = tunable_parameters(ir, lock)
    if not ir.layers or ir.physics_domain not in ("OPTICAL", "RF_THZ") or "d_H_nm" not in tunable or lock.band_lo is None:
        return None
    if any(t.name not in ("reflectance", "transmittance", "absorption") for t in lock.targets):
        return None
    is_ar = any((t.name == "reflectance" and t.comparator == "<=") or (t.name == "transmittance" and t.comparator == ">=")
                for t in lock.targets)
    if is_ar:
        if (opt := optimize_optical_stack(ir, lock, packs)) is not None:
            return opt
    lo, hi = lock.band_lo, lock.band_hi or lock.band_lo
    lams = [lo + (hi - lo) * i / (JOINT_SAMPLES - 1) for i in range(JOINT_SAMPLES)] if hi > lo else [lo]
    current = int(tunable.get("n_pairs", 0))
    max_pairs = 6 if is_ar else 30
    counts = sorted(range(1, max_pairs + 1), key=lambda n: (n < current, abs(n - current))) if current else [0]
    tried = 0
    for pairs in counts:
        batch: list[tuple[dict[str, float], MetaIR]] = []
        for factor in _scale_factors(lock):
            move = {"d_H_nm": tunable["d_H_nm"] * (factor - 1), "d_L_nm": tunable["d_L_nm"] * (factor - 1)}
            if pairs:
                move["n_pairs"] = pairs - current
            move = {k: v for k, v in move.items() if abs(v) > 1e-9}
            if not move:
                continue
            try:
                batch.append((move, apply_proposal(ir, _probe("TUNE_UNIT_CELL_PARAMS", parameter_deltas=move), lock, packs)))
            except (SchemaFriction, ValidationError):
                continue
        if not batch:
            continue
        lines = [f"NOM {optical_stack(edited, lock, packs, lam).encode()} {1 / lam!r}"
                 for _, edited in batch for lam in lams]
        values = [tuple(float(v) for v in line.split()) for line in native.run(lines)]
        for k, (move, edited) in enumerate(batch):
            if not _meets_nominally(values[k * len(lams):(k + 1) * len(lams)], lock):
                continue
            tried += 1
            if evaluate_physics(edited, lock, packs).status == "CERTIFIED":
                return move, edited
            if tried >= JOINT_CERTIFY_LIMIT:
                return None
    return None


def _move_text(move: dict[str, float]) -> str:
    return ", ".join(f"{k} by {v:+.6g}" for k, v in sorted(move.items()))


def joint_levers(ir: MetaIR, lock: InitLock, packs: DataPacks) -> list[CandidateBridgeLever]:
    key = (ir.seal(), lock.seal(), packs.lock_digest)
    if key in _JOINT_CACHE:
        return _JOINT_CACHE[key]
    out: list[CandidateBridgeLever] = []
    tight = _with_tightest_tools(ir, lock, packs)
    for base in (ir, tight) if tight is not ir else (ir,):
        if (found := _joint_search(base, lock, packs)) is None:
            continue
        move, edited = found
        names = tuple(sorted(move))
        if base is not ir:  # two probes: the tighter tools first, then the parameters verified on them
            ops = tuple(sorted({s.operator_id for s in base.process} - {s.operator_id for s in ir.process}))
            out.append(CandidateBridgeLever(
                lever_kind="OPERATOR_SUBSTITUTION", allow_listed_candidates=ops,
                quantitative_requirement=f"substitute these deposition operators, then move {_move_text(move)}"))
        clean = base is ir and not find_conflicts(edited, packs, process_t_max_k=lock.process_t_max_k)
        out.append(CandidateBridgeLever(
            lever_kind="UNIT_CELL_REPARAMETERIZE", allow_listed_candidates=names,
            quantitative_requirement=(f"move {_move_text(move)} together (additive parameter_deltas)"
                                      + (VERIFIED if clean else ""))))
        break
    _JOINT_CACHE[key] = out
    return out


def parameter_levers(ir: MetaIR, lock: InitLock, packs: DataPacks, evaluation: Evaluation) -> list[CandidateBridgeLever]:
    """Unlocked parameter moves that certify the physics closure, or confirm reachability within the domain."""
    if evaluation.physics.status == "CERTIFIED":
        return []
    cache_key = (ir.seal(), lock.seal(), packs.lock_digest)
    if cache_key in _REACH_CACHE:
        hit = _REACH_CACHE[cache_key]
        return [hit] if hit is not None else []
    tunable = tunable_parameters(ir, lock)
    for name, deltas in PARAMETER_STEPS.items():
        if name not in tunable:
            continue
        for delta in deltas:
            try:
                edited = apply_proposal(ir, _probe("TUNE_UNIT_CELL_PARAMS", parameter_deltas={name: delta}), lock, packs)
            except (SchemaFriction, ValidationError):
                continue
            if evaluate_physics(edited, lock, packs).status == "CERTIFIED":
                lever = CandidateBridgeLever(
                    lever_kind="UNIT_CELL_REPARAMETERIZE", allow_listed_candidates=(name,),
                    quantitative_requirement=f"move {name} by about {delta:+g} (additive parameter_deltas)")
                _REACH_CACHE[cache_key] = lever
                return [lever]
    # Multi-step reachability: check current tools first, then tightest allow-listed tools so we never prune prematurely.
    tight_ir = _with_tightest_tools(ir, lock, packs)
    for base_ir in (ir, tight_ir) if tight_ir is not ir else (ir,):
        for name in PARAMETER_STEPS:
            if name not in tunable:
                continue
            cur = tunable[name]
            for bound_val, step_hint in _domain_extremes(name, cur, lock):
                if abs(step_hint) <= 1e-9:
                    continue
                try:
                    extreme = apply_proposal(base_ir, _probe("TUNE_UNIT_CELL_PARAMS", parameter_deltas={name: bound_val - cur}),
                                             lock, packs)
                except (SchemaFriction, ValidationError):
                    continue
                if evaluate_physics(extreme, lock, packs).status == "CERTIFIED":
                    lever = CandidateBridgeLever(
                        lever_kind="UNIT_CELL_REPARAMETERIZE", allow_listed_candidates=(name,),
                        quantitative_requirement=(f"move {name} by about {step_hint:+g} toward {bound_val:g} "
                                                  "(multi-step additive parameter_deltas)"))
                    _REACH_CACHE[cache_key] = lever
                    return [lever]
    for base_ir in (ir, tight_ir) if tight_ir is not ir else (ir,):
        for move in _dense_moves(ir, lock, tunable):
            move = {k: v for k, v in move.items() if abs(v) > 1e-9}
            if not move:
                continue
            try:
                edited = apply_proposal(base_ir, _probe("TUNE_UNIT_CELL_PARAMS", parameter_deltas=move), lock, packs)
            except (SchemaFriction, ValidationError):
                continue
            if evaluate_physics(edited, lock, packs).status != "CERTIFIED":
                continue
            clean = not find_conflicts(edited, packs, process_t_max_k=lock.process_t_max_k)
            text = ", ".join(f"{k} by {v:+.4g}" for k, v in sorted(move.items()))
            lever = CandidateBridgeLever(
                lever_kind="UNIT_CELL_REPARAMETERIZE", allow_listed_candidates=tuple(sorted(move)),
                quantitative_requirement=f"move {text} (additive parameter_deltas)" + (VERIFIED if clean else ""))
            _REACH_CACHE[cache_key] = lever
            return [lever]
    _REACH_CACHE[cache_key] = None
    return []


def tolerance_operator_levers(ir: MetaIR, lock: InitLock, packs: DataPacks, evaluation: Evaluation) -> list[CandidateBridgeLever]:
    """When an operator's own tolerance dominates lock.tol_abs_nm and blocks physics, offer strictly tighter tools."""
    if evaluation.physics.status == "CERTIFIED" or not ir.layers:
        return []
    current_ops = {s.operator_id for s in ir.process if s.layer_index is not None}
    better: list[str] = []
    for oid in sorted(current_ops):
        cur = packs.operator(oid)
        if not cur.deposits_material or cur.op_class not in DEPOSITS:
            continue
        if cur.thickness_tol_nm <= lock.tol_abs_nm + 1e-9:
            continue
        for cand in sorted(packs.operators.values(), key=lambda o: (o.thickness_tol_nm, o.t_process_k, o.operator_id)):
            if (cand.deposits_material == cur.deposits_material and cand.op_class in DEPOSITS
                    and cand.thickness_tol_nm < cur.thickness_tol_nm - 1e-9
                    and (lock.process_t_max_k is None or cand.t_process_k <= lock.process_t_max_k)):
                better.append(cand.operator_id)
                break
    if not better:
        return []
    try:
        sub = apply_proposal(ir, _probe("SUBSTITUTE_OPERATOR", new_operator_ids=tuple(better[:2])), lock, packs)
        ev_sub = evaluate_physics(sub, lock, packs)
    except (SchemaFriction, ValidationError):
        return []
    if ev_sub.status != "CERTIFIED" and ev_sub.tol_margin_rel <= evaluation.physics.tol_margin_rel + 1e-9:
        return []
    certifies = ev_sub.status == "CERTIFIED" and not find_conflicts(sub, packs, process_t_max_k=lock.process_t_max_k)
    return [CandidateBridgeLever(
        lever_kind="OPERATOR_SUBSTITUTION", allow_listed_candidates=tuple(better),
        quantitative_requirement=("substitute deposition operators with tighter thickness tolerance"
                                  + (VERIFIED if certifies else "")))]


def levers_for(ir: MetaIR, lock: InitLock, packs: DataPacks, evaluation: Evaluation) -> list[CandidateBridgeLever]:
    key = (ir.seal(), lock.seal(), packs.lock_digest)
    if key in _LEVERS_CACHE:
        return list(_LEVERS_CACHE[key])
    proc = process_levers(ir, lock, packs)
    if ir.lattice is not None:
        if evaluation.certified:
            _LEVERS_CACHE[key] = ()
            return []
        reach = lattice_reach(ir, lock, packs)
        if reach is None:
            _LEVERS_CACHE[key] = ()
            return []  # proven: no compatible process and geometry of this topology certifies
        out = [*proc, *reach] if (proc and evaluation.physics.status == "CERTIFIED") else list(reach)
        _LEVERS_CACHE[key] = tuple(out)
        return out
    param = parameter_levers(ir, lock, packs, evaluation)
    if evaluation.physics.status != "CERTIFIED" and not any(
            x.quantitative_requirement.endswith(VERIFIED) for x in param):
        param = joint_levers(ir, lock, packs) or param
    tol = tolerance_operator_levers(ir, lock, packs, evaluation)
    out = (proc + tol + param) if (evaluation.physics.status == "INCONCLUSIVE" and tol) else (proc + param + tol)
    _LEVERS_CACHE[key] = tuple(out)
    return out


def _laminate_exclusion(ir: MetaIR, lock: InitLock, packs: DataPacks) -> str | None:
    """Exact feasibility over the one free parameter of a two-phase laminate, its volume fraction."""
    lam = ir.laminate
    a, b = (packs.solids[m] for m in lam.materials)
    delta_t = lock.delta_t_service_k if lock.delta_t_service_k is not None else lam.delta_t_service_k
    strain = abs(a["cte_ppm"] - b["cte_ppm"]) * 1e-6 * delta_t
    if strain > MAX_CTE_STRAIN:
        return (f"thermal mismatch strain {strain:.4f} exceeds {MAX_CTE_STRAIN} at every volume fraction of "
                f"{' / '.join(lam.materials)}")
    k1, k2 = a["k_wmk"], b["k_wmk"]
    lo, hi = 0.0, 1.0
    for target in lock.targets:
        if target.name not in ("k_par", "k_perp"):
            return None
        # k_par is linear in f and 1/k_perp is linear in f, so each target keeps one side of a single root
        u0, u1 = (k2, k1) if target.name == "k_par" else (1 / k2, 1 / k1)
        bound = target.threshold if target.name == "k_par" else 1 / target.threshold
        need_at_least = (target.comparator == ">=") == (target.name == "k_par")
        if u1 == u0:
            if (u0 >= bound) != need_at_least:
                lo, hi = 1.0, 0.0
            continue
        root = (bound - u0) / (u1 - u0)
        if need_at_least == (u1 > u0):
            lo = max(lo, root)
        else:
            hi = min(hi, root)
    if lock.anisotropy_ratio_min is not None:  # k_par/k_perp = 1 + f(1-f)(k1/k2 + k2/k1 - 2)
        spread = k1 / k2 + k2 / k1 - 2
        room = 0.25 - (lock.anisotropy_ratio_min - 1) / spread if spread > 0 else -1.0
        if lock.anisotropy_ratio_min > 1:
            if room < 0:
                return f"no volume fraction of {' / '.join(lam.materials)} reaches the required anisotropy ratio"
            lo, hi = max(lo, 0.5 - room**0.5), min(hi, 0.5 + room**0.5)
    tol = max(lam.fraction_tol, lock.tol_rel)
    lo, hi = lo + (tol if lo > 0 else 0.0), hi - (tol if hi < 1 else 0.0)
    if lo > hi + 1e-9:
        return f"no volume fraction of {' / '.join(lam.materials)} meets every conductivity target at once"
    return None


def _undepositable(ir: MetaIR, lock: InitLock, packs: DataPacks) -> str | None:
    """A material the family cannot drop, with no allow-listed deposition cold enough for what is already there."""
    fixed = list(ir.laminate.materials) if ir.laminate else list(lock.stack_materials)
    ceilings = [packs.t_ceiling(x.material) for x in ir.layers if x.role == "EXISTING"]
    ceilings.append(packs.t_ceiling(material_id(ir.substrate)))
    if lock.process_t_max_k is not None:
        ceilings.append(lock.process_t_max_k)
    ceiling = min(ceilings)
    for material in fixed:
        temps = [o.t_process_k for o in packs.operators.values()
                 if o.deposits_material == material and o.op_class in DEPOSITS]
        if not temps or min(temps) > ceiling:
            return f"no allow-listed operator deposits {material} at or below {ceiling:g} K"
    return None


def _unrepairable_chemistry(ir: MetaIR, lock: InitLock, packs: DataPacks) -> str | None:
    """A chemical-etch conflict on a locked-material or AR task with no clearing etchant or passivation in the pack."""
    is_ar = any((t.name == "reflectance" and t.comparator == "<=") or (t.name == "transmittance" and t.comparator == ">=")
                for t in lock.targets)
    if not (lock.stack_materials or is_ar):
        return None
    conflicts = find_conflicts(ir, packs, process_t_max_k=lock.process_t_max_k)
    chem = [c for c in conflicts if c.kind == "chemistry"]
    if not chem:
        return None
    for o in packs.operators.values():
        if o.op_class in ("ETCH", "RELEASE") and _clears(
                ir, lock, packs, _probe("SUBSTITUTE_OPERATOR", new_operator_ids=(o.operator_id,)), "chemistry"):
            return None
    for mat in ("Al2O3", "SiO2", "TiO2"):
        op = next((o.operator_id for o in sorted(packs.operators.values(), key=lambda o: o.t_process_k)
                   if o.deposits_material == mat and o.conformal), None)
        if op and _clears(ir, lock, packs, _probe("INSERT_PROCESS_BRIDGE", new_operator_ids=(op,)), "chemistry"):
            return None
    return (f"no sealed-pack selective etchant or passivation barrier resolves {chem[0].operator_id} "
            f"attacking {chem[0].material}")


def exclusion_proof(ir: MetaIR, lock: InitLock, packs: DataPacks, evaluation: Evaluation) -> str | None:
    """Why no edit inside this family can certify, or None when that is not proven.

    Only exhaustive finite-domain searches and closed-form bounds count. A lever screen that finds nothing is not a
    proof: it samples single and paired moves, and an undecided enclosure is not a failure.
    """
    if evaluation.certified:
        return None
    if ir.lattice is not None:
        if lock.isotropic and not isotropy_eligible(ir.lattice.topology, lock.planar):
            return f"{ir.lattice.topology} is a directional topology and the lock requires isotropic stiffness"
        if lattice_reach(ir, lock, packs) is None and evaluation.physics.status != "CERTIFIED":
            return "no compatible sealed process and no unlocked geometry of this topology certifies (searched in full)"
        if lattice_reach(ir, lock, packs) is None:
            return "no compatible sealed process prints a certifying geometry of this topology (searched in full)"
        return None
    if reason := _undepositable(ir, lock, packs):
        return reason
    if reason := _unrepairable_chemistry(ir, lock, packs):
        return reason
    if ir.laminate is not None:
        return _laminate_exclusion(ir, lock, packs)
    return None


def repairable(ir: MetaIR, lock: InitLock, packs: DataPacks, evaluation: Evaluation) -> bool:
    """A family stays open unless its exclusion is proven."""
    return exclusion_proof(ir, lock, packs, evaluation) is None


def compile_witness(
    branch: Branch, evaluation: Evaluation, levers: list[CandidateBridgeLever], forward_id: str, reverse_id: str,
    lock: InitLock, packs: DataPacks,
) -> FrontierGapWitness:
    parts = sorted(((v, k) for k, v in evaluation.breakdown.items() if v > 0), reverse=True)
    gaps = list(dict.fromkeys(AXIS_GAP[k] for _, k in parts)) or ["EFFECTIVE_PROPERTY_GAP"]
    if evaluation.physics.regime_flags and evaluation.physics.status == "REFUTED" and not evaluation.physics.results:
        gaps = ["REGIME_VALIDITY_GAP"] + [g for g in gaps if g != "REGIME_VALIDITY_GAP"]
    sens: list[DirectionalSensitivity] = []
    units = {"thermal": "K", "feature": "nm", "overhang": "deg", "tolerance": "nm", "aspect": "1"}
    for c in evaluation.process.conflicts:
        if c.kind in units and not any(s.parameter_symbol == f"{c.kind}_{c.material}" for s in sens):
            sens.append(DirectionalSensitivity(
                parameter_symbol=f"{c.kind}_{c.material}", current_value=c.required, required_threshold=c.achievable,
                unit=units[c.kind], signed_deficit=-abs(c.required - c.achievable), local_gradient=-1.0))
    sens.extend(evaluation.physics.sensitivities)
    if evaluation.physics.status != "CERTIFIED" and len(sens) < 6:
        tunable = tunable_parameters(branch.ir, lock)
        for name in ("n_pairs", "relative_density", "thickness_mm", "fraction_a"):
            if name not in tunable or any(s.parameter_symbol == name for s in sens):
                continue
            step = PARAMETER_STEPS[name][0]
            try:
                probed = apply_proposal(branch.ir, _probe("TUNE_UNIT_CELL_PARAMS", parameter_deltas={name: step}), lock, packs)
                ev_p = evaluate_physics(probed, lock, packs)
            except (SchemaFriction, ValidationError):
                continue
            # Negative gradient means increasing `name` reduces the gap toward certification.
            p_gap_cur = max(0.0, -evaluation.physics.tol_margin_rel)
            p_gap_new = 0.0 if ev_p.status == "CERTIFIED" else max(0.0, -ev_p.tol_margin_rel)
            grad = (p_gap_new - p_gap_cur) / step if abs(step) > 1e-12 else 0.0
            sens.append(DirectionalSensitivity(
                parameter_symbol=name, current_value=float(tunable[name]),
                required_threshold=float(tunable[name] + step), unit="1",
                signed_deficit=-abs(p_gap_cur), local_gradient=round(grad, 6)))
            if len(sens) >= 6:
                break
    briefs = []
    if evaluation.process.certificate is not None:
        briefs.append(evaluation.process.certificate.causal_brief)
    if evaluation.physics.certificate is not None:
        briefs.append(evaluation.physics.certificate.causal_brief)
    if not briefs:
        briefs.append("Enclosure straddles the threshold; no physical refutation was derived.")
    return FrontierGapWitness(
        forward_node_id=forward_id, reverse_node_id=reverse_id, total_distance=min(evaluation.distance, 1.0),
        primary_gap_type=gaps[0], secondary_gap_types=tuple(gaps[1:]), sensitivities=tuple(sens[:6]),
        conflicting_steps=tuple(sorted({c.step_id for c in evaluation.process.conflicts})[:8]),
        bridge_levers=tuple(levers[:4]), causal_brief=" ".join(briefs)[:420],
    )


def validate_proposal(raw: Any, targets: dict[str, str], lock: InitLock, packs: DataPacks, ir: MetaIR) -> LocalProbeProposal:
    """Narrow Hypothesis Contract check (path A). `targets` maps legal target ids to their family."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError as exc:
            raise SchemaFriction(f"not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise SchemaFriction("the proposal must be one JSON object")
    data = {k: v for k, v in raw.items() if v not in (None, [], {}, "")}
    if isinstance(data.get("falsifiable_prediction"), str):  # free prose, never read by a verifier
        data["falsifiable_prediction"] = data["falsifiable_prediction"][:240]
    try:
        proposal = LocalProbeProposal.model_validate(data)
    except ValidationError as exc:
        fields = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:4])
        raise SchemaFriction(f"schema violation: {fields}") from exc
    if proposal.target_id not in targets:
        raise SchemaFriction(f"target_id must be one of {sorted(targets)}")
    materials = domain_materials(ir.physics_domain, packs)
    for old, new in proposal.material_substitutions.items():
        if old in locked_materials(lock) or material_id(new) not in materials:
            raise SchemaFriction(f"material substitution {old} -> {new} is not permitted")
    return proposal


def bridge_status(distance: float, certified: bool, refuted_globally: bool) -> str:
    if certified:
        return "EXACT_CLOSURE"
    if refuted_globally or distance > TAU_BRIDGE:
        return "PROVABLY_INCOMPATIBLE"
    return "BRIDGEABLE_NEAR_MISS"
