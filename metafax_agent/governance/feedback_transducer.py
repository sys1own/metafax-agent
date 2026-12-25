"""Deterministic verifier feedback: allow-listed levers, FrontierGapWitness compilation, Duhem-Quine routing.

Path A (malformed probe) earns nothing and never reaches the ledger; path B (numerically inconclusive) never
prunes; only path C, a sealed certificate, becomes a negative constraint.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.governance.bidirectional_frontier import TAU_BRIDGE, Branch, Evaluation
from metafax_agent.governance.design_space import (
    DEPOSITS,
    SchemaFriction,
    apply_proposal,
    coating_operators,
    locked_materials,
    tunable_parameters,
)
from metafax_agent.schemas.metair import InitLock, MetaIR
from metafax_agent.schemas.search import (
    CandidateBridgeLever,
    DirectionalSensitivity,
    FrontierGapWitness,
    LocalProbeProposal,
)
from metafax_agent.sim.evaluate import evaluate_physics
from metafax_agent.sim.process_dag import Conflict, find_conflicts

AXIS_GAP = {
    "thermal": "THERMAL_CEILING_GAP", "res": "FEATURE_RESOLUTION_GAP", "geo": "FEATURE_RESOLUTION_GAP",
    "dim": "FEATURE_RESOLUTION_GAP", "chem": "MATERIAL_INTERFACE_GAP", "int": "MATERIAL_INTERFACE_GAP",
    "prop": "EFFECTIVE_PROPERTY_GAP", "tol": "TOLERANCE_MARGIN_GAP",
}
PARAMETER_STEPS = {"n_pairs": (1, 2, 3), "relative_density": (0.01, 0.02), "strut_angle_deg": (-5.0, 5.0),
                   "thickness_mm": (10.0, 25.0), "cell_period_mm": (-2.0, -4.0), "fraction_a": (-0.2, 0.2)}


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
    return not any(c.kind == kind for c in find_conflicts(edited, packs, process_t_max_k=lock.process_t_max_k))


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


_REACH_CACHE: dict[tuple[str, str], CandidateBridgeLever | None] = {}


def _domain_extremes(name: str, current: float, lock: InitLock) -> list[tuple[float, float]]:
    """(probe_target, step_hint) pairs at a reachable boundary of a tunable parameter."""
    if name == "n_pairs":
        return [(min(30.0, max(12.0, current + 6.0)), min(3.0, 30.0 - current))] if current < 30 else []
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


def parameter_levers(ir: MetaIR, lock: InitLock, packs: DataPacks, evaluation: Evaluation) -> list[CandidateBridgeLever]:
    """Unlocked parameter moves that certify the physics closure, or confirm reachability within the domain."""
    if evaluation.physics.status == "CERTIFIED":
        return []
    cache_key = (ir.seal(), lock.seal())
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
    # Multi-step reachability: never prune a family if its legal domain boundary (with tightest allow-listed tools) certifies.
    tight_ir = _with_tightest_tools(ir, lock, packs)
    for name in PARAMETER_STEPS:
        if name not in tunable:
            continue
        cur = tunable[name]
        for bound_val, step_hint in _domain_extremes(name, cur, lock):
            if abs(step_hint) <= 1e-9:
                continue
            try:
                extreme = apply_proposal(tight_ir, _probe("TUNE_UNIT_CELL_PARAMS", parameter_deltas={name: bound_val - cur}),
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
    _REACH_CACHE[cache_key] = None
    return []


def tolerance_operator_levers(ir: MetaIR, lock: InitLock, packs: DataPacks, evaluation: Evaluation) -> list[CandidateBridgeLever]:
    """When physics is tolerance-limited (not CERTIFIED), offer allow-listed deposition tools with tighter thickness tolerance."""
    if evaluation.physics.status == "CERTIFIED" or not ir.layers:
        return []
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
        return []
    return [CandidateBridgeLever(
        lever_kind="OPERATOR_SUBSTITUTION", allow_listed_candidates=tuple(better),
        quantitative_requirement="substitute deposition operators with tighter thickness tolerance")]


def levers_for(ir: MetaIR, lock: InitLock, packs: DataPacks, evaluation: Evaluation) -> list[CandidateBridgeLever]:
    proc = process_levers(ir, lock, packs)
    tol = tolerance_operator_levers(ir, lock, packs, evaluation)
    param = parameter_levers(ir, lock, packs, evaluation)
    if evaluation.physics.status == "INCONCLUSIVE":
        return proc + tol + param
    return proc + param + tol


def repairable(evaluation: Evaluation, levers: list[CandidateBridgeLever]) -> bool:
    """A family survives only if every failing side has a verified single edit."""
    if evaluation.certified or route(evaluation) == "PATH_B":
        return True
    kinds = {lever.lever_kind for lever in levers}
    if evaluation.process.status != "FEASIBLE" and not kinds - {"UNIT_CELL_REPARAMETERIZE"}:
        return False
    if evaluation.process.status != "FEASIBLE":
        chem = any(c.kind == "chemistry" for c in evaluation.process.conflicts)
        if chem and not any("release" in x.quantitative_requirement or x.lever_kind == "INTERLAYER_PASSIVATION" for x in levers):
            return False
    if evaluation.physics.status == "REFUTED" and "UNIT_CELL_REPARAMETERIZE" not in kinds:
        return False
    return True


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
    materials = set(packs.solids) | set(packs.optical) | set(packs.jca)
    for old, new in proposal.material_substitutions.items():
        if old in locked_materials(lock) or new not in materials:
            raise SchemaFriction(f"material substitution {old} -> {new} is not permitted")
    return proposal


def bridge_status(distance: float, certified: bool, refuted_globally: bool) -> str:
    if certified:
        return "EXACT_CLOSURE"
    if refuted_globally or distance > TAU_BRIDGE:
        return "PROVABLY_INCOMPATIBLE"
    return "BRIDGEABLE_NEAR_MISS"
