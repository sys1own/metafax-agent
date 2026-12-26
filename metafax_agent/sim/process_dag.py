"""PROCESS_COMPATIBILITY_DAG: ordered fabrication steps as a 0/1 system with minimal conflict extraction.

SCIP supplies the irreducible infeasible subsystem and Z3 an independent minimal unsat core. They must agree on
feasibility; a disagreement is an integrity fault, never a verdict.
"""

from __future__ import annotations

from dataclasses import dataclass

from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.sandbox.scip_worker import solve_feasibility
from metafax_agent.sandbox.z3_worker import solve_mus
from metafax_agent.schemas.certificates import (
    ChemicalIncompatibilityWitness,
    FeatureEnvelopeViolation,
    RefutationCertificate,
    ThermalBudgetConflictIIS,
)
from metafax_agent.schemas.errors import SealingError
from metafax_agent.schemas.metair import MetaIR

SUBSTRATE_ALIASES = {"fused_silica": "FUSED_SILICA", "silica": "FUSED_SILICA", "silicon": "Si", "si": "Si"}


def material_id(name: str) -> str:
    return SUBSTRATE_ALIASES.get(name.lower(), name)


@dataclass(frozen=True)
class Conflict:
    kind: str
    """thermal | chemistry | feature | overhang | aspect | tolerance"""
    step_id: str
    operator_id: str
    element_id: str
    material: str
    required: float
    achievable: float
    etchant: str = ""

    @property
    def name(self) -> str:
        return f"{self.kind}_{self.element_id}_vs_{self.step_id}"


@dataclass(frozen=True)
class ProcessReport:
    status: str
    """FEASIBLE | INFEASIBLE"""
    conflicts: tuple[Conflict, ...]
    iis: tuple[str, ...]
    mus: tuple[str, ...]
    certificate: RefutationCertificate | None
    t_peak_k: float
    step_count: int


def find_conflicts(ir: MetaIR, packs: DataPacks, process_t_max_k: float | None = None) -> list[Conflict]:
    """Walk the ordered process; every step is checked against what already exists on the wafer."""
    present: list[tuple[str, str, str]] = [("substrate", material_id(ir.substrate), "EXISTING")]
    for i, lay in reversed(list(enumerate(ir.layers))):
        if lay.role == "EXISTING":
            present.append((f"existing_{i}", material_id(lay.material), "EXISTING"))
    out: list[Conflict] = []
    for step in ir.process:
        op = packs.operator(step.operator_id)
        for element, material, _role in present:
            ceiling = packs.t_ceiling(material)
            if op.t_process_k > ceiling:
                out.append(Conflict("thermal", step.step_id, op.operator_id, element, material, op.t_process_k, ceiling))
        if process_t_max_k is not None and op.t_process_k > process_t_max_k:
            out.append(Conflict("thermal", step.step_id, op.operator_id, "process_t_max", "INIT_LOCK_T_MAX",
                                op.t_process_k, process_t_max_k))
        for etchant in op.etchants:
            attacked = packs.etch_attacks.get(etchant, set())
            for idx, (element, material, role) in enumerate(present):
                covered = any(r == "PASSIVATION" and m not in attacked for _, m, r in present[idx + 1 :])
                if material in attacked and role != "SACRIFICIAL" and element != step.target and not covered:
                    out.append(Conflict("chemistry", step.step_id, op.operator_id, element, material, 1.0, 0.0, etchant))
        lat = ir.lattice
        if lat is not None and step.target == "lattice" and op.op_class == "PATTERNING":
            required_nm = lat.feature_um * 1000
            if op.d_min_nm is not None and op.d_min_nm > required_nm:
                out.append(Conflict("feature", step.step_id, op.operator_id, "d_min", lat.material, required_nm, op.d_min_nm))
            if lat.feature_tol_um > 0 and op.feature_tol_nm > lat.feature_tol_um * 1000:
                out.append(Conflict("tolerance", step.step_id, op.operator_id, "feature_tol", lat.material,
                                    lat.feature_tol_um * 1000, op.feature_tol_nm))
            if op.overhang_deg is not None and op.overhang_deg < lat.inclination_deg:
                out.append(Conflict("overhang", step.step_id, op.operator_id, "strut_angle", lat.material,
                                    lat.inclination_deg, op.overhang_deg))
        if op.deposits_material and op.op_class in ("DEPOSITION", "COATING", "PATTERNING"):
            role = "FUNCTIONAL"
            if step.layer_index is not None and 0 <= step.layer_index < len(ir.layers):
                role = ir.layers[step.layer_index].role
            material = op.deposits_material
            if ir.lattice is not None and step.target == "lattice":
                material = ir.lattice.material
            present.append((step.step_id, material, role))
    return out


def constraint_system(ir: MetaIR, conflicts: list[Conflict]) -> tuple[list[dict], list[dict]]:
    names: dict[str, str] = {}
    cons: list[dict] = []
    for c in conflicts:
        for var in (f"e_{c.element_id}", f"s_{c.step_id}"):
            if var not in names:
                names[var] = var
                cons.append({"name": f"activate_{var}", "terms": {var: 1}, "sense": ">=", "rhs": 1})
        cons.append({"name": c.name, "terms": {f"e_{c.element_id}": 1, f"s_{c.step_id}": 1}, "sense": "<=", "rhs": 1})
    return [{"name": v} for v in names], cons


def _certificate(ir: MetaIR, conflicts: list[Conflict], iis: list[str], mus: list[str]) -> RefutationCertificate:
    by_name = {c.name: c for c in conflicts}
    core = [by_name[n] for n in iis if n in by_name] or [by_name[n] for n in mus if n in by_name]
    c = core[0]
    common = {"family_id": ir.family_id, "causal_scope": "LOCAL_REPAIRABLE",
              "minimal_conflict_ids": tuple(sorted({c.step_id, c.element_id}))}
    if c.kind == "thermal":
        if c.element_id == "process_t_max":
            brief = (f"Step {c.step_id} ({c.operator_id}) needs {c.required:.0f} K but the locked process temperature "
                     f"ceiling is {c.achievable:.0f} K (deficit {c.required - c.achievable:.0f} K).")
        else:
            brief = (f"Step {c.step_id} ({c.operator_id}) needs {c.required:.0f} K but {c.material} already on the part "
                     f"survives only {c.achievable:.0f} K (deficit {c.required - c.achievable:.0f} K).")
        return ThermalBudgetConflictIIS(
            **common, iis_constraints=tuple(iis), mus_constraints=tuple(mus), hot_operator=c.operator_id,
            limited_material=c.material, t_required_k=c.required, t_ceiling_k=c.achievable,
            delta_t_k=c.required - c.achievable, causal_brief=brief,
            mep={"kind": "thermal", "operator": c.operator_id, "material_below": c.material})
    if c.kind == "chemistry":
        brief = (f"Etchant {c.etchant} in {c.operator_id} attacks exposed {c.material} ({c.element_id}) that is "
                 "neither sacrificial nor passivated.")
        return ChemicalIncompatibilityWitness(
            **common, iis_constraints=tuple(iis), exposed_material=c.material, etchant=c.etchant,
            operator_id=c.operator_id, causal_brief=brief,
            mep={"kind": "chemistry", "operator": c.operator_id, "material_below": c.material})
    metric = {"feature": "d_min_nm", "overhang": "overhang_deg", "tolerance": "feature_tol_nm"}[c.kind]
    ratio = c.required / max(c.achievable, 1e-9) if c.kind == "overhang" else c.achievable / max(c.required, 1e-9)
    brief = (f"{c.operator_id} achieves {metric}={c.achievable:g} but the design requires {c.required:g} "
             f"({c.kind} envelope violated).")
    return FeatureEnvelopeViolation(
        **common, metric=metric, required=c.required, achievable=c.achievable, ratio=ratio,
        operator_id=c.operator_id, causal_brief=brief,
        mep={"kind": c.kind, "operator": c.operator_id, "metric": metric, "required": c.required})


_SOLVER_CACHE: dict[str, tuple[list[str], list[str]]] = {}


def _solve(variables: list[dict], constraints: list[dict]) -> tuple[list[str], list[str]]:
    key = repr(constraints)
    if key not in _SOLVER_CACHE:
        mus = solve_mus(variables, constraints)
        scip = solve_feasibility(variables, constraints)
        if mus["status"] != "UNSAT":
            raise SealingError(f"Z3 found a conflict system satisfiable: {mus['status']}")
        if scip["status"] == "FEASIBLE":
            raise SealingError("SCIP and Z3 disagree on process-DAG feasibility")
        core = sorted(mus["unsat_core"])
        _SOLVER_CACHE[key] = (sorted(scip.get("iis_constraints") or core), core)
    return _SOLVER_CACHE[key]


def verify_process(ir: MetaIR, packs: DataPacks, process_t_max_k: float | None = None) -> ProcessReport:
    conflicts = find_conflicts(ir, packs, process_t_max_k=process_t_max_k)
    t_peak = max((packs.operator(s.operator_id).t_process_k for s in ir.process), default=300.0)
    if not conflicts:
        return ProcessReport("FEASIBLE", (), (), (), None, t_peak, len(ir.process))
    variables, constraints = constraint_system(ir, conflicts)
    iis, mus = _solve(variables, constraints)
    return ProcessReport(
        "INFEASIBLE", tuple(conflicts), tuple(iis), tuple(mus), _certificate(ir, conflicts, iis, mus), t_peak,
        len(ir.process),
    )
