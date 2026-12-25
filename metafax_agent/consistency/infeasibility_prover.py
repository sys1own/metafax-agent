"""Stage-1A: refute a lock against universal physical bounds before any candidate or LLM call exists."""

from __future__ import annotations

from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.sandbox.z3_worker import solve_mus
from metafax_agent.schemas.certificates import PhysicalBoundViolation
from metafax_agent.schemas.errors import SealingError
from metafax_agent.schemas.metair import InitLock
from metafax_agent.sim import homogenization as hom
from metafax_agent.sim.lattice_materials import (
    CONVERSION_ANNEALS,
    lattice_material_class,
    patterning_operators,
    route_t_k,
)
from metafax_agent.sim.process_dag import material_id


def _violation(lock: InitLock, name: str, bound: float, requested: float, unit: str, brief: str,
               core: tuple[str, ...] = (), **details: float) -> PhysicalBoundViolation:
    return PhysicalBoundViolation(
        family_id="ALL_FAMILIES", causal_scope="GLOBAL_IRREDUCIBLE", minimal_conflict_ids=(name,),
        bound_name=name, bound_value=bound, requested_value=requested, unit=unit, bound_details=details,
        unsat_core=core, causal_brief=brief[:420], pruned_volume_fraction=1.0,
        mep={"kind": "bound", "bound": name, "init_lock": lock.seal()[:24]})


def passivity_witness(family_id: str, eps_samples: list[complex]) -> PhysicalBoundViolation | None:
    """A passive medium needs Im(eps) >= 0 (exp(-iwt) convention) at every frequency."""
    worst = min(z.imag for z in eps_samples)
    if worst >= -1e-12:
        return None
    return PhysicalBoundViolation(
        family_id=family_id, causal_scope="SUBSPACE_EXCLUDED", minimal_conflict_ids=("PASSIVITY_IM_EPS",),
        bound_name="PASSIVITY_IM_EPS", bound_value=0.0, requested_value=worst, unit="1",
        causal_brief=f"Dispersion fit gives Im(eps)={worst:.3g} < 0: it would amplify in a passive structure.",
        mep={"kind": "passivity", "family": family_id})


def stiffness_core(k_max: float, g_max: float, e_required: float, planar: bool) -> tuple[str, ...]:
    """Z3 MUS over compliances x = 1/K, y = 1/G, where 1/E is linear: the request contradicts the bounds."""
    cx, cy = (0.25, 0.25) if planar else (1 / 9, 1 / 3)
    variables = [{"name": "compliance_bulk", "vtype": "C", "lb": None, "ub": None},
                 {"name": "compliance_shear", "vtype": "C", "lb": None, "ub": None}]
    constraints = [
        {"name": "bulk_upper_bound", "terms": {"compliance_bulk": 1}, "sense": ">=", "rhs": 1 / k_max},
        {"name": "shear_upper_bound", "terms": {"compliance_shear": 1}, "sense": ">=", "rhs": 1 / g_max},
        {"name": "requested_stiffness", "terms": {"compliance_bulk": cx, "compliance_shear": cy}, "sense": "<=",
         "rhs": 1 / e_required},
    ]
    result = solve_mus(variables, constraints)
    if result["status"] != "UNSAT":
        raise SealingError("analytical bound is violated but Z3 finds the system satisfiable")
    return tuple(result["unsat_core"])


def prove_physical_infeasibility(lock: InitLock, packs: DataPacks) -> PhysicalBoundViolation | None:
    for target in lock.targets:
        if target.name in ("reflectance", "transmittance", "absorption") and target.comparator == ">=" and target.threshold > 1:
            return _violation(lock, "PASSIVITY_ENERGY", 1.0, target.threshold, "1",
                              f"A passive structure cannot exceed unit {target.name}.")
        if target.name in ("e_star_gpa", "e_star_rel") and target.comparator == ">=":
            rho = lock.relative_density if lock.relative_density is not None else lock.relative_density_max
            rec = packs.solids.get(material_id(lock.solid_material or ""))
            e_s = lock.solid_e_gpa or (rec and rec["e_gpa"])
            nu_s = lock.solid_nu if lock.solid_nu is not None else (rec and rec["nu"])
            if rho is None or not e_s or nu_s is None:
                continue
            unit_scale = e_s if target.name == "e_star_rel" else 1.0
            required = target.threshold * unit_scale
            if lock.isotropic:
                if lock.planar:
                    b = hom.planar_bounds(e_s, nu_s, rho)
                    name = "MILTON_CHERKAEV_PLANAR_HS_UPPER"
                else:
                    k, g = hom.bulk_shear(e_s, nu_s)
                    b = hom.hashin_shtrikman(k, g, 0, 0, rho)
                    name = "HASHIN_SHTRIKMAN_UPPER"
                if required > b["E_hi"]:
                    core = stiffness_core(b["K_hi"], b["G_hi"], required, lock.planar)
                    return _violation(
                        lock, name, b["E_hi"], required, "GPa",
                        f"Requested isotropic E*={required:.4g} GPa exceeds the upper bound E+={b['E_hi']:.4g} GPa "
                        f"(K+={b['K_hi']:.4g}, G+={b['G_hi']:.4g}) at relative density {rho:g}.",
                        core, K_upper=b["K_hi"], G_upper=b["G_hi"], E_upper=b["E_hi"])
            elif required > rho * e_s:
                return _violation(lock, "VOIGT_UPPER", rho * e_s, required, "GPa",
                                  f"Requested E*={required:.4g} GPa exceeds the Voigt bound {rho * e_s:.4g} GPa.")
        if target.name in ("k_par", "k_perp") and target.comparator == ">=" and lock.stack_materials:
            recs = [packs.solids[m]["k_wmk"] for m in lock.stack_materials if m in packs.solids]
            if recs and target.threshold > max(recs):
                return _violation(lock, "WIENER_UPPER", max(recs), target.threshold, "W/mK",
                                  "Effective conductivity cannot exceed the most conductive constituent.")
    if lock.process_t_max_k is not None:
        dep_classes = ("DEPOSITION", "COATING")
        if lock.physics_domain == "OPTICAL":
            mats = set(lock.stack_materials) if lock.stack_materials else set(packs.optical)
            ops = [o for o in packs.operators.values()
                   if o.op_class == "DEPOSITION" and o.deposits_material in mats]
        else:
            ops = [o for o in packs.operators.values() if o.op_class in ("PATTERNING", *dep_classes)]
            if lock.physics_domain == "MECHANICAL" and (allowed := lattice_material_class(lock, packs)):
                ops = patterning_operators(packs, allowed) or ops
        if ops:
            min_t = min(o.t_process_k for o in ops)
            if lock.process_t_max_k < min_t - 1e-9:
                lowest = sorted(o.operator_id for o in ops if abs(o.t_process_k - min_t) <= 1e-9)
                return _violation(
                    lock, "PROCESS_WINDOW_THERMAL_FLOOR", min_t, lock.process_t_max_k, "K",
                    f"Requested process temperature ceiling {lock.process_t_max_k:g} K is strictly below the lowest "
                    f"compatible sealed-pack fabrication operator temperature {min_t:g} K ({', '.join(lowest[:3])}); "
                    "infeasible within the sealed data pack.",
                    ("process_t_max_k", "sealed_pack_operator_t_min"), min_operator_t_k=min_t)
            if lock.physics_domain == "MECHANICAL":  # every print that fits still has to be finished
                floor = min(route_t_k(o, packs) for o in ops)
                if lock.process_t_max_k < floor - 1e-9:
                    op = min(ops, key=lambda o: (route_t_k(o, packs), o.operator_id))
                    return _violation(
                        lock, "PROCESS_WINDOW_THERMAL_FLOOR", floor, lock.process_t_max_k, "K",
                        f"No sealed process finishes this lattice solid below {floor:g} K: {op.operator_id} prints at "
                        f"{op.t_process_k:g} K, but {op.deposits_material} has its properties only after "
                        f"{CONVERSION_ANNEALS[op.operator_id]}. The locked process temperature ceiling is "
                        f"{lock.process_t_max_k:g} K; infeasible within the sealed data pack.",
                        ("process_t_max_k", "sealed_pack_operator_t_min"), min_operator_t_k=floor)
    return None
