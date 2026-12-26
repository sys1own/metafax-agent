"""Zero-token what-if on a certified design. Used by `metafax probe` and the web workspace; writes nothing.

Callers must have audited the workspace first. A probe inside the certified box repeats what the seal already
covers; anything outside it is reported as OUT_OF_CERTIFIED_DOMAIN and is evidence about a different design.
"""

from __future__ import annotations

import math
from typing import Any

from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.governance.design_space import apply_proposal, tunable_parameters
from metafax_agent.schemas.errors import ConfigError, MetafaxError
from metafax_agent.schemas.metair import InitLock, MetaIR
from metafax_agent.schemas.search import LocalProbeProposal
from metafax_agent.sim import homogenization as hom
from metafax_agent.sim import runtime_bridge as native
from metafax_agent.sim import tmm_affine as tmm
from metafax_agent.sim.evaluate import acoustic_stack, evaluate_physics, layer_tolerances, optical_stack
from metafax_agent.sim.lattice_mechanics import evaluate_lattice, isotropy_eligible
from metafax_agent.sim.process_dag import material_id, verify_process

SPECTRUM_POINTS = 61
_BASE = {"proposal_id": "probe", "target_kind": "NEAR_FEASIBLE_BRANCH", "target_id": "probe",
         "expected_gap_axis_closed": "TOLERANCE_MARGIN_GAP", "falsifiable_prediction": "what-if"}


def certified_tolerances(ir: MetaIR, lock: InitLock, packs: DataPacks) -> dict[str, float]:
    """How far each tunable parameter may sit from its certified value and still be covered by the seal."""
    out = {name: 0.0 for name in tunable_parameters(ir, lock)}
    if ir.layers:
        tols = layer_tolerances(ir, lock, packs)
        built = [i for i, x in enumerate(ir.layers)
                 if x.role == "FUNCTIONAL" and x.material not in {y.material for y in lock.existing_layers}]
        for name, offset in (("d_H_nm", 0), ("d_L_nm", 1)):
            if name in out and len(built) > offset:
                material = ir.layers[built[offset]].material
                out[name] = min(tols[i] for i in built if ir.layers[i].material == material)
        for i, tol in enumerate(tols):
            key = f"d_layer_{i}_nm"
            if key in out:
                out[key] = tol
        if "thickness_mm" in out:
            out["thickness_mm"] = tols[0] / 1e6
    if ir.lattice is not None:
        if "relative_density" in out:
            out["relative_density"] = ir.lattice.density_tol_rel * ir.lattice.relative_density
        if "feature_um" in out:
            out["feature_um"] = ir.lattice.feature_tol_um
    if ir.laminate is not None and "fraction_a" in out:
        out["fraction_a"] = ir.laminate.fraction_tol
    return out


def certified_domain(ir: MetaIR, lock: InitLock, packs: DataPacks) -> dict[str, Any]:
    values, tols = tunable_parameters(ir, lock), certified_tolerances(ir, lock, packs)
    return {
        "parameters": {k: {"value": v, "tolerance": tols[k]} for k, v in sorted(values.items())},
        "tol_abs_nm": lock.tol_abs_nm, "tol_rel": lock.tol_rel,
        "band": None if lock.band_lo is None else [lock.band_lo, lock.band_hi or lock.band_lo],
        "band_unit": lock.band_unit,
        "operators": sorted({s.operator_id for s in ir.process}),
    }


def _spectrum(ir: MetaIR, lock: InitLock, packs: DataPacks, lo: float, hi: float) -> dict[str, Any]:
    name = lock.targets[0].name
    n = 1 if hi == lo else SPECTRUM_POINTS
    xs = [lo if n == 1 else lo + (hi - lo) * i / (n - 1) for i in range(n)]
    acoustic = ir.physics_domain == "ACOUSTIC"
    stacks = [(acoustic_stack(ir, lock, packs, x), 1.0) if acoustic else (optical_stack(ir, lock, packs, x), 1 / x)
              for x in xs]
    lines = native.run([f"AFF {st.encode()} {nu!r} 0.0" for st, nu in stacks])
    nominal, low, high, power = [], [], [], 0.0
    for (st, nu), line in zip(stacks, lines):
        r, t = tmm.oracle_rt(st, nu)
        power = max(power, r + t)
        bounds = native.parse_bounds(line)
        r_iv = t_iv = None
        if bounds:
            r_iv = (max(0.0, bounds[0][0]), min(1.0, bounds[0][1]))
            t_iv = (max(0.0, bounds[1][0]), min(1.0, bounds[1][1]))
        if name == "transmittance":
            value, iv = t, t_iv
        elif name == "absorption":
            value, iv = 1 - r - t, None if r_iv is None else (max(0.0, 1 - r_iv[1]), min(1.0, 1 - r_iv[0]))
        else:
            value, iv = r, r_iv
        nominal.append(value)
        low.append(iv[0] if iv else None)
        high.append(iv[1] if iv else None)
    return {
        "x_label": "frequency (Hz)" if acoustic else "wavelength (nm)", "y_label": name, "x": xs,
        "nominal": nominal, "lo": low, "hi": high, "max_power_sum": power, "passive": power <= 1 + 1e-9,
        "interval_kind": "first-order affine enclosure, outward rounded",
    }


def _sweep(ir: MetaIR, lock: InitLock, packs: DataPacks) -> dict[str, Any] | None:
    """Stiffness against density (lattice) or conductivity against fraction (laminate), with the physical bound."""
    if ir.lattice is not None:
        rec = packs.solids.get(ir.lattice.material)
        e_s = lock.solid_e_gpa or (rec and rec["e_gpa"])
        nu = lock.solid_nu if lock.solid_nu is not None else (rec and rec["nu"])
        if not e_s or nu is None:
            return None
        absolute = lock.targets[0].name == "e_star_gpa"
        scale = e_s if absolute else 1.0
        xs = [0.02 + i * 0.01 for i in range(39)]
        k, g = hom.bulk_shear(e_s, nu)
        if not isotropy_eligible(ir.lattice.topology, planar=True):  # directional: an isotropic bound would not apply
            upper = [x * scale for x in xs]
            bound_label = "Voigt upper bound (anisotropic lattice)"
        else:
            upper = [hom.hashin_shtrikman(k, g, 0, 0, x)["E_hi"] / e_s * scale for x in xs]
            bound_label = "isotropic Hashin-Shtrikman upper bound"
        return {
            "x_label": "relative density", "y_label": "E* (GPa)" if absolute else "E* / E_s", "x": xs,
            "nominal": [evaluate_lattice(ir.lattice.topology, x, ir.lattice.inclination_deg).e_rel * scale for x in xs],
            "lo": [None] * len(xs),
            "hi": upper,
            "bound_label": bound_label,
        }
    if ir.laminate is not None and len(ir.laminate.materials) == 2:
        ks = [packs.solids[m]["k_wmk"] for m in ir.laminate.materials]
        xs = [i / 50 for i in range(1, 50)]
        primary = lock.targets[0].name if lock.targets else "k_par"
        index = 0 if primary == "k_par" else 1
        return {
            "x_label": f"fraction of {ir.laminate.materials[0]}", "y_label": primary, "x": xs,
            "nominal": [hom.laminate_conductivity(ks, [x, 1 - x])[index] for x in xs],
            "lo": [None] * len(xs), "hi": [None] * len(xs),
        }
    return None


def probe_design(
    ir_data: dict[str, Any], lock_data: dict[str, Any], packs: DataPacks, *, settings: dict[str, float] | None = None,
    operators: list[str] | None = None, tol_abs_nm: float | None = None, tol_rel: float | None = None,
    band: tuple[float, float] | None = None, curves: bool = False,
) -> dict[str, Any]:
    lock = InitLock.model_validate(lock_data)
    certified_ir = ir = MetaIR.model_validate(ir_data)
    domain = certified_domain(certified_ir, lock, packs)
    outside: list[str] = []
    try:
        if operators:
            ir = apply_proposal(ir, LocalProbeProposal(
                **_BASE, edit_operation="SUBSTITUTE_OPERATOR", new_operator_ids=tuple(operators)), lock, packs)
            outside.append("the process operators differ from the certified process")
        for name, value in (settings or {}).items():
            if isinstance(value, bool) or not math.isfinite(float(value)):
                raise ConfigError(f"{name} must be a finite number")
            current = tunable_parameters(ir, lock)
            if name not in current:
                raise ConfigError(f"'{name}' is not tunable; tunable parameters are {sorted(current)}")
            reference = domain["parameters"].get(name)
            if reference is not None and abs(value - reference["value"]) > reference["tolerance"] + 1e-9:
                outside.append(f"{name} = {value:g} is outside {reference['value']:g} ± {reference['tolerance']:g}")
            if value != current[name]:
                ir = apply_proposal(ir, LocalProbeProposal(
                    **_BASE, edit_operation="TUNE_UNIT_CELL_PARAMS",
                    parameter_deltas={name: float(value) - current[name]}), lock, packs)
    except MetafaxError:
        raise
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    changes: dict[str, Any] = {}
    for key, value, limit in (("tol_abs_nm", tol_abs_nm, lock.tol_abs_nm), ("tol_rel", tol_rel, lock.tol_rel)):
        if value is not None:
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ConfigError(f"{key} must be a non-negative finite number")
            changes[key] = value
            if value > limit + 1e-12:
                outside.append(f"{key} = {value:g} exceeds the certified {limit:g}")
    if band is not None:
        lo, hi = band
        if isinstance(lo, bool) or isinstance(hi, bool) or not (math.isfinite(lo) and math.isfinite(hi)) or lock.band_lo is None or not 0 < lo <= hi:
            raise ConfigError("this design takes no band, or the band is not ordered")
        changes.update(band_lo=lo, band_hi=hi)
        if lo < lock.band_lo - 1e-9 or hi > (lock.band_hi or lock.band_lo) + 1e-9:
            outside.append(f"band {lo:g}-{hi:g} {lock.band_unit} leaves the certified "
                           f"{lock.band_lo:g}-{lock.band_hi or lock.band_lo:g}")
    try:
        probe_lock = InitLock.model_validate({**lock.model_dump(), **changes})
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    process = verify_process(ir, packs, process_t_max_k=probe_lock.process_t_max_k)
    physics = evaluate_physics(ir, probe_lock, packs)
    out: dict[str, Any] = {
        "certifies": process.status == "FEASIBLE" and physics.status == "CERTIFIED",
        "domain_status": "OUT_OF_CERTIFIED_DOMAIN" if outside else "IN_CERTIFIED_DOMAIN",
        "outside": outside, "certified_domain": domain,
        "parameters": tunable_parameters(ir, probe_lock),
        "process": {
            "status": process.status, "t_peak_k": process.t_peak_k,
            "conflicts": [{"name": c.name, "required": c.required, "achievable": c.achievable}
                          for c in process.conflicts[:4]],
        },
        "results": [{"name": r.name, "status": r.status, "nominal": r.nominal, "certified_bound": r.certified_bound,
                     "comparator": r.comparator, "threshold": r.threshold} for r in physics.results],
        "reason": physics.certificate.causal_brief if physics.certificate is not None else "",
        "curve": None,
    }
    if curves:
        if probe_lock.band_lo is not None and ir.layers and ir.physics_domain in ("OPTICAL", "RF_THZ", "ACOUSTIC"):
            out["curve"] = _spectrum(ir, probe_lock, packs, probe_lock.band_lo, probe_lock.band_hi or probe_lock.band_lo)
        else:
            out["curve"] = _sweep(ir, probe_lock, packs)
    return out


def process_flow(ir_data: dict[str, Any], packs: DataPacks) -> list[dict[str, Any]]:
    """The fabrication sequence with, for each step, the lowest temperature ceiling of what is already in place."""
    ir = MetaIR.model_validate(ir_data)
    made = {s.layer_index for s in ir.process if s.layer_index is not None}
    present = [material_id(ir.substrate)] + [x.material for i, x in enumerate(ir.layers) if i not in made]
    steps = []
    for number, step in enumerate(ir.process, start=1):
        op = packs.operator(step.operator_id)
        limiting = min((m for m in present if m in packs.solids), key=packs.t_ceiling, default=None)
        thickness = None
        if step.layer_index is not None and step.layer_index < len(ir.layers):
            thickness = ir.layers[step.layer_index].thickness_nm
        steps.append({
            "number": number, "step_id": step.step_id, "operator_id": step.operator_id, "op_class": op.op_class,
            "target": step.target, "material": op.deposits_material, "thickness_nm": thickness,
            "t_process_k": op.t_process_k,
            "surviving_t_ceiling_k": None if limiting is None else packs.t_ceiling(limiting),
            "limited_by": limiting, "d_min_nm": op.d_min_nm, "overhang_deg": op.overhang_deg,
            "feature_tol_nm": op.feature_tol_nm, "thickness_tol_nm": op.thickness_tol_nm,
            "thickness_tol_rel": op.thickness_tol_rel, "etchants": list(op.etchants),
        })
        if op.deposits_material:
            present.append(op.deposits_material)
    return steps
