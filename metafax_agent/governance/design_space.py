"""Finite, allow-listed design space: reference templates to MetaIR, and the edits a local probe may apply.

The physical layer order is always derived from the deposition order, so reordering a process moves layers.
Materials and parameters that the sealed lock fixes are immutable.
"""

from __future__ import annotations

from typing import Any

from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.schemas.metair import (
    InitLock,
    LatticeSpec,
    LayerSpec,
    MetaIR,
    ProcessOperatorSpec,
    ProcessStep,
    ThermalLaminateSpec,
)
from metafax_agent.schemas.search import LocalProbeProposal
from metafax_agent.sim.evaluate import architecture_digest
from metafax_agent.sim.lattice_materials import (
    annealed,
    lattice_material_class,
    patterning_operators,
    unconverted,
)
from metafax_agent.sim.lattice_mechanics import isotropy_eligible
from metafax_agent.sim.process_dag import material_id
from metafax_agent.storage.sealing import SealTag, seal_jcs

DEPOSITS = ("DEPOSITION", "COATING")
MIRROR_NM = 100.0
TUNABLE = ("n_pairs", "d_H_nm", "d_L_nm", "relative_density", "strut_angle_deg", "feature_um", "thickness_mm",
           "cell_period_mm", "fraction_a")


class SchemaFriction(ValueError):
    """Duhem-Quine path A: the proposal is not well formed for this design. Never a physical refutation."""


def design_signature(ir: MetaIR) -> str:
    """Name-free identity of architecture plus ordered process."""
    ops = [[s.operator_id, s.layer_index, s.target.split("_")[0]] for s in ir.process]
    return seal_jcs(SealTag.METAIR, {"arch": architecture_digest(ir), "period": ir.cell_period_mm, "ops": ops})


def center_wavelength(lock: InitLock) -> float:
    if lock.band_lo is None:
        return 1550.0
    return (lock.band_lo + (lock.band_hi if lock.band_hi is not None else lock.band_lo)) / 2


def operator_for(packs: DataPacks, material: str, toolchain: str | None) -> str:
    """Allow-listed operator depositing `material`, preferring the named toolchain, else the coolest one."""
    options = sorted(
        (op for op in packs.operators.values() if op.deposits_material == material and op.op_class in DEPOSITS),
        key=lambda op: (op.t_process_k, op.operator_id),
    )
    if not options:
        raise SchemaFriction(f"no allow-listed operator deposits '{material}'")
    for op in options:
        if toolchain and op.operator_id.startswith(toolchain):
            return op.operator_id
    return options[0].operator_id


def _steps(items: list[tuple[str, str, int | None]]) -> tuple[ProcessStep, ...]:
    return tuple(ProcessStep(step_id=f"s{i}", operator_id=o, target=t, layer_index=ix) for i, (o, t, ix) in enumerate(items))


def _planar(
    family: dict[str, Any], lock: InitLock, packs: DataPacks, built: list[tuple[LayerSpec, str]],
    extra_steps: list[tuple[str, int]] = (), domain: str = "OPTICAL", morphology: str | None = None,
) -> MetaIR:
    """`built` lists (layer, operator) from the incident side; CAP layers go on top (deposited last),
    integrated FUNCTIONAL coatings and EXISTING layers go below."""
    caps = [(x, operator_for(packs, x.material, None)) for x in lock.existing_layers if x.role == "CAP"]
    coatings = [(x, operator_for(packs, x.material, None)) for x in lock.existing_layers if x.role not in ("EXISTING", "CAP")]
    existing = [x for x in lock.existing_layers if x.role == "EXISTING"]
    deposited = caps + built + coatings
    layers = tuple([x for x, _ in deposited] + existing)
    items = [(op, f"layer_{i}", i) for i, (_, op) in reversed(list(enumerate(deposited)))]
    items += [(op, f"layer_{i}", None) for op, i in extra_steps]
    return MetaIR(
        family_id=family["family_id"], family_label=family["label"], physics_domain=domain,
        morphology_class=morphology or family["morphology_class"], substrate=lock.substrate, layers=layers,
        process=_steps(items),
    )


def lattice_operator(template: dict[str, Any], lock: InitLock, packs: DataPacks) -> ProcessOperatorSpec:
    """The starting process: the named or template toolchain, unless it cannot print the locked solid."""
    op = packs.operator(lock.default_toolchain or template["toolchain"])
    allowed = lattice_material_class(lock, packs)
    if allowed is None or op.deposits_material in allowed:
        return op
    options = patterning_operators(packs, allowed)
    if not options:
        raise SchemaFriction(f"no allow-listed operator prints the locked lattice solid {sorted(allowed)}")
    return options[0]


def instantiate(family: dict[str, Any], lock: InitLock, packs: DataPacks) -> MetaIR:
    """Concrete design for one reference family under this lock."""
    t = family["template"]
    kind = t["kind"]
    lam = center_wavelength(lock)
    tool = lock.default_toolchain or t.get("toolchain")
    if kind == "bragg":
        pairs = lock.n_pairs or t["pairs"]
        high, low = lock.stack_materials if len(lock.stack_materials) == 2 else (t["high"], t["low"])
        if packs.nk(high, lam).real < packs.nk(low, lam).real:
            high, low = low, high
        built = []
        for _ in range(pairs):
            for mat in (high, low):
                d = t["order"] * lam / (4 * packs.nk(mat, lam).real)
                built.append((LayerSpec(material=mat, thickness_nm=round(d, 2)), operator_for(packs, mat, tool)))
        if (lock.n_pairs is None and not lock.existing_layers and len(built) >= 2
                and abs(packs.nk(low, lam) - packs.nk(material_id(lock.substrate), lam)) < 1e-9):
            built.pop()
        return _planar(family, lock, packs, built)
    if kind == "airgap_al":
        high = LayerSpec(material="TiO2", thickness_nm=round(lam / (4 * packs.nk("TiO2", lam).real), 2))
        gap = LayerSpec(material="SiO2", thickness_nm=round(lam / 4, 2), role="SACRIFICIAL")
        mirror = LayerSpec(material="Al", thickness_nm=MIRROR_NM, role="MIRROR")
        built = [(high, operator_for(packs, "TiO2", tool)), (gap, operator_for(packs, "SiO2", tool)),
                 (mirror, "SPUTTER_AL")]
        return _planar(family, lock, packs, built, extra_steps=[("WET_ETCH_HF", 1)])
    if kind == "antireflection":
        mats: tuple[str, ...] = ("MgF2", "Al2O3")
        if len(lock.stack_materials) == 2:
            a, b = lock.stack_materials
            mats = (a, b) if packs.nk(a, lam).real <= packs.nk(b, lam).real else (b, a)
        built = [(LayerSpec(material=m, thickness_nm=round(lam / (4 * packs.nk(m, lam).real), 2)),
                  operator_for(packs, m, tool)) for m in mats]
        return _planar(family, lock, packs, built)
    if kind == "lattice":
        op = lattice_operator(t, lock, packs)
        rho = lock.relative_density or min(t["relative_density"], lock.relative_density_max or 1.0)
        lattice = LatticeSpec(
            topology=t["topology"], material=op.deposits_material or "ACRYLATE",
            relative_density=rho, inclination_deg=lock.inclination_deg or t["inclination_deg"],
            feature_um=lock.feature_um or t["feature_um"],
            feature_tol_um=max(lock.feature_tol_um, lock.tol_abs_nm / 1000,
                               lock.tol_rel * (lock.feature_um or t["feature_um"])),
            density_tol_rel=lock.tol_rel,
        )
        return MetaIR(
            family_id=family["family_id"], family_label=family["label"], physics_domain="MECHANICAL",
            morphology_class=family["morphology_class"], substrate=lock.substrate, lattice=lattice,
            process=annealed(_steps([(op.operator_id, "lattice", None)])),
        )
    if kind == "acoustic":
        layer = LayerSpec(material=t["material"], thickness_nm=t["thickness_mm"] * 1e6)
        return MetaIR(
            family_id=family["family_id"], family_label=family["label"], physics_domain="ACOUSTIC",
            morphology_class=family["morphology_class"], substrate=lock.substrate, layers=(layer,), cell_period_mm=10.0,
            process=_steps([(lock.default_toolchain or t["toolchain"], "layer_0", 0)]),
        )
    if kind == "laminate":
        lam_spec = ThermalLaminateSpec(materials=tuple(t["materials"]), fractions=tuple(t["fractions"]),
                                       delta_t_service_k=lock.delta_t_service_k or 0.0)
        items = [(operator_for(packs, m, None), "laminate", None) for m in reversed(t["materials"])]
        return MetaIR(
            family_id=family["family_id"], family_label=family["label"], physics_domain="THERMAL",
            morphology_class=family["morphology_class"], substrate=lock.substrate, laminate=lam_spec,
            process=_steps(items),
        )
    raise SchemaFriction(f"unknown template kind '{kind}'")


# ----------------------------------------------------------------------------------------------- edits
def domain_materials(physics_domain: str, packs: DataPacks) -> set[str]:
    """Materials the evaluator of this physics domain has data for; nothing else may enter a design."""
    if physics_domain in ("OPTICAL", "RF_THZ"):
        return set(packs.optical)
    if physics_domain == "ACOUSTIC":
        return set(packs.jca) | {"AIR"}
    return set(packs.solids)


def _require_domain(ir: MetaIR, material: str | None, packs: DataPacks, what: str) -> None:
    if material is not None and material not in domain_materials(ir.physics_domain, packs):
        raise SchemaFriction(f"{what}: '{material}' has no sealed {ir.physics_domain.lower()} data")


def locked_materials(lock: InitLock) -> set[str]:
    out = {x.material for x in lock.existing_layers}
    out |= set(lock.stack_materials)
    if lock.solid_material:
        out.add(lock.solid_material)
    return out


def _restack(ir: MetaIR, ordered: list[ProcessStep], layers: list[LayerSpec] | None = None) -> MetaIR:
    """Rebuild layer order from the deposition order of `ordered`; existing layers stay at the bottom."""
    layers = list(layers if layers is not None else ir.layers)
    deposit_steps = [s for s in ordered if s.layer_index is not None]
    existing = [x for x in layers if x.role == "EXISTING"]
    new_layers = [layers[s.layer_index] for s in reversed(deposit_steps)] + existing
    index_of = {s.layer_index: i for i, s in enumerate(reversed(deposit_steps))}
    items = []
    for s in ordered:
        if s.layer_index is not None:
            i = index_of[s.layer_index]
            items.append((s.operator_id, f"layer_{i}", i))
        elif s.target.startswith("layer_") and int(s.target[6:]) in index_of:
            items.append((s.operator_id, f"layer_{index_of[int(s.target[6:])]}", None))
        else:
            items.append((s.operator_id, s.target, None))
    return MetaIR.model_validate({**ir.model_dump(), "layers": [x.model_dump() for x in new_layers],
                                  "process": [s.model_dump() for s in _steps(items)]})


def _with(ir: MetaIR, **changes: Any) -> MetaIR:
    data = ir.model_dump()
    for key, value in changes.items():
        if isinstance(value, (list, tuple)):
            value = [v.model_dump() if hasattr(v, "model_dump") else v for v in value]
        elif hasattr(value, "model_dump"):
            value = value.model_dump()
        data[key] = value
    return MetaIR.model_validate(data)


def _substitute(ir: MetaIR, op: ProcessOperatorSpec, packs: DataPacks, lock: InitLock | None = None) -> MetaIR:
    if ir.lattice is not None and op.op_class == "PATTERNING" and op.deposits_material and lock is not None:
        allowed = lattice_material_class(lock, packs)
        if allowed is not None and op.deposits_material not in allowed:
            raise SchemaFriction(f"{op.operator_id} prints {op.deposits_material}, which the locked lattice solid excludes")
    changed = False
    process, lattice = [], ir.lattice
    for step in ir.process:
        old = packs.operator(step.operator_id)
        same_deposit = op.op_class in DEPOSITS and old.op_class in DEPOSITS and old.deposits_material == op.deposits_material
        same_tooling = (op.op_class == old.op_class == "PATTERNING") or (
            op.op_class in ("ETCH", "RELEASE") and old.op_class in ("ETCH", "RELEASE"))
        if same_deposit or same_tooling:
            if old.etchants and step.target.startswith("layer_"):
                sacrificial = ir.layers[int(step.target[6:])].material
                if not any(sacrificial in packs.etch_attacks.get(e, set()) for e in op.etchants):
                    raise SchemaFriction(f"{op.operator_id} cannot remove the sacrificial {sacrificial}")
            changed = changed or old.operator_id != op.operator_id
            step = ProcessStep(step_id=step.step_id, operator_id=op.operator_id, target=step.target, layer_index=step.layer_index)
            if lattice is not None and step.target == "lattice" and op.deposits_material:
                lattice = LatticeSpec.model_validate({**lattice.model_dump(), "material": op.deposits_material})
        process.append(step)
    if not changed:
        raise SchemaFriction(f"{op.operator_id} has no step it can replace in this process")
    return _with(ir, process=list(annealed(process)) if lattice is not None else process, lattice=lattice)


def coating_operators(lock: InitLock, packs: DataPacks) -> set[str]:
    materials = {x.material for x in lock.existing_layers if x.role != "EXISTING"}
    return {o for o, op in packs.operators.items() if op.deposits_material in materials and op.op_class == "COATING"}


def _invert(ir: MetaIR, pair: tuple[str, str], lock: InitLock, packs: DataPacks) -> MetaIR:
    ops = [s.operator_id for s in ir.process]
    first, second = pair
    if first not in ops or second not in ops or first == second:
        raise SchemaFriction("order_swap_pair must name two different operators present in the process")
    coatings = coating_operators(lock, packs)
    ordered = list(ir.process)
    if (first in coatings) != (second in coatings):
        coat = first if first in coatings else second
        other = second if coat == first else first
        block = [s for s in ordered if s.operator_id == coat]
        rest = [s for s in ordered if s.operator_id != coat]
        ordered = rest + block if ops.index(coat) < ops.index(other) else block + rest
    else:
        a = [i for i, o in enumerate(ops) if o == first]
        b = [i for i, o in enumerate(ops) if o == second]
        if len(a) != len(b):
            raise SchemaFriction("cannot exchange operator blocks of different size")
        for i, j in zip(a, b):
            ordered[i], ordered[j] = ordered[j], ordered[i]
    out = _restack(ir, ordered)
    if unconverted(out):
        raise SchemaFriction("a conversion anneal cannot move ahead of the printing it converts")
    return out


def _swap_material(ir: MetaIR, old: str, new: str, lock: InitLock, packs: DataPacks) -> MetaIR:
    if old in locked_materials(lock):
        raise SchemaFriction(f"'{old}' is fixed by the lock and cannot be substituted")
    if ir.lattice is not None and ir.lattice.material == old:
        ops = [o for o in packs.operators.values() if o.deposits_material == new and o.op_class == "PATTERNING"]
        if not ops:
            raise SchemaFriction(f"no patterning operator builds '{new}'")
        return _substitute(ir, sorted(ops, key=lambda o: o.operator_id)[0], packs, lock)
    if not any(x.material == old for x in ir.layers):
        raise SchemaFriction(f"'{old}' is not part of this design")
    layers = [LayerSpec.model_validate({**x.model_dump(), "material": new}) if x.material == old else x for x in ir.layers]
    toolchain = next((s.operator_id.split("_")[0] for s in ir.process
                      if packs.operator(s.operator_id).deposits_material == old), None)
    new_op = operator_for(packs, new, toolchain)
    process = [ProcessStep(step_id=s.step_id, operator_id=new_op, target=s.target, layer_index=s.layer_index)
               if packs.operator(s.operator_id).deposits_material == old else s for s in ir.process]
    return _with(ir, layers=layers, process=process)


def _insert(ir: MetaIR, op: ProcessOperatorSpec, packs: DataPacks) -> MetaIR:
    items = [(s.operator_id, s.target, s.layer_index) for s in ir.process]
    if ir.lattice is not None:
        if op.deposits_material is None or not op.conformal:
            raise SchemaFriction("only conformal coatings can be inserted on a lattice")
        return _with(ir, process=list(_steps(items + [(op.operator_id, "lattice_coating", None)])))
    etch_at = next((i for i, s in enumerate(ir.process) if packs.operator(s.operator_id).etchants), None)
    if op.deposits_material and etch_at is not None:  # passivate what the etchant would reach
        anchor = next((i for i, x in enumerate(ir.layers) if x.role == "MIRROR"), None)
        if anchor is None:
            raise SchemaFriction("no mirror layer to passivate")
        layers = list(ir.layers)
        layers.insert(anchor, LayerSpec(material=op.deposits_material, thickness_nm=10.0, role="PASSIVATION"))

        def shift(i: int) -> int:
            return i + (i >= anchor)

        shifted = []
        for s in ir.process:
            target = s.target
            if target.startswith("layer_"):
                target = f"layer_{shift(int(target[6:]))}"
            index = None if s.layer_index is None else shift(s.layer_index)
            shifted.append(ProcessStep(step_id=s.step_id, operator_id=s.operator_id, target=target, layer_index=index))
        pos = next(i for i, s in enumerate(shifted) if s.layer_index == anchor + 1) + 1
        shifted.insert(pos, ProcessStep(step_id="new", operator_id=op.operator_id, target=f"layer_{anchor}", layer_index=anchor))
        return _restack(ir, shifted, layers)
    raise SchemaFriction(f"{op.operator_id} has no valid insertion point in this process")


def cap_thickness_tunable(lock: InitLock) -> bool:
    return any(d.startswith("polymer_cap_thickness_nm=tunable") for d in lock.defaults_applied)


def tunable_layer_indices(ir: MetaIR, lock: InitLock) -> list[int]:
    """Indices of optical layers whose individual thickness may be tuned."""
    if ir.physics_domain not in ("OPTICAL", "RF_THZ"):
        return []
    locked_coat_mats = {y.material for y in lock.existing_layers if y.role != "CAP"}
    allow_cap = cap_thickness_tunable(lock)
    out: list[int] = []
    for i, lay in enumerate(ir.layers):
        if lay.role == "CAP" and allow_cap:
            out.append(i)
        elif lay.role == "FUNCTIONAL" and lay.material not in locked_coat_mats:
            out.append(i)
    return out


def tunable_parameters(ir: MetaIR, lock: InitLock) -> dict[str, float]:
    """Current value of every parameter a probe may move (locked quantities are absent)."""
    out: dict[str, float] = {}
    built = [x for x in ir.layers if x.role == "FUNCTIONAL" and x.material not in {y.material for y in lock.existing_layers}]
    if ir.physics_domain in ("OPTICAL", "RF_THZ") and len(built) >= 2:
        high, low = built[0].material, built[1].material
        mats = [x.material for x in built]
        even_bragg = len(built) % 2 == 0 and mats == [high, low] * (len(built) // 2)
        odd_bragg = len(built) >= 3 and len(built) % 2 == 1 and mats == [high, low] * (len(built) // 2) + [high]
        if lock.n_pairs is None and (even_bragg or odd_bragg):
            out["n_pairs"] = (len(built) + 1) // 2
        out["d_H_nm"], out["d_L_nm"] = built[0].thickness_nm, built[1].thickness_nm
        # Expose per-layer thickness keys for non-periodic multilayer stacks (up to 8 independently tunable layers).
        layer_idxs = tunable_layer_indices(ir, lock)
        if len(layer_idxs) <= 8:
            for i in layer_idxs:
                out[f"d_layer_{i}_nm"] = ir.layers[i].thickness_nm
    if ir.lattice is not None:
        if lock.relative_density is None:
            out["relative_density"] = ir.lattice.relative_density
        if lock.inclination_deg is None:
            out["strut_angle_deg"] = ir.lattice.inclination_deg
        if lock.feature_um is None:
            out["feature_um"] = ir.lattice.feature_um
    if ir.physics_domain == "ACOUSTIC":
        out["thickness_mm"] = ir.layers[0].thickness_nm / 1e6
        if ir.cell_period_mm is not None:
            out["cell_period_mm"] = ir.cell_period_mm
    if ir.laminate is not None:
        out["fraction_a"] = ir.laminate.fractions[0]
    return out


def _set_pairs(ir: MetaIR, lock: InitLock, pairs: int) -> MetaIR:
    if not 1 <= pairs <= 30:
        raise SchemaFriction("n_pairs must stay within 1..30")
    coat_materials = {y.material for y in lock.existing_layers}
    idx = [i for i, x in enumerate(ir.layers) if x.role == "FUNCTIONAL" and x.material not in coat_materials]
    odd_bragg = len(idx) % 2 == 1
    unit = [ir.layers[idx[0]], ir.layers[idx[1]]]
    tools = {s.layer_index: s.operator_id for s in ir.process if s.layer_index is not None}
    head = list(range(idx[0]))
    tail = list(range(idx[-1] + 1, len(ir.layers)))
    mid_layers = unit * pairs
    mid_ops = [tools[idx[0]], tools[idx[1]]] * pairs
    if odd_bragg:
        mid_layers.pop()
        mid_ops.pop()
    layers = [ir.layers[i] for i in head] + mid_layers + [ir.layers[i] for i in tail]
    ops = [tools.get(i) for i in head] + mid_ops + [tools.get(i) for i in tail]
    items = [(ops[i], f"layer_{i}", i) for i in reversed(range(len(layers))) if ops[i] is not None]
    items += [(s.operator_id, s.target, None) for s in ir.process if s.layer_index is None]
    return _with(ir, layers=layers, process=list(_steps(items)))


def _tune(ir: MetaIR, lock: InitLock, deltas: dict[str, float]) -> MetaIR:
    out = ir
    # Apply n_pairs first so subsequent per-layer thickness deltas can address newly added layers cleanly.
    ordered = sorted(deltas.items(), key=lambda kv: (kv[0] != "n_pairs", kv[0]))
    for name, delta in ordered:
        current = tunable_parameters(out, lock)
        if name not in current:
            raise SchemaFriction(f"parameters not tunable here: [{name!r}]; tunable: {sorted(current)}")
        value = current[name] + delta
        if value <= 0:
            raise SchemaFriction(f"{name} would become non-positive")
        if name == "n_pairs":
            if abs(delta - round(delta)) > 1e-9:
                raise SchemaFriction("n_pairs changes by whole pairs")
            out = _set_pairs(out, lock, int(round(value)))
        elif name.startswith("d_layer_") and name.endswith("_nm"):
            idx = int(name[len("d_layer_"):-len("_nm")])
            layers = [LayerSpec.model_validate({**x.model_dump(), "thickness_nm": value}) if i == idx else x
                      for i, x in enumerate(out.layers)]
            out = _with(out, layers=layers)
        elif name in ("d_H_nm", "d_L_nm"):
            built = [x for x in out.layers if x.role == "FUNCTIONAL" and x.material not in {y.material for y in lock.existing_layers}]
            material = built[0 if name == "d_H_nm" else 1].material
            out = _with(out, layers=[LayerSpec.model_validate({**x.model_dump(), "thickness_nm": value})
                                     if x.material == material and x.role == "FUNCTIONAL" else x for x in out.layers])
        elif name in ("relative_density", "strut_angle_deg", "feature_um"):
            if name == "relative_density" and value > (lock.relative_density_max or 0.999) + 1e-12:
                raise SchemaFriction("relative_density would exceed the locked ceiling")
            field = "inclination_deg" if name == "strut_angle_deg" else name
            out = _with(out, lattice=LatticeSpec.model_validate({**out.lattice.model_dump(), field: value}))
        elif name == "thickness_mm":
            out = _with(out, layers=[LayerSpec.model_validate({**out.layers[0].model_dump(), "thickness_nm": value * 1e6})])
        elif name == "cell_period_mm":
            out = _with(out, cell_period_mm=value)
        else:
            if not 0 < value < 1:
                raise SchemaFriction("fraction_a must stay inside (0, 1)")
            out = _with(out, laminate=ThermalLaminateSpec.model_validate(
                {**out.laminate.model_dump(), "fractions": [value, 1 - value]}))
    return out


def apply_proposal(ir: MetaIR, proposal: LocalProbeProposal, lock: InitLock, packs: DataPacks) -> MetaIR:
    """Apply only the fields belonging to the proposal's edit operation; returns a new design."""
    out = _edited(ir, proposal, lock, packs)
    if lock.isotropic and out.lattice is not None and not isotropy_eligible(out.lattice.topology, lock.planar):
        raise SchemaFriction(f"{out.lattice.topology} is directional; the lock requires isotropic stiffness")
    return out


def _edited(ir: MetaIR, proposal: LocalProbeProposal, lock: InitLock, packs: DataPacks) -> MetaIR:
    unknown = [o for o in proposal.new_operator_ids if o not in packs.operators]
    if unknown:
        raise SchemaFriction(f"operators not allow-listed: {unknown}")
    op = proposal.edit_operation
    if op in ("SUBSTITUTE_OPERATOR", "INSERT_PROCESS_BRIDGE"):
        if not proposal.new_operator_ids:
            raise SchemaFriction(f"{op} needs new_operator_ids")
        out = ir
        errors = []
        applied = 0
        for oid in proposal.new_operator_ids:
            try:
                if op == "INSERT_PROCESS_BRIDGE":
                    _require_domain(out, packs.operator(oid).deposits_material, packs, oid)
                out = (_substitute(out, packs.operator(oid), packs, lock) if op == "SUBSTITUTE_OPERATOR"
                       else _insert(out, packs.operator(oid), packs))
                applied += 1
            except SchemaFriction as exc:
                errors.append(str(exc))
        if not applied:
            raise SchemaFriction("; ".join(errors))
        return out
    if op == "INVERT_PROCESS_ORDER":
        if proposal.order_swap_pair is None:
            raise SchemaFriction("INVERT_PROCESS_ORDER needs order_swap_pair")
        return _invert(ir, proposal.order_swap_pair, lock, packs)
    if op == "SWAP_SINGLE_MATERIAL":
        if len(proposal.material_substitutions) != 1:
            raise SchemaFriction("SWAP_SINGLE_MATERIAL needs exactly one substitution")
        ((old, new),) = proposal.material_substitutions.items()
        _require_domain(ir, material_id(new), packs, "material substitution")
        return _swap_material(ir, old, material_id(new), lock, packs)
    if op == "TUNE_UNIT_CELL_PARAMS":
        if not proposal.parameter_deltas:
            raise SchemaFriction("TUNE_UNIT_CELL_PARAMS needs parameter_deltas")
        return _tune(ir, lock, proposal.parameter_deltas)
    return ir  # TEST_VALIDITY_BOUNDARY re-checks the current design
