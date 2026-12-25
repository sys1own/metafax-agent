"""Which solids, and so which patterning processes, a lock allows a lattice to be built from.

A lattice's stiffness, yield strength and process are one material system. A lock that names a solid, or states its
modulus, therefore restricts both the solid a design may use and the operators that can print it; a polymer process
never silently inherits a ceramic modulus.
"""

from __future__ import annotations

from collections.abc import Iterable

from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.schemas.metair import InitLock, MetaIR, ProcessOperatorSpec, ProcessStep
from metafax_agent.sim.process_dag import material_id

SILICA_CLASS = frozenset({"FUSED_SILICA", "SiO2", "POSS_SILICA"})
CLASSES = {
    "ceramic": frozenset({"Al2O3", "TiO2", "Si3N4"}) | SILICA_CLASS,
    "polymer": frozenset({"ACRYLATE", "IPDIP", "SU8", "PDMS", "POLYIMIDE_PI2611", "OPTICAL_POLYMER"}),
    "metal": frozenset({"Al", "COPPER"}),
}
"""Words a directive may use for a lattice solid without naming one."""
MODULUS_MATCH = 1.5
"""A sealed solid stands in for a stated E_s only when the two moduli agree within this factor."""
CONTRADICTION = 3.0
"""A stated E_s this far from the named solid's sealed modulus describes some other material."""
CONVERSION_ANNEALS = {"2GL_POSS": "ANNEAL_POSS_923K"}
"""Printing steps whose solid only has its data-pack properties after a furnace step."""


def annealed(process: Iterable[ProcessStep]) -> tuple[ProcessStep, ...]:
    """A lattice process with each conversion anneal directly after the printing that needs it, and none left over."""
    steps: list[tuple[str, str, int | None]] = []
    for step in process:
        if step.target == "lattice" and step.operator_id in CONVERSION_ANNEALS.values():
            continue
        steps.append((step.operator_id, step.target, step.layer_index))
        if step.target == "lattice" and (anneal := CONVERSION_ANNEALS.get(step.operator_id)):
            steps.append((anneal, "lattice", None))
    return tuple(ProcessStep(step_id=f"s{i}", operator_id=o, target=t, layer_index=x) for i, (o, t, x) in enumerate(steps))


def unconverted(ir: MetaIR) -> bool:
    """Whether a printed solid is missing, or precedes, the anneal that gives it its properties."""
    return any(
        step.target == "lattice" and (anneal := CONVERSION_ANNEALS.get(step.operator_id)) is not None
        and not any(later.operator_id == anneal for later in ir.process[i + 1:])
        for i, step in enumerate(ir.process))


def route_t_k(op: ProcessOperatorSpec, packs: DataPacks) -> float:
    """The hottest step needed to turn this operator's print into its finished solid."""
    anneal = CONVERSION_ANNEALS.get(op.operator_id)
    return max(op.t_process_k, packs.operator(anneal).t_process_k) if anneal else op.t_process_k


def patterning_operators(packs: DataPacks, materials: frozenset[str] | None = None) -> list[ProcessOperatorSpec]:
    """Allow-listed operators that print a solid, coolest first, restricted to `materials` when given."""
    return sorted(
        (op for op in packs.operators.values()
         if op.op_class == "PATTERNING" and op.deposits_material
         and (materials is None or op.deposits_material in materials)),
        key=lambda op: (route_t_k(op, packs), op.operator_id))


def material_class(name: str) -> frozenset[str]:
    """The sealed solids that are the same material as `name`."""
    if name in CLASSES:
        return CLASSES[name]
    canonical = material_id(name)
    return SILICA_CLASS if canonical in SILICA_CLASS else frozenset({canonical})


def lattice_material_class(lock: InitLock, packs: DataPacks) -> frozenset[str] | None:
    """Solids this lock permits for a lattice. None: unrestricted. Empty: no sealed solid matches the stated modulus."""
    if lock.solid_material:
        return material_class(lock.solid_material)
    if lock.solid_e_gpa is None:
        return None
    return frozenset(
        op.deposits_material for op in patterning_operators(packs)
        if op.deposits_material in packs.solids
        and 1 / MODULUS_MATCH <= packs.solids[op.deposits_material]["e_gpa"] / lock.solid_e_gpa <= MODULUS_MATCH)


def unbuildable_reason(lock: InitLock, packs: DataPacks) -> str:
    """Why no sealed process can print the locked lattice solid, or an empty string when one can."""
    if lock.physics_domain != "MECHANICAL":
        return ""
    allowed = lattice_material_class(lock, packs)
    if allowed is not None and patterning_operators(packs, allowed):
        if lock.solid_material and lock.solid_e_gpa:
            moduli = [packs.solids[m]["e_gpa"] for m in allowed if m in packs.solids]
            if moduli and all(max(lock.solid_e_gpa / e, e / lock.solid_e_gpa) > CONTRADICTION for e in moduli):
                return (f"the directive states E_s = {lock.solid_e_gpa:g} GPa but names {lock.solid_material}, whose "
                        f"sealed record has E = {moduli[0]:g} GPa")
        return ""
    if allowed is None:
        return ""
    sealed = ", ".join(sorted({op.deposits_material for op in patterning_operators(packs)}))
    wanted = f"a {lock.solid_material} lattice" if lock.solid_material else \
        f"a lattice solid with E_s near {lock.solid_e_gpa:g} GPa"
    return f"no sealed patterning process fabricates {wanted}; sealed lattice solids are {sealed}"
