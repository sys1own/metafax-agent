"""Which named materials a thermal laminate or an acoustic absorber can actually be built from.

The lock carries them in `stack_materials`: two laminate constituents, or one absorber material. As with lattices,
a material is only bound when the sealed packs can build it; a process never silently stands in for another material.
"""

from __future__ import annotations

from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.schemas.metair import InitLock

LAYER_CLASSES = ("DEPOSITION", "COATING")


def unbuildable_stack_reason(lock: InitLock, packs: DataPacks) -> str:
    """Why the locked laminate or absorber materials cannot be built, or an empty string when they can."""
    domain, named = lock.physics_domain, lock.stack_materials
    if domain not in ("THERMAL", "ACOUSTIC"):
        return ""
    if lock.solid_material:
        return f"'solid_material' names a lattice solid and does not apply to {domain.lower()} tasks"
    if not named:
        return ""
    listed = "/".join(named)
    if domain == "ACOUSTIC":
        built = sorted({d["template"]["material"] for d in packs.dags if d["physics_domain"] == "ACOUSTIC"})
        if len(named) == 1 and named[0] in built:
            return ""
        return (f"no sealed reference family or process builds a {listed} absorber; sealed absorber materials are "
                f"{', '.join(built)}")
    layers = {op.deposits_material for op in packs.operators.values() if op.op_class in LAYER_CLASSES}
    usable = sorted(m for m in layers if m in packs.solids)
    if len(named) != 2 or named[0] == named[1]:
        return f"a thermal laminate needs two different constituents, not {listed}"
    if missing := [m for m in named if m not in usable]:
        return f"no sealed process deposits {missing[0]} as a laminate layer; sealed layer solids are {', '.join(usable)}"
    return ""
