"""The ten universal archetypes: five inherited from the frozen core plus five metamaterial archetypes."""

from __future__ import annotations

from metafax_agent.composition.frozen_bridge import inherited_archetypes

INHERITED = ("ALGEBRAIC_CLOSURE", "PARAM_SWEEP", "ODE_PDE", "FIXED_POINT", "MONTE_CARLO")

METAMATERIAL: dict[str, tuple[str, str]] = {
    # archetype: (implementing module, certified proof mode)
    "EFFECTIVE_MEDIUM_HOMOGENIZATION": ("metafax_agent.sim.homogenization", "RIGOROUS_BOUND_CHECK"),
    "TRANSFER_MATRIX_LAYER_STACK": ("metafax_agent.sim.tmm_affine", "BALANCED_TREE_AFFINE_REDHEFFER"),
    "LATTICE_MECHANICS_CLOSURE": ("metafax_agent.sim.lattice_mechanics", "SCALING_CLOSURE_WITH_STABILITY"),
    "PROCESS_COMPATIBILITY_DAG": ("metafax_agent.sim.process_dag", "SCIP_IIS_Z3_MUS"),
    "TOLERANCE_INTERVAL_CERT": ("metafax_agent.sim.evaluate", "ORDER2_TAYLOR_BOX_ENCLOSURE"),
}


def registry() -> dict[str, tuple[str, str]]:
    frozen = inherited_archetypes()
    out = {name: ("metafax_agent.hypo_verify", frozen.CERTIFIED_PROOF_MODES[frozen.UniversalArchetype[name]][0])
           for name in INHERITED}
    out.update(METAMATERIAL)
    return out
