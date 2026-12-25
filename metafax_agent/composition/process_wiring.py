"""Typed MaterialProcessState transitions: operator pre/post-conditions plus Q^7 dimension and scale guards."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from metafax_agent.composition.frozen_bridge import unit_algebra
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.schemas.metair import LatticeSpec, MetaIR, ProcessOperatorSpec
from metafax_agent.schemas.process_state import IntervalF64, MaterialProcessState
from metafax_agent.sim.process_dag import material_id

# (exponents [M,L,T,I,Theta,N,J], scale to SI, plausible SI magnitude range)
_UNITS: dict[str, tuple[tuple[int, ...], float, tuple[float, float]]] = {
    "nm": ((0, 1, 0, 0, 0, 0, 0), 1e-9, (1e-10, 10.0)),
    "um": ((0, 1, 0, 0, 0, 0, 0), 1e-6, (1e-10, 10.0)),
    "mm": ((0, 1, 0, 0, 0, 0, 0), 1e-3, (1e-10, 10.0)),
    "K": ((0, 0, 0, 0, 1, 0, 0), 1.0, (1.0, 1.0e4)),
    "Hz": ((0, 0, -1, 0, 0, 0, 0), 1.0, (1e-3, 1e16)),
    "GPa": ((1, -1, -2, 0, 0, 0, 0), 1e9, (1.0, 2e12)),
    "deg": ((0, 0, 0, 0, 0, 0, 0), 1.0, (0.0, 360.0)),
    "1": ((0, 0, 0, 0, 0, 0, 0), 1.0, (0.0, 1e6)),
}


class WiringError(ValueError):
    pass


@dataclass(frozen=True)
class Quantity:
    value: float
    unit: str

    @property
    def dimension(self):
        if self.unit not in _UNITS:
            raise WiringError(f"unknown unit '{self.unit}'")
        return unit_algebra().BioUnit(tuple(Fraction(e) for e in _UNITS[self.unit][0]))

    def si(self) -> float:
        _, scale, (lo, hi) = _UNITS[self.unit]
        v = self.value * scale
        if not lo <= abs(v) <= hi and v != 0:
            raise WiringError(f"{self.value} {self.unit} is outside the plausible scale range for its dimension")
        return v


def require_compatible(a: Quantity, b: Quantity) -> tuple[float, float]:
    """SI values of two quantities of identical Q^7 dimension; raises otherwise."""
    if a.dimension != b.dimension:
        raise WiringError(f"dimension mismatch: {a.unit} vs {b.unit}")
    return a.si(), b.si()


def substrate_state(ir: MetaIR, packs: DataPacks) -> MaterialProcessState:
    mat = material_id(ir.substrate)
    cls = packs.surface_class.get(mat, mat)
    present = [mat, *(material_id(x.material) for x in reversed(ir.layers) if x.role == "EXISTING")]
    top = packs.surface_class.get(present[-1], present[-1])
    return MaterialProcessState(
        physics_domain=ir.physics_domain, morphology_class=ir.morphology_class, layer_or_phase_stack=tuple(present),
        top_surface_class=top, accepted_base_classes=frozenset({cls}),
        t_ceiling_k=min(packs.t_ceiling(m) for m in present),
        d_min_feature_nm=1.0, overhang_angle_deg=0.0, aspect_ratio_limit=1.0,
        chemical_immunity_mask=frozenset(e for e, mats in packs.etch_attacks.items() if not mats & set(present)),
        thickness_or_pitch_nm=IntervalF64(lo=0.0, hi=0.0),
    )


def apply_operator(
    state: MaterialProcessState, op: ProcessOperatorSpec, packs: DataPacks, thickness_nm: float = 0.0,
    lattice: LatticeSpec | None = None,
) -> MaterialProcessState:
    """Forward transition. Raises WiringError when a pre-condition fails."""
    hot, ceiling = require_compatible(Quantity(op.t_process_k, "K"), Quantity(state.t_ceiling_k, "K"))
    if hot > ceiling:
        raise WiringError(f"{op.operator_id} runs at {hot:g} K above the {ceiling:g} K ceiling")
    stack = state.layer_or_phase_stack
    for etchant in op.etchants:
        if etchant not in state.chemical_immunity_mask:
            raise WiringError(f"{op.operator_id}: the part is not immune to {etchant}")
    update: dict = {}
    mat = lattice.material if lattice is not None else op.deposits_material
    if op.deposits_material:
        tol = max(op.thickness_tol_nm, op.thickness_tol_rel * thickness_nm)
        cls = packs.surface_class.get(mat, mat)
        update.update(
            layer_or_phase_stack=(*stack, mat), top_surface_class=cls,
            t_ceiling_k=min(state.t_ceiling_k, packs.t_ceiling(mat)),
            chemical_immunity_mask=frozenset(e for e in state.chemical_immunity_mask
                                             if mat not in packs.etch_attacks.get(e, set())),
            thickness_or_pitch_nm=IntervalF64(lo=max(thickness_nm - tol, 0.0), hi=thickness_nm + tol),
        )
    if op.d_min_nm is not None and op.op_class == "PATTERNING":
        require_compatible(Quantity(op.d_min_nm, "nm"), Quantity(state.d_min_feature_nm, "nm"))
        update.update(d_min_feature_nm=op.d_min_nm, overhang_angle_deg=op.overhang_deg or 0.0,
                      aspect_ratio_limit=op.aspect_ratio_limit or 1.0)
        if lattice is not None:
            size = lattice.feature_um * 1000
            spread = op.feature_tol_nm
            update["thickness_or_pitch_nm"] = IntervalF64(lo=max(op.d_min_nm - spread, 0.0), hi=max(op.d_min_nm, size) + spread)
    return MaterialProcessState.model_validate({**state.model_dump(exclude={"state_blake3"}), **update})


def forward_state(ir: MetaIR, packs: DataPacks) -> tuple[MaterialProcessState, int]:
    """State after the longest valid process prefix, and the number of steps applied."""
    state = substrate_state(ir, packs)
    for applied, step in enumerate(ir.process):
        thickness = 0.0
        if step.layer_index is not None and step.layer_index < len(ir.layers):
            thickness = ir.layers[step.layer_index].thickness_nm
        try:
            state = apply_operator(state, packs.operator(step.operator_id), packs, thickness,
                                   ir.lattice if step.target == "lattice" else None)
        except WiringError:
            return state, applied
    return state, len(ir.process)
