"""Process operator contracts (tag 0x64) and the canonical design IR metafax.ir.v1 (tag 0x01)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from metafax_agent.schemas.process_state import Frozen, MorphologyClass, PhysicsDomain
from metafax_agent.storage.sealing import SealTag, seal_jcs

OpClass = Literal["DEPOSITION", "COATING", "PATTERNING", "ETCH", "RELEASE", "ANNEAL", "BONDING"]


class ProcessOperatorSpec(Frozen):
    """A unit fabrication step with explicit pre-conditions, post-conditions and tolerance transfer."""

    operator_id: str
    op_class: OpClass
    deposits_material: str | None = None
    t_process_k: float = 300.0
    d_min_nm: float | None = None
    overhang_deg: float | None = None
    aspect_ratio_limit: float | None = None
    thickness_tol_nm: float = 0.0
    thickness_tol_rel: float = 0.0
    feature_tol_nm: float = 0.0
    etchants: tuple[str, ...] = ()
    conformal: bool = False
    pre_conditions: dict[str, str] = Field(default_factory=dict)
    continuous_params: dict[str, float] = Field(default_factory=dict)
    post_conditions: dict[str, str] = Field(default_factory=dict)
    tolerance_transfer_laws: dict[str, str] = Field(default_factory=dict)
    provenance: str = "EMPIRICAL_PRIOR"

    def seal(self) -> str:
        return seal_jcs(SealTag.PROCESS_OPERATOR_SPEC, self)


class LayerSpec(Frozen):
    material: str
    thickness_nm: float = Field(gt=0)
    tol_nm: float = Field(default=0.0, ge=0)
    role: Literal["FUNCTIONAL", "EXISTING", "SACRIFICIAL", "PASSIVATION", "MIRROR", "CAP"] = "FUNCTIONAL"


class LatticeSpec(Frozen):
    topology: Literal["PYRAMIDAL", "OCTET", "REENTRANT", "GYROID_TPMS", "COLUMNAR", "ISOTROPIC_FOAM", "PLANAR_ISOTROPIC"]
    material: str
    relative_density: float = Field(gt=0, lt=1)
    inclination_deg: float = Field(default=45.0, ge=0, le=90)
    feature_um: float = Field(gt=0)
    feature_tol_um: float = Field(default=0.0, ge=0)
    density_tol_rel: float = Field(default=0.0, ge=0)


class ThermalLaminateSpec(Frozen):
    materials: tuple[str, ...]
    fractions: tuple[float, ...]
    fraction_tol: float = 0.0
    delta_t_service_k: float = 0.0


class ProcessStep(Frozen):
    step_id: str
    operator_id: str
    target: str
    layer_index: int | None = None


class MetaIR(Frozen):
    ir_version: Literal["metafax.ir.v1"] = "metafax.ir.v1"
    family_id: str
    family_label: str
    physics_domain: PhysicsDomain
    morphology_class: MorphologyClass
    incident_medium: str = "air"
    substrate: str
    layers: tuple[LayerSpec, ...] = ()
    """Ordered from the incident side down to the substrate."""
    lattice: LatticeSpec | None = None
    laminate: ThermalLaminateSpec | None = None
    cell_period_mm: float | None = None
    """Lateral unit-cell period of a resonator or porous array (quasi-static regime guard)."""
    process: tuple[ProcessStep, ...]
    declared_assumptions: tuple[str, ...] = ()

    def seal(self) -> str:
        return seal_jcs(SealTag.METAIR, self)


class PropertyTarget(Frozen):
    name: Literal["reflectance", "transmittance", "absorption", "e_star_gpa", "e_star_rel", "k_perp", "k_par"]
    comparator: Literal[">=", "<="]
    threshold: float


class InitLock(Frozen):
    """The sealed task contract (tag 0x07). Nothing downstream may weaken it."""

    directive_text: str
    physics_domain: PhysicsDomain
    targets: tuple[PropertyTarget, ...]
    band_lo: float | None = None
    band_hi: float | None = None
    band_unit: Literal["nm", "Hz"] = "nm"
    tol_abs_nm: float = 0.0
    tol_rel: float = 0.0
    incidence_deg: float = 0.0
    substrate: str = "fused_silica"
    existing_layers: tuple[LayerSpec, ...] = ()
    named_architecture: str | None = None
    n_pairs: int | None = None
    stack_materials: tuple[str, ...] = ()
    solid_material: str | None = None
    isotropic: bool = False
    planar: bool = False
    solid_e_gpa: float | None = None
    solid_nu: float | None = None
    delta_t_service_k: float | None = None
    relative_density_max: float | None = None
    relative_density: float | None = None
    feature_um: float | None = None
    feature_tol_um: float = 0.0
    inclination_deg: float | None = None
    default_toolchain: str | None = None
    process_t_max_k: float | None = None
    pareto: bool = False
    total_thickness_max_mm: float | None = None
    anisotropy_ratio_min: float | None = None
    defaults_applied: tuple[str, ...] = ()

    def seal(self) -> str:
        return seal_jcs(SealTag.INIT_LOCK, self)
