"""The seven sealed RefutationCertificate classes (tags 0x50-0x56)."""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import Field, model_validator

from metafax_agent.schemas.process_state import Frozen
from metafax_agent.storage.sealing import SealTag, seal_jcs

CausalScope = Literal["GLOBAL_IRREDUCIBLE", "SUBSPACE_EXCLUDED", "LOCAL_REPAIRABLE"]


class RefutationCertificate(Frozen):
    TAG: ClassVar[SealTag]

    cert_kind: str
    causal_scope: CausalScope
    family_id: str
    minimal_conflict_ids: tuple[str, ...]
    mep: dict[str, str | float]
    """Minimal Exclusion Predicate: node-id free, the only part used as a negative constraint."""
    causal_brief: str = Field(max_length=420)
    pruned_volume_fraction: float = Field(default=0.1, ge=0, le=1)
    cert_blake3: str = ""

    def compute_seal(self) -> str:
        return seal_jcs(self.TAG, self.model_dump(mode="json", exclude={"cert_blake3"}))

    @property
    def mep_digest(self) -> str:
        return seal_jcs(self.TAG, self.mep)

    @model_validator(mode="after")
    def _seal(self) -> RefutationCertificate:
        expected = self.compute_seal()
        if self.cert_blake3 and self.cert_blake3 != expected:
            raise ValueError("cert_blake3 does not match the canonical payload")
        object.__setattr__(self, "cert_blake3", expected)
        return self


class ThermalBudgetConflictIIS(RefutationCertificate):
    TAG: ClassVar[SealTag] = SealTag.CERT_THERMAL_BUDGET_IIS
    cert_kind: Literal["ThermalBudgetConflictIIS"] = "ThermalBudgetConflictIIS"
    iis_constraints: tuple[str, ...]
    mus_constraints: tuple[str, ...]
    hot_operator: str
    limited_material: str
    t_required_k: float
    t_ceiling_k: float
    delta_t_k: float


class ChemicalIncompatibilityWitness(RefutationCertificate):
    TAG: ClassVar[SealTag] = SealTag.CERT_CHEMICAL_INCOMPATIBILITY
    cert_kind: Literal["ChemicalIncompatibilityWitness"] = "ChemicalIncompatibilityWitness"
    iis_constraints: tuple[str, ...]
    exposed_material: str
    etchant: str
    operator_id: str


class FeatureEnvelopeViolation(RefutationCertificate):
    TAG: ClassVar[SealTag] = SealTag.CERT_FEATURE_ENVELOPE
    cert_kind: Literal["FeatureEnvelopeViolation"] = "FeatureEnvelopeViolation"
    metric: str
    required: float
    achievable: float
    ratio: float
    operator_id: str


class PhysicalBoundViolation(RefutationCertificate):
    TAG: ClassVar[SealTag] = SealTag.CERT_PHYSICAL_BOUND
    cert_kind: Literal["PhysicalBoundViolation"] = "PhysicalBoundViolation"
    bound_name: str
    bound_value: float
    requested_value: float
    unit: str
    bound_details: dict[str, float] = Field(default_factory=dict)
    unsat_core: tuple[str, ...] = ()


class RegimeValidityWitness(RefutationCertificate):
    TAG: ClassVar[SealTag] = SealTag.CERT_REGIME_VALIDITY
    cert_kind: Literal["RegimeValidityWitness"] = "RegimeValidityWitness"
    ratio_name: str
    ratio: float
    limit: float


class ToleranceCollapseWitness(RefutationCertificate):
    TAG: ClassVar[SealTag] = SealTag.CERT_TOLERANCE_COLLAPSE
    cert_kind: Literal["ToleranceCollapseWitness"] = "ToleranceCollapseWitness"
    property_name: str
    threshold: float
    counterexample_value: float
    at_wavelength: float
    counterexample_offsets: dict[str, float]


class MultiRootEnclosureWitness(RefutationCertificate):
    TAG: ClassVar[SealTag] = SealTag.CERT_MULTI_ROOT
    cert_kind: Literal["MultiRootEnclosureWitness"] = "MultiRootEnclosureWitness"
    branches: tuple[float, ...]


CERTIFICATE_CLASSES: dict[str, type[RefutationCertificate]] = {
    c.__name__: c
    for c in (
        ThermalBudgetConflictIIS,
        ChemicalIncompatibilityWitness,
        FeatureEnvelopeViolation,
        PhysicalBoundViolation,
        RegimeValidityWitness,
        ToleranceCollapseWitness,
        MultiRootEnclosureWitness,
    )
}


def load_certificate(payload: dict) -> RefutationCertificate:
    return CERTIFICATE_CLASSES[payload["cert_kind"]].model_validate(payload)
