"""Unified MaterialProcessState (tag 0x60): directional fabrication state shared by both search frontiers.

In a forward node the invariants are capabilities reached so far; in a reverse node they are requirements of the
remaining suffix. The record is frozen and self-sealing: state_blake3 is recomputed on every construction.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_serializer, model_validator

from metafax_agent.storage.sealing import SealTag, seal_jcs

PhysicsDomain = Literal["OPTICAL", "ACOUSTIC", "MECHANICAL", "THERMAL", "RF_THZ"]
MorphologyClass = Literal[
    "PLANAR_STACK", "TRUSS_LATTICE", "TPMS_SHELL", "RESONATOR_ARRAY", "GRADED_POROUS", "HYBRID_COMPOSITE"
]


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class IntervalF64(Frozen):
    lo: float
    hi: float

    @model_validator(mode="after")
    def _ordered(self) -> IntervalF64:
        if self.lo > self.hi:
            raise ValueError(f"interval lo={self.lo} exceeds hi={self.hi}")
        return self

    @property
    def width(self) -> float:
        return self.hi - self.lo

    def contains(self, other: IntervalF64) -> bool:
        return self.lo <= other.lo and other.hi <= self.hi


class AffineIntervalBox(Frozen):
    """nominal + sum(error_terms[s] * eps_s), eps_s in [-1, 1]; shared symbols carry correlation."""

    nominal: float
    error_terms: dict[str, float] = Field(default_factory=dict)

    def interval(self) -> IntervalF64:
        rad = sum(abs(v) for v in self.error_terms.values())
        return IntervalF64(lo=self.nominal - rad, hi=self.nominal + rad)


class MaterialProcessState(Frozen):
    physics_domain: PhysicsDomain
    morphology_class: MorphologyClass
    layer_or_phase_stack: tuple[str, ...]
    top_surface_class: str
    accepted_base_classes: frozenset[str]
    t_ceiling_k: float
    d_min_feature_nm: float
    overhang_angle_deg: float
    aspect_ratio_limit: float
    chemical_immunity_mask: frozenset[str]
    thickness_or_pitch_nm: IntervalF64
    effective_property_box: dict[str, IntervalF64] = Field(default_factory=dict)
    worst_case_tol_margin_rel: float = 0.0
    regime_validity_flags: frozenset[str] = frozenset()
    thickness_profile_affine: AffineIntervalBox | None = None
    alignment_tolerance_affine: AffineIntervalBox | None = None
    state_blake3: str = ""

    @field_serializer("accepted_base_classes", "chemical_immunity_mask", "regime_validity_flags")
    def _sorted(self, v: frozenset[str]) -> list[str]:
        return sorted(v)

    def compute_seal(self) -> str:
        return seal_jcs(SealTag.MATERIAL_PROCESS_STATE, self.model_dump(mode="json", exclude={"state_blake3"}))

    @model_validator(mode="after")
    def _seal(self) -> MaterialProcessState:
        expected = self.compute_seal()
        if self.state_blake3 and self.state_blake3 != expected:
            raise ValueError("state_blake3 does not match the canonical payload")
        object.__setattr__(self, "state_blake3", expected)
        return self
