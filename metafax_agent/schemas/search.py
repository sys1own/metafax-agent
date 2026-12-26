"""Layer 3 search contracts: nodes, bridge edges (0x65), gap witnesses (0x61), probes and progress (0x63)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from metafax_agent.schemas.process_state import Frozen, MaterialProcessState
from metafax_agent.storage.sealing import SealTag, seal_jcs

GapType = Literal[
    "THERMAL_CEILING_GAP",
    "FEATURE_RESOLUTION_GAP",
    "MATERIAL_INTERFACE_GAP",
    "EFFECTIVE_PROPERTY_GAP",
    "TOLERANCE_MARGIN_GAP",
    "REGIME_VALIDITY_GAP",
]
EdgeStatus = Literal["EXACT_CLOSURE", "BRIDGEABLE_NEAR_MISS", "IN_FLIGHT", "PROVABLY_INCOMPATIBLE", "EXHAUSTED"]
EditOperation = Literal[
    "INSERT_PROCESS_BRIDGE",
    "SUBSTITUTE_OPERATOR",
    "INVERT_PROCESS_ORDER",
    "SWAP_SINGLE_MATERIAL",
    "TUNE_UNIT_CELL_PARAMS",
    "TEST_VALIDITY_BOUNDARY",
]


class DualFrontierNode(Frozen):
    node_id: str
    direction: Literal["FORWARD", "REVERSE"]
    node_kind: Literal["OR_STATE", "AND_OPERATOR_CONJUNCTION"]
    family_id: str
    parent_ids: tuple[str, ...] = ()
    state: MaterialProcessState | None = None
    operator_id: str | None = None
    verification_status: Literal["CERTIFIED", "UNVERIFIED_PROPOSAL", "REFUTED", "INCONCLUSIVE"]
    g_cost: float = 0.0
    attractor_id: str | None = None
    depth_from_attractor: int = 0
    visits: int = 0
    q_value: float = 0.0
    eig_prior: float = 0.5
    behavior_descriptor: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)


class BridgeEdge(Frozen):
    edge_id: str
    forward_node_id: str
    reverse_node_id: str
    family_id: str
    distance_total: float = Field(ge=0, le=1)
    distance_breakdown: dict[str, float]
    status: EdgeStatus
    dominant_gap_type: str = ""
    witness_blake3: str | None = None
    probe_attempts: int = 0

    def seal(self) -> str:
        return seal_jcs(SealTag.BRIDGE_EDGE, self)


class DirectionalSensitivity(Frozen):
    parameter_symbol: str
    current_value: float
    required_threshold: float
    unit: str
    signed_deficit: float
    local_gradient: float


class CandidateBridgeLever(Frozen):
    lever_kind: Literal[
        "OPERATOR_SUBSTITUTION",
        "PROCESS_ORDER_INVERSION",
        "BASE_MATERIAL_SWAP",
        "INTERLAYER_PASSIVATION",
        "UNIT_CELL_REPARAMETERIZE",
        "TOPOLOGY_FAMILY_PIVOT",
    ]
    allow_listed_candidates: tuple[str, ...]
    quantitative_requirement: str


class FrontierGapWitness(Frozen):
    forward_node_id: str
    reverse_node_id: str
    total_distance: float = Field(ge=0, le=1)
    primary_gap_type: GapType
    secondary_gap_types: tuple[GapType, ...] = ()
    sensitivities: tuple[DirectionalSensitivity, ...] = ()
    conflicting_steps: tuple[str, ...] = ()
    bridge_levers: tuple[CandidateBridgeLever, ...] = ()
    causal_brief: str = Field(max_length=420)
    witness_blake3: str = ""

    @model_validator(mode="after")
    def _seal(self) -> FrontierGapWitness:
        expected = seal_jcs(SealTag.FRONTIER_GAP_WITNESS, self.model_dump(mode="json", exclude={"witness_blake3"}))
        if self.witness_blake3 and self.witness_blake3 != expected:
            raise ValueError("witness_blake3 mismatch")
        object.__setattr__(self, "witness_blake3", expected)
        return self


class LocalProbeProposal(Frozen):
    """Narrow Hypothesis Contract: one active target, at most 2 operators, 1 material, 3 parameters."""

    proposal_id: str = Field(max_length=64)
    target_kind: Literal["BRIDGE_EDGE", "FORWARD_NODE", "REVERSE_NODE", "NEAR_FEASIBLE_BRANCH"]
    target_id: str
    edit_operation: EditOperation
    new_operator_ids: tuple[str, ...] = Field(default=(), max_length=2)
    material_substitutions: dict[str, str] = Field(default_factory=dict, max_length=1)
    parameter_deltas: dict[str, float] = Field(default_factory=dict, max_length=10)
    order_swap_pair: tuple[str, str] | None = None
    expected_gap_axis_closed: GapType
    falsifiable_prediction: str = Field(max_length=240)
    assumptions_invoked: tuple[str, ...] = ()


class ProgressReceipt(Frozen):
    cycle: int
    d_best_before: float
    d_best_after: float
    gap: float = 0.0
    close: float = 0.0
    hypervolume: float = 0.0
    refutation: float = 0.0
    boundary: float = 0.0
    total: float = 0.0
    zero_credit_reason: str | None = None
    receipt_blake3: str = ""

    @model_validator(mode="after")
    def _seal(self) -> ProgressReceipt:
        expected = seal_jcs(SealTag.PROGRESS_RECEIPT, self.model_dump(mode="json", exclude={"receipt_blake3"}))
        if self.receipt_blake3 and self.receipt_blake3 != expected:
            raise ValueError("receipt_blake3 mismatch")
        object.__setattr__(self, "receipt_blake3", expected)
        return self
