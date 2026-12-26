"""Oscillation-proof bidirectional progress functional ΔP and its sealed receipts (tag 0x63).

The gap term telescopes on the running minimum distance, so revisiting an old state earns exactly nothing;
refutation credit is capped over the whole run.
"""

from __future__ import annotations

import math
from typing import Any

from metafax_agent.schemas.search import ProgressReceipt

CLOSE_CREDIT = 1.50
HV_WEIGHT = 2.00
REF_CAP = 0.45
REF_BASE = 0.08
REF_DECAY = 0.72
BOUNDARY_WEIGHT = 0.12
BOUNDARY_CAP = 0.25
BRANCH_GAP_WEIGHT = 0.25
BRANCH_GAP_CAP = 0.40
ZERO_REASONS = ("SCHEMA_REPAIR", "RUNG0_DUPLICATE", "INCONCLUSIVE", "PROSE_ONLY")


class ProgressLedger:
    def __init__(self, d0: float) -> None:
        self.d0 = max(d0, 1e-9)
        self.best = d0
        self.closed = False
        self.refutation_total = 0.0
        self.family_refutations: dict[str, int] = {}
        self.family_best: dict[str, float] = {}
        self.branch_gap_total = 0.0
        self.hypervolume = 0.0
        self.receipts: list[ProgressReceipt] = []

    def refutation_credit(self, family_id: str, pruned_volume: float) -> float:
        k = self.family_refutations.get(family_id, 0) + 1
        self.family_refutations[family_id] = k
        credit = min(REF_CAP - self.refutation_total, REF_BASE * REF_DECAY ** (k - 1) * min(max(pruned_volume, 0.0), 1.0))
        credit = max(credit, 0.0)
        self.refutation_total += credit
        return credit

    def seed_family(self, family_id: str, distance: float) -> None:
        """Record a family's initial distance so later strictly-improving drops telescope from it."""
        self.family_best.setdefault(family_id, distance)

    def _branch_gap_credit(self, family_id: str, distance: float) -> float:
        prev = self.family_best.get(family_id)
        if prev is None:
            self.family_best[family_id] = distance
            return 0.0
        if distance >= prev - 1e-12:
            return 0.0
        self.family_best[family_id] = distance
        credit = min(BOUNDARY_CAP - self.branch_gap_total, BRANCH_GAP_WEIGHT * (prev - distance) / self.d0)
        credit = max(credit, 0.0)
        self.branch_gap_total += credit
        return credit

    def update(
        self, cycle: int, distance: float, *, certified: bool = False, hypervolume: float = 0.0,
        refutation: tuple[str, float] | None = None, boundary: tuple[float, float] | None = None,
        branch_gap: tuple[str, float] | None = None, zero_reason: str | None = None,
    ) -> ProgressReceipt:
        before = self.best
        gap = close = hv = ref = bound = 0.0
        if zero_reason is None:
            self.best = min(self.best, distance)
            gap = max(0.0, before - self.best) / self.d0
            if certified and not self.closed:
                self.closed, close = True, CLOSE_CREDIT
            hv = HV_WEIGHT * max(0.0, hypervolume - self.hypervolume)
            self.hypervolume = max(self.hypervolume, hypervolume)
            if refutation is not None:
                ref = self.refutation_credit(*refutation)
            if boundary is not None and boundary[0] > boundary[1] > 0:
                bound = min(BOUNDARY_WEIGHT * math.log2(boundary[0] / boundary[1]), BOUNDARY_CAP)
            elif branch_gap is not None and gap == 0.0:
                bound = self._branch_gap_credit(*branch_gap)
        receipt = ProgressReceipt(
            cycle=cycle, d_best_before=before, d_best_after=self.best, gap=gap, close=close, hypervolume=hv,
            refutation=ref, boundary=bound, total=gap + close + hv + ref + bound, zero_credit_reason=zero_reason,
        )
        self.receipts.append(receipt)
        return receipt

    def total(self) -> float:
        return sum(r.total for r in self.receipts)

    def to_json(self) -> dict[str, Any]:
        return {
            "d0": self.d0, "best": self.best, "closed": self.closed, "refutation_total": self.refutation_total,
            "family_refutations": self.family_refutations, "family_best": self.family_best,
            "branch_gap_total": self.branch_gap_total, "hypervolume": self.hypervolume,
            "receipts": [r.model_dump(mode="json") for r in self.receipts],
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> ProgressLedger:
        out = cls(data["d0"])
        out.best, out.closed = data["best"], data["closed"]
        out.refutation_total, out.hypervolume = data["refutation_total"], data["hypervolume"]
        out.family_refutations = dict(data["family_refutations"])
        out.family_best = dict(data.get("family_best") or {})
        out.branch_gap_total = float(data.get("branch_gap_total", 0.0))
        out.receipts = [ProgressReceipt.model_validate(r) for r in data["receipts"]]
        return out
