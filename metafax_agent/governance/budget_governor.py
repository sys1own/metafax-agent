"""Role-aware BudgetGovernor: hard USD cap, 12.5% Protected Closing Reserve, atomic holds, hash-chained billing.

Carried over from the sister verification agent. Every outbound metered call is preceded by a persisted HOLD row carrying its
worst-case cost; the hold is closed by a RELEASE row once the calls are settled. A hold still open when a governor
reopens the ledger (crash mid-flight) is booked at its worst case, so provider charges can never go missing.
"""

from __future__ import annotations

import uuid
from typing import Any

from metafax_agent.storage.state_db import StateDB

KIND_HOLD = "HOLD"
KIND_RELEASE = "RELEASE"
KIND_SETTLE = "SETTLE"
KIND_RECONCILED = "HOLD_RECONCILED_WORST_CASE"
ROLE_SEARCH = "SEARCH"
ROLE_CERTIFY = "CERTIFY"


def open_holds(db: StateDB) -> dict[str, dict[str, Any]]:
    holds: dict[str, dict[str, Any]] = {}
    for row in db.billing_rows():
        p = row["payload"]
        if p.get("kind") == KIND_HOLD:
            holds[p["hold_id"]] = p
        elif p.get("kind") in (KIND_RELEASE, KIND_RECONCILED):
            holds.pop(p.get("hold_id", ""), None)
    return holds


def reconcile_orphaned_holds(db: StateDB) -> float:
    """Book every still-open hold at its worst-case amount (idempotent). Returns the USD reconciled."""
    total = 0.0
    for hold_id, p in open_holds(db).items():
        amount = round(float(p.get("amount_usd", 0.0)), 8)
        db.append_billing({
            "kind": KIND_RECONCILED, "hold_id": hold_id, "cycle": p.get("cycle", 0),
            "role": p.get("role", ROLE_SEARCH), "tier": p.get("tier", "unknown"), "amount_usd": amount, "settled": True,
        })
        total += amount
    return round(total, 8)


class BudgetGovernor:
    def __init__(self, db: StateDB, cap_usd: float, reserve_fraction: float = 0.125) -> None:
        if not cap_usd >= 0:
            raise ValueError("budget cap must be non-negative")
        self.db = db
        self.cap_usd = cap_usd
        self.reserve_usd = cap_usd * reserve_fraction
        reconcile_orphaned_holds(db)
        self.spent_usd = db.billing_total_usd()
        self._held: dict[str, float] = {}

    @property
    def search_cap_usd(self) -> float:
        return self.cap_usd - self.reserve_usd

    @property
    def held_usd(self) -> float:
        return sum(self._held.values())

    def cap_for(self, role: str) -> float:
        return self.cap_usd if role == ROLE_CERTIFY else self.search_cap_usd

    def available_usd(self, role: str = ROLE_SEARCH) -> float:
        return max(0.0, self.cap_for(role) - self.spent_usd - self.held_usd)

    def can_spend(self, amount_usd: float, role: str = ROLE_SEARCH) -> bool:
        return self.spent_usd + self.held_usd + amount_usd <= self.cap_for(role) + 1e-9

    def hold(self, worst_case_usd: float, role: str, tier: str, cycle: int, label: str = "call") -> str | None:
        """Reserve a worst-case amount and persist it before dispatch. None (nothing written) if it does not fit."""
        amount = max(0.0, float(worst_case_usd))
        if not self.can_spend(amount, role=role):
            return None
        hold_id = uuid.uuid4().hex[:16]
        self.db.append_billing({
            "kind": KIND_HOLD, "hold_id": hold_id, "cycle": cycle, "role": role, "tier": tier, "label": label,
            "amount_usd": round(amount, 8), "settled": False,
        })
        self._held[hold_id] = amount
        return hold_id

    def release(self, hold_id: str | None, reason: str = "settled") -> None:
        if hold_id is None or hold_id not in self._held:
            return
        self._held.pop(hold_id)
        self.db.append_billing(
            {"kind": KIND_RELEASE, "hold_id": hold_id, "reason": reason, "settled": False, "amount_usd": 0.0}
        )

    def settle(
        self, actual_usd: float, role: str, tier: str, cycle: int, usage: dict[str, Any] | None = None,
        hold_id: str | None = None, finish_reason: str | None = None,
    ) -> float:
        """Record the provider-reported cost of a completed call. Real spend is never dropped."""
        amount = max(0.0, float(actual_usd))
        self.spent_usd = round(self.spent_usd + amount, 8)
        payload: dict[str, Any] = {
            "kind": KIND_SETTLE, "cycle": cycle, "role": role, "tier": tier, "amount_usd": round(amount, 8),
            "spent_usd": self.spent_usd, "settled": True,
        }
        if hold_id:
            payload["hold_id"] = hold_id
        if finish_reason:
            payload["finish_reason"] = finish_reason
        if usage:
            payload["usage"] = usage
        self.db.append_billing(payload)
        return self.spent_usd


def usage_totals(db: StateDB) -> dict[str, float]:
    """Provider-reported token and USD totals derived from the ledger itself."""
    prompt = cached = completion = 0
    calls = 0
    for row in db.billing_rows():
        u = row["payload"].get("usage")
        if row["payload"].get("settled") and u:
            calls += 1
            prompt += int(u.get("prompt_tokens", 0))
            cached += int(u.get("cached_tokens", 0))
            completion += int(u.get("completion_tokens", 0))
    return {
        "calls": calls, "prompt_tokens": prompt, "cached_tokens": cached, "completion_tokens": completion,
        "cache_hit_ratio": cached / prompt if prompt else 0.0, "settled_usd": db.billing_total_usd(),
    }
