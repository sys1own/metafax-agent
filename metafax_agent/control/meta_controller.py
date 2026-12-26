"""Six-mode adaptive meta-controller with a three-tier hierarchical stall detector.

Inside one cycle the lexicographic ceiling (b_pass, b_repair, b_exec) <= (2, 2, 2) bounds rework.
"""

from __future__ import annotations

from typing import Any

from metafax_agent.governance.bidirectional_frontier import TAU_BRIDGE, Branch

SEED, BRIDGE, REPAIR, PIVOT, PROOF, TERMINATE = (
    "SEED_BIDIRECTIONAL", "BRIDGE_PROBE", "LOCAL_REPAIR", "DIVERSITY_PIVOT", "EXHAUSTION_PROOF", "TERMINATE")
MODES = (SEED, BRIDGE, REPAIR, PIVOT, PROOF, TERMINATE)
MAX_PASS = MAX_REPAIR = MAX_EXEC = 2
PARETO = "PARETO_REFINE"
STALE_PROBES_LIMIT = 3
"""Tier 1: this many fruitless probes in a row and a family has plateaued, so the search moves elsewhere."""
FAMILY_EXHAUSTED_LIMIT = 6
"""A plateaued family gets this many fruitless probes in all, across pivots, before it is set aside."""
T2_DUPLICATES = 2
T2_FLOOR = 0.02
T3_WINDOW = 12
T3_FLOOR = 0.01


class MetaController:
    def __init__(self, state: dict[str, Any] | None = None) -> None:
        state = state or {}
        self.mode: str = state.get("mode", SEED)
        self.duplicates: int = state.get("duplicates", 0)
        self.history: list[list[Any]] = state.get("history", [])
        """One [mode, family, ΔP, duplicate] row per probe cycle."""

    def state(self) -> dict[str, Any]:
        return {"mode": self.mode, "duplicates": self.duplicates, "history": self.history}

    def record(self, family: str, delta: float, duplicate: bool) -> None:
        self.duplicates = self.duplicates + 1 if duplicate else 0
        self.history.append([self.mode, family, delta, duplicate])

    def family_stalled(self, family: str) -> bool:
        """Tier 2 trigger: repeated proposals, or this family's own last probes adding almost nothing."""
        if self.duplicates >= T2_DUPLICATES:
            return True
        recent = [r for r in self.history if r[1] == family][-STALE_PROBES_LIMIT:]
        return len(recent) == STALE_PROBES_LIMIT and sum(r[2] for r in recent) < T2_FLOOR

    def exhausted(self, branches: dict[str, Branch]) -> bool:
        """Tier 3: no net progress over the whole search's window, across two modes, with nothing left unprobed."""
        recent = self.history[-T3_WINDOW:]
        # a proposal Rung-0 turned away never tested its family: only a new candidate counts as having probed it
        tested = {r[1] for r in self.history if len(r) < 4 or not r[3]}
        return (
            len(recent) == T3_WINDOW and sum(r[2] for r in recent) < T3_FLOOR and len({r[0] for r in recent}) >= 2
            and not any(b.open and family not in tested and b.distance <= TAU_BRIDGE for family, b in branches.items())
        )

    def next_mode(self, branches: dict[str, Branch]) -> str:
        open_branches = [b for b in branches.values() if b.open]
        if not open_branches:
            self.mode = PROOF
        elif self.history and self.family_stalled(self.history[-1][1]):
            self.mode = PIVOT
        elif any(b.tol_margin < 0 and b.distance <= 0.1 and b.breakdown.get("thermal", 0) == 0
                 and b.breakdown.get("chem", 0) == 0 and b.breakdown.get("res", 0) == 0 for b in open_branches):
            self.mode = REPAIR
        elif any(b.distance <= TAU_BRIDGE for b in open_branches):
            self.mode = BRIDGE
        else:
            self.mode = PIVOT
        return self.mode
