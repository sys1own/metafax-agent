"""Provider contract for the two-stage probe (reasoning prose, then constrained JSON) and the scripted provider."""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass, field
from typing import Protocol

from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.governance.budget_governor import BudgetGovernor
from metafax_agent.schemas.errors import BudgetExhausted
from metafax_agent.schemas.search import FrontierGapWitness


@dataclass(frozen=True)
class CallUsage:
    model: str
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    cost_usd: float
    finish_reason: str = "stop"


@dataclass(frozen=True)
class ProbeRequest:
    system_a: str
    """Block A || Block B: the cacheable prefix."""
    block_c: str
    system_b: str
    """Stage B static schema prefix (Block A_B)."""
    stage_b_suffix: str
    """Target line appended after the Stage A prose in Block C_B."""
    cycle: int
    role: str
    target_id: str
    witness: FrontierGapWitness
    tunable: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ProbeResponse:
    stage_a_text: str
    raw_proposal: str
    usages: tuple[CallUsage, ...] = ()


class Provider(Protocol):
    name: str

    def propose(self, request: ProbeRequest) -> ProbeResponse: ...

    def repair(
        self, request: ProbeRequest, bad: str, error: str, *, attempt: int = 1,
        history: list[tuple[str, str]] | None = None,
    ) -> ProbeResponse: ...


def common_prefix(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class ScriptedProvider:
    """Offline policy that follows the witness levers. With `p_correct < 1` it makes seeded mistakes.

    When given a budget and pricing it books modeled costs (chars/3 tokens, 64-token prefix cache) through the
    same hold/settle path as a live provider, so budget and cache behaviour can be tested at no charge.
    """

    name = "scripted"

    def __init__(
        self, packs: DataPacks, budget: BudgetGovernor | None = None, pricing: dict | None = None, *,
        p_correct: float = 1.0, seed: int = 0,
    ) -> None:
        self.packs = packs
        self.budget = budget
        self.pricing = pricing
        self.p_correct = p_correct
        self.rng = random.Random(seed)
        self._previous: dict[str, str] = {}
        self._last_proposal = ""

    def _price(self, model: str, prompt: str, completion: str) -> CallUsage:
        prompt_tok = math.ceil(len(prompt) / 3)
        shared = common_prefix(self._previous.get(model, ""), prompt) // 3
        cached = shared // 64 * 64
        self._previous[model] = prompt
        comp = math.ceil(len(completion) / 3) + 200
        cost = 0.0
        if self.budget is not None and self.pricing is not None:
            p = self.pricing[model]
            cost = ((prompt_tok - cached) * p.input_usd_per_mtok + cached * p.cached_input_usd_per_mtok
                    + comp * p.output_usd_per_mtok) / 1e6
        return CallUsage(model, prompt_tok, cached, comp, cost)

    def _book(self, usages: tuple[CallUsage, ...], request: ProbeRequest) -> None:
        """Like the live provider: reserve every stage at once, so a cycle is never half bought."""
        if self.budget is None or self.pricing is None:
            return
        total = sum(u.cost_usd for u in usages)
        hold = self.budget.hold(total, role=request.role, tier=usages[0].model, cycle=request.cycle, label="modeled")
        if hold is None:
            raise BudgetExhausted(f"modeled cycle of ${total:.5f} does not fit under the cap")
        for u in usages:
            self.budget.settle(u.cost_usd, request.role, u.model, request.cycle, hold_id=hold, usage={
                "prompt_tokens": u.prompt_tokens, "cached_tokens": u.cached_tokens,
                "completion_tokens": u.completion_tokens, "modeled": True})
        self.budget.release(hold)

    def _choose(self, request: ProbeRequest) -> dict:
        w = request.witness
        base = {"proposal_id": f"c{request.cycle}", "target_kind": "BRIDGE_EDGE", "target_id": request.target_id,
                "expected_gap_axis_closed": w.primary_gap_type, "falsifiable_prediction": "the gap axis closes"}
        levers = list(w.bridge_levers)
        if not levers:
            return {**base, "edit_operation": "TEST_VALIDITY_BOUNDARY"}
        lever = levers[0]
        if lever.lever_kind == "PROCESS_ORDER_INVERSION":
            return {**base, "edit_operation": "INVERT_PROCESS_ORDER",
                    "order_swap_pair": list(lever.allow_listed_candidates)}
        if lever.lever_kind == "UNIT_CELL_REPARAMETERIZE":
            text, number = lever.quantitative_requirement, r"([+-][\d.]+(?:e[+-]?\d+)?)"
            moves = re.findall(rf"(\w+) (?:by about|by) {number}", text)  # one parameter step, or several at once
            moves += re.findall(rf"(\w+) to \S+ \(delta {number}\)", text)  # a solved lattice target
            return {**base, "edit_operation": "TUNE_UNIT_CELL_PARAMS",
                    "parameter_deltas": {name: float(delta) for name, delta in moves}}
        chosen: dict[str, str] = {}
        for oid in lever.allow_listed_candidates:
            op = self.packs.operators[oid]
            chosen.setdefault(op.deposits_material if op.op_class in ("DEPOSITION", "COATING") else op.op_class, oid)
        edit = "INSERT_PROCESS_BRIDGE" if lever.lever_kind == "INTERLAYER_PASSIVATION" else "SUBSTITUTE_OPERATOR"
        return {**base, "edit_operation": edit, "new_operator_ids": list(chosen.values())[:2]}

    def _mistake(self, request: ProbeRequest) -> dict:
        base = {"proposal_id": f"c{request.cycle}-x", "target_kind": "BRIDGE_EDGE", "target_id": request.target_id,
                "expected_gap_axis_closed": request.witness.primary_gap_type, "falsifiable_prediction": "guess"}
        kind = self.rng.choice(("repeat", "tune", "noop"))
        if kind == "repeat" and self._last_proposal:
            return {**json.loads(self._last_proposal), "target_id": request.target_id}
        if kind == "tune" and request.tunable:
            name = self.rng.choice(sorted(request.tunable))
            step = 1 if name == "n_pairs" else 0.002 * request.tunable[name]
            return {**base, "edit_operation": "TUNE_UNIT_CELL_PARAMS", "parameter_deltas": {name: step}}
        return {**base, "edit_operation": "TEST_VALIDITY_BOUNDARY"}

    def propose(self, request: ProbeRequest) -> ProbeResponse:
        correct = self.rng.random() < self.p_correct
        data = self._choose(request) if correct else self._mistake(request)
        raw = json.dumps(data, sort_keys=True)
        self._last_proposal = raw
        prose = f"Scripted policy: {data['edit_operation']} on {request.target_id}."
        usages = (self._price("deepseek-v4-pro", request.system_a + request.block_c, prose * 8),
                  self._price("deepseek-flash", request.system_b + prose + request.stage_b_suffix, raw))
        self._book(usages, request)
        return ProbeResponse(prose, raw, usages)

    def repair(
        self, request: ProbeRequest, bad: str, error: str, *, attempt: int = 1,
        history: list[tuple[str, str]] | None = None,
    ) -> ProbeResponse:
        raw = json.dumps(self._choose(request), sort_keys=True)
        usages = (self._price("deepseek-flash", request.system_b + bad + error, raw),)
        self._book(usages, request)
        return ProbeResponse("", raw, usages)
