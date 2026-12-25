"""Billing safety of the live provider, exercised against a mock transport (no network, no spend)."""

from __future__ import annotations

import json

import httpx
import pytest

from metafax_agent.control.deepseek_provider import DeepSeekProvider
from metafax_agent.control.llm_two_stage import ProbeRequest
from metafax_agent.governance.budget_governor import BudgetGovernor, open_holds, usage_totals
from metafax_agent.schemas.errors import BudgetExhausted, ProviderError
from metafax_agent.schemas.search import FrontierGapWitness
from metafax_agent.storage.state_db import StateDB

WITNESS = FrontierGapWitness(forward_node_id="F", reverse_node_id="R", total_distance=0.1,
                             primary_gap_type="THERMAL_CEILING_GAP", causal_brief="too hot")
REQUEST = ProbeRequest(system_a="prefix " * 300, block_c="gap", system_b="schema " * 100,
                       stage_b_suffix='Use "target_id": "E:x".', cycle=1, role="SEARCH", target_id="E:x", witness=WITNESS)


def sse(content: str, finish: str, reasoning: str = "", cached: int = 0) -> httpx.Response:
    chunks = [{"choices": [{"delta": {"reasoning_content": reasoning}}]}, {"choices": [{"delta": {"content": content}}]},
              {"choices": [{"delta": {}, "finish_reason": finish}]},
              {"choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 50, "prompt_cache_hit_tokens": cached}}]
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


def provider(handler, budget: float = 1.0, db: StateDB | None = None):
    db = db or StateDB(":memory:")
    governor = BudgetGovernor(db, budget)
    return DeepSeekProvider(governor, api_key="dummy", transport=httpx.MockTransport(handler)), governor


def test_two_stage_settles_provider_tokens_and_closes_the_hold():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return sse("use PEALD" if len(bodies) == 1 else '{"a":1}', "stop", cached=640)

    client, governor = provider(handler)
    response = client.propose(REQUEST)
    assert response.raw_proposal == '{"a":1}' and response.stage_a_text == "use PEALD"
    assert bodies[1]["response_format"] == {"type": "json_object"} and bodies[1]["thinking"] == {"type": "disabled"}
    totals = usage_totals(governor.db)
    assert totals["cached_tokens"] == 1280 and totals["settled_usd"] > 0
    assert not open_holds(governor.db) and governor.held_usd == 0
    first = governor.db.billing_rows()[0]["payload"]
    assert first["kind"] == "HOLD", "the worst case is reserved before the first outbound request"


def test_truncated_stage_a_is_rejected_after_billing_and_reasoning_is_never_used():
    def handler(request):
        return sse("", "length", reasoning="the answer is PEALD" * 20)

    client, governor = provider(handler)
    with pytest.raises(ProviderError) as err:
        client.propose(REQUEST)
    assert err.value.code == "PROVIDER_TRUNCATED"
    assert usage_totals(governor.db)["calls"] == 2, "one bounded retry, both billed"
    assert governor.db.billing_total_usd() > 0 and not open_holds(governor.db)


def test_unaffordable_probe_never_dispatches():
    calls = []
    client, governor = provider(lambda r: calls.append(r) or sse("x", "stop"), budget=0.004)
    with pytest.raises(BudgetExhausted):
        client.propose(REQUEST)
    assert not calls and governor.db.billing_total_usd() == 0


def test_completed_calls_are_not_bought_twice():
    calls = []

    def handler(request):
        calls.append(request)
        return sse("plan" if len(calls) == 1 else "{}", "stop")

    client, governor = provider(handler)
    client.propose(REQUEST)
    spent = governor.db.billing_total_usd()
    again, _ = provider(handler, db=governor.db)
    again.propose(REQUEST)
    assert len(calls) == 2 and governor.db.billing_total_usd() == spent


def test_orphaned_hold_is_booked_at_worst_case():
    db = StateDB(":memory:")
    BudgetGovernor(db, 1.0).hold(0.25, "SEARCH", "m", 1)
    assert BudgetGovernor(db, 1.0).spent_usd == 0.25


def test_auth_failure_is_reported_without_the_key():
    client, _ = provider(lambda r: httpx.Response(401, text="bad key dummy"))
    with pytest.raises(ProviderError) as err:
        client.propose(REQUEST)
    assert err.value.code == "PROVIDER_AUTH_FAILED" and "dummy" not in err.value.message
