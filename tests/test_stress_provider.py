"""Stress findings ST-09, ST-10 and ST-12: no doomed calls, bounded failure counting, Stage-B-only retries."""

from __future__ import annotations

import json

import httpx
import pytest
from test_deepseek_provider import REQUEST, provider, sse

from metafax_agent.control.deepseek_provider import STAGE_A_MAX_TOKENS, STAGE_A_SAFE_FLOOR, load_pricing
from metafax_agent.control.live_pipeline import resume_pipeline, run_pipeline
from metafax_agent.control.llm_two_stage import ScriptedProvider
from metafax_agent.schemas.errors import BudgetExhausted, ProviderError
from metafax_agent.storage.state_db import StateDB

PRICING = load_pricing().models
# a run that needs probes: the scripted policy below always makes a mistake, so it never certifies early
DIRECTIVE = ("Design a TiO2/SiO2 quarter-wave Bragg mirror on fused silica with reflectance R >= 0.99 across "
             "1450-1650 nm under ±3 nm tolerance with a 450 K polymer layer. Default deposition is PECVD.")


def _is_reasoner(request: httpx.Request) -> bool:
    return json.loads(request.content)["model"] == "deepseek-v4-pro"


# ------------------------------------------------------------------------------ ST-09
def test_st09_no_call_is_bought_below_the_safe_completion_floor():
    calls = []
    client, governor = provider(lambda r: calls.append(r) or sse("x", "stop"), budget=0.02)
    with pytest.raises(BudgetExhausted, match="cannot fund a complete probe"):
        client.propose(REQUEST)
    assert calls == [] and governor.db.billing_rows() == []


def test_st09_the_floor_follows_what_completions_actually_needed():
    client, governor = provider(lambda r: sse("x", "stop"))
    assert client.stage_a_floor() == STAGE_A_SAFE_FLOOR
    governor.settle(0.01, "SEARCH", "deepseek-v4-pro", 1, usage={"stage": "stage_a", "completion_tokens": 6000},
                    finish_reason="stop")
    assert client.stage_a_floor() == 6600
    governor.settle(0.01, "SEARCH", "deepseek-v4-pro", 2, usage={"stage": "stage_a", "completion_tokens": 7000},
                    finish_reason="length")
    assert client.stage_a_floor() == STAGE_A_MAX_TOKENS


def test_st09_a_truncated_call_is_not_retried_without_room_for_a_larger_one():
    calls = []
    client, _ = provider(lambda r: calls.append(r) or sse("", "length"), budget=0.032)
    with pytest.raises(BudgetExhausted):
        client.propose(REQUEST)
    assert len(calls) == 1


# ------------------------------------------------------------------------------ ST-12
def test_st12_a_truncated_stage_b_retries_only_stage_b():
    reasoning, projection = [], []

    def handler(request):
        if _is_reasoner(request):
            reasoning.append(request)
            return sse("use PEALD", "stop")
        projection.append(json.loads(request.content)["max_tokens"])
        return sse('{"a":', "length") if len(projection) == 1 else sse('{"a":1}', "stop")

    client, _ = provider(handler)
    assert client.propose(REQUEST).raw_proposal == '{"a":1}'
    assert len(reasoning) == 1 and projection == [800, 1600]


def test_st12_a_stage_b_that_fails_twice_still_buys_stage_a_once():
    reasoning = []

    def handler(request):
        if _is_reasoner(request):
            reasoning.append(request)
            return sse("use PEALD", "stop")
        return sse("", "length")

    client, _ = provider(handler)
    with pytest.raises(ProviderError) as err:
        client.propose(REQUEST)
    assert err.value.code == "PROVIDER_TRUNCATED" and len(reasoning) == 1


# ------------------------------------------------------------------------------ ST-10
def _flaky(failing: set[int]):
    """A scripted policy whose chosen propose calls fail the way a flaky endpoint does."""
    counter = [0]

    class Flaky(ScriptedProvider):
        def propose(self, request):
            counter[0] += 1
            if counter[0] in failing:
                raise ProviderError("PROVIDER_EMPTY_OUTPUT", "injected")
            return super().propose(request)

    return lambda budget, packs: Flaky(packs, budget, PRICING, p_correct=0.0), counter


def _run(tmp_path, failing, budget=1.0, max_cycles=8):
    factory, counter = _flaky(failing)
    outcome = run_pipeline(DIRECTIVE, tmp_path, budget_usd=budget, provider_factory=factory, approve_assumptions=True,
                           max_cycles=max_cycles)
    return outcome, counter[0]


def test_st10_isolated_failures_do_not_accumulate_into_a_stop(tmp_path):
    outcome, calls = _run(tmp_path, {1, 3, 5})
    assert outcome.verdict != "INCONCLUSIVE_UNVERIFIED" and calls >= 6


def test_st10_consecutive_failures_still_stop(tmp_path):
    outcome, calls = _run(tmp_path, {2, 3})
    assert outcome.verdict == "INCONCLUSIVE_UNVERIFIED" and calls == 3


def test_st10_the_run_total_is_capped(tmp_path):
    outcome, calls = _run(tmp_path, set(range(1, 40, 2)), max_cycles=30)
    assert outcome.verdict == "INCONCLUSIVE_UNVERIFIED" and calls == 11


# ------------------------------------------------------------------------------ ST-09 closing reserve
def _checkpoint(root):
    with StateDB(root / "state.db") as db:
        return db.latest_checkpoint()["payload"]


def test_st09_the_closing_reserve_persists_and_is_reported_honestly(tmp_path):
    factory, _ = _flaky(set())
    lines: list[str] = []
    outcome = run_pipeline(DIRECTIVE, tmp_path, budget_usd=0.0015, provider_factory=factory, approve_assumptions=True,
                           progress=lines.append)
    assert outcome.verdict == "BUDGET_EXHAUSTED_CHECKPOINTED" and outcome.exit_code == 3
    assert _checkpoint(tmp_path)["reserve_mode"] is True
    assert any("cannot fund a model probe" in line for line in lines)
    lines.clear()
    again = resume_pipeline(tmp_path, provider_factory=factory, progress=lines.append)
    assert again.verdict == "BUDGET_EXHAUSTED_CHECKPOINTED"
    assert not any("trying the Protected Closing Reserve" in line for line in lines), "already in the reserve"
    raised = resume_pipeline(tmp_path, provider_factory=factory, budget_usd=1.0, max_cycles=30)
    assert raised.verdict != "BUDGET_EXHAUSTED_CHECKPOINTED" and _checkpoint(tmp_path)["reserve_mode"] is False
