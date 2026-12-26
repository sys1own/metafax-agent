"""Milestone 3: compatibility distances, anti-gaming invariants, context budgets and the scripted ablation."""

from __future__ import annotations

import json
import random
import statistics

import pytest
from tasks import OFF_DOMAIN, OUT_OF_REGIME, TASK1, TASK2, TASK3, TASK4, TWO_STEP

from metafax_agent.control.context_compiler import CAP_A, CAP_B, CAP_C, CAP_TOTAL, ContextCompiler, count_tokens
from metafax_agent.control.deepseek_provider import load_pricing
from metafax_agent.control.live_pipeline import SearchEngine
from metafax_agent.control.llm_two_stage import ProbeResponse, ScriptedProvider, common_prefix
from metafax_agent.control.preflight_scope import preflight
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.governance.budget_governor import BudgetGovernor
from metafax_agent.governance.design_space import instantiate
from metafax_agent.governance.progress_functional import REF_CAP, ProgressLedger
from metafax_agent.governance.refutation_ledger import rule_matches
from metafax_agent.schemas.errors import PreflightRefusalError
from metafax_agent.schemas.metair import LayerSpec, MetaIR
from metafax_agent.storage.state_db import StateDB

PACKS = DataPacks()
PRICING = load_pricing()
CACHES: dict[str, dict] = {}


def engine_for(directive: str, provider=None, *, budget: float = 50.0, **provider_kwargs):
    lock = preflight(directive)
    db = StateDB(":memory:")
    governor = BudgetGovernor(db, budget)
    if provider is None:
        provider = ScriptedProvider(PACKS, governor, PRICING.models, **provider_kwargs)
    engine = SearchEngine(lock, PACKS, db, governor, provider, cache=CACHES.setdefault(directive, {}))
    engine.approved = True
    return engine


# ------------------------------------------------------------------------------ distances
def test_task1_distance_is_a_single_thermal_axis():
    engine = engine_for(TASK1)
    engine.seed()
    branch = engine.branches["FAM-OPT-03"]
    assert round(branch.distance, 4) == 0.1169
    assert {k for k, v in branch.breakdown.items() if v} == {"thermal"}


def test_task2_distance_factors_into_three_axes():
    engine = engine_for(TASK2)
    engine.seed()
    branch = engine.branches["FAM-MECH-01"]
    assert round(branch.distance, 4) == 0.2503
    assert {k: round(v, 4) for k, v in branch.breakdown.items() if v} == {"res": 0.0983, "geo": 0.0531, "dim": 0.0989}


def test_task3_records_two_walls_at_zero_tokens_and_excludes_no_unproven_family():
    engine = engine_for(TASK3)
    engine.seed()
    status = {f: b.status for f, b in engine.branches.items()}
    assert status == dict.fromkeys(("FAM-OPT-01", "FAM-OPT-02", "FAM-OPT-03"), "ACTIVE_BRIDGE")
    kinds = {e.certificate.cert_kind for e in engine.ledger.entries.values()}
    assert {"ToleranceCollapseWitness", "ChemicalIncompatibilityWitness"} <= kinds
    assert engine.budget.spent_usd == 0.0


def test_task4_is_refuted_at_cycle_zero_for_free():
    engine = engine_for(TASK4)
    outcome = engine.run()
    assert (outcome.verdict, outcome.exit_code, outcome.record["cycles"]) == ("DEFINITIVE_INFEASIBILITY_CERTIFIED", 2, 0)
    cert = outcome.record["certificates"][0]
    assert cert["cert_kind"] == "PhysicalBoundViolation" and round(cert["bound_value"], 3) == 7.768
    assert engine.budget.spent_usd == 0.0


@pytest.mark.parametrize("directive,code", [(OUT_OF_REGIME, "REFUSED_OUT_OF_REGIME"), (OFF_DOMAIN, "REFUSED_UNSUITABLE")])
def test_preflight_refusals(directive, code):
    with pytest.raises(PreflightRefusalError) as err:
        preflight(directive)
    assert err.value.code == code and int(err.value.exit_code) == 5


def test_two_step_task_needs_two_probes_and_unprobed_approval_pauses():
    engine = engine_for(TWO_STEP)
    engine.approved = False
    assert engine.run().verdict == "PAUSED_AWAITING_ASSUMPTION_APPROVAL"
    assert engine.budget.spent_usd == 0.0
    engine.approved = True
    outcome = engine.run()
    assert outcome.verdict == "GOAL_ACHIEVED_CERTIFIED" and outcome.record["cycles"] == 2
    # the bridge introduces a new operator prior, which waits in Block C: both probes share one cached prefix
    assert outcome.record["epoch_rollovers"] == 1
    assert len({entry["prefix_blake3"] for entry in outcome.record["cycle_log"]}) == 1


# ------------------------------------------------------------------------------ anti-gaming
def test_oscillation_earns_nothing():
    ledger = ProgressLedger(0.75)
    assert ledger.update(1, 0.90).total == 0.0
    assert ledger.update(2, 0.75).total == 0.0
    ledger.update(3, 0.50)
    for cycle, distance in enumerate((0.75, 0.50) * 5, 4):
        assert ledger.update(cycle, distance).total == 0.0
    ledger.update(20, 0.0, certified=True)
    assert sum(r.gap for r in ledger.receipts) <= 1.0 + 1e-12


def test_refutation_farming_is_capped():
    ledger = ProgressLedger(1.0)
    for i in range(500):
        ledger.update(i, 1.0, refutation=(f"family-{i % 40}", 1.0))
    assert ledger.refutation_total <= REF_CAP + 1e-12
    assert ledger.total() <= REF_CAP + 1e-12


class GarbageProvider:
    name = "garbage"

    def __init__(self):
        self.repairs = 0

    def propose(self, request):
        return ProbeResponse("", "this is not json")

    def repair(self, request, bad, error):
        self.repairs += 1
        return ProbeResponse("", '{"edit_operation": "REWRITE_EVERYTHING"}')


def test_malformed_probes_earn_zero_and_never_reach_the_ledger():
    provider = GarbageProvider()
    engine = engine_for(TASK1, provider)
    outcome = engine.run()
    assert outcome.verdict == "STALLED_CIRCUIT_BREAKER" and outcome.exit_code == 4
    assert all(row["delta_p"] == 0.0 and row["zero_reason"] == "SCHEMA_REPAIR" for row in outcome.record["cycle_log"])
    assert provider.repairs <= 2 * len(outcome.record["cycle_log"])
    assert {e.certificate.cert_kind for e in engine.ledger.entries.values()} == {"ThermalBudgetConflictIIS"}


def _perturbed(ir: MetaIR, rng: random.Random, scale_nm: float) -> MetaIR:
    layers = [LayerSpec(material=x.material, thickness_nm=x.thickness_nm + rng.uniform(-scale_nm, scale_nm),
                        role=x.role) if x.role != "EXISTING" else x for x in ir.layers]
    return MetaIR.model_validate({**ir.model_dump(), "layers": [x.model_dump() for x in layers]})


def test_rung0_catches_repeated_and_rescaled_proposals():
    engine = engine_for(TASK3)
    engine.seed()
    rng = random.Random(5)
    seeds = {d["family_id"]: instantiate(d, engine.lock, PACKS) for d in PACKS.dags
             if d["family_id"] in ("FAM-OPT-01", "FAM-OPT-02", "FAM-OPT-03")}
    before = engine.evaluate.calls
    repeats = [seeds[f] for f in seeds for _ in range(20)]
    rescaled = [_perturbed(seeds[f], rng, 0.5) for f in seeds for _ in range(40)]
    caught = sum(engine.ledger.screen(ir) is not None for ir in repeats + rescaled)
    assert caught / len(repeats + rescaled) >= 0.95
    assert engine.evaluate.calls == before, "the screen must not call the verifier"


def test_rung0_never_excludes_a_certifiable_bridge():
    engine = engine_for(TASK1)
    engine.run()
    certified = engine.branches["FAM-OPT-03"].ir
    assert not any(rule_matches(e.certificate.mep, certified, engine.lock, PACKS) for e in engine.ledger.entries.values())


# ------------------------------------------------------------------------------ context budgets
def test_context_blocks_respect_caps_and_epoch_pinning():
    engine = engine_for(TASK3)
    engine.seed()
    compiler = ContextCompiler(engine.lock, PACKS)
    assert count_tokens(compiler.block_a) <= CAP_A
    blocks, request_tokens = [], []
    previous, shared, total = "", 0, 0
    for cycle in range(1, 41):
        engine.cycle = cycle
        compiler.maybe_rollover(cycle, False, engine.branches, engine.ledger, sorted(engine.assumptions))
        engine.compiler = compiler
        request = engine._request("FAM-OPT-03")
        assert count_tokens(compiler.block_b) <= CAP_B and count_tokens(request.block_c) <= CAP_C
        request_tokens.append(count_tokens(request.system_a) + count_tokens(request.block_c))
        blocks.append(request.system_a)
        prompt = request.system_a + request.block_c
        shared, total = shared + common_prefix(previous, prompt), total + len(prompt)
        previous = prompt
    assert max(request_tokens) <= CAP_TOTAL
    for start in range(0, 40, 5):
        assert len(set(blocks[start:start + 5])) == 1, "Block A||B must not change between rollovers"
    assert shared / total >= 0.75, "prefix cache hit ratio below the GO floor"


# ------------------------------------------------------------------------------ ablation
BASELINE_P = 0.355
HOPS = {TASK1: 1, TASK2: 2, TASK3: 3, TASK4: None}
"""Independent repairs a forward-only loop must get right in sequence (pre-test model)."""
TRIALS = 200


def linear_cegis(directive: str, rng: random.Random) -> tuple[int, bool, float]:
    """Modeled Baseline A: append-only transcript, full recipe regenerated each cycle, repair odds 0.355."""
    price = PRICING.models["deepseek-v4-pro"]
    base = count_tokens(ContextCompiler(preflight(directive), PACKS).block_a)
    hops, done, cost, previous = HOPS[directive], 0, 0.0, 0
    for cycle in range(1, 17):
        prompt = base + 1800 * (cycle - 1)
        cost += price.compute_usd(prompt, previous, 1200)
        previous = prompt
        if hops is not None and rng.random() < BASELINE_P:
            done += 1
            if done == hops:
                return cycle, True, cost
    return 16, False, cost


def test_scripted_ablation_meets_the_go_thresholds():
    rng = random.Random(11)
    base_cycles, treat_cycles, base_usd, treat_usd, wasted = [], [], [], [], []
    for directive in (TASK1, TASK2, TASK3):
        for seed in range(TRIALS):
            cycles, _, cost = linear_cegis(directive, rng)
            engine = engine_for(directive, p_correct=0.85, seed=seed)
            outcome = engine.run()
            assert outcome.verdict == "GOAL_ACHIEVED_CERTIFIED", (directive, seed, outcome.verdict)
            receipts = engine.progress.receipts
            assert sum(r.gap for r in receipts) <= 1.0 + 1e-9 and sum(r.refutation for r in receipts) <= REF_CAP + 1e-9
            base_cycles.append(cycles)
            treat_cycles.append(outcome.record["cycles"])
            base_usd.append(cost)
            treat_usd.append(engine.budget.spent_usd)
            wasted.append(sum(1 for row in outcome.record["cycle_log"]
                              if row["zero_reason"] is None and row["delta_p"] == 0.0))
    for _ in range(TRIALS):
        cycles, solved, cost = linear_cegis(TASK4, rng)
        assert not solved
        base_usd.append(cost)
        treat_usd.append(0.0)  # certified at cycle 0 by test_task4_is_refuted_at_cycle_zero_for_free

    speedup = statistics.median(base_cycles) / statistics.median(treat_cycles)
    usd_ratio = statistics.mean(base_usd) / statistics.mean(treat_usd)
    summary = {"median_cycle_speedup": speedup, "mean_wasted_calls": statistics.mean(wasted), "usd_ratio": usd_ratio,
               "treatment_mean_cycles": statistics.mean(treat_cycles)}
    print(json.dumps(summary))
    assert speedup >= 2.5
    assert statistics.mean(wasted) <= 0.5
    assert usd_ratio >= 3.0
