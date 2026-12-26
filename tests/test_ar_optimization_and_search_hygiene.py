"""Regression tests for Rung-0 continuous tuning, non-periodic AR optimization, cap ordering, action filtering,
cumulative micro-repair, SCREEN memoization, and telescoping branch progress."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from tasks import TASK1

from metafax_agent.control.context_compiler import render_block_a, render_stage_b_prefix
from metafax_agent.control.deepseek_provider import DeepSeekProvider
from metafax_agent.control.live_pipeline import run_pipeline
from metafax_agent.control.llm_two_stage import ProbeRequest, ScriptedProvider
from metafax_agent.control.preflight_scope import preflight
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.governance import feedback_transducer as feedback
from metafax_agent.governance.bidirectional_frontier import Evaluator, seed_families
from metafax_agent.governance.budget_governor import ROLE_SEARCH, BudgetGovernor
from metafax_agent.governance.design_space import apply_proposal, instantiate
from metafax_agent.governance.progress_functional import ProgressLedger
from metafax_agent.governance.refutation_ledger import RefutationLedger, rule_matches
from metafax_agent.schemas.search import FrontierGapWitness, LocalProbeProposal
from metafax_agent.storage.state_db import StateDB

AR_FULL_PROMPT = (
    "Design a low-reflection TiO2/SiO2 multilayer antireflection coating on fused silica achieving reflectance R <= 0.02 "
    "across 1200–1600 nm under ±4 nm per-layer thickness tolerance, capped with an organic optical polymer layer "
    "(420 K ceiling) and avoiding any unmasked HF wet-etch step."
)


def test_rung0_allows_improving_continuous_tuning_and_blocks_non_improving(tmp_path: Path):
    packs = DataPacks()
    lock = preflight(AR_FULL_PROMPT)
    fam = seed_families(lock, packs)[0]
    ir0 = instantiate(fam, lock, packs)
    ev0 = Evaluator(lock, packs)(ir0)
    assert ev0.physics.status == "REFUTED" and ev0.physics.certificate is not None
    cert = ev0.physics.certificate

    with StateDB(tmp_path / "state.db") as db:
        ledger = RefutationLedger(db, lock, packs)
        ledger.remember(ir0)
        ledger.add(cert, [s.operator_id for s in ir0.process], {})

        # Non-improving / exact duplicate is blocked
        assert ledger.screen(ir0, base=ir0) is not None

        # A continuous edit that strictly improves R at the counterexample wavelength (without crossing 0.02 yet)
        # must NOT be blocked as RUNG0_DUPLICATE.
        improved = apply_proposal(
            ir0,
            LocalProbeProposal(
                proposal_id="t1", target_kind="BRIDGE_EDGE", target_id="E:FAM-OPT-04",
                edit_operation="TUNE_UNIT_CELL_PARAMS",
                parameter_deltas={"d_layer_1_nm": -80.0, "d_layer_2_nm": -90.0},
                expected_gap_axis_closed="TOLERANCE_MARGIN_GAP",
                falsifiable_prediction="reduces reflectance at counterexample wavelength",
            ),
            lock, packs,
        )
        assert not rule_matches(cert.mep, improved, lock, packs, cert)
        assert ledger.screen(improved, base=ir0) is None


def test_polymer_cap_ordering_and_task1_thermal_trap_preserved(tmp_path: Path):
    packs = DataPacks()
    ar_lock = preflight(AR_FULL_PROMPT)
    assert ar_lock.existing_layers[0].role == "CAP"
    assert any("polymer_cap_thickness_nm=tunable" in d for d in ar_lock.defaults_applied)
    ar_ir = instantiate(seed_families(ar_lock, packs)[0], ar_lock, packs)
    assert ar_ir.layers[0].role == "CAP" and ar_ir.layers[0].material == "OPTICAL_POLYMER"
    assert ar_ir.process[-1].operator_id == "SPIN_COAT_POLYMER", "capping polymer must be deposited last"
    assert Evaluator(ar_lock, packs)(ar_ir).process.status == "FEASIBLE"

    # Task 1 integrated 500 nm polymer must remain FUNCTIONAL at s0 and trigger its thermal trap
    t1_lock = preflight(TASK1)
    assert t1_lock.existing_layers[0].role == "FUNCTIONAL"
    assert t1_lock.existing_layers[0].thickness_nm == pytest.approx(500.0)
    t1_ir = instantiate(seed_families(t1_lock, packs)[0], t1_lock, packs)
    assert t1_ir.process[0].operator_id == "SPIN_COAT_POLYMER"
    t1_ev = Evaluator(t1_lock, packs)(t1_ir)
    assert t1_ev.process.status == "INFEASIBLE"
    assert any(c.kind == "thermal" for c in t1_ev.process.conflicts)


def test_non_periodic_ar_prompt_certifies_end_to_end_offline(tmp_path: Path):
    out = run_pipeline(
        AR_FULL_PROMPT,
        tmp_path / "ar_ws",
        provider_factory=lambda b, p: ScriptedProvider(p, b),
        budget_usd=0.50,
        approve_assumptions=True,
    )
    assert out.verdict == "GOAL_ACHIEVED_CERTIFIED" and out.exit_code == 0
    cert = out.record["certified"]
    assert cert["t_peak_k"] <= 420.0
    assert cert["results"][0]["comparator"] == "<="
    assert cert["results"][0]["certified_bound"] <= 0.02
    assert cert["gates"]["consistency_level"] == 4
    ops = [s["operator_id"] for s in cert["ir"]["process"]]
    assert ops[-1] == "SPIN_COAT_POLYMER"
    assert "WET_ETCH_HF" not in ops


def test_domain_lock_action_filtering_and_cumulative_micro_repair(tmp_path: Path):
    packs = DataPacks()
    lock = preflight(AR_FULL_PROMPT)
    block_a = render_block_a(lock, packs)
    stage_b = render_stage_b_prefix(lock, packs)

    # Zero cross-domain operators or materials in optical prompts
    assert "SPIN_COAT_PDMS" not in block_a and "SPIN_COAT_PDMS" not in stage_b
    assert "PDMS" not in stage_b
    assert "CANNOT be substituted" in block_a
    assert "d_layer_0_nm" in stage_b

    # Dielectric AR locks must not seed metallic air-gap Al mirror
    seeded_ids = [f["family_id"] for f in seed_families(lock, packs)]
    assert "FAM-OPT-02" not in seeded_ids

    # Cumulative micro-repair never cache-replays attempt 1 on attempt 2
    seen_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_prompts.append(body["messages"][-1]["content"])
        reply = json.dumps({"attempt": len(seen_prompts)})
        chunks = [
            {"choices": [{"delta": {"content": reply}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 20}},
        ]
        sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    with StateDB(tmp_path / "repair.db") as db:
        budget = BudgetGovernor(db, cap_usd=1.0)
        provider = DeepSeekProvider(budget, api_key="dummy-key", transport=httpx.MockTransport(handler))
        witness = FrontierGapWitness(
            forward_node_id="F:1", reverse_node_id="R:FAM-OPT-04", total_distance=0.2,
            primary_gap_type="TOLERANCE_MARGIN_GAP", causal_brief="test",
        )
        req = ProbeRequest(
            system_a="A", block_c="C", system_b=stage_b, stage_b_suffix='Use "target_id": "E:FAM-OPT-04".',
            cycle=1, role=ROLE_SEARCH, target_id="E:FAM-OPT-04", witness=witness,
        )
        r1 = provider.repair(req, '{"bad": 1}', "err1", attempt=1, history=[('{"bad": 1}', "err1")])
        r2 = provider.repair(
            req, '{"bad": 1}', "err1", attempt=2,
            history=[('{"bad": 1}', "err1"), ('{"bad": 1}', "err1")],
        )
        assert len(seen_prompts) == 2, "attempt 2 must not replay attempt 1 from the memo cache"
        assert "Attempt 1 rejected" in seen_prompts[1] and "Attempt 2 rejected" in seen_prompts[1]
        assert r1.raw_proposal != r2.raw_proposal


def test_screen_memoization_and_telescoping_branch_progress():
    packs = DataPacks()
    lock = preflight(AR_FULL_PROMPT)
    ir = instantiate(seed_families(lock, packs)[0], lock, packs)
    ev = Evaluator(lock, packs)(ir)
    first = feedback.levers_for(ir, lock, packs, ev)
    # Second call hits _LEVERS_CACHE with identical result
    assert (ir.seal(), lock.seal(), packs.lock_digest) in feedback._LEVERS_CACHE
    second = feedback.levers_for(ir, lock, packs, ev)
    assert first == second

    # Telescoping per-branch progress credits a secondary family drop without allowing oscillation
    prog = ProgressLedger(0.20)
    prog.seed_family("FAM-OPT-04", 0.20)
    prog.seed_family("FAM-OPT-01", 0.35)
    r1 = prog.update(1, 0.20, branch_gap=("FAM-OPT-01", 0.22))
    assert r1.total > 0.0
    r2 = prog.update(2, 0.20, branch_gap=("FAM-OPT-01", 0.25))  # regression earns 0
    assert r2.total == 0.0
    r3 = prog.update(3, 0.20, branch_gap=("FAM-OPT-01", 0.22))  # revisit earns 0
    assert r3.total == 0.0
