"""Stress findings ST-03, ST-04, ST-16: only proofs exclude a family, and stop reasons say what happened."""

from __future__ import annotations

import pytest
from test_cycle0_exits_and_parser import pipeline
from test_web_api_and_sse import finish, make_client

from metafax_agent.cli import _factory
from metafax_agent.control import live_pipeline
from metafax_agent.control.deepseek_provider import load_pricing
from metafax_agent.control.live_pipeline import run_pipeline
from metafax_agent.control.llm_two_stage import ScriptedProvider
from metafax_agent.control.preflight_scope import preflight
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.docs_writer.synthesis_dossier import DOSSIER_NAME
from metafax_agent.governance import feedback_transducer as feedback
from metafax_agent.governance.bidirectional_frontier import Evaluator, seed_families
from metafax_agent.governance.design_space import apply_proposal, instantiate

BRAGG = "Design a TiO2/SiO2 quarter-wave Bragg mirror on fused silica with "
WIDE = BRAGG + "reflectance R >= 0.92 across 1350-1800 nm under ±1 nm per-layer thickness tolerance."
BROADBAND = (
    "Design a broadband dielectric mirror with reflectance R >= 0.99 across 1450-1650 nm under ±4 nm per-layer "
    "thickness tolerance, with a 450 K polymer layer on fused silica. Default deposition is PECVD."
)
ABSORBER = "Design an acoustic absorber with sound absorption >= 0.99 across 200-2500 Hz, total thickness at most 30 mm."


@pytest.fixture(scope="module")
def packs() -> DataPacks:
    return DataPacks()


@pytest.mark.parametrize("directive", [WIDE, BROADBAND, ABSORBER])
def test_st04_an_unproven_family_is_never_excluded(packs, directive):
    lock = preflight(directive)
    evaluate = Evaluator(lock, packs)
    for entry in seed_families(lock, packs):
        ir = instantiate(entry, lock, packs)
        assert feedback.exclusion_proof(ir, lock, packs, evaluate(ir)) is None
        assert feedback.repairable(ir, lock, packs, evaluate(ir))


def test_st03_a_joint_pair_count_and_scale_repair_is_found_and_certifies(tmp_path):
    outcome = pipeline(WIDE, tmp_path / "ws")
    assert outcome.verdict == "GOAL_ACHIEVED_CERTIFIED"
    certified = outcome.record["certified"]
    assert certified["results"][0]["certified_bound"] >= 0.92


def test_st03_tighter_tools_alone_pass_rung0_as_the_first_of_two_steps(tmp_path, packs):
    lock = preflight(WIDE)
    ir = instantiate(seed_families(lock, packs)[0], lock, packs)
    levers = feedback.levers_for(ir, lock, packs, Evaluator(lock, packs)(ir))
    swap = next(x for x in levers if x.lever_kind == "OPERATOR_SUBSTITUTION")
    tighter = apply_proposal(ir, feedback._probe(
        "SUBSTITUTE_OPERATOR", new_operator_ids=tuple(swap.allow_listed_candidates)), lock, packs)
    outcome = pipeline(WIDE, tmp_path / "ws")
    assert any(c["zero_reason"] is None and c["distance"] > 0 for c in outcome.record["cycle_log"])
    assert tighter.process != ir.process


@pytest.mark.parametrize(("targets", "excluded"), [
    ("k_par >= 50 W/mK and k_perp <= 5 W/mK", None),
    ("k_par >= 100000 W/mK and k_perp <= 0.001 W/mK", "volume fraction"),
])
def test_st04_a_laminate_is_excluded_only_by_its_closed_form_bound(packs, targets, excluded):
    lock = preflight(f"Design a thermal laminate with {targets}")
    evaluate = Evaluator(lock, packs)
    for entry in seed_families(lock, packs):
        ir = instantiate(entry, lock, packs)
        proof = feedback.exclusion_proof(ir, lock, packs, evaluate(ir))
        if excluded:
            assert proof and excluded in proof
        elif proof:  # an exclusion must hold at every volume fraction
            for i in range(1, 100):
                moved = ir.model_copy(update={"laminate": ir.laminate.model_copy(update={"fraction_a": i / 100})})
                assert not Evaluator(lock, packs)(moved).certified


# ------------------------------------------------------------------------------ ST-16 stop reasons and resume
def _capped(workspace, cycles):
    return live_pipeline.run_pipeline(
        ABSORBER, workspace, budget_usd=0.6, provider_factory=_factory("scripted", None), approve_assumptions=True,
        max_cycles=cycles)


def test_st16_a_cycle_limit_is_named_and_can_be_raised(tmp_path):
    workspace = tmp_path / "ws"
    first = _capped(workspace, 1)
    assert (first.verdict, first.record["stop_reason"], first.record["cycles"]) == (
        "STALLED_CIRCUIT_BREAKER", "MAX_CYCLES", 1)
    assert "limit of 1 probe cycles" in first.record["note"] and "no progress" not in first.record["note"]
    unchanged = live_pipeline.resume_pipeline(workspace, provider_factory=_factory("scripted", None))
    assert unchanged.record["cycles"] == 1
    more = live_pipeline.resume_pipeline(workspace, provider_factory=_factory("scripted", None), max_cycles=2)
    assert more.record["cycles"] == 2 and [c["cycle"] for c in more.record["cycle_log"]] == [1, 2]


def test_st16_the_web_resume_continues_past_the_limit(tmp_path, monkeypatch):
    real = live_pipeline.run_pipeline
    monkeypatch.setattr("metafax_agent.service.run_manager.run_pipeline",
                        lambda *args, **kwargs: real(*args, **kwargs, max_cycles=1))
    client = make_client(tmp_path)
    planned = client.post("/api/v1/plan", json={"directive": ABSORBER, "budget_cap_usd": 0.6}).json()
    started = client.post("/api/v1/runs", json={
        "directive": ABSORBER, "fields": planned["fields"], "budget_cap_usd": 0.6, "plan_id": planned["plan_id"],
        "assumptions_digest": planned["assumptions_digest"], "assumptions_approved": True}).json()
    finish(client, started["run_id"])
    project = client.get(f"/api/v1/projects/{started['project_id']}").json()
    assert project["status"] == "STALLED_CIRCUIT_BREAKER" and project["resumable"] and project["cycles"] == 1
    again = client.post(f"/api/v1/runs/{started['run_id']}/resume", json={"max_cycles": 2})
    assert again.status_code == 202
    finish(client, again.json()["run_id"])
    assert client.get(f"/api/v1/projects/{started['project_id']}").json()["cycles"] == 2


def test_st16_the_diagnosis_separates_refutations_from_undecided(tmp_path):
    outcome = _capped(tmp_path / "ws", 2)
    diagnosis = outcome.record["diagnosis"]
    for family in diagnosis["families"]:
        assert not any("could not decide" in r or "allowance" in r for r in family["reasons"])
        if family["status"] != "ACTIVE_BRIDGE":
            assert f"closest open family is {family['family_id']}" not in diagnosis["summary"]
    from metafax_agent.docs_writer.synthesis_dossier import publish
    publish(tmp_path / "ws")
    assert "| undecided |" in (tmp_path / "ws" / DOSSIER_NAME).read_text()


PRICING = load_pricing().models


def test_st01_a_directional_family_is_excluded_for_being_directional(tmp_path):
    outcome = run_pipeline(
        "Design a silica ceramic lattice with isotropic effective Young's modulus E* >= 6 GPa at relative density 0.25, "
        "solid modulus 70 GPa, Poisson ratio 0.22", tmp_path, budget_usd=0.1, approve_assumptions=True,
        provider_factory=lambda budget, packs: ScriptedProvider(packs, budget, PRICING))
    rows = {f["family_id"]: f for f in outcome.record["diagnosis"]["families"]}
    assert "directional topology" in rows["FAM-MECH-01"]["reasons"][-1]
