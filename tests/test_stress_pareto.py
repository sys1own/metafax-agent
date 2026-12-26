"""Stress finding ST-11: the Pareto frontier holds certified designs only and converges on its hypervolume."""

from __future__ import annotations

import pytest

from metafax_agent.control.deepseek_provider import load_pricing
from metafax_agent.control.live_pipeline import resume_pipeline, run_pipeline
from metafax_agent.control.llm_two_stage import ScriptedProvider
from metafax_agent.control.preflight_scope import preflight
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.docs_writer.synthesis_dossier import render_dossier
from metafax_agent.governance.bidirectional_frontier import Evaluator
from metafax_agent.governance.pareto_front import CONVERGED_ROUNDS, ParetoFront, dominates, hypervolume
from metafax_agent.schemas.metair import MetaIR
from metafax_agent.storage.state_db import StateDB

PRICING = load_pricing().models
BRAGG = ("Design a Pareto-optimal TiO2/SiO2 Bragg mirror on fused silica with reflectance R >= 0.95 across "
         "1500-1600 nm with a 450 K polymer layer already on the substrate")
ABSORBER = ("Pareto trade-off: acoustic absorber with sound absorption >= 0.5 across 800-2500 Hz, "
            "total thickness at most 100 mm")
LAMINATE = "Pareto trade-off: thermal laminate with k_par >= 100 W/mK and k_perp <= 5 W/mK"


def _factory(budget, packs):
    return ScriptedProvider(packs, budget, PRICING)


def _run(directive, root, **kwargs):
    return run_pipeline(directive, root, budget_usd=0.6, provider_factory=_factory, approve_assumptions=True, **kwargs)


@pytest.fixture(scope="module")
def bragg(tmp_path_factory):
    root = tmp_path_factory.mktemp("pareto") / "run"
    return _run(BRAGG, root), root


def test_st11_volume_is_exact_on_known_boxes():
    assert hypervolume([(0.5, 0.5), (1.0, 0.25)]) == pytest.approx(0.375)
    assert hypervolume([(1.0, 1.0, 0.5, 0.5), (0.5, 0.5, 1.0, 1.0)]) == pytest.approx(0.25 + 0.25 - 0.0625)


@pytest.mark.parametrize("directive", [BRAGG, ABSORBER])
def test_st11_every_frontier_row_is_certified_and_obeys_the_lock(tmp_path, directive):
    outcome = _run(directive, tmp_path)
    lock, packs = preflight(directive), DataPacks()
    evaluate = Evaluator(lock, packs)
    rows = outcome.record["pareto"]
    assert outcome.verdict == "PARETO_CONVERGED_CERTIFIED" and len(rows) >= 3
    assert len({r["ir_seal"] for r in rows}) == len(rows)
    for row in rows:
        ev = evaluate(MetaIR.model_validate(row["ir"]))
        assert ev.certified, row["parameters"]
        if lock.process_t_max_k is not None:
            assert ev.process.t_peak_k <= lock.process_t_max_k
        if lock.total_thickness_max_mm is not None:
            assert row["size"] <= lock.total_thickness_max_mm + 1e-9
        assert row["parity_max_delta"] <= 1e-11
    assert not any(dominates(tuple(a["goodness"]), tuple(b["goodness"])) for a in rows for b in rows if a is not b)
    with StateDB(tmp_path / "state.db") as db:
        dossier = render_dossier(tmp_path, db)
    target = lock.targets[0]
    assert f"{target.name} {target.comparator.replace('>', '&gt;').replace('<', '&lt;')} {target.threshold:g}" in dossier


def test_st11_convergence_takes_four_flat_rounds_and_volume_never_falls(bragg):
    outcome, root = bragg
    with StateDB(root / "state.db") as db:
        front = ParetoFront(db.get_metadata("pareto_front"))
    history = front.history
    assert outcome.verdict == "PARETO_CONVERGED_CERTIFIED" and len(history) > CONVERGED_ROUNDS
    assert history == sorted(history), "hypervolume must be non-decreasing"
    assert outcome.record["cycles"] >= CONVERGED_ROUNDS
    tail = history[-CONVERGED_ROUNDS - 1:]
    assert all((b - a) / max(b, 1e-9) < 0.005 for a, b in zip(tail, tail[1:]))
    assert not ParetoFront({"members": front.members[:2], "history": history}).converged()
    assert not ParetoFront({"members": front.members, "history": history[:CONVERGED_ROUNDS]}).converged()


def test_st11_fewer_than_three_certified_designs_is_reported_as_it_is(tmp_path):
    outcome = _run(LAMINATE, tmp_path)
    assert outcome.verdict == "GOAL_ACHIEVED_CERTIFIED" and len(outcome.record["pareto"]) < 3
    assert "not reported as converged" in outcome.record["note"]


def test_st11_the_cycle_limit_is_not_called_convergence(tmp_path):
    outcome = _run(BRAGG, tmp_path, max_cycles=2)
    assert outcome.verdict == "GOAL_ACHIEVED_CERTIFIED" and outcome.record["cycles"] == 2


def test_st11_a_stopped_refinement_resumes_to_the_same_frontier(tmp_path, bragg):
    seen = []

    def control():
        seen.append(1)
        return "STOP" if len(seen) == 3 else None

    stopped = _run(BRAGG, tmp_path, control=control)
    assert stopped.verdict == "STOPPED_BY_OPERATOR"
    resumed = resume_pipeline(tmp_path, provider_factory=_factory)
    assert resumed.verdict == bragg[0].verdict
    assert [r["ir_seal"] for r in resumed.record["pareto"]] == [r["ir_seal"] for r in bragg[0].record["pareto"]]
