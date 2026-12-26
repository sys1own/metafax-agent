"""Regressions for instant Cycle-0 empty exits: directive reading, lattice material binding, repair levers, the pause
before an exhaustion verdict, and the gap and progress credit the API reports."""

from __future__ import annotations

import pytest
from conftest import ROOT
from tasks import TASK1, TASK2, TASK3, TASK4, TWO_STEP
from test_web_api_and_sse import finish, make_client, run

from metafax_agent.cli import _factory
from metafax_agent.control import live_pipeline
from metafax_agent.control.preflight_scope import preflight
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.docs_writer.audit import audit_workspace
from metafax_agent.docs_writer.synthesis_dossier import DOSSIER_NAME, publish
from metafax_agent.governance import feedback_transducer as feedback
from metafax_agent.governance.bidirectional_frontier import Evaluator, seed_families
from metafax_agent.governance.design_space import SchemaFriction, instantiate
from metafax_agent.schemas.errors import PreflightRefusalError

SILICA = (
    "Design and certify an architected silica cellular lattice with relative density 0.20, solid Young's modulus 70 GPa, "
    "and solid Poisson's ratio 0.22 that achieves an effective Young's modulus E* >= 6.2 GPa without exceeding Euler "
    "buckling limits. The lattice must be fabricable with a minimum strut feature size of 50 micrometers under a 500 K "
    "thermal process ceiling. Report the forward-reverse gap closure and the governing homogenization or buckling margin."
)
SILICA_HOT = SILICA.replace("500 K", "950 K")  # warm enough for the glass anneal
BEYOND_THE_PHASES = "Design a thermal laminate with k_par >= 300 W/mK and k_perp <= 0.5 W/mK"
CLOSURE_EXCLUDED = (
    "Design a silica lattice with relative density 0.20, 45 degrees strut inclination, solid modulus 70 GPa and "
    "E* >= 6.2 GPa."
)


@pytest.fixture(scope="module")
def packs() -> DataPacks:
    return DataPacks()


def pipeline(directive, workspace, approve=True):
    outcome = live_pipeline.run_pipeline(
        directive, workspace, budget_usd=0.6, provider_factory=_factory("scripted", None), approve_assumptions=approve)
    publish(workspace)
    return outcome


def seeds(directive, packs):
    lock = preflight(directive)
    evaluate = Evaluator(lock, packs)
    out = {}
    for entry in seed_families(lock, packs):
        ir = instantiate(entry, lock, packs)
        ev = evaluate(ir)
        levers = feedback.levers_for(ir, lock, packs, ev)
        out[entry["family_id"]] = (ir, ev, levers, feedback.repairable(ir, lock, packs, ev))
    return lock, out


# ------------------------------------------------------------------------------ directive reading
def test_the_reported_directive_is_read_in_full():
    lock = preflight(SILICA)
    assert lock.solid_material == "fused_silica" and lock.feature_um == 50.0
    assert (lock.relative_density, lock.solid_e_gpa, lock.solid_nu, lock.process_t_max_k) == (0.2, 70.0, 0.22, 500.0)
    assert [(t.name, t.comparator, t.threshold) for t in lock.targets] == [("e_star_gpa", ">=", 6.2)]


@pytest.mark.parametrize(("phrase", "field", "value"), [
    ("50 micrometers minimum strut feature size", "feature_um", 50.0),
    ("a minimum strut feature size of 50 microns", "feature_um", 50.0),
    ("a minimum strut feature size of 100 nanometers", "feature_um", 0.1),
    ("a strut diameter of 2 millimeters and a 9 mm unit cell", "feature_um", 2000.0),
    ("a minimum feature size of 8 um and a unit cell of 100 um", "feature_um", 8.0),
    ("a process temperature below 500 kelvin", "process_t_max_k", 500.0),
    ("62 degrees strut inclination", "inclination_deg", 62.0),
    ("an overhang angle of 62 degrees", "inclination_deg", 62.0),
    ("a relative density of 15 percent", "relative_density", 0.15),
    ("relative density at most 0.15", "relative_density_max", 0.15),
    ("rho <= 0.15", "relative_density_max", 0.15),
    ("a solid modulus of 70 gigapascals", "solid_e_gpa", 70.0),
])
def test_spelled_units_and_phrasings(phrase, field, value):
    lock = preflight(f"Design a cellular lattice with E* >= 0.05 E_s and {phrase}.")
    assert getattr(lock, field) == pytest.approx(value)


def test_spelled_units_in_the_other_domains():
    acoustic = preflight("Design an absorber with absorption >= 0.80 from 800 hertz to 1.2 kilohertz, "
                         "5 nanometers tolerance.")
    assert (acoustic.band_lo, acoustic.band_hi, acoustic.tol_abs_nm) == (800.0, 1200.0, 5.0)
    optical = preflight("A TiO2/SiO2 Bragg reflector with reflectance >= 0.9 at 1.55 microns and a 400 K process ceiling.")
    assert (optical.band_lo, optical.process_t_max_k) == (1550.0, 400.0)


@pytest.mark.parametrize(("directive", "solid", "substrate"), [
    ("A silica lattice on a silicon substrate with E* >= 1 GPa", "fused_silica", "silicon"),
    ("A gyroid lattice on a fused silica substrate with E* >= 0.02 E_s", None, "fused_silica"),
    ("A gyroid lattice coated with 20 nm alumina with E* >= 0.02 E_s", None, "fused_silica"),
    ("An architected alumina cellular lattice with E* >= 2 GPa", "Al2O3", "fused_silica"),
])
def test_lattice_solid_is_told_apart_from_substrate_and_coating(directive, solid, substrate):
    lock = preflight(directive)
    assert (lock.solid_material, lock.substrate) == (solid, substrate)


def test_a_leading_article_is_not_an_absorption_target():
    lock = preflight("A truss lattice with E* >= 0.02 E_s")
    assert [t.name for t in lock.targets] == ["e_star_rel"]


@pytest.mark.parametrize("directive", [TASK1, TASK2, TASK3, TASK4, TWO_STEP])
def test_benchmark_directives_read_the_same_under_both_parser_versions(directive):
    assert preflight(directive, 1).seal() == preflight(directive, 2).seal()


@pytest.mark.parametrize("directive", [
    "A titanium lattice with E* >= 0.02 E_s",
    "An alumina lattice with E* >= 2 GPa",
    "A cellular lattice with E* >= 2 GPa and solid modulus 200 GPa",
])
def test_a_solid_no_sealed_process_prints_is_refused_before_anything_exists(tmp_path, directive):
    with pytest.raises(PreflightRefusalError) as refused:
        pipeline(directive, tmp_path / "ws")
    assert refused.value.code == "REFUSED_UNSUPPORTED_MATERIAL" and not (tmp_path / "ws").exists()


def test_a_workspace_sealed_by_the_old_parser_still_audits(tmp_path, monkeypatch):
    with monkeypatch.context() as old:
        old.setattr(live_pipeline, "PARSER_VERSION", 1)
        old.setattr(live_pipeline, "preflight", lambda directive: preflight(directive, 1))
        assert preflight(SILICA, 1).seal() != preflight(SILICA, 2).seal()
        pipeline(SILICA, tmp_path / "ws")
    audit_workspace(tmp_path / "ws")


# ------------------------------------------------------------------------------ material binding and repair levers
def test_a_silica_lock_never_builds_polymer_and_certifies_on_a_silica_process(packs):
    _, families = seeds(SILICA_HOT, packs)
    assert {ir.lattice.material for ir, *_ in families.values()} == {"POSS_SILICA"}
    ir, ev, _, _ = families["FAM-MECH-01"]
    assert ev.certified and [s.operator_id for s in ir.process] == ["2GL_POSS", "ANNEAL_POSS_923K"]
    # stiffness is independent of angle for these two at a locked density: a sound exclusion
    for family in ("FAM-MECH-02", "FAM-MECH-03"):
        assert not families[family][3]


def test_the_locked_solid_cannot_be_swapped_for_a_polymer(packs):
    lock, families = seeds(SILICA_HOT, packs)
    with pytest.raises(SchemaFriction):
        feedback.apply_proposal(families["FAM-MECH-01"][0], feedback._probe(
            "SUBSTITUTE_OPERATOR", new_operator_ids=("2PP_IPDIP",)), lock, packs)


def test_a_stated_modulus_alone_selects_a_matching_solid(packs):
    _, families = seeds("A cellular lattice with relative density 0.2, solid modulus 70 GPa and E* >= 6.2 GPa", packs)
    assert families["FAM-MECH-01"][0].lattice.material == "POSS_SILICA"


def test_repairable_lattice_branch_stays_open_and_advances_to_a_probe(tmp_path, packs):
    _, families = seeds(TASK2, packs)
    _, ev, levers, survives = families["FAM-MECH-01"]
    assert not ev.certified and survives and levers
    outcome = pipeline(TASK2, tmp_path / "ws")
    assert outcome.verdict == "GOAL_ACHIEVED_CERTIFIED" and outcome.record["cycles"] >= 1


def test_a_move_the_coarse_steps_miss_keeps_the_family_open(tmp_path, packs):
    """Stiffness needs a steeper strut than the start and yield forbids going much further."""
    directive = "A silica lattice with relative density 0.2, solid modulus 70 GPa and E* >= 12.5 GPa"
    _, families = seeds(directive, packs)
    _, ev, levers, survives = families["FAM-MECH-01"]
    assert not ev.certified and survives
    assert any("strut_angle_deg" in lever.allow_listed_candidates for lever in levers)
    outcome = pipeline(directive, tmp_path / "ws")
    assert (outcome.verdict, outcome.record["cycles"]) == ("GOAL_ACHIEVED_CERTIFIED", 1)


def test_the_approval_ledger_names_the_solid_the_certificate_rests_on(tmp_path):
    ledger = " ".join(pipeline(SILICA_HOT, tmp_path / "ws", approve=False).record["assumptions"])
    assert "lattice solid POSS_SILICA" in ledger and "ANNEAL_POSS_923K" in ledger
    assert "ACRYLATE" not in ledger


# ------------------------------------------------------------------------------ the POSS glass anneal
def test_the_reported_directive_is_proven_infeasible_below_the_anneal_temperature(tmp_path):
    outcome = pipeline(SILICA, tmp_path / "ws", approve=False)
    assert (outcome.verdict, outcome.exit_code, outcome.record["cycles"]) == ("DEFINITIVE_INFEASIBILITY_CERTIFIED", 2, 0)
    cert = outcome.record["certificates"][0]
    assert (cert["bound_name"], cert["bound_value"], cert["requested_value"]) == ("PROCESS_WINDOW_THERMAL_FLOOR", 923, 500)
    assert "ANNEAL_POSS_923K" in outcome.record["diagnosis"]["summary"]
    audit_workspace(tmp_path / "ws")


def test_a_warm_enough_silica_lattice_certifies_with_the_anneal(tmp_path):
    outcome = pipeline(SILICA_HOT, tmp_path / "ws")
    assert outcome.verdict == "GOAL_ACHIEVED_CERTIFIED"
    assert [s["operator_id"] for s in outcome.record["certified"]["ir"]["process"]] == ["2GL_POSS", "ANNEAL_POSS_923K"]
    audit_workspace(tmp_path / "ws")


def test_the_anneal_follows_its_printing_step_through_edits(packs):
    lock, families = seeds(TASK2, packs)
    start = families["FAM-MECH-01"][0]

    def edit(ir, operator):
        return feedback.apply_proposal(ir, feedback._probe("SUBSTITUTE_OPERATOR", new_operator_ids=(operator,)), lock, packs)

    silica = edit(start, "2GL_POSS")
    assert [s.operator_id for s in silica.process] == ["2GL_POSS", "ANNEAL_POSS_923K"]
    assert [s.operator_id for s in edit(silica, "2PP_IPDIP").process] == ["2PP_IPDIP"]
    with pytest.raises(SchemaFriction):
        feedback.apply_proposal(silica, feedback._probe(
            "INVERT_PROCESS_ORDER", order_swap_pair=("2GL_POSS", "ANNEAL_POSS_923K")), lock, packs)


def test_a_cool_ceiling_steers_an_unrestricted_lattice_away_from_the_anneal(tmp_path):
    outcome = pipeline(TASK2 + " Keep the process temperature below 500 K.", tmp_path / "ws")
    assert outcome.verdict == "GOAL_ACHIEVED_CERTIFIED"
    assert [s["operator_id"] for s in outcome.record["certified"]["ir"]["process"]] == ["2PP_IPDIP"]


# ------------------------------------------------------------------------------ pause and exhaustion
def test_exclusions_that_rest_on_no_prior_finish_without_an_approval_pause(tmp_path):
    outcome = pipeline(CLOSURE_EXCLUDED, tmp_path / "ws", approve=False)
    assert (outcome.verdict, outcome.record["cycles"]) == ("FRONTIER_EXHAUSTED_CERTIFIED", 0)
    assert not outcome.record["pending_assumptions"]
    dossier = (tmp_path / "ws" / DOSSIER_NAME).read_text(encoding="utf-8")
    assert "## Why no design is certified" in dossier and "TOPOLOGY" not in outcome.record["diagnosis"]["summary"]
    assert all(f["reasons"] for f in outcome.record["diagnosis"]["families"])
    audit_workspace(tmp_path / "ws")


def test_exclusions_that_rest_on_priors_pause_and_say_why(tmp_path):
    outcome = pipeline(BEYOND_THE_PHASES, tmp_path / "ws", approve=False)
    assert outcome.verdict == "PAUSED_AWAITING_ASSUMPTION_APPROVAL"
    assert "exclusion rests on these priors" in outcome.record["note"]


def test_the_api_never_reports_a_closed_gap_for_an_exhausted_run(tmp_path):
    client = make_client(tmp_path)
    project_id, run_id = run(client, BEYOND_THE_PHASES)
    waiting = client.get(f"/api/v1/runs/{run_id}").json()
    assert waiting["approval"]["reason"]
    resumed = client.post(f"/api/v1/runs/{run_id}/approve",
                          json={"assumptions_digest": waiting["approval"]["assumptions_digest"]})
    finish(client, resumed.json()["run_id"])
    meta = client.get(f"/api/v1/projects/{project_id}").json()
    assert meta["status"] == "FRONTIER_EXHAUSTED_CERTIFIED"
    assert meta["d_min"] > 0 and meta["progress_total"] > 0
    assert meta["telemetry"]["d_min"] == meta["d_min"]
    assert meta["telemetry"]["progress_total"] == meta["progress_total"]
    assert meta["telemetry"]["cache_hit_ratio"] is None  # no model call, so there is no ratio to show
    assert all(r["ended_at"] >= r["started_at"] for r in meta["runs"])
    dossier = client.get(f"/api/v1/projects/{project_id}/dossier").json()
    assert f"Total progress credit: {meta['progress_total']:.4f}" in dossier["markdown"]
    assert dossier["diagnosis"]["families"]


def test_the_hud_closes_the_gap_only_for_a_certified_design():
    script = (ROOT / "metafax_agent" / "static" / "app.js").read_text(encoding="utf-8")
    assert "setGap(0)" not in script
    assert 'CERTIFIED_DESIGN = ["GOAL_ACHIEVED_CERTIFIED", "PARETO_CONVERGED_CERTIFIED"]' in script
    assert 'F.formatMetric(t.progress_total)' in script
