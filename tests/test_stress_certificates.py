"""Stress findings ST-01, ST-02, ST-05, ST-06: no wrong certificate, no dropped constraint, no crash, no silent cap."""

from __future__ import annotations

import json

import pytest
from test_cycle0_exits_and_parser import pipeline
from test_web_api_and_sse import approved, finish, make_client

from metafax_agent.cli import _factory
from metafax_agent.control import live_pipeline
from metafax_agent.control.llm_two_stage import ProbeResponse, ScriptedProvider
from metafax_agent.control.preflight_scope import preflight
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.docs_writer.audit import audit_workspace
from metafax_agent.governance.bidirectional_frontier import Evaluator, seed_families
from metafax_agent.governance.design_space import SchemaFriction, apply_proposal, instantiate
from metafax_agent.schemas.errors import PreflightRefusalError
from metafax_agent.schemas.metair import LatticeSpec, MetaIR
from metafax_agent.schemas.search import LocalProbeProposal
from metafax_agent.sim.evaluate import evaluate_physics, isotropic_upper
from metafax_agent.sim.lattice_mechanics import SYMMETRY, isotropy_eligible

ISOTROPIC = (
    "Design an isotropic ceramic architected lattice with effective modulus E* >= 6 GPa at relative density 0.25 using "
    "a solid with E_s = 70 GPa and Poisson ratio nu = 0.22."
)
ABSORBER = "Design an acoustic absorber with sound absorption >= 0.70 across 1500-2500 Hz"
MIRROR = "Design a TiO2/SiO2 Bragg mirror with reflectance >= 0.9 across 1500-1600 nm"
LAMINATE = "Design a thermal laminate with k_par >= 50 W/mK and k_perp <= 5 W/mK"
EIGHT_PAIR = (
    "Design an 8-pair dielectric multilayer reflector with reflectance R >= 0.97 across 1400-1700 nm under ±3 nm "
    "per-layer thickness tolerance, on fused silica, process temperature ceiling 450 K. Default deposition is PECVD."
)


@pytest.fixture(scope="module")
def packs() -> DataPacks:
    return DataPacks()


# ------------------------------------------------------------------------------ ST-01 isotropy
def test_st01_every_topology_declares_a_symmetry_class():
    for topology in LatticeSpec.model_fields["topology"].annotation.__args__:
        assert topology in SYMMETRY
    assert not isotropy_eligible("PYRAMIDAL") and not isotropy_eligible("REENTRANT")
    assert isotropy_eligible("OCTET") and isotropy_eligible("GYROID_TPMS")


def test_st01_isotropic_lock_never_certifies_a_directional_lattice(tmp_path, packs):
    outcome = pipeline(ISOTROPIC, tmp_path / "ws")
    certified = outcome.record["certified"]
    if certified:
        topology = certified["ir"]["lattice"]["topology"]
        assert isotropy_eligible(topology)
        assert certified["results"][0]["certified_bound"] <= isotropic_upper(70, 0.22, 0.25, False)
    else:
        assert outcome.verdict in ("FRONTIER_EXHAUSTED_CERTIFIED", "STALLED_CIRCUIT_BREAKER")
    pyramidal = next(b for b in outcome.record["branches"] if b["family_id"] == "FAM-MECH-01")
    assert pyramidal["status"] == "PRUNED_SUBSPACE"
    audit_workspace(tmp_path / "ws")


@pytest.mark.parametrize("rho", [0.05, 0.15, 0.25, 0.4, 0.6, 0.9])
@pytest.mark.parametrize("nu", [0.0, 0.22, 0.35, 0.45])
def test_st01_certified_isotropic_stiffness_never_exceeds_hashin_shtrikman(packs, rho, nu):
    lock = preflight(ISOTROPIC).model_copy(update={"relative_density": rho, "solid_nu": nu})
    for entry in seed_families(lock, packs):
        ir = instantiate(entry, lock, packs)
        for angle in (20.0, 45.0, 62.0, 85.0):
            moved = MetaIR.model_validate({**ir.model_dump(), "lattice": {**ir.lattice.model_dump(), "inclination_deg": angle}})
            report = evaluate_physics(moved, lock.model_copy(update={"targets": (
                lock.targets[0].model_copy(update={"threshold": 1e-3}),)}), packs)
            if report.status == "CERTIFIED":
                assert isotropy_eligible(moved.lattice.topology)
                assert report.results[0].certified_bound <= isotropic_upper(70, nu, rho, False) * (1 + 1e-9)


# ------------------------------------------------------------------------------ ST-02 stated constraints
@pytest.mark.parametrize(("directive", "cap_mm", "tol_nm"), [
    (ABSORBER + ", total thickness at most 20 mm, under ±0.5 mm thickness tolerance.", 20.0, 500000.0),
    (ABSORBER + ", total thickness <= 30 mm, under ±0.5 mm tolerance.", 30.0, 500000.0),
    (ABSORBER + ", thickness cap <= 30 mm.", 30.0, 0.0),
    (ABSORBER + ", at most 25 mm thick.", 25.0, 0.0),
    (MIRROR + ", total thickness at most 1 um.", 0.001, 0.0),
])
def test_st02_thickness_caps_and_millimetre_tolerances_reach_the_lock(directive, cap_mm, tol_nm):
    lock = preflight(directive)
    assert lock.total_thickness_max_mm == pytest.approx(cap_mm)
    assert lock.tol_abs_nm == pytest.approx(tol_nm)


@pytest.mark.parametrize("directive", [
    LAMINATE + ", total thickness at most 2 mm.",
    LAMINATE + ", at most 2 mm.",
    MIRROR + " at 45 degrees incidence.",
    MIRROR + " at oblique incidence.",
    MIRROR + " with at most 10 layers.",
    MIRROR + " and reflectance >= 0.99 across 1540-1560 nm.",
    ABSORBER + " with at most 30 mm.",
    "A gyroid lattice with E* >= 0.02 E_s, total thickness at most 2 mm",
])
def test_st02_a_constraint_that_cannot_be_enforced_is_refused_not_dropped(tmp_path, directive):
    with pytest.raises(PreflightRefusalError) as refused:
        pipeline(directive, tmp_path / "ws")
    assert refused.value.code in ("REFUSED_OUT_OF_REGIME", "REFUSED_UNSUPPORTED_CONSTRAINT")
    assert refused.value.exit_code == 5 and not (tmp_path / "ws").exists()


def test_st02_incidence_in_a_json_lock_is_refused(packs):
    data = preflight(MIRROR + ".").model_dump(mode="json")
    with pytest.raises(PreflightRefusalError):
        preflight(json.dumps({**data, "incidence_deg": 30}))


def test_st02_certified_stack_respects_the_thickness_cap(tmp_path, packs):
    outcome = pipeline(ABSORBER + ", total thickness at most 20 mm, under ±0.5 mm thickness tolerance.", tmp_path / "ws")
    certified = outcome.record["certified"]
    if certified:
        total_mm = sum(x["thickness_nm"] for x in certified["ir"]["layers"]) / 1e6
        assert total_mm + 0.5 <= 20.0 + 1e-9
    lock = preflight(ABSORBER + ", total thickness at most 20 mm.")
    entry = seed_families(lock, packs)[0]
    report = evaluate_physics(instantiate(entry, lock, packs), lock, packs)  # the 50 mm template layer
    assert report.status == "REFUTED" and report.certificate.bound_name == "TOTAL_THICKNESS_CAP"


def test_st02_the_web_surface_refuses_with_422(tmp_path):
    client = make_client(tmp_path)
    response = client.post("/api/v1/runs", json={"directive": MIRROR + " at 45 degrees incidence."})
    assert response.status_code == 422 and response.json()["error"] == "REFUSED_OUT_OF_REGIME"


# ------------------------------------------------------------------------------ ST-05 domain-scoped proposals
DOMAIN_DIRECTIVES = [
    EIGHT_PAIR,
    "Find a layered optical architecture with reflectance >= 0.9 across 1500-1600 nm on a silicon substrate.",
    "Design an antireflection coating with transmittance >= 0.98 across 1500-1600 nm.",
    ABSORBER + ".",
    "A gyroid lattice with E* >= 0.02 E_s",
    LAMINATE + ".",
]


def _proposal(**fields) -> LocalProbeProposal:
    return LocalProbeProposal(proposal_id="fuzz", target_kind="BRIDGE_EDGE", target_id="t",
                              expected_gap_axis_closed="THERMAL_CEILING_GAP", falsifiable_prediction="fuzz", **fields)


@pytest.mark.parametrize("directive", DOMAIN_DIRECTIVES)
def test_st05_every_pack_material_and_operator_evaluates_or_is_schema_friction(packs, directive):
    lock = preflight(directive)
    evaluate = Evaluator(lock, packs)
    materials = sorted(set(packs.solids) | set(packs.optical) | set(packs.jca) | {"AIR", "unobtainium"})
    for entry in seed_families(lock, packs):
        ir = instantiate(entry, lock, packs)
        present = sorted({x.material for x in ir.layers} | ({ir.lattice.material} if ir.lattice else set()))
        proposals = [_proposal(edit_operation="SWAP_SINGLE_MATERIAL", material_substitutions={old: new})
                     for old in present for new in materials]
        proposals += [_proposal(edit_operation=edit, new_operator_ids=(oid,)) for oid in sorted(packs.operators)
                      for edit in ("SUBSTITUTE_OPERATOR", "INSERT_PROCESS_BRIDGE")]
        for proposal in proposals:
            try:
                candidate = apply_proposal(ir, proposal, lock, packs)
            except (SchemaFriction, ValueError):
                continue
            evaluate(candidate)  # must never raise


class _Stubborn(ScriptedProvider):
    """A model that keeps proposing one cross-domain edit."""

    def __init__(self, packs, budget, fields):
        super().__init__(packs, budget)
        self.fields = fields

    def propose(self, request):
        raw = json.dumps({"proposal_id": "p", "target_kind": "BRIDGE_EDGE", "target_id": request.target_id,
                          "expected_gap_axis_closed": "TOLERANCE_MARGIN_GAP", "falsifiable_prediction": "x", **self.fields})
        return ProbeResponse("swap", raw, ())

    def repair(self, request, bad, error):
        return self.propose(request)


@pytest.mark.parametrize("fields", [
    {"edit_operation": "SWAP_SINGLE_MATERIAL", "material_substitutions": {"TiO2": "PDMS"}},
    {"edit_operation": "INSERT_PROCESS_BRIDGE", "new_operator_ids": ["SPUTTER_CU"]},
])
def test_st05_a_cross_domain_proposal_is_friction_and_the_run_resumes(tmp_path, packs, fields):
    workspace = tmp_path / "ws"
    stubborn = lambda budget, loaded: _Stubborn(loaded, budget, fields)  # noqa: E731
    first = live_pipeline.run_pipeline(EIGHT_PAIR, workspace, budget_usd=0.6, provider_factory=stubborn,
                                       approve_assumptions=True, max_cycles=2,
                                       control=iter([None, "PAUSE"]).__next__)
    assert first.verdict == "PAUSED_BY_OPERATOR"
    done = live_pipeline.resume_pipeline(workspace, provider_factory=_factory("scripted", None))
    assert done.verdict in live_pipeline.TERMINAL
    log = done.record["cycle_log"]
    assert log[0]["zero_reason"] == "SCHEMA_REPAIR" and log[0]["delta_p"] == 0
    assert not any("PDMS" in json.dumps(c.get("mep", {})) for c in done.record["certificates"])


# ------------------------------------------------------------------------------ ST-06 the spend cap
def test_st06_resume_keeps_the_stored_cap_and_raising_it_needs_confirmation(tmp_path):
    client = make_client(tmp_path, provider="scripted")
    planned = client.post("/api/v1/plan", json={"directive": EIGHT_PAIR, "budget_cap_usd": 0.0005}).json()
    started = client.post("/api/v1/runs", json=approved(planned, EIGHT_PAIR))
    assert started.status_code == 202, started.text
    project_id, run_id = started.json()["project_id"], started.json()["run_id"]
    finish(client, run_id)
    project = client.get(f"/api/v1/projects/{project_id}").json()
    assert project["status"] == "BUDGET_EXHAUSTED_CHECKPOINTED" and project["cap_usd"] == 0.0005
    refused = client.post(f"/api/v1/runs/{run_id}/resume", json={"budget_cap_usd": 0.6})
    assert refused.status_code == 409 and refused.json()["error"] == "CAP_INCREASE_NOT_CONFIRMED"
    resumed = client.post(f"/api/v1/runs/{run_id}/resume", json={})
    assert resumed.status_code == 202
    finish(client, resumed.json()["run_id"])
    after = client.get(f"/api/v1/projects/{project_id}").json()
    assert after["cap_usd"] == 0.0005
    raised = client.post(f"/api/v1/runs/{resumed.json()['run_id']}/resume",
                         json={"budget_cap_usd": 0.6, "confirm_cap_increase": True})
    assert raised.status_code == 202
    finish(client, raised.json()["run_id"])
    assert client.get(f"/api/v1/projects/{project_id}").json()["cap_usd"] == 0.6


def test_st06_the_ui_never_sends_the_composer_budget_on_resume():
    source = (__import__("pathlib").Path(__file__).parents[1] / "metafax_agent" / "static" / "app.js").read_text()
    body = source.split("async function resumeRun()")[1].split("function renderRaiseCap")[0]
    assert "budget" not in body.split('await api("POST"')[1].split(";")[0]

