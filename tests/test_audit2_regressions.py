"""Permanent regression tests for Audit #2 findings MF2-01 through MF2-10."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from metafax_agent.control.deepseek_provider import load_pricing
from metafax_agent.control.live_pipeline import run_pipeline
from metafax_agent.control.llm_two_stage import ScriptedProvider
from metafax_agent.control.preflight_scope import preflight
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.docs_writer.audit import audit_workspace
from metafax_agent.governance.bidirectional_frontier import Evaluator, seed_families
from metafax_agent.governance.design_space import apply_proposal, instantiate
from metafax_agent.governance.feedback_transducer import (
    _probe,
    compile_witness,
    levers_for,
)
from metafax_agent.schemas.errors import ConfigError, PreflightRefusalError, SealingError
from metafax_agent.schemas.exit_codes import MetafaxExitCode
from metafax_agent.service.config import ServerConfig
from metafax_agent.web.app import create_app


def _factory():
    models = load_pricing().models
    return lambda budget, packs: ScriptedProvider(packs, budget, models)


def _client(tmp_path):
    cfg = ServerConfig(projects_dir=tmp_path / "projects", provider="scripted", max_run_usd=1.0)
    app = create_app(cfg)
    return app, TestClient(app, base_url="http://127.0.0.1:8000")


# ------------------------------------------------------------------------------ MF2-01
@pytest.mark.parametrize("directive", [
    "Design an unobtainium/SiO2 Bragg mirror on fused silica with reflectance >= 0.96 over 1450-1650 nm.",
    "Design a graphene-aerogel optical stack with reflectance >= 0.95 over 1450-1650 nm.",
    "Design a TiO2/SiO2 Bragg mirror on a perovskite substrate with reflectance >= 0.95 over 1450-1650 nm.",
])
def test_mf2_01_unknown_material_refused_zero_spend_cli_and_web(tmp_path, directive):
    with pytest.raises(PreflightRefusalError) as exc:
        preflight(directive)
    assert exc.value.code == "REFUSED_UNSUPPORTED_MATERIAL"
    assert int(exc.value.exit_code) == int(MetafaxExitCode.PREFLIGHT_REFUSED_OR_CLI) == 5

    ws = tmp_path / "cli_ws"
    res = subprocess.run(
        [sys.executable, "-m", "metafax_agent.cli", "run", "--directive", directive,
         "--workspace", str(ws), "--budget-usd", "0.30", "--provider", "scripted", "--approve-assumptions"],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 5
    assert not ws.exists()

    _, client = _client(tmp_path)
    for ep in ("/api/v1/projects", "/api/v1/plan", "/api/v1/runs"):
        r = client.post(ep, json={"directive": directive})
        assert r.status_code == 422, (ep, r.status_code, r.text)
        assert r.json()["error"] == "REFUSED_UNSUPPORTED_MATERIAL"
        assert r.json()["spent_usd"] == 0.0


@pytest.mark.parametrize("directive", [
    "Design a TiO2/SiO2 Bragg mirror on fused silica with reflectance >= 0.96 over 1450-1650 nm and process temperature <= 400 K.",
    "Design a micro-architected cellular lattice with relative density at most 0.15, effective modulus E* >= 0.080 E_s, minimum strut dimension 8.0 ± 0.5 µm and 62° internal strut inclination, starting from the default DLP process.",
    "Design a passive acoustic absorber with absorption >= 0.80 over 800-1200 Hz.",
    "Design a thermal metamaterial laminate with k_par >= 100 W/mK and k_perp <= 2.0 W/mK.",
])
def test_mf2_01_valid_directives_do_not_false_refuse(directive):
    lock = preflight(directive)
    assert lock.physics_domain in ("OPTICAL", "MECHANICAL", "ACOUSTIC", "THERMAL")


# ------------------------------------------------------------------------------ MF2-02
def test_mf2_02_tolerance_bragg_5nm_certifies_and_provides_gradients(tmp_path):
    directive = "Design a TiO2/SiO2 Bragg mirror on fused silica with reflectance >= 0.96 over 1450-1650 nm with ±5 nm per layer."
    out = run_pipeline(directive, tmp_path / "ws_5nm", budget_usd=0.60, provider_factory=_factory(), approve_assumptions=True)
    assert out.verdict == "GOAL_ACHIEVED_CERTIFIED"
    assert out.exit_code == 0

    packs = DataPacks()
    lock = preflight(directive)
    ev_fn = Evaluator(lock, packs)
    fam = seed_families(lock, packs)[0]
    ir = instantiate(fam, lock, packs)
    def pairs(count):
        move = {"n_pairs": count - len(ir.layers) // 2}
        return apply_proposal(ir, _probe("TUNE_UNIT_CELL_PARAMS", parameter_deltas=move), lock, packs)

    # ten pairs used to be INCONCLUSIVE from enclosure blow-up alone; the lossless enclosure decides it
    assert ev_fn(pairs(10)).certified
    # a stack that misses the floor gets a pair-count lever and its sensitivity
    ir_over = pairs(3)
    ev_over = ev_fn(ir_over)
    levers = levers_for(ir_over, lock, packs, ev_over)
    assert any(lv.lever_kind == "UNIT_CELL_REPARAMETERIZE" for lv in levers)
    from metafax_agent.governance.bidirectional_frontier import Branch
    branch = Branch(family_id=fam["family_id"], label=fam["label"], ir=ir_over)
    witness = compile_witness(branch, ev_over, levers, "F:0", "R:0", lock, packs)
    assert any(s.parameter_symbol == "n_pairs" for s in witness.sensitivities)


# ------------------------------------------------------------------------------ MF2-03
def test_mf2_03_project_meta_tamper_caught_by_cli_and_web_get(tmp_path):
    app, client = _client(tmp_path)
    bragg = "Design a 5-pair quarter-wave TiO2/SiO2 Bragg mirror on fused silica with reflectance >= 0.95 over 1450-1650 nm."
    pl = client.post("/api/v1/plan", json={"directive": bragg, "budget_cap_usd": 0.30}).json()
    r = client.post("/api/v1/runs", json={
        "directive": bragg, "plan_id": pl["plan_id"], "assumptions_digest": pl["assumptions_digest"], "budget_cap_usd": 0.30,
    }).json()
    pid, rid = r["project_id"], r["run_id"]
    app.state.service.runs.wait(rid)

    # Normal Trash + Restore stays audit-clean
    assert client.delete(f"/api/v1/projects/{pid}").status_code == 200
    assert client.post(f"/api/v1/projects/{pid}/restore").status_code == 200
    assert audit_workspace(tmp_path / "projects" / pid / "workspace")["verdict"] == "GOAL_ACHIEVED_CERTIFIED"

    # Flip settled_usd in project_meta.json
    meta_path = tmp_path / "projects" / pid / "project_meta.json"
    tampered = json.loads(meta_path.read_text(encoding="utf-8"))
    tampered["settled_usd"] = 123.45
    meta_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")

    # Web GET flags TAMPERED
    detail = client.get(f"/api/v1/projects/{pid}").json()
    assert detail["integrity"] == "TAMPERED"
    assert detail["status"] == "TAMPERED"
    listing = {p["project_id"]: p for p in client.get("/api/v1/projects").json()}
    assert listing[pid]["integrity"] == "TAMPERED"
    assert listing[pid]["status"] == "TAMPERED"

    # CLI audit fails with SealingError / exit 6 on both workspace and project root
    with pytest.raises(SealingError):
        audit_workspace(tmp_path / "projects" / pid / "workspace")
    cli_res = subprocess.run(
        [sys.executable, "-m", "metafax_agent.cli", "audit", "--workspace", str(tmp_path / "projects" / pid / "workspace")],
        capture_output=True, text=True, check=False,
    )
    assert cli_res.returncode == 6


# ------------------------------------------------------------------------------ MF2-04
def test_mf2_04_rf_thz_uniformly_refused_and_8001_cli_parity(tmp_path):
    _, client = _client(tmp_path)
    rf_payload = {
        "directive": "Design a passive RF / THz metamaterial absorber with absorption >= 0.90 over 1450-1650 nm.",
        "fields": {"domain": "RF_THZ"},
    }
    for ep in ("/api/v1/projects", "/api/v1/plan", "/api/v1/runs"):
        r = client.post(ep, json=rf_payload)
        assert r.status_code == 422, (ep, r.status_code, r.text)
        assert r.json()["error"] == "REFUSED_UNSUPPORTED_DOMAIN"
        assert r.json()["spent_usd"] == 0.0
    assert list((tmp_path / "projects").glob("p-*")) == []

    # 8001-char directive fails cleanly in preflight (CLI parity)
    with pytest.raises(ConfigError, match="8000"):
        preflight("Design a Bragg mirror " + "x" * 8001)


# ------------------------------------------------------------------------------ MF2-05
def test_mf2_05_plan_with_project_tag_iterate_succeeds_no_409(tmp_path):
    app, client = _client(tmp_path)
    bragg = "Design a TiO2/SiO2 Bragg mirror on fused silica with reflectance >= 0.96 over 1450-1650 nm."
    pl0 = client.post("/api/v1/plan", json={"directive": bragg, "budget_cap_usd": 0.30}).json()
    r0 = client.post("/api/v1/runs", json={
        "directive": bragg, "plan_id": pl0["plan_id"], "assumptions_digest": pl0["assumptions_digest"], "budget_cap_usd": 0.30,
    }).json()
    parent_id = r0["project_id"]
    app.state.service.runs.wait(r0["run_id"])

    # Unknown @project:<id> in /plan -> 404
    assert client.post("/api/v1/plan", json={"directive": "@project:p-deadbeef " + bragg}).status_code == 404

    # Same-domain @project:<id> Plan -> Approve & Run succeeds with 202 (no 409)
    d_iter = f"@project:{parent_id} Design a TiO2/SiO2 Bragg mirror on fused silica with reflectance >= 0.96 over 1450-1650 nm and process temperature <= 360 K."
    pl_i = client.post("/api/v1/plan", json={"directive": d_iter, "budget_cap_usd": 0.30})
    assert pl_i.status_code == 200
    pj = pl_i.json()
    assert pj["status"] == "READY"
    assert pj["parent_id"] == parent_id

    r_i = client.post("/api/v1/runs", json={
        "directive": d_iter, "plan_id": pj["plan_id"],
        "assumptions_digest": pj["assumptions_digest"], "budget_cap_usd": 0.30,
    })
    assert r_i.status_code == 202, r_i.text
    app.state.service.runs.wait(r_i.json()["run_id"])
    child_id = r_i.json()["project_id"]
    assert client.get(f"/api/v1/projects/{child_id}").json()["parent_id"] == parent_id

    # Contradictory @project:<id> Plan surfaces warning
    d_contra = f"@project:{parent_id} Design an acoustic absorber with absorption >= 0.80 over 800-1200 Hz."
    pc = client.post("/api/v1/plan", json={"directive": d_contra, "budget_cap_usd": 0.30}).json()
    assert pc["warnings"]


# ------------------------------------------------------------------------------ MF2-06
def test_mf2_06_probe_rejects_json_booleans(tmp_path):
    app, client = _client(tmp_path)
    bragg = "Design a 5-pair quarter-wave TiO2/SiO2 Bragg mirror on fused silica with reflectance >= 0.95 over 1450-1650 nm."
    pl = client.post("/api/v1/plan", json={"directive": bragg, "budget_cap_usd": 0.30}).json()
    r = client.post("/api/v1/runs", json={
        "directive": bragg, "plan_id": pl["plan_id"], "assumptions_digest": pl["assumptions_digest"], "budget_cap_usd": 0.30,
    }).json()
    pid = r["project_id"]
    app.state.service.runs.wait(r["run_id"])

    for payload in (
        {"settings": {"n_pairs": True}},
        {"settings": {"d_H_nm": False}},
        {"tol_abs_nm": True},
        {"tol_rel": False},
        {"band": [True, 1650]},
    ):
        resp = client.post(f"/api/v1/projects/{pid}/probe", json=payload)
        assert resp.status_code == 400, (payload, resp.status_code, resp.text)


# ------------------------------------------------------------------------------ MF2-07
def test_mf2_07_sub_catalog_thermal_ceiling_definitive_infeasibility(tmp_path):
    directive = "Design a TiO2/SiO2 Bragg mirror on fused silica with reflectance >= 0.96 over 1450-1650 nm and process temperature <= 200 K."
    ws = tmp_path / "ws_200k"
    out = run_pipeline(directive, ws, budget_usd=0.30, provider_factory=_factory(), approve_assumptions=True)
    assert out.verdict == "DEFINITIVE_INFEASIBILITY_CERTIFIED"
    assert out.exit_code == int(MetafaxExitCode.DEFINITIVE_INFEASIBILITY) == 2
    assert out.record["cycles"] == 0
    brief = " ".join(c["causal_brief"] for c in out.record["certificates"])
    assert "343 K" in brief
    # Offline audit must reproduce the certificate cleanly
    from metafax_agent.docs_writer.synthesis_dossier import publish
    publish(ws)
    assert audit_workspace(ws)["verdict"] == "DEFINITIVE_INFEASIBILITY_CERTIFIED"


# ------------------------------------------------------------------------------ MF2-10
def test_mf2_10_x_frame_options_header_present(tmp_path):
    _, client = _client(tmp_path)
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.headers.get("x-frame-options") == "DENY"
    assert "frame-ancestors 'none'" in resp.headers.get("content-security-policy", "")
