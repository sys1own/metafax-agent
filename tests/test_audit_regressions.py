"""Permanent offline regression tests for audit findings MF-01 through MF-14."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from metafax_agent.control.deepseek_provider import DeepSeekProvider, load_pricing
from metafax_agent.control.live_pipeline import run_pipeline
from metafax_agent.control.llm_two_stage import ProbeRequest, ScriptedProvider
from metafax_agent.control.preflight_scope import preflight
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.docs_writer.audit import audit_workspace
from metafax_agent.docs_writer.synthesis_dossier import publish
from metafax_agent.governance.bidirectional_frontier import Evaluator
from metafax_agent.governance.budget_governor import BudgetGovernor, open_holds
from metafax_agent.governance.design_space import instantiate
from metafax_agent.schemas.errors import PreflightRefusalError, ProviderError
from metafax_agent.schemas.search import FrontierGapWitness
from metafax_agent.service.config import ServerConfig
from metafax_agent.sim.process_dag import verify_process
from metafax_agent.storage.state_db import StateDB
from metafax_agent.web.app import create_app

PACKS = DataPacks()
PRICING = load_pricing().models


def _factory():
    return lambda budget, packs: ScriptedProvider(packs, budget, PRICING)


# ------------------------------------------------------------------------------ MF-01
def test_mf01_process_t_max_k_enforced_in_process_dag_and_certifies(tmp_path):
    directive = (
        "Design a 5-pair quarter-wave TiO2/SiO2 Bragg mirror on fused silica with reflectance >= 0.95 "
        "over 1450-1650 nm and process temperature <= 400 K."
    )
    lock = preflight(directive)
    assert lock.process_t_max_k == 400.0
    fam = next(d for d in PACKS.dags if d["family_id"] == "FAM-OPT-03")
    ir = instantiate(fam, lock, PACKS)
    proc = verify_process(ir, PACKS, process_t_max_k=lock.process_t_max_k)
    assert proc.status == "INFEASIBLE"
    assert any(c.element_id == "process_t_max" and c.kind == "thermal" for c in proc.conflicts)
    assert proc.iis and proc.mus

    out = run_pipeline(directive, tmp_path / "ws", budget_usd=0.60, provider_factory=_factory(), approve_assumptions=True)
    publish(tmp_path / "ws")
    assert out.verdict == "GOAL_ACHIEVED_CERTIFIED"
    assert out.exit_code == 0
    assert out.record["cycles"] >= 1
    assert out.record["certified"]["t_peak_k"] <= 400.0
    assert audit_workspace(tmp_path / "ws")["verdict"] == "GOAL_ACHIEVED_CERTIFIED"


# ------------------------------------------------------------------------------ MF-02
def test_mf02_multi_step_bragg_not_falsely_pruned_at_cycle_zero(tmp_path):
    directive = "Design a TiO2/SiO2 Bragg mirror on fused silica with reflectance >= 0.999 over 1450-1650 nm."
    out = run_pipeline(directive, tmp_path / "ws", budget_usd=0.60, provider_factory=_factory(), approve_assumptions=True)
    publish(tmp_path / "ws")
    assert out.verdict == "GOAL_ACHIEVED_CERTIFIED"
    assert out.exit_code == 0
    assert audit_workspace(tmp_path / "ws")["verdict"] == "GOAL_ACHIEVED_CERTIFIED"


# ------------------------------------------------------------------------------ MF-03
def test_mf03_shorthand_regex_no_phantom_targets_and_passive_sum_refused(tmp_path):
    directive = "Design a broadband dielectric reflector using TiO2 and SiO2 on glass with reflectance >= 0.95 across 1450-1650 nm."
    lock = preflight(directive)
    assert [(t.name, t.comparator, t.threshold) for t in lock.targets] == [("reflectance", ">=", 0.95)]
    out = run_pipeline(directive, tmp_path / "ws", budget_usd=0.60, provider_factory=_factory(), approve_assumptions=True)
    assert out.verdict == "GOAL_ACHIEVED_CERTIFIED"

    with pytest.raises(PreflightRefusalError) as exc:
        preflight("Design a dielectric reflector with reflectance >= 0.8 and transmittance >= 0.5 over 1450-1650 nm.")
    assert exc.value.code == "REFUSED_IMPOSSIBLE"


# ------------------------------------------------------------------------------ MF-04 & MF-05
def test_mf04_acoustic_mep_uses_real_frequency_and_certifies(tmp_path):
    directive = "Design an acoustic absorber with absorption >= 0.80 over 800-1200 Hz."
    out = run_pipeline(directive, tmp_path / "ws", budget_usd=0.60, provider_factory=_factory(), approve_assumptions=True)
    publish(tmp_path / "ws")
    assert out.verdict == "GOAL_ACHIEVED_CERTIFIED"
    assert out.exit_code == 0
    for cert in out.record["certificates"]:
        if cert["cert_kind"] == "ToleranceCollapseWitness":
            assert 800.0 <= float(cert["mep"]["at"]) <= 1200.0
    assert audit_workspace(tmp_path / "ws")["verdict"] == "GOAL_ACHIEVED_CERTIFIED"


def test_mf05_acoustic_phi_lock_unit_alignment_with_tol_abs_nm(tmp_path):
    directive = "Design an acoustic absorber with absorption >= 0.50 over 800-1000 Hz with +/- 5 nm tolerance."
    out = run_pipeline(directive, tmp_path / "ws", budget_usd=0.60, provider_factory=_factory(), approve_assumptions=True)
    publish(tmp_path / "ws")
    assert out.verdict == "GOAL_ACHIEVED_CERTIFIED"
    assert out.exit_code == 0


# ------------------------------------------------------------------------------ MF-06
def test_mf06_path_b_advances_branch_on_strict_distance_drop(tmp_path):
    directive = (
        "Design a 5-pair quarter-wave TiO2/SiO2 Bragg mirror on fused silica carrying a pre-existing "
        "500 nm optical polymer layer with reflectance >= 0.95 over 1450-1650 nm and +/- 5 nm tolerance."
    )
    lock = preflight(directive)
    ev_fn = Evaluator(lock, PACKS)
    fam = next(d for d in PACKS.dags if d["family_id"] == "FAM-OPT-03")
    ir0 = instantiate(fam, lock, PACKS)
    ev0 = ev_fn(ir0)
    assert ev0.distance > 0.1  # thermal conflict active

    out = run_pipeline(directive, tmp_path / "ws", budget_usd=0.60, provider_factory=_factory(), approve_assumptions=True)
    # Cycle 1 swaps PECVD -> PEALD/IBSD, dropping distance from ~0.117 to <0.01 even under PATH_B
    c1 = out.record["cycle_log"][0]
    assert c1["distance"] < 0.01
    assert out.record["branches"][0]["depth"] >= 2
    assert out.record["branches"][0]["distance"] < 0.01


# ------------------------------------------------------------------------------ MF-07, MF-08, MF-09, MF-10, MF-12a
def test_mf07_mf08_mf09_mf10_mf12a_api_hardening(tmp_path):
    app = create_app(ServerConfig(tmp_path / "projects", provider="scripted", max_run_usd=0.60))
    client = TestClient(app, base_url="http://127.0.0.1:8000")

    # MF-09: /api/v1/projects enforces positive scope gating with zero disk writes
    r_bad = client.post("/api/v1/projects", json={"directive": "Bake sourdough bread."})
    assert r_bad.status_code == 422
    assert r_bad.json()["error"] == "REFUSED_UNSUITABLE"
    assert client.get("/api/v1/projects").json() == []

    # MF-12a: NUL / control characters rejected with 400
    r_ctrl = client.post("/api/v1/runs", json={
        "directive": "Design a 5-pair Bragg mirror\x00 with reflectance >= 0.95 over 1450-1650 nm."
    })
    assert r_ctrl.status_code == 400

    # Run and certify a Bragg project
    bragg = "Design a 5-pair quarter-wave TiO2/SiO2 Bragg mirror on fused silica with reflectance >= 0.95 over 1450-1650 nm."
    r_start = client.post("/api/v1/runs", json={"directive": bragg, "budget_cap_usd": 0.30})
    pid, rid = r_start.json()["project_id"], r_start.json()["run_id"]
    app.state.service.runs.wait(rid)
    digest = client.get(f"/api/v1/runs/{rid}").json()["approval"]["assumptions_digest"]
    r_app = client.post(f"/api/v1/runs/{rid}/approve", json={"assumptions_digest": digest})
    app.state.service.runs.wait(r_app.json()["run_id"])

    # MF-08: non-finite floats in /probe return HTTP 400, never 500
    for payload in (
        {"tol_abs_nm": "1e999"},
        {"tol_rel": "inf"},
        {"settings": {"d_H_nm": "NaN"}},
        {"band": [1400, "1e999"]},
        {"settings": {"d_H_nm": "abc"}},
    ):
        resp = client.post(f"/api/v1/projects/{pid}/probe", json=payload)
        assert resp.status_code == 400, (payload, resp.status_code, resp.text)

    # MF-10: @project:<id> Iterate warns on domain contradiction
    r_iter = client.post("/api/v1/runs", json={
        "directive": f"@project:{pid} Design a thermal laminate with k_par >= 100 and k_perp <= 2.0."
    })
    assert r_iter.status_code == 202
    assert r_iter.json()["warnings"], "expected contradiction warning when child domain differs from parent"
    app.state.service.runs.wait(r_iter.json()["run_id"])

    # MF-07: editing unsealed project_meta.json cannot spoof /api/v1/projects/{id} and fails audit
    meta_path = tmp_path / "projects" / pid / "project_meta.json"
    tampered = json.loads(meta_path.read_text(encoding="utf-8"))
    tampered["settled_usd"] = 999.99
    tampered["cycles"] = 42
    meta_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")

    view = client.get(f"/api/v1/projects/{pid}").json()
    assert view["settled_usd"] == 0.0
    assert view["cycles"] == 0
    aud = client.post(f"/api/v1/projects/{pid}/audit")
    assert aud.status_code == 422
    assert aud.json()["error"] == "TAMPERED"


# ------------------------------------------------------------------------------ MF-12b
def test_mf12b_deepseek_mid_stream_cooperative_cancel_releases_hold(tmp_path):
    cancel_flag = threading.Event()

    class SlowStream(httpx.SyncByteStream):
        def __iter__(self):
            yield b'data: {"choices":[{"delta":{"reasoning_content":"step 1"}}]}\n\n'
            cancel_flag.set()
            yield b'data: {"choices":[{"delta":{"reasoning_content":"step 2"}}]}\n\n'
            yield b"data: [DONE]\n\n"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=SlowStream(), headers={"content-type": "text/event-stream"})

    with StateDB(tmp_path / "state.db") as db:
        gov = BudgetGovernor(db, 0.50)
        provider = DeepSeekProvider(
            gov, api_key="sk-test-fake-key", transport=httpx.MockTransport(handler),
            should_cancel=cancel_flag.is_set,
        )
        witness = FrontierGapWitness(
            forward_node_id="F:1", reverse_node_id="R:FAM-OPT-03", total_distance=0.1,
            primary_gap_type="THERMAL_CEILING_GAP", causal_brief="test",
        )
        req = ProbeRequest(
            system_a="sys", block_c="ctx", system_b="fmt", stage_b_suffix="suf",
            cycle=1, role="SEARCH", target_id="E:FAM-OPT-03", witness=witness,
        )
        with pytest.raises(ProviderError) as exc:
            provider.propose(req)
        assert exc.value.code == "PROVIDER_CANCELLED"
        assert open_holds(db) == {}
        assert gov.held_usd == 0.0


# ------------------------------------------------------------------------------ MF-14
def test_mf14_inspector_handles_marked_v12_tokens():
    js = (Path(__file__).resolve().parent.parent / "metafax_agent" / "static" / "inspector.js").read_text(encoding="utf-8")
    assert 'typeof token === "object"' in js
    app_js = (Path(__file__).resolve().parent.parent / "metafax_agent" / "static" / "app.js").read_text(encoding="utf-8")
    assert "function parseProbeArgs(" in app_js
