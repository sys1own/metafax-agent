"""Regression tests for universal target/comparator parsing, upper-bound verification, and Plan with Flash clarification."""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from metafax_agent.consistency.gates import evaluate_gates
from metafax_agent.control.preflight_scope import preflight
from metafax_agent.control.probe import probe_design
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.governance.bidirectional_frontier import Evaluator, seed_families
from metafax_agent.governance.design_space import instantiate
from metafax_agent.schemas.errors import ConfigError
from metafax_agent.service.config import ServerConfig
from metafax_agent.sim.parity_32pt import run_parity
from metafax_agent.storage.sealing import SealTag, seal_jcs
from metafax_agent.web.app import create_app

AR_FULL_PROMPT = (
    "Design a low-reflection TiO2/SiO2 multilayer antireflection coating on fused silica achieving reflectance R <= 0.02 "
    "across 1200–1600 nm under ±4 nm per-layer thickness tolerance, capped with an organic optical polymer layer "
    "(420 K ceiling) and avoiding any unmasked HF wet-etch step."
)
AR_SIMPLE_CERT = (
    "Design an antireflection coating on fused silica achieving reflectance R <= 0.02 across 1200-1600 nm "
    "under ±4 nm per-layer thickness tolerance."
)
AR_UNDERSPECIFIED = "Design a TiO2/SiO2 antireflection coating on fused silica for 1200–1600 nm."


def _planner_transport(replies: list[dict]):
    idx = {"i": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        content = json.dumps(replies[min(idx["i"], len(replies) - 1)])
        idx["i"] += 1
        chunks = [
            {"choices": [{"delta": {"content": content}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 220, "completion_tokens": 90, "prompt_cache_hit_tokens": 0}},
        ]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    return httpx.MockTransport(handler)


def _client(tmp_path: Path, *, provider: str = "scripted", transport=None) -> TestClient:
    cfg = ServerConfig(
        projects_dir=tmp_path,
        provider=provider,
        api_key="dummy-test-key" if provider == "deepseek" else None,
        max_run_usd=0.75,
        transport=transport,
    )
    return TestClient(create_app(cfg), base_url="http://127.0.0.1")


# ------------------------------------------------------------------ 1. Parser regressions
def test_parser_exact_ar_repro_prompt():
    lock = preflight(AR_FULL_PROMPT)
    assert lock.physics_domain == "OPTICAL"
    assert len(lock.targets) == 1
    assert lock.targets[0].name == "reflectance"
    assert lock.targets[0].comparator == "<="
    assert lock.targets[0].threshold == pytest.approx(0.02)
    assert (lock.band_lo, lock.band_hi, lock.band_unit) == (1200.0, 1600.0, "nm")
    assert lock.tol_abs_nm == pytest.approx(4.0)
    assert lock.process_t_max_k == pytest.approx(420.0)
    assert lock.substrate == "fused_silica"
    assert lock.stack_materials == ("TiO2", "SiO2")


@pytest.mark.parametrize("directive,domain,expected_targets,extra", [
    (
        "Antireflection coating on fused silica with R <= 0.01 across 1200-1600 nm.",
        "OPTICAL", [("reflectance", "<=", 0.01)], {},
    ),
    (
        "Optical coating on fused silica with reflectance (R) <= 0.02 across 1200-1600 nm.",
        "OPTICAL", [("reflectance", "<=", 0.02)], {},
    ),
    (
        "Reflectance >= 0.9995 across 1450-1650 nm on fused silica.",
        "OPTICAL", [("reflectance", ">=", 0.9995)], {},
    ),
    (
        "Antireflection coating on fused silica with reflectance in [0.0, 0.02] across 1200-1600 nm.",
        "OPTICAL", [("reflectance", ">=", 0.0), ("reflectance", "<=", 0.02)], {},
    ),
    (
        "Antireflection coating on fused silica with reflectance between 0.005 and 0.02 across 1200-1600 nm.",
        "OPTICAL", [("reflectance", ">=", 0.005), ("reflectance", "<=", 0.02)], {},
    ),
    (
        "Acoustic absorber with absorption >= 0.85 across 800-1200 Hz and thickness <= 20 millimeters.",
        "ACOUSTIC", [("absorption", ">=", 0.85)], {"total_thickness_max_mm": 20.0},
    ),
    (
        "Mechanical lattice with effective Young's modulus E* >= 8.5 GPa at relative density 0.20, solid modulus E_s = 70 GPa, Poisson ratio 0.22.",
        "MECHANICAL", [("e_star_gpa", ">=", 8.5)], {},
    ),
    (
        "Thermal laminate with conductivity ratio (k_par / k_perp >= 50).",
        "THERMAL", [], {"anisotropy_ratio_min": 50.0},
    ),
])
def test_parser_universal_targets_and_comparators(directive, domain, expected_targets, extra):
    lock = preflight(directive)
    assert lock.physics_domain == domain
    assert [(t.name, t.comparator, t.threshold) for t in lock.targets] == expected_targets
    for key, val in extra.items():
        assert getattr(lock, key) == pytest.approx(val)


def test_parser_missing_target_gives_lower_and_upper_bound_examples():
    with pytest.raises(ConfigError) as exc:
        preflight(AR_UNDERSPECIFIED)
    msg = str(exc.value)
    assert "no target property with a numeric bound was found" in msg
    assert ">=" in msg and "<=" in msg


# ------------------------------------------------------------------ 2. Upper-bound verification pipeline
def test_upper_bound_ar_certifies_and_bragg_is_refuted():
    packs = DataPacks()
    lock = preflight(AR_SIMPLE_CERT)
    families = seed_families(lock, packs)
    assert families[0]["family_id"] == "FAM-OPT-04", "antireflection family must seed first for R <= 0.02"

    ev_fn = Evaluator(lock, packs)
    ar_ir = instantiate(families[0], lock, packs)
    ar_ev = ev_fn(ar_ir)
    assert ar_ev.certified
    assert ar_ev.distance == 0.0
    assert ar_ev.physics.results[0].comparator == "<="
    assert ar_ev.physics.results[0].certified_bound is not None
    assert ar_ev.physics.results[0].certified_bound <= 0.02

    parity = run_parity(design_points=ar_ev.physics.stacks)
    seal = seal_jcs(SealTag.CHECKPOINT_STATE, {"ir": ar_ir.seal(), "parity": parity.digest})
    gates = evaluate_gates(
        ar_ir, lock, packs, ar_ev.physics, ar_ev.process,
        certificate_seal=seal, parity_delta=parity.max_delta,
        assumptions_approved=True, design_signature=ar_ev.signature,
    )
    assert gates.passed, f"expected all gates to pass for certified AR stack: {gates.failed_gates} {gates.details}"

    # Verify Bragg mirror is refuted (not vacuously certified) against R <= 0.02
    bragg_fam = next(f for f in families if f["template"]["kind"] == "bragg")
    bragg_ir = instantiate(bragg_fam, lock, packs)
    bragg_ev = ev_fn(bragg_ir)
    assert not bragg_ev.certified
    assert bragg_ev.physics.status == "REFUTED"
    assert bragg_ev.distance > 0.1

    # Verify zero-token /probe on certified AR stack
    probe_in = probe_design(ar_ir.model_dump(mode="json"), lock.model_dump(mode="json"), packs, curves=True)
    assert probe_in["certifies"] and probe_in["domain_status"] == "IN_CERTIFIED_DOMAIN"
    assert probe_in["results"][0]["comparator"] == "<="
    assert probe_in["results"][0]["certified_bound"] <= 0.02

    probe_out = probe_design(ar_ir.model_dump(mode="json"), lock.model_dump(mode="json"), packs, tol_abs_nm=12.0, curves=True)
    assert probe_out["domain_status"] == "OUT_OF_CERTIFIED_DOMAIN" and probe_out["outside"]


# ------------------------------------------------------------------ 3. Plan with Flash clarification & digest gating
def test_plan_complete_ar_prompt_reaches_ready_without_executing(tmp_path):
    client = _client(tmp_path)
    resp = client.post("/api/v1/plan", json={
        "directive": AR_FULL_PROMPT,
        "fields": {"thermal_ceiling_k": 420, "tolerance_value": 4, "tolerance_unit": "nm"},
        "budget_cap_usd": 0.50,
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "READY"
    assert data["executed"] is False
    assert data["proposed_directive"] == AR_FULL_PROMPT
    assert data["assumptions_ledger"]
    assert data["assumptions_digest"]
    assert data["lock"]["targets"] == [{"name": "reflectance", "comparator": "<=", "threshold": 0.02}]
    assert client.get("/api/v1/projects").json() == []


def test_plan_underspecified_clarification_round_trip_and_digest_guards(tmp_path):
    # Pass 1: mock LLM returns an unsupported chip ("Band average", "Statistical 3-sigma") alongside a valid numeric question
    replies = [
        {
            "restated_goal": "Antireflection coating on fused silica across 1200-1600 nm",
            "proposed_directive": None,
            "assumptions": ["Normal incidence, deterministic worst-case interval bounds"],
            "clarifications": [
                {"field": "directive", "question": "Evaluation mode?", "options": ["Band average", "Statistical 3-sigma"]},
                {"field": "directive", "question": "Maximum reflectance?", "options": ["reflectance R <= 0.02", "reflectance R <= 0.01"]},
            ],
            "suggested": {},
        },
        {
            "restated_goal": "TiO2/SiO2 antireflection coating on fused silica with R <= 0.02 across 1200-1600 nm",
            "proposed_directive": (
                "Design a TiO2/SiO2 antireflection coating on fused silica achieving reflectance R <= 0.02 "
                "across 1200-1600 nm under ±4 nm per-layer thickness tolerance."
            ),
            "assumptions": ["Worst-case deterministic interval bounds across 1200-1600 nm at normal incidence"],
            "clarifications": [],
            "suggested": {},
        },
    ]
    client = _client(tmp_path, provider="deepseek", transport=_planner_transport(replies))

    # Pass 1: NEEDS_CLARIFICATION, unsupported chips filtered out
    p1 = client.post("/api/v1/plan", json={"directive": AR_UNDERSPECIFIED, "budget_cap_usd": 0.5}).json()
    assert p1["status"] == "NEEDS_CLARIFICATION"
    assert p1["executed"] is False
    assert p1["assumptions_digest"] is None
    all_opts = [o for c in p1["clarifications"] for o in c["options"]]
    assert "Band average" not in all_opts and "Statistical 3-sigma" not in all_opts
    assert "reflectance R <= 0.02" in all_opts

    # Pass 2: submit clarification_answers -> transitions cleanly to READY
    p2 = client.post("/api/v1/plan", json={
        "directive": AR_UNDERSPECIFIED,
        "budget_cap_usd": 0.5,
        "clarification_answers": [
            {"field": "directive", "question": "Maximum reflectance?", "answer": "reflectance R <= 0.02"}
        ],
        "prior_plan": {"problem": p1["problem"], "clarifications": p1["clarifications"]},
    }).json()
    assert p2["status"] == "READY"
    assert p2["executed"] is False
    assert "R <= 0.02" in p2["proposed_directive"]
    assert any(a["source"] == "CLARIFICATION" for a in p2["assumptions_ledger"])
    assert p2["assumptions_digest"]
    assert client.get("/api/v1/projects").json() == []

    # 400 when digest is omitted; 409 when directive is edited or plan is invalidated
    base_run = {
        "directive": p2["proposed_directive"],
        "fields": p2["fields"],
        "budget_cap_usd": p2["budget_cap_usd"],
        "plan_id": p2["plan_id"],
        "assumptions_digest": p2["assumptions_digest"],
        "assumptions_approved": True,
    }
    r400 = client.post("/api/v1/runs", json={**base_run, "assumptions_digest": None})
    assert r400.status_code == 400 and r400.json()["error"] == "ASSUMPTIONS_DIGEST_REQUIRED"

    r409_edit = client.post("/api/v1/runs", json={**base_run, "directive": base_run["directive"] + " edited"})
    assert r409_edit.status_code == 409 and r409_edit.json()["error"] == "ASSUMPTIONS_DIGEST_MISMATCH"

    client.post(f"/api/v1/plan/{p2['plan_id']}/invalidate")
    r409_inv = client.post("/api/v1/runs", json=base_run)
    assert r409_inv.status_code == 409 and r409_inv.json()["error"] == "ASSUMPTIONS_DIGEST_MISMATCH"


def test_direct_ar_run_certifies_end_to_end_offline(tmp_path):
    client = _client(tmp_path)
    p = client.post("/api/v1/plan", json={"directive": AR_SIMPLE_CERT, "budget_cap_usd": 0.5}).json()
    assert p["status"] == "READY"
    started = client.post("/api/v1/runs", json={
        "directive": p["proposed_directive"],
        "fields": p["fields"],
        "budget_cap_usd": p["budget_cap_usd"],
        "plan_id": p["plan_id"],
        "assumptions_digest": p["assumptions_digest"],
        "assumptions_approved": True,
    })
    assert started.status_code == 202
    pid = started.json()["project_id"]
    deadline = time.time() + 15
    meta = None
    while time.time() < deadline:
        meta = client.get(f"/api/v1/projects/{pid}").json()
        if not meta["running"]:
            break
        time.sleep(0.1)
    assert meta is not None and meta["status"] == "GOAL_ACHIEVED_CERTIFIED"
    assert client.post(f"/api/v1/projects/{pid}/audit").json()["clean"]
