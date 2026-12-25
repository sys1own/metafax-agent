"""The /api/v1 surface and SSE v2.0, end to end against the real pipeline with the offline provider (no spend)."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import threading
import zipfile
from types import SimpleNamespace

import httpx
import pytest
from conftest import ROOT
from fastapi.testclient import TestClient
from tasks import OFF_DOMAIN, OUT_OF_REGIME, TASK1, TASK4, TWO_STEP

from metafax_agent.control.llm_two_stage import ScriptedProvider
from metafax_agent.docs_writer.audit import audit_workspace
from metafax_agent.service.config import ServerConfig
from metafax_agent.service.evidence import _json
from metafax_agent.web.app import create_app

BASE = "http://127.0.0.1:8000"


def make_client(root, **kwargs) -> TestClient:
    kwargs.setdefault("provider", "scripted")
    return TestClient(create_app(ServerConfig(root, **kwargs)), base_url=BASE)


def finish(client: TestClient, run_id: str) -> None:
    client.app.state.service.runs.wait(run_id, 120)


def run(client: TestClient, directive: str, **body) -> tuple[str, str]:
    response = client.post("/api/v1/runs", json={"directive": directive, "budget_cap_usd": 0.6, **body})
    assert response.status_code == 202, response.text
    out = response.json()
    finish(client, out["run_id"])
    return out["project_id"], out["run_id"]


def plan(client: TestClient, directive: str, **fields) -> dict:
    response = client.post("/api/v1/plan", json={"directive": directive, "fields": fields, "budget_cap_usd": 0.6})
    assert response.status_code == 200, response.text
    return response.json()


def approved(planned: dict, directive: str) -> dict:
    return {"directive": directive, "fields": planned["fields"], "budget_cap_usd": planned["budget_cap_usd"],
            "plan_id": planned["plan_id"], "assumptions_digest": planned["assumptions_digest"],
            "assumptions_approved": True}


def events(client: TestClient, run_id: str, last: int | None = None) -> list[tuple[int, str, dict]]:
    headers = {} if last is None else {"Last-Event-ID": str(last)}
    response = client.get(f"/api/v1/runs/{run_id}/events", headers=headers)
    assert response.status_code == 200
    assert response.headers["x-accel-buffering"] == "no"
    assert response.headers["cache-control"] == "no-cache, no-transform"
    assert response.headers["content-type"].startswith("text/event-stream")
    out = []
    for block in response.text.split("\n\n"):
        row = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line and not line.startswith(":"))
        if "event" in row:
            out.append((int(row["id"]), row["event"], json.loads(row["data"])))
    return out


@pytest.fixture(scope="module")
def certified(tmp_path_factory):
    """One planned, approved and certified Task 1 project, shared by the read-only tests."""
    root = tmp_path_factory.mktemp("web")
    client = make_client(root)
    planned = plan(client, TASK1)
    response = client.post("/api/v1/runs", json=approved(planned, TASK1))
    assert response.status_code == 202, response.text
    out = response.json()
    finish(client, out["run_id"])
    return client, root, out["project_id"], out["run_id"]


def test_server_facts_headers_and_static(tmp_path):
    client = make_client(tmp_path)
    caps = client.get("/api/v1/capabilities").json()
    assert caps["native_runtime"]["ready"] and caps["native_runtime"]["points"] == 32
    assert caps["data_packs"]["ok"] and caps["max_run_usd"] == 0.75
    assert {d["id"]: d["available"] for d in caps["domains"]}["RF_THZ"] is False
    assert "TRANSFER_MATRIX_LAYER_STACK" in caps["archetypes"]
    packs = client.get("/api/v1/packs").json()
    assert "fused_silica" in packs["substrates"] and packs["operators"] and packs["solids"]
    for path in ("/", "/app.js", "/inspector.js", "/formatters.js", "/styles.css", "/favicon.ico", "/favicon.svg",
                 "/metafax-emblem.svg", "/favicon-32x32.png", "/vendor/marked.min.js", "/vendor/katex/katex.min.js"):
        response = client.get(path)
        assert response.status_code == 200, path
        assert "script-src 'self'" in response.headers["content-security-policy"]
    assert client.get("/api/v1/projects/p-00000000").status_code == 404
    assert client.get("/api/v1/projects/..%2F..").status_code == 404
    assert client.get("/api/v1/runs/r-nothing/events").status_code == 404


def test_host_and_origin_guards(tmp_path):
    client = make_client(tmp_path)
    assert client.get("/api/v1/projects", headers={"host": "evil.example"}).status_code == 403
    blocked = client.post("/api/v1/runs", json={"directive": TASK1}, headers={"origin": "http://evil.example"})
    assert blocked.status_code == 403 and blocked.json()["error"] == "CROSS_ORIGIN_BLOCKED"
    assert client.get("/api/v1/projects").json() == []


@pytest.mark.parametrize(("directive", "code"), [(OUT_OF_REGIME, "REFUSED_OUT_OF_REGIME"),
                                                 (OFF_DOMAIN, "REFUSED_UNSUITABLE")])
def test_preflight_refusal_costs_nothing_and_creates_nothing(tmp_path, directive, code):
    client = make_client(tmp_path)
    for path in ("/api/v1/runs", "/api/v1/plan"):
        response = client.post(path, json={"directive": directive})
        assert response.status_code == 422
        assert response.json()["error"] == code and response.json()["spent_usd"] == 0
    inline = client.post("/api/v1/preflight", json={"directive": directive}).json()
    assert inline == {"ok": False, "code": code, "detail": inline["detail"], "spent_usd": 0.0}
    assert client.get("/api/v1/projects").json() == []
    assert client.get("/api/v1/capabilities").json()["side_spend_usd"] == 0


def test_input_validation(tmp_path):
    client = make_client(tmp_path)
    for body in ({"directive": ""}, {"directive": "x" * 8001}, {"directive": TASK1, "fields": {"domain": "PLASMA"}},
                 {"directive": TASK1, "fields": {"thermal_ceiling_k": -1}},
                 {"directive": TASK1, "fields": {"tolerance_value": 7}}):
        response = client.post("/api/v1/runs", json=body)
        assert response.status_code == 400, (body, response.text)
    assert client.get("/api/v1/projects").json() == []


def test_plan_never_executes_and_approval_is_bound_to_what_was_reviewed(tmp_path):
    client = make_client(tmp_path)
    planned = plan(client, TASK1)
    assert planned["status"] == "READY" and planned["executed"] is False and planned["assumptions_ledger"]
    assert client.get("/api/v1/projects").json() == [], "planning must not create or run anything"
    body = approved(planned, TASK1)

    def refused(payload, status, code):
        response = client.post("/api/v1/runs", json=payload)
        assert (response.status_code, response.json()["error"]) == (status, code), response.text

    refused({**body, "assumptions_digest": None}, 400, "ASSUMPTIONS_DIGEST_REQUIRED")
    refused({"directive": TASK1, "assumptions_approved": True}, 400, "ASSUMPTIONS_DIGEST_REQUIRED")
    refused({**body, "assumptions_digest": "0" * 64}, 409, "ASSUMPTIONS_DIGEST_MISMATCH")
    refused({**body, "directive": TASK1 + " Keep it thin."}, 409, "ASSUMPTIONS_DIGEST_MISMATCH")
    refused({**body, "fields": {**body["fields"], "thermal_ceiling_k": 440}}, 409, "ASSUMPTIONS_DIGEST_MISMATCH")
    refused({**body, "budget_cap_usd": 0.5}, 409, "ASSUMPTIONS_DIGEST_MISMATCH")
    client.post(f"/api/v1/plan/{planned['plan_id']}/invalidate")
    refused(body, 409, "ASSUMPTIONS_DIGEST_MISMATCH")
    assert client.get("/api/v1/projects").json() == []


def test_certified_run_and_sse_replay(certified):
    client, _, project_id, run_id = certified
    meta = client.get(f"/api/v1/projects/{project_id}").json()
    assert meta["status"] == "GOAL_ACHIEVED_CERTIFIED" and meta["group"] == "CERTIFIED" and meta["has_dossier"]
    stream = events(client, run_id)
    ids = [i for i, _, _ in stream]
    assert ids == sorted(set(ids)) and ids[0] == 1
    terminal = [e for e in stream if e[1] in ("run_completed", "run_failed")]
    assert len(terminal) == 1 and stream[-1] == terminal[0] and terminal[0][2]["exit_code"] == 0
    assert all(data["run_id"] == run_id for _, _, data in stream)
    telemetry = next(data for _, kind, data in stream if kind == "telemetry")
    for key in ("mode", "cycle", "d_min", "delta_p", "cache_hit_ratio", "spent_usd", "cap_usd"):
        assert key in telemetry
    later = events(client, run_id, last=ids[2])
    assert [i for i, _, _ in later] == ids[3:]
    assert events(client, run_id, last=ids[-1]) == []
    assert [s["id"] for s in meta["steps"]] == [i for i, kind, _ in stream if kind == "step_log"]


def test_evidence_views_and_audit(certified):
    client, root, project_id, _ = certified
    base = f"/api/v1/projects/{project_id}"
    dossier = client.get(f"{base}/dossier").json()
    assert dossier["seal_matches"] and dossier["tag"] == "0x16" and dossier["process"]
    assert all(s["t_process_k"] <= s["surviving_t_ceiling_k"] for s in dossier["process"] if s["surviving_t_ceiling_k"])
    frontier = client.get(f"{base}/frontier").json()
    assert any(row["status"] == "CERTIFIED" and row["distance"] == 0 for row in frontier["cartography"])
    assert frontier["witnesses"] and frontier["pareto"] and frontier["process"] and frontier["progress_log"]
    assert frontier["billing"]["total_usd"] > 0
    audit = client.post(f"{base}/audit").json()
    assert audit["clean"] and audit["verdict"] == "GOAL_ACHIEVED_CERTIFIED" and audit["dossier_seal"] == dossier["seal"]
    assert str(root) not in json.dumps([dossier, frontier, audit, client.get(base).json()])


def test_spec_is_unsealed_and_leaves_the_seal_alone(certified):
    client, root, project_id, _ = certified
    workspace = root / project_id / "workspace"
    sealed = {n: (workspace / n).read_bytes() for n in ("SYNTHESIS_DOSSIER.md", "run_manifest.json")}
    made = client.post(f"/api/v1/projects/{project_id}/spec", json={}).json()
    assert made["exists"] and made["sealed"] is False and "UNSEALED" in made["markdown"]
    assert {n: (workspace / n).read_bytes() for n in sealed} == sealed
    assert client.post(f"/api/v1/projects/{project_id}/audit").json()["clean"]


def test_probe_is_free_and_names_what_left_the_certified_box(certified):
    client, _, project_id, _ = certified
    url = f"/api/v1/projects/{project_id}/probe"
    inside = client.post(url, json={}).json()
    assert inside["domain_status"] == "IN_CERTIFIED_DOMAIN" and inside["certifies"] and inside["tokens_used"] == 0
    assert inside["curve"]["passive"] and inside["curve"]["max_power_sum"] <= 1 + 1e-9
    assert all(lo <= n <= hi for lo, n, hi in zip(inside["curve"]["lo"], inside["curve"]["nominal"],
                                                  inside["curve"]["hi"]))
    domain = inside["certified_domain"]
    for request in ({"band": [1300, 1650]}, {"tol_abs_nm": 9},
                    {"settings": {"d_H_nm": domain["parameters"]["d_H_nm"]["value"] + 25}}):
        outside = client.post(url, json=request).json()
        assert outside["domain_status"] == "OUT_OF_CERTIFIED_DOMAIN" and outside["outside"], request
    assert client.post(url, json={"settings": {"nothing": 1}}).status_code == 400
    assert client.post(url, json={"tol_abs_nm": -1}).status_code == 400


def test_exports_are_leak_free_and_verify_offline(certified, tmp_path):
    client, root, project_id, _ = certified
    base = f"/api/v1/projects/{project_id}/export"
    bundle = client.get(f"{base}/bundle")
    assert bundle.status_code == 200 and bundle.headers["content-disposition"].endswith('_audit_bundle.zip"')
    with zipfile.ZipFile(io.BytesIO(bundle.content)) as zf:
        for name in zf.namelist():
            data = zf.read(name)
            assert str(root).encode() not in data and not name.startswith("/"), name
        zf.extractall(tmp_path)
    assert audit_workspace(tmp_path / project_id)["verdict"] == "GOAL_ACHIEVED_CERTIFIED"
    metair = client.get(f"{base}/metair").json()
    assert metair["metair"]["process"] and metair["ir_seal"]
    dag = client.get(f"{base}/dag").json()
    assert [s["number"] for s in dag["steps"]] == list(range(1, len(dag["steps"]) + 1))


def test_budget_cap_is_clamped(certified):
    client, _, project_id, _ = certified
    assert client.get(f"/api/v1/projects/{project_id}").json()["cap_usd"] == 0.6
    assert client.app.state.service.runs.cap(50) == 0.75


def test_tampered_project_fails_closed(certified, tmp_path):
    client, root, project_id, _ = certified
    copy = tmp_path / "copy"
    shutil.copytree(root / project_id, copy / project_id)
    other = make_client(copy)
    dossier = copy / project_id / "workspace" / "SYNTHESIS_DOSSIER.md"
    data = bytearray(dossier.read_bytes())
    data[-2] ^= 1
    dossier.write_bytes(bytes(data))
    base = f"/api/v1/projects/{project_id}"
    assert other.get(f"{base}/dossier").json()["seal_matches"] is False
    for response in (other.post(f"{base}/audit"), other.post(f"{base}/probe", json={}),
                     other.get(f"{base}/export/bundle"), other.get(f"{base}/export/metair"),
                     other.post(f"{base}/spec", json={})):
        assert response.status_code == 422 and response.json()["error"] == "TAMPERED", response.text
    assert other.get(base).json()["integrity"] == "TAMPERED"
    assert dossier.read_bytes() == bytes(data), "nothing repairs or rewrites a sealed file"


def test_infeasibility_proof_is_free_and_not_probeable(tmp_path):
    client = make_client(tmp_path)
    project_id, run_id = run(client, TASK4)
    meta = client.get(f"/api/v1/projects/{project_id}").json()
    assert meta["status"] == "DEFINITIVE_INFEASIBILITY_CERTIFIED" and meta["exit_code"] == 2
    assert meta["group"] == "INFEASIBLE_PROOF" and meta["settled_usd"] == 0
    assert client.post(f"/api/v1/projects/{project_id}/audit").json()["clean"]
    probe = client.post(f"/api/v1/projects/{project_id}/probe", json={})
    assert probe.status_code == 422 and probe.json()["error"] == "NOT_CERTIFIED"
    assert events(client, run_id)[-1][1] == "run_completed"


def test_draft_trash_and_restore(tmp_path):
    client = make_client(tmp_path)
    made = client.post("/api/v1/projects", json={"directive": TASK1, "name": "draft one"})
    assert made.status_code == 201
    project_id = made.json()["project_id"]
    base = f"/api/v1/projects/{project_id}"
    for response in (client.post(f"{base}/probe", json={}), client.post(f"{base}/audit")):
        assert response.status_code == 422 and response.json()["error"] == "DRAFT_PROJECT"
    assert client.get(f"{base}/frontier").json()["cartography"] == []
    assert client.delete(base).json()["trashed"] is True
    assert client.get("/api/v1/projects").json() == [] and client.get(base).status_code == 404
    assert client.get("/api/v1/projects?include_trashed=true").json()[0]["trashed"] is True
    assert client.post(f"{base}/restore").json()["trashed"] is False
    assert client.get(base).status_code == 200


def test_project_tag_links_a_parent(certified):
    client, _, project_id, _ = certified
    out = client.post("/api/v1/runs", json={"directive": f"@project:{project_id}", "budget_cap_usd": 0.6}).json()
    finish(client, out["run_id"])
    child = client.get(f"/api/v1/projects/{out['project_id']}").json()
    assert child["parent_id"] == project_id and "@project" not in child["directive"]
    assert client.get(f"/api/v1/projects/{project_id}/summary").json()["tokens_used"] == 0
    client.delete(f"/api/v1/projects/{out['project_id']}")


def test_unapproved_run_waits_and_only_the_reviewed_ledger_releases_it(tmp_path):
    client = make_client(tmp_path)
    project_id, run_id = run(client, TASK1)
    waiting = client.get(f"/api/v1/runs/{run_id}").json()
    assert waiting["status"] == "PAUSED_AWAITING_ASSUMPTION_APPROVAL" and waiting["approval"]["pending"]
    assert any(kind == "assumptions" for _, kind, _ in events(client, run_id))
    url = f"/api/v1/runs/{run_id}"
    assert client.post(f"{url}/resume", json={}).json()["error"] == "APPROVAL_REQUIRED"
    assert client.post(f"{url}/approve", json={}).status_code == 400
    assert client.post(f"{url}/approve", json={"assumptions_digest": "f" * 64}).status_code == 409
    resumed = client.post(f"{url}/approve",
                          json={"assumptions_digest": waiting["approval"]["assumptions_digest"]})
    assert resumed.status_code == 202
    finish(client, resumed.json()["run_id"])
    meta = client.get(f"/api/v1/projects/{project_id}").json()
    assert meta["status"] == "GOAL_ACHIEVED_CERTIFIED" and len(meta["runs"]) == 2
    assert client.post(f"{url}/pause").json()["error"] == "RUN_NOT_RUNNING"


def test_pause_takes_effect_between_cycles_and_resume_finishes(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = ScriptedProvider.propose

    def held(self, request):
        entered.set()
        release.wait(60)
        return original(self, request)

    monkeypatch.setattr(ScriptedProvider, "propose", held)
    client = make_client(tmp_path)
    planned = plan(client, TWO_STEP)
    out = client.post("/api/v1/runs", json=approved(planned, TWO_STEP)).json()
    assert entered.wait(60)
    busy = client.delete(f"/api/v1/projects/{out['project_id']}")
    assert busy.status_code == 409 and busy.json()["error"] == "RUN_IN_PROGRESS"
    assert client.post(f"/api/v1/runs/{out['run_id']}/pause").status_code == 202
    release.set()
    finish(client, out["run_id"])
    paused = client.get(f"/api/v1/runs/{out['run_id']}").json()
    assert paused["status"] == "PAUSED_BY_OPERATOR" and paused["resumable"], paused
    resumed = client.post(f"/api/v1/runs/{out['run_id']}/resume", json={}).json()
    finish(client, resumed["run_id"])
    assert client.get(f"/api/v1/runs/{resumed['run_id']}").json()["exit_code"] == 0


def _planner(content: str):
    def handler(request: httpx.Request) -> httpx.Response:
        chunks = [{"choices": [{"delta": {"content": content}}]}, {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                  {"choices": [], "usage": {"prompt_tokens": 800, "completion_tokens": 120}}]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    return httpx.MockTransport(handler)


def test_model_planner_is_metered_and_its_premises_reach_the_ledger(tmp_path):
    reply = json.dumps({"restated_goal": "mirror", "assumptions": ["normal incidence"],
                        "suggested": {"thermal_ceiling_k": 440, "tolerance_value": 99},
                        "clarifications": [{"field": "base_material", "question": "Which?", "options": ["silicon"]}]})
    client = make_client(tmp_path, provider="deepseek", api_key="dummy-test-key", transport=_planner(reply))
    planned = plan(client, TASK1)
    texts = [a["text"] for a in planned["assumptions_ledger"]]
    assert "normal incidence" in texts and any("thermal_ceiling_k = 440" in t for t in texts)
    assert not any("tolerance_value = 99" in t for t in texts), "a suggestion that contradicts the directive is dropped"
    assert planned["planner_cost_usd"] > 0 and planned["clarifications"][0]["options"] == ["silicon"]
    assert client.get("/api/v1/capabilities").json()["side_spend_usd"] == pytest.approx(planned["planner_cost_usd"])
    assert client.get("/api/v1/projects").json() == []


def test_spec_commentary_survives_a_lone_backslash(tmp_path):
    reply = '{"commentary_markdown": "Keep \\(T\\) below the polymer limit."}'
    assert _json(reply)["commentary_markdown"].startswith("Keep \\(T\\)")


def test_model_planner_bad_output_is_a_502_not_a_crash(tmp_path):
    client = make_client(tmp_path, provider="deepseek", api_key="dummy-test-key", transport=_planner("not json"))
    response = client.post("/api/v1/plan", json={"directive": TASK1})
    assert response.status_code == 502 and "dummy-test-key" not in response.text


def test_formatters_edge_cases():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = """
const F = require(process.argv[1]);
const got = [
  F.formatMetric(-0), F.formatMetric(0.1 + 0.2), F.formatMetric(1e-9), F.formatMetric(null), F.formatMetric("x"),
  F.formatGap(-0.0000001), F.formatError(0), F.formatError(1.7763568394002505e-15), F.formatExact(3.0000000000000004),
  F.formatUsd(0), F.formatUsd(0.6, {kind: "cap"}), F.formatUsd(0.00001), F.formatUsd(undefined),
  F.formatPercent(0.875), F.formatClock(135), F.formatLength(267.24000000000001), F.formatTick(0.25, 0.25),
  F.formatText("spent $0.004412345 and -0.0 at 0.30000000000000004 hash 3f2a9c"),
];
process.stdout.write(JSON.stringify(got));
"""
    path = str(ROOT / "metafax_agent" / "static" / "formatters.js")
    out = subprocess.run([node, "-e", script, path], capture_output=True, text=True, check=True, timeout=60).stdout
    assert json.loads(out) == [
        "0.0000", "0.3000", "1.00e-9", "—", "—", "0.0000", "0", "1.78e-15", "3", "$0.0000", "$0.60", "<$0.0001", "—",
        "87.5%", "02:15", "267.24 nm", "0.25", "spent $0.0044 and 0.0 at 0.3 hash 3f2a9c",
    ]


def test_a_run_still_creating_its_database_is_not_an_error(tmp_path):
    client = make_client(tmp_path)
    project_id = client.post("/api/v1/projects", json={"directive": TASK1}).json()["project_id"]
    store = client.app.state.service.store
    store.workspace(project_id).mkdir(parents=True, exist_ok=True)
    (store.workspace(project_id) / "state.db").write_bytes(b"")  # created, tables not written yet
    store.update(project_id, status="RUNNING")
    assert client.get(f"/api/v1/projects/{project_id}").status_code == 200
    assert client.get(f"/api/v1/projects/{project_id}/frontier").json()["cartography"] == []


def test_the_chart_never_puts_a_certified_lattice_above_its_bound():
    """An isotropic bound drawn over an anisotropic lattice would show the certified curve breaking physics."""
    from metafax_agent.control.probe import _sweep
    from metafax_agent.data_packs.loader import DataPacks
    from metafax_agent.schemas.metair import InitLock, MetaIR

    for topology in ("PYRAMIDAL", "REENTRANT", "GYROID_TPMS", "OCTET", "ISOTROPIC_FOAM"):
        ir = MetaIR.model_construct(lattice=SimpleNamespace(topology=topology, material="ACRYLATE", inclination_deg=62.0),
                                    laminate=None)
        lock = InitLock.model_construct(solid_e_gpa=None, solid_nu=None,
                                        targets=(SimpleNamespace(name="e_star_rel"),))
        curve = _sweep(ir, lock, DataPacks())
        assert all(n <= hi + 1e-12 for n, hi in zip(curve["nominal"], curve["hi"])), (topology, curve["bound_label"])
