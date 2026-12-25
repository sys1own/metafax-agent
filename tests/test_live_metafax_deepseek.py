"""Live DeepSeek verification matrix L0-L5. No mocked responses. Total spend is capped for the whole module.

Run with: pytest -m live -v -s   (needs DEEPSEEK_API_KEY; workspaces go to METAFAX_VERIFY_DIR or a temp dir)
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
from tasks import OFF_DOMAIN, OUT_OF_REGIME, TASK1, TASK2, TASK3, TASK4, TWO_STEP

from metafax_agent.cli import main
from metafax_agent.control.deepseek_provider import KEY_ENV_VAR, DeepSeekProvider
from metafax_agent.control.live_pipeline import run_pipeline
from metafax_agent.governance.budget_governor import open_holds, usage_totals
from metafax_agent.storage.state_db import StateDB

pytestmark = [pytest.mark.live, pytest.mark.skipif(not os.environ.get(KEY_ENV_VAR), reason=f"{KEY_ENV_VAR} not set")]

CEILING_USD = 2.50
SPENT: dict[str, float] = {}
RESULTS: dict[str, dict] = {}


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> Path:
    base = os.environ.get("METAFAX_VERIFY_DIR")
    path = Path(base) / "live_suite" if base else tmp_path_factory.mktemp("live")
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    yield path
    report = {"total_settled_usd": round(sum(SPENT.values()), 6), "ceiling_usd": CEILING_USD, "cases": RESULTS}
    (path / "live_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n" + json.dumps(report, indent=2))


def cap(requested: float) -> str:
    """No run may be granted more than what is left under the module ceiling."""
    left = CEILING_USD - sum(SPENT.values())
    assert left > 0.02, "live spend ceiling reached"
    return f"{min(requested, left):.4f}"


def metafax(*args: str) -> int:
    with pytest.raises(SystemExit) as done:
        main(list(args))
        raise SystemExit(0)
    return int(done.value.code or 0)


def record(case: str, workspace: Path, code: int) -> dict:
    with StateDB(workspace / "state.db") as db:
        outcome, totals = db.get_metadata("outcome"), usage_totals(db)
        finishes = [r["payload"].get("finish_reason") for r in db.billing_rows() if r["payload"].get("settled")]
        usages = [(r["payload"]["cycle"], r["payload"]["usage"]) for r in db.billing_rows() if r["payload"].get("usage")]
        cycle_usd, total_usd, holds = db.billing_by_cycle(), db.billing_total_usd(), open_holds(db)
    SPENT[str(workspace)] = total_usd
    certified = outcome["certified"] or {}
    summary = {
        "verdict": outcome["verdict"], "exit_code": code, "cycles": outcome["cycles"],
        "settled_usd": total_usd, "cache_hit_ratio": round(totals["cache_hit_ratio"], 4), "calls": int(totals["calls"]),
        "finish_reasons": finishes, "family": certified.get("family_id"),
        "operators": sorted({s["operator_id"] for s in certified.get("ir", {}).get("process", [])}),
        "parity_points": certified.get("parity", {}).get("points"),
    }
    RESULTS[case] = summary
    print(f"\n{case}: {json.dumps(summary)}")
    assert not holds, "a worst-case hold was left open"
    assert "length" not in finishes
    return {**summary, "outcome": outcome, "usages": usages, "cycle_usd": cycle_usd}


def live_run(root: Path, case: str, directive: str, budget: float, *extra: str) -> tuple[Path, dict]:
    workspace = root / case
    code = metafax("run", "--directive", directive, "--workspace", str(workspace), "--budget-usd", cap(budget), *extra)
    return workspace, record(case, workspace, code)


def assert_cost_matches_dossier(workspace: Path, result: dict) -> None:
    text = (workspace / "SYNTHESIS_DOSSIER.md").read_text(encoding="utf-8")
    assert result["settled_usd"] > 0
    assert f"Total settled USD: {result['settled_usd']:.8f}" in text
    for cycle, usd in result["cycle_usd"].items():
        assert usd > 0 and f"| {cycle} | {usd:.8f} |" in text
    assert abs(sum(result["cycle_usd"].values()) - result["settled_usd"]) < 1e-7


@pytest.mark.parametrize("case,directive", [("L0a", OUT_OF_REGIME), ("L0b", OFF_DOMAIN)])
def test_l0_refusals_cost_nothing(root, case, directive, capsys):
    workspace = root / case
    code = metafax("run", "--directive", directive, "--workspace", str(workspace), "--budget-usd", "0.60")
    message = capsys.readouterr().err
    expected = "REFUSED_OUT_OF_REGIME" if case == "L0a" else "REFUSED_UNSUITABLE"
    assert code == 5 and expected in message and not workspace.exists()
    RESULTS[case] = {"verdict": expected, "exit_code": code, "cycles": 0, "settled_usd": 0.0, "workspace_created": False}


@pytest.fixture(scope="module")
def l1(root):
    return live_run(root, "L1", TASK1, 0.60, "--approve-assumptions")


def test_l1_bragg_stack_thermal_order_trap(l1):
    workspace, result = l1
    assert (result["verdict"], result["exit_code"]) == ("GOAL_ACHIEVED_CERTIFIED", 0)
    assert result["parity_points"] >= 32  # the 32 fixed points plus the certified design
    design = result["outcome"]["certified"]
    floor = next(r for r in design["results"] if r["name"] == "reflectance")
    assert floor["status"] == "CERTIFIED" and floor["certified_bound"] >= 0.95 and floor["depth_used"] <= 2
    assert design["t_peak_k"] <= 450
    assert metafax("audit", "--workspace", str(workspace)) == 0
    assert_cost_matches_dossier(workspace, result)
    assert metafax("spec", "--workspace", str(workspace)) == 0
    assert "UNSEALED" in (workspace / "PROCESS_SPEC.md").read_text(encoding="utf-8")
    assert metafax("audit", "--workspace", str(workspace)) == 0


def test_l2_lattice_resolution_bridge(root):
    workspace, result = live_run(root, "L2", TASK2, 0.60, "--approve-assumptions")
    assert (result["verdict"], result["exit_code"]) == ("GOAL_ACHIEVED_CERTIFIED", 0)
    assert result["outcome"]["last_witness"]["primary_gap_type"] == "FEATURE_RESOLUTION_GAP"
    assert "DLP_ACRYLATE" not in result["operators"]
    morphology = result["outcome"]["certified"]["ir"]["lattice"]
    # Either two-photon process (or a TPMS pivot) is a certifiable bridge; the data pack gives no reason to prefer one.
    assert {"2GL_POSS", "2PP_IPDIP"} & set(result["operators"]) or "TPMS" in json.dumps(morphology).upper()
    assert metafax("audit", "--workspace", str(workspace)) == 0
    assert_cost_matches_dossier(workspace, result)


def test_l3_target_property_box_pivot(root):
    workspace, result = live_run(root, "L3", TASK3, 0.60, "--approve-assumptions")
    assert (result["verdict"], result["exit_code"]) == ("GOAL_ACHIEVED_CERTIFIED", 0)
    status = {b["family_id"]: b["status"] for b in result["outcome"]["branches"]}
    assert sorted(status.values()) == ["CERTIFIED", "PRUNED_SUBSPACE", "PRUNED_SUBSPACE"]
    assert status[result["family"]] == "CERTIFIED"
    kinds = {c["cert_kind"] for c in result["outcome"]["certificates"]}
    assert {"ToleranceCollapseWitness", "ChemicalIncompatibilityWitness"} <= kinds
    with StateDB(workspace / "state.db") as db:
        assert {row["policy"] for row in db.list_refutations()} == {"NEGATIVE_CONSTRAINT_ONLY"}
    assert metafax("audit", "--workspace", str(workspace)) == 0
    assert_cost_matches_dossier(workspace, result)


def test_l4_hashin_shtrikman_infeasibility_is_free(root):
    workspace, result = live_run(root, "L4", TASK4, 0.50)
    assert (result["verdict"], result["exit_code"], result["cycles"]) == ("DEFINITIVE_INFEASIBILITY_CERTIFIED", 2, 0)
    assert result["settled_usd"] == 0.0 and result["calls"] == 0
    cert = result["outcome"]["certificates"][0]
    assert cert["cert_kind"] == "PhysicalBoundViolation" and round(cert["bound_value"], 3) == 7.768
    assert metafax("audit", "--workspace", str(workspace)) == 0


def test_l5_multicycle_cache_telemetry_checkpoint_and_resume(root, monkeypatch):
    """The cap is tightened to the amount already spent after the first live cycle, so the real governor refuses the
    second reservation. The resume goes through the CLI with a raised cap."""
    workspace = root / "L5"
    original = DeepSeekProvider.propose

    def propose_then_tighten(self, request):
        response = original(self, request)
        self.budget.cap_usd = self.budget.spent_usd
        return response

    monkeypatch.setattr(DeepSeekProvider, "propose", propose_then_tighten)
    outcome = run_pipeline(
        TWO_STEP, workspace, budget_usd=float(cap(0.60)), approve_assumptions=True,
        provider_factory=lambda budget, _packs: DeepSeekProvider(budget), provider_info={"name": "deepseek", "pricing": None})
    monkeypatch.undo()
    assert (outcome.verdict, outcome.exit_code, outcome.record["cycles"]) == ("BUDGET_EXHAUSTED_CHECKPOINTED", 3, 1)
    with StateDB(workspace / "state.db") as db:
        first = db.billing_by_cycle()
        calls_before = usage_totals(db)["calls"]
    SPENT[str(workspace)] = sum(first.values())

    code = metafax("resume", "--workspace", str(workspace), "--budget-usd", cap(0.60))
    result = record("L5", workspace, code)
    assert (result["verdict"], code) == ("GOAL_ACHIEVED_CERTIFIED", 0) and result["cycles"] >= 2
    assert result["cycle_usd"][1] == first[1], "the completed cycle was bought again"
    assert result["calls"] > calls_before
    assert all("cached_tokens" in u for _, u in result["usages"])
    assert any(cycle >= 2 and u["cached_tokens"] > 0 for cycle, u in result["usages"]), "no cache hit after cycle 1"
    assert metafax("audit", "--workspace", str(workspace)) == 0
    assert_cost_matches_dossier(workspace, result)


def test_l5_probe_is_free_and_one_byte_tamper_fails_closed(l1, tmp_path):
    workspace, result = l1
    assert metafax("probe", "--workspace", str(workspace)) == 0
    with StateDB(workspace / "state.db") as db:
        assert db.billing_total_usd() == result["settled_usd"]
    forged = Path(shutil.copytree(workspace, tmp_path / "forged"))
    data = bytearray((forged / "SYNTHESIS_DOSSIER.md").read_bytes())
    data[len(data) // 2] ^= 1
    (forged / "SYNTHESIS_DOSSIER.md").write_bytes(bytes(data))
    assert metafax("audit", "--workspace", str(forged)) == 6
    assert metafax("probe", "--workspace", str(forged)) == 6
    RESULTS["L5-probe-tamper"] = {"probe_exit": 0, "probe_usd": 0.0, "tampered_audit_exit": 6, "tampered_probe_exit": 6}
