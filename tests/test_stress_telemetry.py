"""Stress findings ST-13, ST-15, ST-17 and ST-18: a stable cached prefix, early heartbeats, plain gate wording and
checkpoints that do not grow with the run."""

from __future__ import annotations

import re
import time

import pytest
from test_cli_audit_and_packaging import scripted_run

from metafax_agent.control import meta_controller as modes
from metafax_agent.control.deepseek_provider import load_pricing
from metafax_agent.control.live_pipeline import SearchEngine, run_pipeline
from metafax_agent.control.llm_two_stage import ScriptedProvider
from metafax_agent.control.preflight_scope import preflight
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.governance.budget_governor import BudgetGovernor
from metafax_agent.storage.state_db import StateDB

PRICING = load_pricing().models
LONG = ("Design a TiO2/SiO2 quarter-wave Bragg mirror on fused silica with reflectance R >= 0.999 across 1400-1700 nm "
        "under ±4 nm tolerance with a 450 K polymer layer. Default deposition is PECVD.")


@pytest.fixture(scope="module")
def long_run(tmp_path_factory):
    """Twenty probe cycles with the stall rules held off, recording every request the model would have received."""
    requests = []

    class Recording(ScriptedProvider):
        def propose(self, request):
            requests.append(request)
            return super().propose(request)

    patch = pytest.MonkeyPatch()
    patch.setattr(modes, "FAMILY_EXHAUSTED_LIMIT", 10_000)
    patch.setattr(modes.MetaController, "next_mode", lambda self, branches: modes.BRIDGE)
    patch.setattr(modes.MetaController, "exhausted", lambda self, branches: False)
    path = tmp_path_factory.mktemp("long") / "state.db"
    packs, db = DataPacks(), StateDB(path)
    budget = BudgetGovernor(db, 50.0)
    provider = Recording(packs, budget, PRICING, p_correct=0.0, seed=3)
    engine = SearchEngine(preflight(LONG), packs, db, budget, provider, max_cycles=20)
    engine.approved = True
    outcome = engine.run()
    patch.undo()
    yield engine, outcome, requests, path
    db.close()


# ------------------------------------------------------------------------------ ST-13
def test_st13_the_prefix_is_byte_identical_inside_an_epoch(long_run):
    _, outcome, requests, _ = long_run
    assert outcome.record["epoch_rollovers"] == 4, "cycles 1, 6, 11 and 16 only, however much was learnt between them"
    prefixes = {r.cycle: r.system_a for r in requests}
    assert max(prefixes) >= 10
    for epoch in (range(1, 6), range(6, 11)):
        assert len({prefixes[c] for c in epoch if c in prefixes}) == 1, list(epoch)


def test_st13_news_inside_an_epoch_travels_in_the_dynamic_block(long_run):
    _, _, requests, _ = long_run
    fresh = [r for r in requests if "## Found since this epoch began" in r.block_c]
    assert fresh and all("Found since this epoch began" not in r.system_a for r in requests)


# ------------------------------------------------------------------------------ ST-18
def test_st18_checkpoint_size_stays_bounded(long_run):
    _, _, _, path = long_run
    with StateDB(path) as db:
        sizes = dict(db._conn.execute("SELECT cycle, length(payload_jcs) FROM run_checkpoints").fetchall())
        journal = db._conn.execute("SELECT count(*), sum(length(payload_jcs)) FROM run_journal").fetchone()
    assert max(sizes) == 20
    assert sizes[20] <= 1.3 * sizes[10], sizes
    assert journal[1] < 8000 * journal[0], "each journaled item is stored once"


def test_st18_the_restored_state_is_exactly_the_saved_state(long_run):
    engine, _, _, path = long_run
    with StateDB(path) as db:
        restored = db.latest_checkpoint()["payload"]
        assert db.verify_integrity() == []
    live = engine.snapshot()
    for key in ("cycle_log", "witnesses", "progress", "meta", "signatures"):
        assert restored[key] == live[key], key


def test_st18_a_missing_journal_row_fails_the_integrity_check(tmp_path):
    with StateDB(tmp_path / "state.db") as db:
        db.save_checkpoint(1, "BRIDGE_PROBE", {"cycle_log": [{"a": 1}, {"a": 2}], "meta": {"history": []}})
        assert db.verify_integrity() == []
        assert db.latest_checkpoint()["payload"]["cycle_log"] == [{"a": 1}, {"a": 2}]
        db._conn.execute("DELETE FROM run_journal WHERE stream='cycle_log' AND seq=1")
        db._conn.commit()
        assert any("entries are missing" in f for f in db.verify_integrity())


# ------------------------------------------------------------------------------ ST-15
def test_st15_progress_arrives_within_two_seconds_and_keeps_arriving(tmp_path):
    stamps = [time.monotonic()]
    run_pipeline(LONG, tmp_path, budget_usd=0.6, approve_assumptions=True, max_cycles=1,
                 provider_factory=lambda budget, packs: ScriptedProvider(packs, budget, PRICING),
                 progress=lambda _msg: stamps.append(time.monotonic()))
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    assert gaps[0] < 2.0, gaps[0]
    assert max(gaps) < 4.0, max(gaps)


# ------------------------------------------------------------------------------ ST-17
def test_st17_the_dossier_speaks_only_in_metafax_terms(tmp_path):
    assert scripted_run(tmp_path / "run", "Design a TiO2/SiO2 quarter-wave Bragg mirror on fused silica with "
                        "reflectance R >= 0.95 across 1500-1600 nm", "0.60", "--approve-assumptions") == 0
    text = (tmp_path / "run" / "SYNTHESIS_DOSSIER.md").read_text(encoding="utf-8")
    assert "Phi_active" in text and "every functional layer affects" in text
    assert not re.search(r"heterologous|pathway|polytope|enforcement_ratio", text, re.I)
