"""Materials named in a THERMAL or ACOUSTIC directive: bound into the design, or refused before any spend."""

from __future__ import annotations

import pytest
from test_web_api_and_sse import make_client

from metafax_agent.cli import _factory
from metafax_agent.control import live_pipeline
from metafax_agent.control.preflight_scope import preflight, require_buildable
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.docs_writer.audit import audit_workspace
from metafax_agent.docs_writer.synthesis_dossier import publish
from metafax_agent.governance.bidirectional_frontier import seed_families
from metafax_agent.governance.design_space import SchemaFriction, apply_proposal, instantiate
from metafax_agent.governance.feedback_transducer import _probe
from metafax_agent.schemas.errors import PreflightRefusalError
from metafax_agent.schemas.metair import InitLock
from metafax_agent.service.meter import SideMeter

THERMAL = "Design a {} with in-plane thermal conductivity >= 50 W/mK and through-plane thermal conductivity <= 5 W/mK."
ACOUSTIC = "Design a {} with absorption >= 0.80 over 800-1200 Hz."
SI_SIO2 = THERMAL.format("Si/SiO2 layered thermal laminate")
MELAMINE = ACOUSTIC.format("melamine foam sound absorber")
GYROID = ACOUSTIC.format("printed gyroid sound absorber")


@pytest.fixture(scope="module")
def packs() -> DataPacks:
    return DataPacks()


def pipeline(directive, workspace):
    outcome = live_pipeline.run_pipeline(
        directive, workspace, budget_usd=0.6, provider_factory=_factory("scripted", None), approve_assumptions=True)
    publish(workspace)
    return outcome


def refusal(directive, packs) -> str:
    with pytest.raises(PreflightRefusalError) as refused:
        require_buildable(preflight(directive), packs)
    assert refused.value.code == "REFUSED_UNSUPPORTED_MATERIAL"
    return refused.value.reason


# ------------------------------------------------------------------------------ binding
def test_named_laminate_materials_are_built_and_certified(tmp_path, packs):
    lock = preflight(SI_SIO2)
    assert lock.stack_materials == ("Si", "SiO2")
    (entry,) = seed_families(lock, packs)
    ir = instantiate(entry, lock, packs)
    assert ir.laminate.materials == ("Si", "SiO2") and ir.family_label == entry["label"]
    assert "Si/SiO2" in ir.family_label and "Copper" not in ir.family_label
    assert {packs.operator(s.operator_id).deposits_material for s in ir.process} == {"Si", "SiO2"}
    outcome = pipeline(SI_SIO2, tmp_path / "ws")
    assert outcome.verdict == "GOAL_ACHIEVED_CERTIFIED"
    assert outcome.record["certified"]["ir"]["laminate"]["materials"] == ["Si", "SiO2"]
    audit_workspace(tmp_path / "ws")


@pytest.mark.parametrize(("phrase", "materials"), [
    ("copper/PDMS thermal laminate", ("COPPER", "PDMS")),
    ("Cu-PDMS laminate", ("COPPER", "PDMS")),
    ("laminate of silicon and silica", ("Si", "SiO2")),
    ("silicon nitride / silicon laminate", ("Si3N4", "Si")),
    ("copper and polyimide laminate", ("COPPER", "POLYIMIDE_PI2611")),
    ("copper/PDMS heat sink laminate", ("COPPER", "PDMS")),
    ("thermal laminate", ()),
])
def test_laminate_phrasings(phrase, materials):
    assert preflight(THERMAL.format(phrase)).stack_materials == materials


@pytest.mark.parametrize(("name", "material", "family"), [
    ("printed gyroid sound absorber", "PRINTED_GYROID", "FAM-ACO-02"),
    ("labyrinthine sound absorber", "PRINTED_LABYRINTH", "FAM-ACO-01"),
    ("printed acrylate gyroid absorber", "PRINTED_GYROID", "FAM-ACO-02"),
])
def test_a_named_absorber_seeds_only_its_own_family(packs, name, material, family):
    lock = preflight(ACOUSTIC.format(name))
    require_buildable(lock, packs)
    assert lock.stack_materials == (material,)
    assert [e["family_id"] for e in seed_families(lock, packs)] == [family]
    other = next(d for d in packs.dags if d["physics_domain"] == "ACOUSTIC" and d["family_id"] != family)
    with pytest.raises(SchemaFriction):
        instantiate(other, lock, packs)


def test_bound_materials_cannot_be_swapped_away(packs):
    lock = preflight(SI_SIO2)
    ir = instantiate(seed_families(lock, packs)[0], lock, packs)
    with pytest.raises(SchemaFriction, match="fixed by the lock"):
        apply_proposal(ir, _probe("SWAP_SINGLE_MATERIAL", material_substitutions={"SiO2": "PDMS"}), lock, packs)


# ------------------------------------------------------------------------------ substrates and backings
@pytest.mark.parametrize("phrase", [
    "on a silicon substrate", "on silicon", "on a copper substrate", "with a substrate of copper",
    "bonded to a copper heat sink", "with an aluminium backing plate", "with a backing plate made of aluminium",
    "on top of a steel plate", "for a silicon chip",
])
def test_surroundings_are_not_laminate_materials(phrase):
    assert preflight(THERMAL.format(f"Si/SiO2 laminate {phrase}")).stack_materials == ("Si", "SiO2")
    assert preflight(THERMAL.format(f"thermal laminate {phrase}")).stack_materials == ()


@pytest.mark.parametrize("phrase", [
    "on an aluminium backing plate", "backed by a steel plate", "backed by aluminium", "with a rigid steel backing",
    "with a metal backing", "against a concrete wall", "for a steel enclosure", "on a silicon substrate",
    "for a room with wood walls",
])
def test_surroundings_are_not_the_absorber_material(phrase):
    assert preflight(ACOUSTIC.format(f"gyroid absorber {phrase}")).stack_materials == ("PRINTED_GYROID",)
    assert preflight(ACOUSTIC.format(f"sound absorber {phrase}")).stack_materials == ()


# ------------------------------------------------------------------------------ refusals
@pytest.mark.parametrize(("phrase", "words"), [
    ("copper laminate", "only copper"),
    ("Si/SiO2/Al2O3 laminate", "more than two"),
    ("Si/SiO2 laminate coated with alumina", "more than two"),
    ("diamond thermal laminate", "diamond"),
    ("silicon carbide laminate", "silicon carbide"),
    ("copper foam and PDMS laminate", "foam"),
    ("copper/air laminate", "air"),
    ("acrylate/copper laminate", "ACRYLATE"),
    ("copper-free thermal laminate", "excludes"),
    ("ceramic thermal laminate", "ceramic"),
])
def test_unbuildable_laminates_are_refused(packs, phrase, words):
    assert words in refusal(THERMAL.format(phrase), packs)


@pytest.mark.parametrize(("phrase", "words"), [
    ("melamine foam sound absorber", "MELAMINE_FOAM"),
    ("polyurethane foam sound absorber", "POLYURETHANE_FOAM"),
    ("glass wool sound absorber", "glass wool"),
    ("felt absorber", "felt"),
    ("foam absorber", "foam"),
    ("porous absorber made of copper", "copper"),
    ("PLA gyroid absorber", "PLA"),
    ("ceramic porous absorber", "ceramic"),
    ("gyroid and labyrinth absorber", "more than one"),
    ("gyroid absorber backed by melamine foam", "more than one"),
    ("gyroid absorber with a melamine foam backing", "more than one"),
])
def test_unbuildable_absorbers_are_refused(packs, phrase, words):
    assert words in refusal(ACOUSTIC.format(phrase), packs)


def test_an_unsealed_material_is_refused_before_a_missing_band_asks_for_clarification():
    with pytest.raises(PreflightRefusalError):
        preflight("Design a glass wool sound absorber with absorption >= 0.80.")


@pytest.mark.parametrize("directive", [MELAMINE, THERMAL.format("copper laminate")])
def test_a_refused_material_creates_no_workspace_and_reaches_no_model(tmp_path, monkeypatch, directive):
    with pytest.raises(PreflightRefusalError):
        pipeline(directive, tmp_path / "ws")
    assert not (tmp_path / "ws").exists()

    def spend(*args, **kwargs):
        raise AssertionError("the planner was called")

    monkeypatch.setattr(SideMeter, "ask", spend)
    client = make_client(tmp_path / "web", provider="deepseek", api_key="unused")
    for route in ("/api/v1/plan", "/api/v1/runs"):
        response = client.post(route, json={"directive": directive, "budget_cap_usd": 0.6})
        assert response.json()["error"] == "REFUSED_UNSUPPORTED_MATERIAL", response.text
    checked = client.post("/api/v1/preflight", json={"directive": directive}).json()
    assert (checked["ok"], checked["code"], checked["spent_usd"]) == (False, "REFUSED_UNSUPPORTED_MATERIAL", 0.0)


@pytest.mark.parametrize(("domain_directive", "changes"), [
    (SI_SIO2, {"stack_materials": ("Si",)}),
    (SI_SIO2, {"stack_materials": ("Si", "Si")}),
    (SI_SIO2, {"stack_materials": ("Si", "UNOBTAINIUM")}),
    (SI_SIO2, {"solid_material": "Si"}),
    (GYROID, {"stack_materials": ("MELAMINE_FOAM",)}),
])
def test_a_json_lock_is_held_to_the_same_rule(packs, domain_directive, changes):
    data = {**preflight(domain_directive).model_dump(mode="json"), **changes}
    lock = preflight(InitLock.model_validate(data).model_dump_json())
    with pytest.raises(PreflightRefusalError):
        require_buildable(lock, packs)


# ------------------------------------------------------------------------------ older parser versions
@pytest.mark.parametrize("directive", [SI_SIO2, MELAMINE])
def test_older_parser_versions_read_no_laminate_or_absorber_material(directive):
    assert preflight(directive, 1).stack_materials == preflight(directive, 2).stack_materials == ()


@pytest.mark.parametrize("directive", [SI_SIO2, MELAMINE, THERMAL.format("copper laminate")])
def test_a_workspace_sealed_by_parser_version_2_still_audits(tmp_path, monkeypatch, directive):
    with monkeypatch.context() as old:
        old.setattr(live_pipeline, "PARSER_VERSION", 2)
        old.setattr(live_pipeline, "preflight", lambda text: preflight(text, 2))
        pipeline(directive, tmp_path / "ws")
    audit_workspace(tmp_path / "ws")
