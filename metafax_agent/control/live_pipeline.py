"""Run pipeline: zero-token seeding, dual-frontier probing, certification and crash-resumable checkpoints."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from metafax_agent.composition.frozen_bridge import verify_frozen_core
from metafax_agent.consistency.gates import GateOutcome, evaluate_gates
from metafax_agent.consistency.infeasibility_prover import prove_physical_infeasibility
from metafax_agent.control import meta_controller as modes
from metafax_agent.control.context_compiler import ContextCompiler, render_block_c
from metafax_agent.control.llm_two_stage import ProbeRequest, Provider
from metafax_agent.control.preflight_scope import PARSER_VERSION, preflight, require_buildable
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.governance import feedback_transducer as feedback
from metafax_agent.governance.bidirectional_frontier import (
    Branch,
    Evaluation,
    Evaluator,
    MomeArchive,
    behavior_descriptor,
    f2a_match,
    forward_node_state,
    puct_scores,
    reverse_node_state,
    seed_families,
)
from metafax_agent.governance.budget_governor import ROLE_CERTIFY, ROLE_SEARCH, BudgetGovernor, usage_totals
from metafax_agent.governance.design_space import SchemaFriction, apply_proposal, instantiate, tunable_parameters
from metafax_agent.governance.pareto_front import (
    CONVERGED_ROUNDS,
    MAX_ROUNDS,
    MIN_MEMBERS,
    ParetoFront,
    goodness,
    margins,
    neighbours,
    size_anchor,
    size_of,
)
from metafax_agent.governance.progress_functional import ProgressLedger
from metafax_agent.governance.refutation_ledger import RefutationLedger
from metafax_agent.schemas import heartbeat
from metafax_agent.schemas.certificates import RefutationCertificate, load_certificate
from metafax_agent.schemas.errors import BudgetExhausted, ConfigError, MetafaxError, ProviderError, SealingError
from metafax_agent.schemas.exit_codes import VERDICT_EXIT
from metafax_agent.schemas.metair import InitLock, MetaIR
from metafax_agent.schemas.search import BridgeEdge, DualFrontierNode, FrontierGapWitness
from metafax_agent.sim.evaluate import thickness_excess
from metafax_agent.sim.parity_32pt import run_parity
from metafax_agent.storage.sealing import SealTag, seal_jcs
from metafax_agent.storage.state_db import StateDB
from metafax_agent.storage.workspace_lock import WorkspaceBusy, workspace_lock

STATE_DB_NAME = "state.db"
DIRECTIVE_NAME = "directive.txt"
DEFAULT_MAX_CYCLES = 24
MAX_PROVIDER_FAILURES = 2
"""Consecutive failed probes before the run stops; any healthy probe resets the count."""
MAX_TOTAL_PROVIDER_FAILURES = 6
PAUSED = "PAUSED_AWAITING_ASSUMPTION_APPROVAL"
TERMINAL = {
    "GOAL_ACHIEVED_CERTIFIED", "PARETO_CONVERGED_CERTIFIED", "FRONTIER_EXHAUSTED_CERTIFIED",
    "DEFINITIVE_INFEASIBILITY_CERTIFIED", "STALLED_CIRCUIT_BREAKER",
}
MAX_CYCLES_STOP = "MAX_CYCLES"
TRIED_KEPT = 6
OPERATOR_VERDICTS = {"PAUSE": "PAUSED_BY_OPERATOR", "STOP": "STOPPED_BY_OPERATOR"}
ProviderFactory = Callable[[BudgetGovernor, DataPacks], Provider]
Progress = Callable[[str], None]
EventSink = Callable[[str, dict[str, Any]], None]
Control = Callable[[], "str | None"]
"""Polled between cycles; returns "PAUSE", "STOP" or None."""


def minimum_gap(branches: Any) -> float | None:
    """Smallest gap among searchable families, or among all of them once none is searchable. None without families.

    Takes live `Branch` objects or the branch records of a persisted outcome.
    """
    rows = [b if isinstance(b, dict) else {"status": b.status, "distance": b.distance} for b in branches]
    searchable = [r for r in rows if r["status"] != "PRUNED_SUBSPACE"] or rows
    return min((r["distance"] for r in searchable), default=None)


@dataclass
class RunOutcome:
    verdict: str
    exit_code: int
    record: dict[str, Any]
    """The persisted, JSON-safe outcome record the dossier is rendered from."""


def operator_prior(op: Any) -> str:
    parts = [f"T_process={op.t_process_k:g} K"]
    if op.d_min_nm is not None:
        parts.append(f"d_min={op.d_min_nm:g} nm, overhang={op.overhang_deg or 0:g} deg")
    if op.thickness_tol_nm or op.thickness_tol_rel or op.feature_tol_nm:
        parts.append(f"tolerance={op.thickness_tol_nm or op.feature_tol_nm:g} nm, {op.thickness_tol_rel:g} rel")
    if op.etchants:
        parts.append(f"etchants={','.join(op.etchants)}")
    return f"EMPIRICAL_PRIOR operator {op.operator_id}: {'; '.join(parts)}"


def material_priors(material: str, domain: str, packs: DataPacks) -> set[str]:
    out = set()
    if material in packs.solids:
        out.add(f"EMPIRICAL_PRIOR material {material}: T_ceiling={packs.t_ceiling(material):g} K (data pack)")
    if domain == "OPTICAL" and material in packs.optical:
        out.add(f"EMPIRICAL_PRIOR optical constants of {material} (data pack)")
    if material in packs.jca:
        out.add(f"EMPIRICAL_PRIOR JCA acoustic parameters of {material} (data pack)")
    if domain == "MECHANICAL" and material in packs.solids:
        rec = packs.solids[material]
        out.add(f"EMPIRICAL_PRIOR lattice solid {material}: E={rec['e_gpa']:g} GPa, nu={rec['nu']:g}, "
                f"yield={rec['yield_mpa']:g} MPa (data pack; values stated in the lock override E and nu)")
        if material == "POSS_SILICA":
            out.add("EMPIRICAL_PRIOR POSS_SILICA has silica-glass constants only after ANNEAL_POSS_923K; anneal "
                    "shrinkage is not modelled, so lattice dimensions are as annealed")
    return out


def assumptions_for(ir: MetaIR, packs: DataPacks) -> set[str]:
    """Every empirical prior a design's verdict rests on."""
    out = {operator_prior(packs.operator(step.operator_id)) for step in ir.process}
    materials = {x.material for x in ir.layers}
    if ir.lattice:
        materials.add(ir.lattice.material)
    if ir.laminate:
        materials.update(ir.laminate.materials)
    for material in materials:
        out |= material_priors(material, ir.physics_domain, packs)
    return out


def preview_assumptions(lock: InitLock, packs: DataPacks) -> list[str]:
    """The priors a run would rest on: every seed family plus each operator its verified levers offer. Zero tokens."""
    evaluate = Evaluator(lock, packs)
    out: set[str] = set()
    for entry in seed_families(lock, packs):
        try:
            ir = instantiate(entry, lock, packs)
        except (SchemaFriction, ValidationError):
            continue
        ev = evaluate(ir)
        out |= assumptions_for(ir, packs)
        if ev.certified:
            continue
        for lever in feedback.levers_for(ir, lock, packs, ev):
            for candidate in lever.allow_listed_candidates:
                op = packs.operators.get(candidate)
                if op is None:
                    continue
                out.add(operator_prior(op))
                if op.deposits_material:
                    out |= material_priors(op.deposits_material, ir.physics_domain, packs)
    return sorted(out)


class SearchEngine:
    def __init__(
        self, lock: InitLock, packs: DataPacks, db: StateDB, budget: BudgetGovernor, provider: Provider | None, *,
        cache: dict[str, Evaluation] | None = None, max_cycles: int = DEFAULT_MAX_CYCLES, progress: Progress | None = None,
        state: dict[str, Any] | None = None, on_event: EventSink | None = None, control: Control | None = None,
        approved_priors: list[str] | None = None,
    ) -> None:
        self.on_event = on_event or (lambda _kind, _data: None)
        self.control = control or (lambda: None)
        self.lock, self.packs, self.db, self.budget, self.provider = lock, packs, db, budget, provider
        self.max_cycles = max_cycles
        self.say = progress or (lambda _msg: None)
        self.evaluate = Evaluator(lock, packs, cache)
        self.ledger = RefutationLedger(db, lock, packs)
        state = state or {}
        self.cycle: int = state.get("cycle", 0)
        self.seeded: bool = state.get("seeded", False)
        self.approved: bool = state.get("approved", False)
        self.assumptions: set[str] = set(state.get("assumptions", []))
        self.branches = {k: Branch.from_json(v) for k, v in state.get("branches", {}).items()}
        self.meta = modes.MetaController(state.get("meta"))
        self.compiler = ContextCompiler(lock, packs, state.get("compiler"))
        self.progress = ProgressLedger.from_json(state["progress"]) if "progress" in state else ProgressLedger(1.0)
        self.archive = MomeArchive()
        self.archive.load(state.get("archive", {}))
        self.descriptors = {k: tuple(v) for k, v in state.get("descriptors", {}).items()}
        self.ledger.signatures = set(state.get("signatures", []))
        self.ledger.rung0_hits = state.get("rung0_hits", 0)
        self.note: str = state.get("note", "")
        self.tried: dict[str, list[str]] = state.get("tried", {})
        self.rollover_pending: bool = state.get("rollover_pending", False)
        self.fresh_walls: list[str] = state.get("fresh_walls", [])
        # the closing reserve stays engaged across resumes unless the operator raised the cap
        self.reserve_mode: bool = bool(state.get("reserve_mode")) and budget.cap_usd <= state.get("reserve_cap_usd", 0.0)
        self.provider_failures: int = state.get("provider_failures", 0)
        self.cycle_log: list[dict[str, Any]] = state.get("cycle_log", [])
        self.schema_frictions: int = state.get("schema_frictions", 0)
        self.wasted_calls: int = state.get("wasted_calls", 0)
        self.last_witness: dict[str, Any] | None = state.get("last_witness")
        self.witnesses: list[dict[str, Any]] = state.get("witnesses", [])
        stored = state.get("approved_priors")
        priors = approved_priors if approved_priors is not None else stored
        self.approved_priors: set[str] | None = None if priors is None else set(priors) | set(stored or [])

    # ---------------------------------------------------------------- state
    def snapshot(self) -> dict[str, Any]:
        return {
            "cycle": self.cycle, "seeded": self.seeded, "approved": self.approved,
            "assumptions": sorted(self.assumptions), "branches": {k: b.to_json() for k, b in self.branches.items()},
            "meta": self.meta.state(), "compiler": self.compiler.state(), "progress": self.progress.to_json(),
            "archive": self.archive.to_json(), "descriptors": {k: list(v) for k, v in self.descriptors.items()},
            "signatures": sorted(self.ledger.signatures), "rung0_hits": self.ledger.rung0_hits, "note": self.note,
            "rollover_pending": self.rollover_pending, "cycle_log": self.cycle_log, "tried": self.tried,
            "fresh_walls": self.fresh_walls,
            "reserve_mode": self.reserve_mode, "reserve_cap_usd": self.budget.cap_usd,
            "provider_failures": self.provider_failures,
            "schema_frictions": self.schema_frictions, "wasted_calls": self.wasted_calls,
            "last_witness": self.last_witness, "witnesses": self.witnesses,
            "approved_priors": None if self.approved_priors is None else sorted(self.approved_priors),
        }

    def checkpoint(self) -> None:
        self.db.save_checkpoint(self.cycle, self.meta.mode, self.snapshot())
        self.db.set_epoch_state("prefix", self.compiler.state())

    def _learn(self, ir: MetaIR) -> None:
        self.assumptions |= assumptions_for(ir, self.packs)

    def _summary(self, ir: MetaIR) -> str:
        """One design in a few words: what a later proposal must not repeat."""
        params = ", ".join(f"{k}={v:.4g}" for k, v in sorted(tunable_parameters(ir, self.lock).items()))
        tools = "+".join(sorted({s.operator_id for s in ir.process}))
        return f"{params or 'geometry unchanged'} [{tools}]"

    def _remember_tried(self, family: str, ir: MetaIR, ev: Evaluation) -> None:
        outcome = "certified" if ev.certified else f"d={ev.distance:.3f}"
        self.tried[family] = [*self.tried.get(family, []), f"{self._summary(ir)} -> {outcome}"][-TRIED_KEPT:]

    def _repeat_note(self, family: str, ir: MetaIR, match: str) -> str:
        entry = self.ledger.entries.get(match)
        why = f"still fails: {entry.certificate.causal_brief[:110]}" if entry else "was already evaluated"
        if excess := thickness_excess(ir, self.lock, self.packs):  # this design's own figure, not the recorded one
            cap = self.lock.total_thickness_max_mm
            why = (f"can be {cap * (1 + excess):.6g} mm thick once its tolerance is added; the lock allows {cap:g} mm, "
                   "so the nominal thickness must leave room for the tolerance")
        history = "; ".join(self.tried.get(family, [])[-3:])
        return (f"{self._summary(ir)} {why}. Already tried here: {history or 'the seed design'}. "
                "Change a different parameter or tool, or move well beyond these values.")

    def _refute(self, branch_ir: MetaIR, certificate: RefutationCertificate | None, prune: bool) -> float | None:
        """Record one certificate; returns its pruned volume when the predicate is new."""
        if certificate is None:
            return None
        if prune and certificate.causal_scope == "LOCAL_REPAIRABLE":
            data = certificate.model_dump(mode="json", exclude={"cert_blake3"})
            certificate = load_certificate({**data, "causal_scope": "SUBSPACE_EXCLUDED"})
        operators = [s.operator_id for s in branch_ir.process]
        if self.ledger.add(certificate, operators, tunable_parameters(branch_ir, self.lock)):
            self.fresh_walls.append(certificate.causal_brief[:160])
            self.on_event("certificate", {"cert_kind": certificate.cert_kind, "family_id": certificate.family_id,
                                          "causal_brief": certificate.causal_brief, "cycle": self.cycle})
            return certificate.pruned_volume_fraction
        return None

    def _persist_pair(self, family: str, ev: Evaluation) -> None:
        branch = self.branches[family]
        ir = branch.ir
        forward_id, reverse_id = f"F:{ev.signature[:16]}", f"R:{family}"
        status = "CERTIFIED" if ev.certified else "REFUTED" if feedback.route(ev) == "PATH_C" else "INCONCLUSIVE"
        descriptor = behavior_descriptor(ir, ev, self.packs)
        self.descriptors[family] = descriptor
        for node_id, direction, state in (
                (forward_id, "FORWARD", forward_node_state(ir, self.packs)),
                (reverse_id, "REVERSE", reverse_node_state(ir, self.lock, self.packs, ev))):
            node = DualFrontierNode(
                node_id=node_id, direction=direction, node_kind="OR_STATE", family_id=family, state=state,
                verification_status=status, attractor_id=reverse_id, depth_from_attractor=branch.depth,
                visits=branch.visits, q_value=branch.q_value, behavior_descriptor=descriptor)
            self.db.upsert_node(node_id, direction, node.node_kind, family, status, node.model_dump(mode="json"))
        edge = BridgeEdge(
            edge_id=f"E:{family}", forward_node_id=forward_id, reverse_node_id=reverse_id, family_id=family,
            distance_total=min(ev.distance, 1.0), distance_breakdown=ev.breakdown,
            status="EXHAUSTED" if branch.status == "EXHAUSTED" else feedback.bridge_status(
                ev.distance, ev.certified, branch.status == "PRUNED_SUBSPACE"),
            probe_attempts=branch.probe_attempts)
        self.db.upsert_edge(edge.edge_id, forward_id, reverse_id, edge.status, edge.distance_total, edge.model_dump(mode="json"))
        cell = self.archive.insert(forward_id, descriptor, min(ev.distance, 1.0), ev.physics.tol_margin_rel, len(ir.process))
        if cell is not None:
            self.db.upsert_cell(cell, forward_id, {"family_id": family, "distance": ev.distance})

    def telemetry(self, *, family_id: str = "", delta_p: float = 0.0, zero_reason: str | None = None) -> None:
        """One structured snapshot of the search for live displays. Display only; nothing reads it back."""
        branch = self.branches.get(family_id)
        usage = usage_totals(self.db)
        self.on_event("telemetry", {
            "cycle": self.cycle, "mode": self.meta.mode, "family_id": family_id,
            "status": branch.status if branch else "", "d_min": minimum_gap(self.branches.values()), "delta_p": delta_p,
            "progress_total": self.progress.total(), "zero_reason": zero_reason,
            "cache_hit_ratio": usage["cache_hit_ratio"] if usage["calls"] else None,
            "spent_usd": self.db.billing_total_usd(), "cap_usd": self.budget.cap_usd,
        })

    # ---------------------------------------------------------------- seeding
    def seed(self) -> str | None:
        """Cycle 0, zero LLM. Returns a terminal verdict if one is already decided."""
        heartbeat.stage("cycle 0 SEED: checking the physical bounds", announce=True)
        bound = prove_physical_infeasibility(self.lock, self.packs)
        if bound is not None:
            self.ledger.add(bound)
            self.on_event("certificate", {"cert_kind": bound.cert_kind, "family_id": bound.family_id,
                                          "causal_brief": bound.causal_brief, "cycle": 0})
            self.seeded = True
            return "DEFINITIVE_INFEASIBILITY_CERTIFIED"
        refutations: list[tuple[str, float]] = []
        for entry in seed_families(self.lock, self.packs):
            try:
                ir = instantiate(entry, self.lock, self.packs)
            except (SchemaFriction, ValidationError):
                continue
            default_tool = self.lock.default_toolchain or entry["template"].get("toolchain")
            if ir.lattice is not None and ir.process[0].operator_id != default_tool:
                self.say(f"cycle 0 seed {entry['family_id']}: {default_tool} cannot print the locked lattice solid; "
                         f"starting from {ir.process[0].operator_id} ({ir.lattice.material})")
            heartbeat.stage(f"cycle 0 SEED {entry['family_id']}: evaluating the reference design", announce=True)
            ev = self.evaluate(ir)
            self.ledger.remember(ir)
            self._learn(ir)
            heartbeat.stage(f"cycle 0 SCREEN {entry['family_id']}: screening single and paired edits", announce=not ev.certified)
            branch = Branch(family_id=entry["family_id"], label=entry["label"], ir=ir, distance=ev.distance,
                            breakdown=ev.breakdown, tol_margin=ev.physics.tol_margin_rel)
            levers = [] if ev.certified else feedback.levers_for(ir, self.lock, self.packs, ev)
            proof = None if ev.certified else feedback.exclusion_proof(ir, self.lock, self.packs, ev)
            if ev.certified:
                branch.status = "CERTIFIED"
            elif proof:
                branch.status, branch.exclusion = "PRUNED_SUBSPACE", proof
            else:
                branch.status = "ACTIVE_BRIDGE"
            pruned = branch.status == "PRUNED_SUBSPACE"
            if not ev.certified and feedback.route(ev) == "PATH_C":
                for cert in (ev.physics.certificate, ev.process.certificate):
                    volume = self._refute(ir, cert, pruned)
                    if volume is not None:
                        refutations.append((branch.family_id, volume))
            self.branches[branch.family_id] = branch
            found = "" if ev.certified or proof or any(
                x.quantitative_requirement.endswith(feedback.VERIFIED) for x in levers) else "; screen found no immediate repair"
            self.say(f"cycle 0 seed {branch.family_id}: {branch.status}, d={ev.distance:.4f}{found}")
            self.telemetry(family_id=branch.family_id)
        if not self.branches:
            raise ConfigError(f"no reference family covers this {self.lock.physics_domain.lower()} target")
        open_d = [b.distance for b in self.branches.values() if b.status != "PRUNED_SUBSPACE"]
        self.progress = ProgressLedger(min(open_d or [b.distance for b in self.branches.values()]))
        for family, branch in self.branches.items():
            self.progress.seed_family(family, branch.distance)
        for family, volume in refutations:
            self.progress.update(0, self.progress.best, refutation=(family, volume))
        for family, branch in self.branches.items():
            self._persist_pair(family, self.evaluate(branch.ir))
        self.seeded = True
        self.telemetry()  # the progress ledger now exists, so this carries the seeding credit
        return None

    # ---------------------------------------------------------------- verification
    def verify_end_to_end(self, branch: Branch) -> dict[str, Any] | None:
        """32-point parity and the eight epistemic gates. None when a gate fails."""
        record, gates = self._certify(branch.ir)
        if record is None:
            self.say(f"gates rejected {branch.family_id}: {gates.failed_gates} {gates.details.get('consistency')}")
            return None
        return {"family_id": branch.family_id, "label": branch.label, **record}

    def _certify(self, ir: MetaIR) -> tuple[dict[str, Any] | None, GateOutcome]:
        """The full certificate of one design that already passes the process rules and the physics closure."""
        heartbeat.stage("VERIFY: parity and epistemic gates")
        ev = self.evaluate(ir)
        parity = run_parity(design_points=ev.physics.stacks)
        results = [{"name": r.name, "comparator": r.comparator, "threshold": r.threshold, "status": r.status,
                    "nominal": r.nominal, "certified_bound": r.certified_bound,
                    "first_order": list(r.first_order) if r.first_order else None, "depth_used": r.depth_used,
                    "at": r.at} for r in ev.physics.results]
        seal = seal_jcs(SealTag.CHECKPOINT_STATE, {"ir": ir.seal(), "results": results, "parity": parity.digest})
        gates = evaluate_gates(
            ir, self.lock, self.packs, ev.physics, ev.process, certificate_seal=seal,
            parity_delta=parity.max_delta, assumptions_approved=self.approved, design_signature=ev.signature)
        if not gates.passed:
            return None, gates
        return {
            "ir": ir.model_dump(mode="json"), "ir_seal": ir.seal(), "certificate_seal": seal, "results": results,
            "regime_flags": list(ev.physics.regime_flags), "details": ev.physics.details,
            "t_peak_k": ev.process.t_peak_k,
            "parity": {"points": parity.points, "max_delta": parity.max_delta, "worst_case": parity.worst_case,
                       "digest": parity.digest},
            "gates": {"consistency_level": gates.consistency_level, "details": gates.details},
        }, gates

    # ---------------------------------------------------------------- certified Pareto refinement
    def _offer(self, front: ParetoFront, ir: MetaIR, family: str) -> bool:
        """Certify a candidate and keep it when it adds something to the frontier."""
        seal = ir.seal()
        if seal in front.seen:
            return False
        front.seen.add(seal)
        ev = self.evaluate(ir)
        if not ev.certified:
            return False
        priors = assumptions_for(ir, self.packs)
        if self.approved_priors is not None and priors - self.approved_priors:
            return False  # it rests on something the operator did not approve
        draft = {"ir": ir.model_dump(mode="json"), "t_peak_k": ev.process.t_peak_k, "results": [
            {"name": r.name, "comparator": r.comparator, "threshold": r.threshold, "nominal": r.nominal,
             "certified_bound": r.certified_bound} for r in ev.physics.results]}
        size, unit = size_of(ir)
        point = goodness(draft, size, self.lock, front.anchor)
        tools = "+".join(sorted({s.operator_id for s in ir.process}))
        if front.rejects(point):
            return False
        record, _ = self._certify(ir)
        if record is None:
            return False
        self.assumptions |= priors
        first = record["results"][0] if record["results"] else None
        worst = None if first is None else (first["nominal"] if first["certified_bound"] is None else first["certified_bound"])
        front.add({
            "family_id": family, "label": self.branches[family].label, "tool": tools,
            "n_pairs": tunable_parameters(ir, self.lock).get("n_pairs"),
            "parameters": tunable_parameters(ir, self.lock), "property": first["name"] if first else "",
            "comparator": first["comparator"] if first else "", "worst_value": worst,
            "threshold": first["threshold"] if first else None,
            "margin": min(margins(record["results"]), default=0.0), "steps": len(ir.process),
            "t_peak_k": record["t_peak_k"], "size": size, "size_unit": unit, "goodness": list(point),
            "ir": record["ir"], "ir_seal": record["ir_seal"], "certificate_seal": record["certificate_seal"],
            "parity_max_delta": record["parity"]["max_delta"]})
        return True

    def _refine_pareto(self) -> RunOutcome | ParetoFront:
        """Deterministic rounds around the certified frontier until its hypervolume stops growing (zero tokens).

        Returns the frontier, or an outcome when the operator stopped the run between rounds.
        """
        front = ParetoFront(self.db.get_metadata("pareto_front"))
        usable = sorted((f, b) for f, b in self.branches.items() if b.status != "PRUNED_SUBSPACE")
        if not front.anchor:
            front.anchor = size_anchor(self.lock, [b.ir for _, b in usable])
            for family, branch in usable:
                if branch.status == "CERTIFIED":
                    self._offer(front, branch.ir, family)
            front.history.append(front.volume())
            self.db.set_metadata("pareto_front", front.state())
        while not front.converged() and len(front.history) <= MAX_ROUNDS and self.cycle < self.max_cycles:
            signal = self.control()
            if signal in OPERATOR_VERDICTS:
                self.checkpoint()
                return self.finish(OPERATOR_VERDICTS[signal], note="stopped between cycles; resume continues from here")
            parents = [(m["ir_seal"], MetaIR.model_validate(m["ir"]), m["family_id"]) for m in front.next_parents()]
            if len(front.history) == 1:  # the other families join once, whether or not their seed certified
                parents += [(b.ir.seal(), b.ir, f) for f, b in usable
                            if b.ir.seal() not in {p[0] for p in parents}]
            if not parents and len(front.history) > CONVERGED_ROUNDS and len(front.members) < MIN_MEMBERS:
                break  # every design within one edit of the frontier has been tried
            self.cycle += 1
            self.meta.mode = modes.PARETO
            added = 0
            for seal, parent, family in parents:
                front.expanded.add(seal)
                added += sum(self._offer(front, child, family) for child in neighbours(parent, self.lock, self.packs))
            front.history.append(front.volume())
            receipt = self.progress.update(self.cycle, self.progress.best, hypervolume=front.history[-1])  # volume only
            self.cycle_log.append({
                "cycle": self.cycle, "mode": modes.PARETO, "family_id": "", "proposal": None, "zero_reason": None,
                "delta_p": receipt.total, "receipt": receipt.receipt_blake3,
                "note": f"frontier {len(front.members)} members, hypervolume {front.history[-1]:.5f}, {added} added"})
            self.db.set_metadata("pareto_front", front.state())
            self.say(f"cycle {self.cycle} {modes.PARETO}: {len(front.members)} certified members, "
                     f"hypervolume {front.history[-1]:.5f} (+{added})")
            self.telemetry(delta_p=receipt.total)
            self.checkpoint()
        return front

    # ---------------------------------------------------------------- one probe cycle
    def _witness(self, branch: Branch, ev: Evaluation) -> FrontierGapWitness:
        levers = feedback.levers_for(branch.ir, self.lock, self.packs, ev)
        return feedback.compile_witness(
            branch, ev, levers, f"F:{ev.signature[:16]}", f"R:{branch.family_id}", self.lock, self.packs)

    def _request(self, family: str) -> ProbeRequest:
        branch = self.branches[family]
        ev = self.evaluate(branch.ir)
        witness = self._witness(branch, ev)
        self.last_witness = witness.model_dump(mode="json")
        self.witnesses.append({"cycle": self.cycle, "family_id": family, "witness": self.last_witness})
        self.on_event("witness", self.witnesses[-1])
        # Block B changes only on the epoch schedule or a diversity pivot; anything newer goes in Block C
        force = self.rollover_pending
        if self.compiler.maybe_rollover(self.cycle, force, self.branches, self.ledger, sorted(self.assumptions)):
            self.fresh_walls = []
        self.rollover_pending = False
        operators = [s.operator_id for s in branch.ir.process]
        params = tunable_parameters(branch.ir, self.lock)
        target = f"E:{family}"
        local = self.ledger.local(family, operators, witness.primary_gap_type, params)
        process = list(dict.fromkeys(operators))
        fresh = [f"assumption now relied on: {a}" for a in sorted(self.assumptions - set(self.compiler.listed_assumptions))]
        block_c = render_block_c(branch, target, witness, local, self.meta.mode, params, process, self.note,
                                 fresh + [f"refuted: {brief}" for brief in self.fresh_walls])
        return ProbeRequest(
            system_a=self.compiler.prefix, block_c=block_c, system_b=self.compiler.stage_b_prefix,
            stage_b_suffix=f'Use "target_id": "{target}".', cycle=self.cycle,
            role=ROLE_CERTIFY if self.reserve_mode else ROLE_SEARCH, target_id=target, witness=witness, tunable=params)

    def _proposal_candidate(self, request: ProbeRequest, raw: str, family: str) -> tuple[MetaIR | None, str, dict | None]:
        branch = self.branches[family]
        history: list[tuple[str, str]] = []
        for attempt in range(modes.MAX_REPAIR + 1):
            try:
                proposal = feedback.validate_proposal(raw, {request.target_id: family}, self.lock, self.packs, branch.ir)
                candidate = apply_proposal(branch.ir, proposal, self.lock, self.packs)
                return candidate, "", proposal.model_dump(mode="json")
            except (SchemaFriction, ValidationError) as exc:
                error = str(exc)[:300]
                self.schema_frictions += 1
                history.append((raw, error))
                if attempt == modes.MAX_REPAIR:
                    return None, error, None
                self.say(f"cycle {self.cycle}: malformed probe, micro-repair ({error})")
                try:
                    raw = self.provider.repair(request, raw, error, attempt=attempt + 1, history=history).raw_proposal
                except TypeError:
                    raw = self.provider.repair(request, raw, error).raw_proposal
                except (BudgetExhausted, ProviderError):
                    return None, error, None
        return None, "", None

    def probe(self, family: str, request: ProbeRequest, raw: str, prose: str) -> None:
        branch = self.branches[family]
        branch.visits += 1
        branch.probe_attempts += 1
        candidate, error, proposal = self._proposal_candidate(request, raw, family)
        entry: dict[str, Any] = {"cycle": self.cycle, "mode": self.meta.mode, "family_id": family,
                                 "proposal": proposal, "prefix_blake3": self.compiler.prefix_blake3}
        certified = duplicate = False
        zero = None
        refutation = None
        if candidate is None:
            zero, self.note = "SCHEMA_REPAIR", error
            branch.stale_probes += 1
        elif candidate.seal() == branch.ir.seal():
            zero, duplicate = "RUNG0_DUPLICATE", True
            self.note = (f"no-op edit: {self._summary(candidate)} is identical to the current design; "
                         "choose a different operator, material, or non-zero parameter delta.")
            branch.stale_probes += 1
        elif (match := self.ledger.screen(candidate, base=branch.ir)) is not None:
            zero, duplicate = "RUNG0_DUPLICATE", True
            self.note = self._repeat_note(family, candidate, match)
            branch.stale_probes += 1
        else:
            try:
                ev = self.evaluate(candidate)
            except (ConfigError, ValueError, KeyError, ArithmeticError) as exc:
                zero, self.note = "SCHEMA_REPAIR", str(exc)[:300]
                self.schema_frictions += 1
                branch.stale_probes += 1
                ev = None
            if ev is not None:
                self.note = ""
                self.ledger.remember(candidate)
                self._remember_tried(family, candidate, ev)
                self._learn(candidate)
                route = feedback.route(ev)
                entry["distance"] = ev.distance
                if route == "CERTIFIED":
                    certified = True
                    branch.ir, branch.status, branch.distance, branch.breakdown = candidate, "CERTIFIED", 0.0, ev.breakdown
                    branch.tol_margin, branch.stale_probes = ev.physics.tol_margin_rel, 0
                    branch.depth += 1
                elif route == "PATH_B":
                    if ev.distance < branch.distance - 1e-12:
                        branch.ir, branch.distance, branch.breakdown = candidate, ev.distance, ev.breakdown
                        branch.tol_margin, branch.stale_probes = ev.physics.tol_margin_rel, 0
                        branch.depth += 1
                        self.note = ("process/gap improved but the physics enclosure is still inconclusive; "
                                     "tighten margin or tune parameters")
                    else:
                        zero = "INCONCLUSIVE"
                        self.note = "the enclosure was inconclusive for that edit; no constraint was recorded"
                        branch.stale_probes += 1
                else:
                    for cert in (ev.physics.certificate, ev.process.certificate):
                        volume = self._refute(candidate, cert, False)
                        if volume is not None:
                            refutation = (family, volume)
                    if ev.distance < branch.distance - 1e-12:
                        branch.ir, branch.distance, branch.breakdown = candidate, ev.distance, ev.breakdown
                        branch.tol_margin, branch.stale_probes = ev.physics.tol_margin_rel, 0
                        branch.depth += 1
                    else:
                        branch.stale_probes += 1
                        self.note = f"that edit did not shrink the gap (d={ev.distance:.4f})"
        if branch.status == "ACTIVE_BRIDGE" and branch.stale_probes >= modes.FAMILY_EXHAUSTED_LIMIT:
            branch.status = "EXHAUSTED"
        self._persist_pair(family, self.evaluate(branch.ir))
        distance = min(b.distance for b in self.branches.values() if b.status != "PRUNED_SUBSPACE")
        receipt = self.progress.update(
            self.cycle, distance, certified=certified, hypervolume=self.archive.hypervolume(), refutation=refutation,
            branch_gap=(family, branch.distance), zero_reason=zero)
        branch.q_value += (receipt.total - branch.q_value) / branch.visits
        self.meta.record(family, receipt.total, duplicate)
        entry.update(zero_reason=zero, delta_p=receipt.total, receipt=receipt.receipt_blake3, note=self.note)
        self.cycle_log.append(entry)
        self.say(f"cycle {self.cycle} {family}: d={branch.distance:.4f} {branch.status} ΔP={receipt.total:.3f} "
                 f"{zero or ''}".rstrip())
        self.telemetry(family_id=family, delta_p=receipt.total, zero_reason=zero)

    # ---------------------------------------------------------------- run
    def _exhausted_without_priors(self) -> bool:
        """Nothing is left to search and no empirical prior bears on why."""
        return bool(self.branches) and all(
            b.status == "PRUNED_SUBSPACE" and feedback.closure_excludes(b.ir, self.lock) for b in self.branches.values())

    def _pause_note(self) -> str:
        closed = sorted(f for f, b in self.branches.items() if b.status == "CERTIFIED")
        still_open = sorted(f for f, b in self.branches.items() if b.open and b.status != "CERTIFIED")
        if closed:
            state = f"{', '.join(closed)} already meets every locked constraint and awaits certification"
        elif still_open:
            count = "1 bridgeable family" if len(still_open) == 1 else f"{len(still_open)} bridgeable families"
            verb = "is" if len(still_open) == 1 else "are"
            state = f"{count} ({', '.join(still_open)}) {verb} ready for Cycle 1+ probing"
        else:
            state = "no family is open, and at least one exclusion rests on these priors"
        return f"{state}; approve the empirical priors to continue"

    def _diagnosis(self, verdict: str) -> dict[str, Any]:
        """Why a finished run certified nothing: what was refuted, what stayed undecided and what is still open."""
        families = []
        for family, branch in sorted(self.branches.items()):
            ev = self.evaluate(branch.ir)
            reasons = [c.causal_brief for c in (ev.physics.certificate, ev.process.certificate) if c is not None]
            undecided = [
                f"{r.name} is {r.nominal:.6g} nominally (required {r.comparator} {r.threshold:g}) but the tolerance "
                "enclosure could not decide it" for r in ev.physics.results
                if r.status == "INCONCLUSIVE"]
            if branch.status == "PRUNED_SUBSPACE":
                reasons.append(f"Excluded: {branch.exclusion or 'no compatible edit exists'}.")
            elif branch.status == "EXHAUSTED":
                undecided.append("probe allowance used up without a certifying edit; this is not an exclusion")
            families.append({"family_id": family, "label": branch.label, "status": branch.status,
                             "distance": branch.distance, "reasons": reasons, "undecided": undecided})
        open_now = [f for f in families if f["status"] in ("ACTIVE_BRIDGE", "UNEXPLORED_SEED")]
        if not families:
            cert = next((e.certificate for _, e in sorted(self.ledger.entries.items())), None)
            lead = ("No design can be built for this lock with the sealed processes."
                    if cert is not None and getattr(cert, "bound_name", "") == "PROCESS_WINDOW_THERMAL_FLOOR"
                    else "No design can exist for this lock.")
            summary = f"{lead} {cert.causal_brief if cert else ''}".strip()
        elif all(f["status"] == "PRUNED_SUBSPACE" for f in families):
            summary = f"No design is certified: all {len(families)} reference families are excluded."
        else:
            summary = f"No design is certified: the search ended as {verdict} after {self.cycle} probe cycles"
            if open_now:
                closest = min(open_now, key=lambda f: f["distance"])
                summary += f"; the closest open family is {closest['family_id']} at gap d={closest['distance']:.4f}."
            else:
                excluded = sum(f["status"] == "PRUNED_SUBSPACE" for f in families)
                spent = len(families) - excluded
                summary += (f"; no family is open any more ({excluded} excluded, {spent} used up "
                            f"{'its' if spent == 1 else 'their'} probe allowance without being ruled out).")
        return {"summary": summary, "families": families}

    def run(self) -> RunOutcome:
        with heartbeat.listening(self.say):
            return self._run()

    def _run(self) -> RunOutcome:
        if not self.seeded:
            verdict = self.seed()
            self.checkpoint()
            if verdict:
                return self.finish(verdict)
        if not self.approved and self.approved_priors is not None and self.assumptions <= self.approved_priors:
            self.approved = True
        if not self.approved:
            self.checkpoint()
            if self._exhausted_without_priors():
                return self.finish("FRONTIER_EXHAUSTED_CERTIFIED", note=(
                    "no assumption approval was needed: every exclusion follows from the analytical closure and the "
                    "values the lock states"))
            return self.finish(PAUSED, note=self._pause_note(),
                               pending=sorted(self.assumptions - (self.approved_priors or set())))
        failures = 0
        while True:
            signal = self.control()
            if signal in OPERATOR_VERDICTS:
                self.checkpoint()
                return self.finish(OPERATOR_VERDICTS[signal], note="stopped between cycles; resume continues from here")
            certified = [b for b in self.branches.values() if b.status == "CERTIFIED"]
            if certified:
                best = max(certified, key=lambda b: (b.tol_margin, b.family_id))
                if self.approved_priors is not None:  # an explicit ledger was approved: nothing outside it certifies
                    pending = sorted(assumptions_for(best.ir, self.packs) - self.approved_priors)
                    if pending:
                        self.approved = False
                        self.checkpoint()
                        return self.finish(PAUSED, note="the certifying design rests on priors outside the approved ledger",
                                           pending=pending)
                record = self.verify_end_to_end(best)
                if record is None:
                    if best.visits == 0 and best.stale_probes < modes.FAMILY_EXHAUSTED_LIMIT:
                        best.status = "ACTIVE_BRIDGE"
                        best.distance = max(best.distance, 0.05)
                        best.stale_probes += 1
                    else:
                        best.status = "EXHAUSTED"
                    continue
                note = "" if self.cycle else (f"reference family {best.family_id} meets every locked constraint as "
                                              "seeded at cycle 0, so no model probe was needed")
                if not self.lock.pareto:
                    return self.finish("GOAL_ACHIEVED_CERTIFIED", certified=record, note=note)
                front = self._refine_pareto()
                if isinstance(front, RunOutcome):
                    return front
                members = sorted(front.members, key=lambda m: (m["steps"], -m["margin"], m["ir_seal"]))
                if front.converged():
                    verdict, note = "PARETO_CONVERGED_CERTIFIED", (
                        f"{len(members)} certified non-dominated designs; hypervolume gained under 0.5% in each of the "
                        f"last {CONVERGED_ROUNDS} refinement rounds")
                else:
                    verdict = "GOAL_ACHIEVED_CERTIFIED"
                    note = (f"the frontier holds {len(members)} certified non-dominated designs; it is not reported as "
                            + (f"converged: fewer than {MIN_MEMBERS} exist" if len(members) < MIN_MEMBERS
                               else "converged: the cycle limit came first"))
                return self.finish(verdict, certified=record, pareto=members, note=note)
            previous = self.meta.mode
            mode = self.meta.next_mode(self.branches)
            if mode == modes.PIVOT and previous != modes.PIVOT:
                self.rollover_pending = True
            if mode == modes.PROOF:
                pruned = all(b.status == "PRUNED_SUBSPACE" for b in self.branches.values())
                return self.finish("FRONTIER_EXHAUSTED_CERTIFIED" if pruned else "STALLED_CIRCUIT_BREAKER")
            if self.meta.exhausted(self.branches):
                return self.finish("STALLED_CIRCUIT_BREAKER", note="no progress within the stall window")
            if self.cycle >= self.max_cycles:
                return self.finish("STALLED_CIRCUIT_BREAKER", stop_reason=MAX_CYCLES_STOP, note=(
                    f"reached the limit of {self.max_cycles} probe cycles with families still open; resume with a "
                    "higher --max-cycles to continue"))
            if self.provider is None:
                raise ConfigError("this run needs an LLM provider to continue")
            forward = {f"F:{f}": b.ir for f, b in self.branches.items() if b.open}
            matched = [family for _, family, _ in f2a_match(forward, self.branches)]
            ranked = [f for _, f in puct_scores(self.branches, self.archive, self.descriptors, diversity=mode == modes.PIVOT)]
            if self.reserve_mode:
                ranked = sorted(ranked, key=lambda f: (self.branches[f].distance, f))
            elif mode == modes.BRIDGE:
                ranked = [f for f in ranked if f in matched] or ranked
            elif mode == modes.PIVOT and self.meta.history:  # a pivot leaves the family that just stalled
                stalled = self.meta.history[-1][1]
                ranked = [f for f in ranked if f != stalled] or ranked
            family = ranked[0]
            self.cycle += 1
            self.telemetry(family_id=family)
            heartbeat.stage(f"cycle {self.cycle} SCREEN {family}: screening edits for the gap witness")
            request = self._request(family)
            try:
                response = self.provider.propose(request)
            except BudgetExhausted as exc:
                self.cycle -= 1
                if not self.reserve_mode:
                    self.reserve_mode = True
                    self.say("exploration budget spent; trying the Protected Closing Reserve on the closest bridge")
                    continue
                self.say(f"the Protected Closing Reserve cannot fund a model probe ({exc}); running zero-cost checks only")
                return self._close_without_probes(str(exc))
            except ProviderError as exc:
                if exc.code == "PROVIDER_CANCELLED":
                    self.cycle -= 1
                    verdict = OPERATOR_VERDICTS.get(self.control() or "STOP", "STOPPED_BY_OPERATOR")
                    self.checkpoint()
                    return self.finish(verdict, note="stopped mid-stream; resume continues from here")
                failures += 1
                self.provider_failures += 1
                self.say(f"cycle {self.cycle}: {exc}")
                self.cycle_log.append({"cycle": self.cycle, "mode": mode, "family_id": family, "proposal": None,
                                       "zero_reason": "PROSE_ONLY", "delta_p": 0.0, "note": str(exc)[:300]})
                self.checkpoint()
                if (failures >= MAX_PROVIDER_FAILURES or self.provider_failures >= MAX_TOTAL_PROVIDER_FAILURES) or exc.code in ("PROVIDER_AUTH_FAILED", "PROVIDER_INSUFFICIENT_BALANCE",
                                                                    "PROVIDER_REQUEST_REJECTED", "PROVIDER_UNREACHABLE"):
                    return self.finish("INCONCLUSIVE_UNVERIFIED", note=str(exc))
                continue
            failures = 0
            self.probe(family, request, response.raw_proposal, response.stage_a_text)
            self.checkpoint()

    def _close_without_probes(self, reason: str) -> RunOutcome:
        """Out of money for the model: apply the analytical exclusion proofs that cost nothing, then checkpoint."""
        for _family, branch in sorted(self.branches.items()):
            if not branch.open or branch.status == "CERTIFIED":
                continue
            why = feedback.exclusion_proof(branch.ir, self.lock, self.packs, self.evaluate(branch.ir))
            if why:
                branch.status, branch.exclusion = "PRUNED_SUBSPACE", why
        self.checkpoint()
        if self.branches and all(b.status == "PRUNED_SUBSPACE" for b in self.branches.values()):
            return self.finish("FRONTIER_EXHAUSTED_CERTIFIED", note="every family was excluded by a zero-cost proof")
        return self.finish("BUDGET_EXHAUSTED_CHECKPOINTED", note=reason)

    def finish(
        self, verdict: str, *, certified: dict[str, Any] | None = None, pareto: list[dict[str, Any]] | None = None,
        note: str = "", pending: list[str] | None = None, stop_reason: str = "",
    ) -> RunOutcome:
        record = {
            "verdict": verdict, "exit_code": int(VERDICT_EXIT[verdict]), "note": note, "cycles": self.cycle,
            "approved": self.approved, "assumptions": sorted(self.assumptions), "certified": certified,
            "pareto": pareto or [], "stop_reason": stop_reason,
            "branches": [
                {"family_id": b.family_id, "label": b.label, "status": b.status, "distance": b.distance,
                 "visits": b.visits, "depth": b.depth} for _, b in sorted(self.branches.items())],
            "certificates": [e.certificate.model_dump(mode="json") for _, e in sorted(self.ledger.entries.items())],
            "cycle_log": self.cycle_log, "progress_total": self.progress.total(), "rung0_hits": self.ledger.rung0_hits,
            "schema_frictions": self.schema_frictions, "epoch_rollovers": self.compiler.rollovers,
            "last_witness": self.last_witness, "witnesses": self.witnesses, "pending_assumptions": pending or [],
        }
        if certified is None and verdict != PAUSED and verdict not in OPERATOR_VERDICTS.values():
            record["diagnosis"] = self._diagnosis(verdict)
        self.db.set_metadata("outcome", record)
        self.telemetry()
        self.say(f"{verdict} (exit {record['exit_code']})")
        return RunOutcome(verdict, record["exit_code"], record)


# -------------------------------------------------------------------- workspace entry points
def _drive(engine: SearchEngine) -> RunOutcome:
    outcome = engine.run()
    engine.db.set_metadata("budget", {"cap_usd": engine.budget.cap_usd, "settled_usd": engine.db.billing_total_usd()})
    return outcome


def run_pipeline(
    directive: str, workspace: str | Path, *, budget_usd: float, provider_factory: ProviderFactory,
    approve_assumptions: bool = False, packs_dir: str | Path | None = None, max_cycles: int = DEFAULT_MAX_CYCLES,
    progress: Progress | None = None, provider_info: dict[str, Any] | None = None, on_event: EventSink | None = None,
    control: Control | None = None, approved_priors: list[str] | None = None,
    inherited_refutations: list[dict[str, Any]] | None = None,
) -> RunOutcome:
    lock = preflight(directive)  # refusals happen before anything is created
    merkle = verify_frozen_core()
    packs = DataPacks(packs_dir)
    require_buildable(lock, packs)
    root = Path(workspace)
    if (root / STATE_DB_NAME).exists():
        raise ConfigError(f"{root} already holds a run; use `metafax resume` or a new workspace")
    root.mkdir(parents=True, exist_ok=True)
    with _exclusive(root):
        return _start(directive, root, lock, merkle, packs, budget_usd, provider_factory, approve_assumptions, packs_dir,
                      max_cycles, progress, provider_info, on_event, control, approved_priors, inherited_refutations)


@contextmanager
def _exclusive(root: Path) -> Iterator[None]:
    try:
        with workspace_lock(root):
            yield
    except WorkspaceBusy as exc:
        raise MetafaxError(str(exc)) from exc


def _start(
    directive: str, root: Path, lock: InitLock, merkle: str, packs: DataPacks, budget_usd: float,
    provider_factory: ProviderFactory, approve_assumptions: bool, packs_dir: str | Path | None, max_cycles: int,
    progress: Progress | None, provider_info: dict[str, Any] | None, on_event: EventSink | None,
    control: Control | None, approved_priors: list[str] | None,
    inherited_refutations: list[dict[str, Any]] | None = None,
) -> RunOutcome:
    if (root / STATE_DB_NAME).exists():  # re-checked under the lock
        raise ConfigError(f"{root} already holds a run; use `metafax resume` or a new workspace")
    (root / DIRECTIVE_NAME).write_text(directive.rstrip("\n") + "\n", encoding="utf-8")
    with StateDB(root / STATE_DB_NAME) as db:
        db.set_metadata("run", {
            "run_id": uuid.uuid4().hex, "init_lock": lock.model_dump(mode="json"), "init_lock_seal": lock.seal(),
            "data_packs_lock_seal": packs.lock_digest, "frozen_core_merkle": merkle, "max_cycles": max_cycles,
            "packs_dir": str(Path(packs_dir).resolve()) if packs_dir else None, "parser_version": PARSER_VERSION,
        })
        if provider_info:  # saved before the first probe, so an interrupted run resumes with the same provider
            db.set_metadata("provider", provider_info)
        budget = BudgetGovernor(db, budget_usd)
        db.set_metadata("budget", {"cap_usd": budget_usd, "settled_usd": 0.0})
        engine = SearchEngine(lock, packs, db, budget, provider_factory(budget, packs), max_cycles=max_cycles,
                              progress=progress, on_event=on_event, control=control, approved_priors=approved_priors)
        for item in inherited_refutations or ():
            try:
                cert = load_certificate(item["certificate"])
                if cert.causal_scope != "GLOBAL_IRREDUCIBLE":
                    engine.ledger.add(cert, item.get("operators", ()), item.get("params", {}))
            except Exception:
                continue
        engine.approved = approve_assumptions
        return _drive(engine)


def resume_pipeline(
    workspace: str | Path, *, provider_factory: ProviderFactory, approve_assumptions: bool = False,
    budget_usd: float | None = None, packs_dir: str | Path | None = None, progress: Progress | None = None,
    on_event: EventSink | None = None, control: Control | None = None, approved_priors: list[str] | None = None,
    max_cycles: int | None = None,
) -> RunOutcome:
    """Continue a checkpointed run. `max_cycles` raises the probe-cycle limit, including one that already stopped it."""
    root = Path(workspace)
    if not (root / STATE_DB_NAME).exists():
        raise ConfigError(f"no run found in {root}")
    merkle = verify_frozen_core()
    with _exclusive(root), StateDB(root / STATE_DB_NAME) as db:
        failures = db.verify_integrity()
        if failures:
            raise SealingError("; ".join(failures[:3]))
        run = db.get_metadata("run")
        packs = DataPacks(packs_dir or run.get("packs_dir"))
        if packs.lock_digest != run["data_packs_lock_seal"] or merkle != run["frozen_core_merkle"]:
            raise ConfigError("the data packs or frozen core differ from the ones this run was sealed against")
        lock = InitLock.model_validate(run["init_lock"])
        previous = db.get_metadata("outcome")
        limit = max(run["max_cycles"], max_cycles or 0)
        extends = bool(previous) and previous.get("stop_reason") == MAX_CYCLES_STOP and limit > previous["cycles"]
        if previous and previous["verdict"] in TERMINAL and not extends:
            return RunOutcome(previous["verdict"], previous["exit_code"], previous)
        if limit != run["max_cycles"]:
            run = {**run, "max_cycles": limit}
            db.set_metadata("run", run)
        cap = budget_usd if budget_usd is not None else db.get_metadata("budget")["cap_usd"]
        budget = BudgetGovernor(db, cap)
        db.set_metadata("budget", {"cap_usd": cap, "settled_usd": db.billing_total_usd()})
        checkpoint = db.latest_checkpoint()
        engine = SearchEngine(
            lock, packs, db, budget, provider_factory(budget, packs), max_cycles=run["max_cycles"], progress=progress,
            state=checkpoint["payload"] if checkpoint else None, on_event=on_event, control=control,
            approved_priors=approved_priors)
        if approve_assumptions:  # the operator has now seen and accepted the ledger as it stands
            engine.approved = True
            if engine.approved_priors is not None:
                engine.approved_priors |= set(previous["assumptions"] if previous else engine.assumptions)
                engine.approved_priors |= set((previous or {}).get("pending_assumptions", []))
        return _drive(engine)
