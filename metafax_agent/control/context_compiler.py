"""Epoch-pinned deterministic context compiler: Block A || Block B || Block C, plus the Stage B prefix.

Block A is fixed for the run; Block B is rebuilt only on an epoch rollover (every k cycles or a structural
event) and is rendered from tables, never summarized by a model; Block C is the only per-cycle text. Nothing
volatile (cycle numbers, clocks, spend, random ids) may appear before the second cache breakpoint.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.governance.bidirectional_frontier import Branch
from metafax_agent.governance.design_space import domain_materials, locked_materials
from metafax_agent.governance.refutation_ledger import LedgerEntry, RefutationLedger
from metafax_agent.schemas.metair import InitLock
from metafax_agent.schemas.search import FrontierGapWitness
from metafax_agent.storage.sealing import SealTag, canonical_jcs_bytes, seal_bytes

CAP_A, CAP_B, CAP_C, CAP_TOTAL = 4200, 2800, 900, 10600
CAP_AB_B, CAP_CB = 1800, 650
EPOCH_K = 5


def count_tokens(text: str) -> int:
    """Conservative estimate: one token per three characters."""
    return math.ceil(len(text) / 3)


def fit(lines: Iterable[str], cap: int) -> str:
    """Join whole lines while they fit under the token cap."""
    out: list[str] = []
    used = 0
    for line in lines:
        cost = count_tokens(line + "\n")
        if used + cost > cap:
            break
        out.append(line)
        used += cost
    return "\n".join(out)


def _domain_operators(lock: InitLock, packs: DataPacks) -> list[tuple[str, Any]]:
    classes = {
        "OPTICAL": ("DEPOSITION", "COATING", "ETCH", "RELEASE"), "MECHANICAL": ("PATTERNING", "DEPOSITION"),
        "ACOUSTIC": ("PATTERNING",), "THERMAL": ("DEPOSITION", "COATING"),
    }.get(lock.physics_domain, ("DEPOSITION", "PATTERNING"))
    allowed_mats = domain_materials(lock.physics_domain, packs)
    out = []
    for oid, op in sorted(packs.operators.items()):
        if op.op_class not in classes:
            continue
        if op.deposits_material is not None and op.deposits_material not in allowed_mats:
            continue
        out.append((oid, op))
    return out


def _operator_table(lock: InitLock, packs: DataPacks) -> list[str]:
    rows = ["| operator_id | class | deposits | T_process K | d_min nm | overhang deg | tol nm | etchants |",
            "|---|---|---|---|---|---|---|---|"]
    for oid, op in _domain_operators(lock, packs):
        tol = op.thickness_tol_nm or op.feature_tol_nm
        rows.append(f"| {oid} | {op.op_class} | {op.deposits_material or '-'} | {op.t_process_k:g} | "
                    f"{'-' if op.d_min_nm is None else f'{op.d_min_nm:g}'} | "
                    f"{'-' if op.overhang_deg is None else f'{op.overhang_deg:g}'} | {tol:g} | "
                    f"{','.join(op.etchants) or '-'} |")
    return rows


def render_block_a(lock: InitLock, packs: DataPacks) -> str:
    contract = lock.model_dump(mode="json", exclude={"directive_text"}, exclude_defaults=True)
    dom_mats = domain_materials(lock.physics_domain, packs)
    solid_list = [f"{m}={r['t_ceiling_k']:g}" for m, r in sorted(packs.solids.items()) if m in dom_mats]
    locked = sorted(locked_materials(lock))
    lock_note = (f"- Locked materials ({', '.join(locked)}) CANNOT be substituted via SWAP_SINGLE_MATERIAL."
                 if locked else "- Locked materials, pair counts and dimensions cannot be changed.")
    lines = [
        "# Metafax-Arch narrow probe contract",
        "You extend a verified dual-frontier search for a civilian architected metamaterial. You never certify anything: "
        "a deterministic oracle checks every edit. Propose exactly ONE small edit that closes the reported gap.",
        "",
        "## 1. Sealed task contract (INIT_LOCK, immutable)",
        canonical_jcs_bytes(contract).decode("utf-8"),
        "",
        f"## 2. Allow-listed {lock.physics_domain} materials (solid T ceiling in K)",
        ", ".join(solid_list) if solid_list else ", ".join(sorted(dom_mats)),
        "",
        f"## 3. Allow-listed {lock.physics_domain} process operators",
        *_operator_table(lock, packs),
        "",
        "## 4. Rules",
        "- A step must not run hotter than the lowest T ceiling of any material already on the part.",
        "- Etchants must not reach exposed, non-sacrificial, unpassivated material.",
        "- Layers are deposited bottom-up; INVERT_PROCESS_ORDER moves a coating from under the stack to the top.",
        lock_note,
        "- Never restate a refuted design or repeat an operator already active on that step.",
        "- Edit operations: SUBSTITUTE_OPERATOR (new_operator_ids, at most 2, replace steps that deposit the same "
        "material with a DIFFERENT operator), INSERT_PROCESS_BRIDGE (new_operator_ids, only for conformal passivation "
        "before an etch step or on a lattice), INVERT_PROCESS_ORDER (order_swap_pair: two operator ids), "
        "SWAP_SINGLE_MATERIAL (material_substitutions, 1, unlocked materials only), TUNE_UNIT_CELL_PARAMS "
        "(parameter_deltas, additive, at most 10), TEST_VALIDITY_BOUNDARY.",
        "- Keep internal reasoning brief and direct; when a verified lever is listed in Block C, select it directly "
        "without re-deriving equations from scratch.",
        "- Answer in at most 150 words: name the edit operation, its exact values and the gap axis it closes.",
    ]
    return fit(lines, CAP_A)


def render_stage_b_prefix(lock: InitLock, packs: DataPacks) -> str:
    dom_ops = [oid for oid, _ in _domain_operators(lock, packs)]
    dom_mats = sorted(domain_materials(lock.physics_domain, packs))
    lines = [
        "Project the analysis into ONE JSON object with exactly these keys (omit unused optional keys):",
        '{"proposal_id": str<=64, "target_kind": "BRIDGE_EDGE", "target_id": str, "edit_operation": '
        '"INSERT_PROCESS_BRIDGE|SUBSTITUTE_OPERATOR|INVERT_PROCESS_ORDER|SWAP_SINGLE_MATERIAL|TUNE_UNIT_CELL_PARAMS|'
        'TEST_VALIDITY_BOUNDARY", "new_operator_ids": [str] (<=2), "material_substitutions": {old: new} (<=1), '
        '"parameter_deltas": {name: additive_number} (<=10), "order_swap_pair": [operator_id, operator_id], '
        '"expected_gap_axis_closed": "THERMAL_CEILING_GAP|FEATURE_RESOLUTION_GAP|MATERIAL_INTERFACE_GAP|'
        'EFFECTIVE_PROPERTY_GAP|TOLERANCE_MARGIN_GAP|REGIME_VALIDITY_GAP", "falsifiable_prediction": one sentence of at most 200 characters, '
        '"assumptions_invoked": [str]}',
        "Use only identifiers from these allow-lists. Return the JSON object only.",
        "operators: " + ", ".join(dom_ops),
        "materials: " + ", ".join(dom_mats),
        "parameter names: n_pairs, d_H_nm, d_L_nm, d_layer_0_nm, d_layer_1_nm, d_layer_2_nm, d_layer_3_nm, "
        "d_layer_4_nm, d_layer_5_nm, d_layer_6_nm, d_layer_7_nm, relative_density, strut_angle_deg, feature_um, "
        "thickness_mm, cell_period_mm, fraction_a",
    ]
    return fit(lines, CAP_AB_B)


def _cartography(branches: dict[str, Branch], ledger: RefutationLedger) -> list[str]:
    rows = ["## Problem-space cartography",
            "| family | design class | status | depth | min gap d | refutations |", "|---|---|---|---|---|---|"]
    for family, b in sorted(branches.items())[:10]:
        rows.append(f"| {family} | {b.label} | {b.status} | {b.depth} | {b.distance:.3f} | {ledger.family_refutations(family)} |")
    return rows


def render_block_b(branches: dict[str, Branch], ledger: RefutationLedger, assumptions: list[str]) -> str:
    certified = [f"- {f} ref {seal_bytes(SealTag.METAIR, canonical_jcs_bytes(b.ir))[:8]}"
                 for f, b in sorted(branches.items()) if b.status == "CERTIFIED"][:8]
    walls = [f"- [{e.certificate.cert_kind}|{e.certificate.family_id}|{e.certificate.mep_digest[:8]}] "
             f"{e.certificate.causal_brief[:150]}" for e in ledger.top_global(12)]
    lines = [
        *_cartography(branches, ledger),
        "", "## Certified reusable modules", *(certified or ["- none yet"]),
        "", "## Active assumptions", *([f"- {a}" for a in sorted(assumptions)[:8]] or ["- none"]),
        "", "## Refuted walls (negative constraints only)", *(walls or ["- none yet"]),
    ]
    return fit(lines, CAP_B)


NOTE_CHARS = 420
FRESH_SHOWN = 4


def render_block_c(
    branch: Branch, target_id: str, witness: FrontierGapWitness, local: list[tuple[float, LedgerEntry]], mode: str,
    tunable: dict[str, float], process: list[str], note: str = "", fresh: Iterable[str] = (),
) -> str:
    lines = [
        "## Active pair",
        f"target_id: {target_id} | family {branch.family_id} ({branch.label}) | gap d={witness.total_distance:.4f}",
        "current process (first step first): " + ", ".join(process),
        f"## Gap witness: {witness.primary_gap_type}"
        + (f" (also {', '.join(witness.secondary_gap_types)})" if witness.secondary_gap_types else ""),
        witness.causal_brief,
    ]
    for s in witness.sensitivities[:4]:
        lines.append(f"- {s.parameter_symbol}: current {s.current_value:g} {s.unit}, limit {s.required_threshold:g}, "
                     f"deficit {s.signed_deficit:.4g}")
    lines.append("## Verified levers (each was checked to remove its conflict)")
    for lever in witness.bridge_levers:
        lines.append(f"- {lever.lever_kind}: {', '.join(lever.allow_listed_candidates)} ({lever.quantitative_requirement})")
    if not witness.bridge_levers:
        lines.append("- none found deterministically")
    if tunable:
        lines.append("tunable parameters: " + ", ".join(f"{k}={v:g}" for k, v in sorted(tunable.items())))
    if note:  # ahead of the neighbours, so the token cap never drops it
        lines.append(f"Previous probe was rejected: {note[:NOTE_CHARS]}")
    if fresh := list(fresh):
        lines.append("## Found since this epoch began")
        lines.extend(f"- {item}" for item in fresh[-FRESH_SHOWN:])
    if local:
        lines.append("## Nearby refuted designs")
        lines.extend(f"- rel={score:.2f} {e.certificate.causal_brief[:160]}" for score, e in local)
    lines.append(f"## Mode: {mode}. Propose one edit for this target only.")
    return fit(lines, CAP_C)


class ContextCompiler:
    def __init__(self, lock: InitLock, packs: DataPacks, state: dict[str, Any] | None = None, epoch_k: int = EPOCH_K) -> None:
        self.epoch_k = epoch_k
        self.block_a = render_block_a(lock, packs)
        self.stage_b_prefix = render_stage_b_prefix(lock, packs)
        self.block_b = state["block_b"] if state else ""
        self.epoch_start = state["epoch_start"] if state else 0
        self.rollovers = state["rollovers"] if state else 0
        self.listed_assumptions: list[str] = state.get("listed_assumptions", []) if state else []

    def maybe_rollover(
        self, cycle: int, force: bool, branches: dict[str, Branch], ledger: RefutationLedger, assumptions: list[str]
    ) -> bool:
        if self.block_b and not force and cycle - self.epoch_start < self.epoch_k:
            return False
        self.block_b = render_block_b(branches, ledger, assumptions)
        self.listed_assumptions = list(assumptions)
        self.epoch_start = cycle
        self.rollovers += 1
        return True

    @property
    def prefix(self) -> str:
        return self.block_a + "\n\n" + self.block_b

    @property
    def prefix_blake3(self) -> str:
        return seal_bytes(SealTag.BLOCK_AB_PREFIX_LOCK, self.prefix.encode("utf-8"))

    def state(self) -> dict[str, Any]:
        return {"block_b": self.block_b, "epoch_start": self.epoch_start, "rollovers": self.rollovers,
                "listed_assumptions": self.listed_assumptions, "prefix_blake3": self.prefix_blake3}
