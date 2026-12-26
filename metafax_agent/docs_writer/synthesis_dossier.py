"""SYNTHESIS_DOSSIER.md: deterministic render of the workspace ledger, sealed with tag 0x16.

Everything here is derived from state.db, so the audit can re-render it and compare byte for byte. No clock,
no free-form model prose; the only user text is the directive, held inside a fence it cannot escape.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from metafax_agent.governance.budget_governor import KIND_RECONCILED, usage_totals
from metafax_agent.schemas.errors import ConfigError
from metafax_agent.storage.manifest import RunManifest
from metafax_agent.storage.sealing import SealTag, canonical_jcs_bytes, seal_bytes, seal_jcs
from metafax_agent.storage.state_db import StateDB

DOSSIER_NAME = "SYNTHESIS_DOSSIER.md"
DIRECTIVE_NAME = "directive.txt"
STATE_DB_NAME = "state.db"


def fenced(text: str, language: str = "text") -> list[str]:
    """A code fence strictly longer than any backtick run inside the text."""
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return [f"{fence}{language}", text.rstrip("\n"), fence]


def cell(value: Any) -> str:
    text = f"{value:.6g}" if isinstance(value, float) else str(value)
    return text.replace("|", "\\|").replace("\n", " ").replace("<", "&lt;").replace(">", "&gt;")


def table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out.extend("| " + " | ".join(cell(v) for v in row) + " |" for row in rows)
    return out


def _certified_section(record: dict[str, Any]) -> list[str]:
    design = record.get("certified")
    if not design:
        return ["## Certified design", "", "No design is certified by this run."]
    ir = design["ir"]
    out = ["## Certified design", "", f"Family {design['family_id']}: {cell(design['label'])}", "",
           f"Design seal (MetaIR, 0x01): `{design['ir_seal']}`", "", "### Verified fabrication process DAG", ""]
    out += table(["step", "operator", "target"],
                 [[s["step_id"], s["operator_id"], s["target"]] for s in ir["process"]])
    out += ["", f"Peak process temperature: {design['t_peak_k']:g} K", ""]
    if ir["layers"]:
        out += ["### Architecture (incident side first)", ""]
        out += table(["#", "material", "thickness nm", "role"],
                     [[i, x["material"], x["thickness_nm"], x["role"]] for i, x in enumerate(ir["layers"])])
    if ir.get("lattice"):
        out += ["### Unit cell", ""]
        out += table(["parameter", "value"], [[k, v] for k, v in sorted(ir["lattice"].items())])
    if ir.get("laminate"):
        out += ["### Laminate", ""]
        out += table(["parameter", "value"], [[k, json.dumps(v)] for k, v in sorted(ir["laminate"].items())])
    out += ["", "### Certified properties and tolerance margins", ""]
    out += table(["property", "requirement", "status", "nominal (worst sample)", "certified bound", "bisection depth"],
                 [[r["name"], f"{r['comparator']} {r['threshold']:g}", r["status"], r["nominal"],
                   "-" if r["certified_bound"] is None else r["certified_bound"], r["depth_used"]]
                  for r in design["results"]])
    if design["regime_flags"]:
        out += ["", "Regime notes: " + ", ".join(design["regime_flags"])]
    details = {k: v for k, v in design["details"].items() if v is not None}
    if details:
        out += [""] + table(["derived quantity", "value"], [[k, v] for k, v in sorted(details.items())])
    parity = design["parity"]
    out += ["", "### Rust and Python parity receipt", "",
            f"{parity['points']} points, max |delta| = {parity['max_delta']:.3e} (limit 1e-11), worst case "
            f"{parity['worst_case']}, digest `{parity['digest']}`", "",
            "### Epistemic gates", "", f"Consistency level {design['gates']['consistency_level']} of 4.", ""]
    out += table(["gate", "detail"], [[k, v] for k, v in sorted(design["gates"]["details"].items())])
    return out


def _cost_section(db: StateDB) -> list[str]:
    by_cycle = db.billing_by_cycle()
    totals = usage_totals(db)
    reconciled = sum(float(r["payload"]["amount_usd"]) for r in db.billing_rows()
                     if r["payload"].get("kind") == KIND_RECONCILED)
    modeled = any((r["payload"].get("usage") or {}).get("modeled") for r in db.billing_rows())
    budget = db.get_metadata("budget") or {}
    count, head = db.billing_head()
    out = ["## Cycle and cost audit (reconciled from the SQLite billing chain)", ""]
    out += table(["cycle", "settled USD"], [[c, f"{v:.8f}"] for c, v in sorted(by_cycle.items())] or [["-", "0.00000000"]])
    out += ["", f"Total settled USD: {db.billing_total_usd():.8f}", f"Budget cap USD: {budget.get('cap_usd', 0):.2f}",
            f"Metered calls: {int(totals['calls'])}; prompt tokens {int(totals['prompt_tokens'])}, of which cache hits "
            f"{int(totals['cached_tokens'])} (ratio {totals['cache_hit_ratio']:.4f}); completion tokens "
            f"{int(totals['completion_tokens'])}",
            f"Booked at worst case after interruption: {reconciled:.8f}",
            f"Billing chain: {count} rows, head `{head}`"]
    if modeled:
        out.append("Costs in this run are modeled by the scripted provider; no provider was charged.")
    return out


def render_dossier(workspace: str | Path, db: StateDB) -> str:
    run = db.get_metadata("run")
    record = db.get_metadata("outcome")
    if run is None or record is None:
        raise ConfigError("the workspace holds no finished or checkpointed run")
    lock = run["init_lock"]
    directive = Path(workspace, DIRECTIVE_NAME).read_text(encoding="utf-8")
    lines = ["# Metafax-Arch synthesis dossier", "",
             f"Verdict: **{record['verdict']}** (exit code {record['exit_code']})",
             f"Run id: `{run['run_id']}`", f"Probe cycles: {record['cycles']}", ""]
    if record["note"]:
        lines += ["Note: " + cell(record["note"]), ""]
    if diagnosis := record.get("diagnosis"):
        lines += ["## Why no design is certified", "", cell(diagnosis["summary"]), ""]
        if diagnosis["families"]:
            lines += table(["family", "status", "gap d", "governing refutation", "undecided"],
                           [[f["family_id"], f["status"], f["distance"], " ".join(f["reasons"]) or "-",
                             " ".join(f.get("undecided", [])) or "-"] for f in diagnosis["families"]]) + [""]
    lines += ["## Locked inputs", "", "Directive as received:", "", *fenced(directive), "",
              "Sealed INIT_LOCK:", "",
              *fenced(canonical_jcs_bytes({k: v for k, v in lock.items() if k != "directive_text"}).decode(), "json"),
              "", f"INIT_LOCK seal (0x07): `{run['init_lock_seal']}`",
              f"Data pack lock (0x24): `{run['data_packs_lock_seal']}`",
              f"Frozen core Merkle: `{run['frozen_core_merkle']}`", "",
              "## Active assumptions ledger", "",
              f"Approved by the operator: {'yes' if record['approved'] else 'no'}. These are empirical priors, not proofs.",
              ""]
    lines += [f"- {cell(a)}" for a in record["assumptions"]] or ["- none"]
    lines += ["", *_certified_section(record), ""]
    lines += ["## Pareto frontier", ""]
    if record["pareto"]:
        lines += ["Every row passed the full certificate; no row dominates another.", ""]
        lines += table(["family", "parameters", "tools", "target", "worst case", "steps", "peak K", "size"],
                       [[p["family_id"], ", ".join(f"{k}={v:.5g}" for k, v in sorted(p["parameters"].items())) or "-",
                         p["tool"], f"{p['property']} {p['comparator']} {p['threshold']:g}", p["worst_value"], p["steps"],
                         p["t_peak_k"],
                         f"{p['size']:.5g} {p['size_unit']}"] for p in record["pareto"]])
    else:
        lines.append("No multi-objective frontier was requested or computed.")
    lines += ["", "## Formal refutation certificates (negative constraints only)", ""]
    if record["certificates"]:
        for cert in record["certificates"]:
            lines += [f"### {cert['cert_kind']} ({cert['family_id']}, {cert['causal_scope']})", "",
                      cell(cert["causal_brief"]), "",
                      *fenced(canonical_jcs_bytes(cert).decode(), "json"), ""]
    else:
        lines += ["None.", ""]
    lines += ["## Search record", ""]
    lines += table(["family", "status", "gap d", "probes"],
                   [[b["family_id"], b["status"], b["distance"], b["visits"]] for b in record["branches"]]
                   or [["-", "-", "-", "-"]])
    if record["cycle_log"]:
        rows = []
        for entry in record["cycle_log"]:
            p = entry.get("proposal") or {}
            change = p.get("new_operator_ids") or p.get("parameter_deltas") or p.get("order_swap_pair") \
                or p.get("material_substitutions") or "-"
            rows.append([entry["cycle"], entry["family_id"], p.get("edit_operation", "-"), json.dumps(change),
                         entry.get("zero_reason") or "-", entry["delta_p"]])
        lines += ["", *table(["cycle", "family", "edit", "change", "zero credit", "progress"], rows)]
    lines += ["", f"Total progress credit: {record['progress_total']:.4f}; Rung-0 interceptions: {record['rung0_hits']}; "
                  f"epoch rollovers: {record['epoch_rollovers']}", "", *_cost_section(db), "",
              "## Scope of this certificate", "",
              "Certification covers the analytical closures named above under the stated tolerance box and empirical "
              "priors. It does not cover adhesion, deposition kinetics, residual stress, surface roughness or any "
              "full-wave or finite-element effect.", ""]
    return "\n".join(lines)


def publish(workspace: str | Path) -> str:
    """Write the dossier and the run manifest from the ledger. Returns the dossier seal."""
    root = Path(workspace)
    with StateDB(root / STATE_DB_NAME) as db:
        text = render_dossier(root, db)
        (root / DOSSIER_NAME).write_text(text, encoding="utf-8", newline="\n")
        run, record = db.get_metadata("run"), db.get_metadata("outcome")
        rows, head = db.billing_head()
        seal = seal_bytes(SealTag.SYNTHESIS_DOSSIER, text.encode("utf-8"))
        RunManifest(
            run_id=run["run_id"], verdict=record["verdict"], exit_code=record["exit_code"],
            init_lock_seal=run["init_lock_seal"], data_packs_lock_seal=run["data_packs_lock_seal"],
            frozen_core_merkle=run["frozen_core_merkle"], billing_rows=rows, billing_head_hash=head,
            artifact_seals={
                DOSSIER_NAME: seal,
                DIRECTIVE_NAME: seal_bytes(SealTag.INIT_LOCK, (root / DIRECTIVE_NAME).read_bytes()),
                "state:run": seal_jcs(SealTag.RUN_MANIFEST, run),
                "state:outcome": seal_jcs(SealTag.RUN_MANIFEST, record),
                "state:budget": seal_jcs(SealTag.RUN_MANIFEST, db.get_metadata("budget")),
            },
        ).write(root)
    return seal
