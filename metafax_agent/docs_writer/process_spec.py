"""PROCESS_SPEC.md: unsealed engineering commentary, deliberately outside the BLAKE3 trust wall."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.docs_writer.synthesis_dossier import STATE_DB_NAME, cell, table
from metafax_agent.schemas.errors import ConfigError
from metafax_agent.storage.state_db import StateDB

SPEC_NAME = "PROCESS_SPEC.md"
_HANDLING = {
    "DEPOSITION": "Calibrate the deposition rate on a witness coupon and measure thickness before the next step.",
    "COATING": "Degas, spin and bake; check thickness uniformity across the part.",
    "PATTERNING": "Print or expose a dose ladder first and measure the smallest features against the requirement.",
    "ETCH": "Confirm selectivity on a test coupon and use an endpoint monitor.",
    "RELEASE": "Release with agitation control and dry without capillary collapse.",
    "ANNEAL": "Ramp slowly and check film stress and cracking.",
    "BONDING": "Inspect for voids.",
}


def render_spec(record: dict[str, Any], packs: DataPacks) -> str:
    design = record.get("certified")
    if not design:
        raise ConfigError(f"there is no certified design to describe (verdict {record['verdict']})")
    lines = ["# Process specification (UNSEALED engineering commentary)", "",
             "This file is not part of the certificate. It carries no BLAKE3 seal and may be edited freely; the "
             "certified facts are in SYNTHESIS_DOSSIER.md.", "",
             f"Design family {design['family_id']}: {cell(design['label'])}", "", "## Process flow", ""]
    rows = []
    for step in design["ir"]["process"]:
        op = packs.operator(step["operator_id"])
        rows.append([step["step_id"], step["operator_id"], step["target"], f"{op.t_process_k - 273.15:.0f}",
                     _HANDLING[op.op_class]])
    lines += table(["step", "operator", "target", "deg C", "handling note"], rows)
    lines += ["", "## Metrology to close the assumptions", "",
              "- Ellipsometry or profilometry after each deposition against the tolerance box.",
              "- Spectral or mechanical verification of the finished part against the certified property.",
              "- Adhesion and thermal-cycling checks; none of these is covered by the certificate.", "",
              "## Open assumptions", ""]
    lines += [f"- {cell(a)}" for a in record["assumptions"]] or ["- none"]
    return "\n".join(lines) + "\n"


def write_spec(workspace: str | Path, packs_dir: str | Path | None = None) -> Path:
    root = Path(workspace)
    with StateDB(root / STATE_DB_NAME) as db:
        record, run = db.get_metadata("outcome"), db.get_metadata("run")
    if record is None:
        raise ConfigError("the workspace holds no outcome yet")
    path = root / SPEC_NAME
    path.write_text(render_spec(record, DataPacks(packs_dir or run.get("packs_dir"))), encoding="utf-8", newline="\n")
    return path
