"""PROGRESS_LOG.md: append-only, one section per run or resume."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOG_NAME = "PROGRESS_LOG.md"


def append_log(workspace: str | Path, action: str, record: dict[str, Any], settled_usd: float) -> Path:
    path = Path(workspace, LOG_NAME)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = [] if path.exists() else ["# Progress log (append-only, unsealed)", ""]
    lines += [f"## {stamp} {action}: {record['verdict']} (exit {record['exit_code']})", "",
              f"cycles {record['cycles']}, settled USD {settled_usd:.6f}", ""]
    for entry in record["cycle_log"]:
        lines.append(f"- cycle {entry['cycle']} {entry['family_id']}: progress {entry['delta_p']:.3f}"
                     + (f" ({entry['zero_reason']})" if entry.get("zero_reason") else ""))
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n\n")
    return path
