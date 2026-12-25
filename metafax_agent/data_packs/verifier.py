"""BLAKE3 verification of a data-pack directory against DATA_PACKS.lock (tag 0x24)."""

from __future__ import annotations

import json
from pathlib import Path

from metafax_agent.schemas.errors import SealingError
from metafax_agent.storage.sealing import SealTag, seal_bytes

REQUIRED = (
    "acoustic_properties",
    "fab_cleanroom_limits",
    "mechanical_thermal_materials",
    "optical_dispersion",
    "process_dags",
)


def verify_data_packs(packs_dir: str | Path) -> str:
    """Return the aggregate digest, or raise SealingError on any mismatch."""
    root = Path(packs_dir)
    try:
        lock = json.loads((root / "DATA_PACKS.lock").read_text(encoding="utf-8"))
        parts = []
        for entry in sorted(lock["packs"], key=lambda e: e["pack_id"]):
            actual = seal_bytes(SealTag.DATA_PACK_LOCK, (root / entry["rel_path"]).read_bytes())
            if actual != entry["blake3"]:
                raise SealingError(f"BLAKE3 mismatch for data pack {entry['pack_id']}")
            parts.append(f"{entry['pack_id']}:{actual}")
        missing = set(REQUIRED) - {p.split(":")[0] for p in parts}
        if missing:
            raise SealingError(f"data packs missing from lock: {sorted(missing)}")
    except (OSError, ValueError, KeyError) as exc:
        raise SealingError(f"data packs unreadable at {root}: {exc}") from exc
    aggregate = seal_bytes(SealTag.DATA_PACK_LOCK, "\n".join(parts).encode())
    if aggregate != lock["aggregate_blake3"]:
        raise SealingError("aggregate DATA_PACKS.lock digest mismatch")
    return aggregate
