"""Sealed run manifest (tag 0x10) binding the locked inputs, ledger head and published artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from metafax_agent.schemas.errors import SealingError
from metafax_agent.storage.sealing import SealTag, seal_jcs

MANIFEST_NAME = "run_manifest.json"


class RunManifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    verdict: str
    exit_code: int
    init_lock_seal: str
    data_packs_lock_seal: str
    frozen_core_merkle: str
    artifact_seals: dict[str, str] = Field(default_factory=dict)
    billing_rows: int = 0
    billing_head_hash: str = "0" * 64

    def write(self, workspace: str | Path) -> str:
        data = self.model_dump(mode="json")
        seal = seal_jcs(SealTag.RUN_MANIFEST, data)
        data["manifest_seal"] = seal
        Path(workspace, MANIFEST_NAME).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return seal

    @classmethod
    def read(cls, workspace: str | Path) -> RunManifest:
        path = Path(workspace, MANIFEST_NAME)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            seal = data.pop("manifest_seal")
            manifest = cls.model_validate(data)
        except (OSError, ValueError, KeyError) as exc:
            raise SealingError(f"run_manifest.json unreadable: {exc}") from exc
        if seal_jcs(SealTag.RUN_MANIFEST, manifest.model_dump(mode="json")) != seal:
            raise SealingError("run_manifest.json seal mismatch")
        return manifest
