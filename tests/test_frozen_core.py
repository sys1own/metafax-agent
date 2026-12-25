"""CI gate: metafax_agent/hypo_verify/ is a byte-exact import of the audited frozen core."""

from __future__ import annotations

import json

import blake3
from conftest import ROOT

FROZEN_DIR = ROOT / "metafax_agent" / "hypo_verify"
LOCK_FILE = ROOT / "FROZEN_CORE.lock"
AUDITED_MERKLE = "b378193ea52e030068aeef4d0c25240a113fafd88ac8b7d092d2b472103c923b"

SKIP_DIRS = {"__pycache__", "target", ".pytest_cache"}


def _manifest() -> tuple[str, dict[str, str]]:
    files: dict[str, str] = {}
    for p in sorted(FROZEN_DIR.rglob("*")):
        if p.is_dir() or any(part in SKIP_DIRS for part in p.parts) or p.suffix in {".pyc", ".so", ".dylib"}:
            continue
        files[p.relative_to(FROZEN_DIR).as_posix()] = blake3.blake3(p.read_bytes()).hexdigest()
    merkle = blake3.blake3()
    for rel, digest in sorted(files.items()):
        merkle.update(f"{rel}:{digest}\n".encode())
    return merkle.hexdigest(), files


def test_frozen_core_lock_matches_disk_and_audited_root() -> None:
    locked = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
    merkle, files = _manifest()
    assert locked["merkle_blake3"] == AUDITED_MERKLE
    assert merkle == AUDITED_MERKLE, f"frozen core Merkle mismatch: {merkle}"
    assert files == locked["files"]
