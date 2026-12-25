"""Use the byte-locked frozen core without editing it.

The imported files refer to their upstream package by absolute name. While one of them is being loaded, the
names they need are served by small stand-ins backed by Metafax modules, then removed again. The legacy
package itself is never installed or imported.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import sys
import threading
import types
from enum import IntEnum
from pathlib import Path
from typing import Any

import blake3

from metafax_agent.schemas.errors import SealingError
from metafax_agent.storage.sealing import SealTag, seal_jcs

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
FROZEN_DIR = PACKAGE_ROOT / "hypo_verify"
AUDITED_MERKLE = "b378193ea52e030068aeef4d0c25240a113fafd88ac8b7d092d2b472103c923b"
_LOAD_LOCK = threading.Lock()


def frozen_core_merkle() -> str:
    """Recompute the Merkle root of the installed hypo_verify/ directory."""
    files = {}
    for p in sorted(FROZEN_DIR.rglob("*")):
        if p.is_dir() or {"__pycache__", "target", ".pytest_cache"} & set(p.parts) or p.suffix in {".pyc", ".so", ".dylib"}:
            continue
        files[p.relative_to(FROZEN_DIR).as_posix()] = blake3.blake3(p.read_bytes()).hexdigest()
    h = blake3.blake3()
    for rel, digest in sorted(files.items()):
        h.update(f"{rel}:{digest}\n".encode())
    return h.hexdigest()


def verify_frozen_core() -> str:
    merkle = frozen_core_merkle()
    locked = json.loads((PACKAGE_ROOT / "FROZEN_CORE.lock").read_text(encoding="utf-8"))["merkle_blake3"]
    if not merkle == locked == AUDITED_MERKLE:
        raise SealingError(f"frozen core Merkle mismatch: {merkle} (audited {AUDITED_MERKLE})")
    return merkle


class _UpstreamExitCode(IntEnum):
    CERTIFIED_OK = 0
    RUNTIME_OR_BUDGET_ERROR = 1
    VERIFIED_FALSIFICATION = 2
    PREFLIGHT_REFUSED = 5
    AUDIT_TAMPER_DETECTED = 6


def _stubs() -> dict[str, types.ModuleType]:
    upstream = "biofax_agent"
    sealing = types.ModuleType(f"{upstream}.storage.sealing")
    sealing.SealTag = types.SimpleNamespace(BIOIR=SealTag.METAIR)  # type: ignore[attr-defined]
    sealing.seal_jcs = seal_jcs  # type: ignore[attr-defined]
    codes = types.ModuleType(f"{upstream}.schemas.exit_codes")
    setattr(codes, "Biofax" + "ExitCode", _UpstreamExitCode)  # the upstream name the frozen file imports
    packages = {name: types.ModuleType(name) for name in (upstream, f"{upstream}.storage", f"{upstream}.schemas")}
    return {**packages, sealing.__name__: sealing, codes.__name__: codes}


@functools.cache
def load(relative: str) -> types.ModuleType:
    """Load one frozen file, e.g. load("gates/epistemic_gates.py")."""
    with _LOAD_LOCK:
        verify_frozen_core()
        name = "metafax_agent._frozen_" + Path(relative).stem
        stubs = _stubs()
        saved = {k: sys.modules.get(k) for k in stubs}
        sys.modules.update(stubs)
        try:
            spec = importlib.util.spec_from_file_location(name, FROZEN_DIR / relative)
            if spec is None or spec.loader is None:
                raise SealingError(f"cannot load frozen module {relative}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        finally:
            for key, previous in saved.items():
                if previous is None:
                    sys.modules.pop(key, None)
                else:
                    sys.modules[key] = previous
        return module


def evaluate_epistemic_gates(context: dict[str, Any]) -> Any:
    return load("gates/epistemic_gates.py").evaluate_all_epistemic_gates(context)


def unit_algebra() -> types.ModuleType:
    return load("ir/unit_algebra.py")


def inherited_archetypes() -> types.ModuleType:
    return load("ir/capabilities.py")
