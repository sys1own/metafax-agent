"""Turn a directive plus explicit structured fields into the contract the run will be sealed against.

A field may add a requirement the directive left open. It may never contradict or weaken one the directive
states: that is refused, so the two can never silently disagree.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from metafax_agent.control.preflight_scope import preflight, require_buildable
from metafax_agent.data_packs.loader import DataPacks
from metafax_agent.schemas.errors import ConfigError, PreflightRefusalError
from metafax_agent.schemas.metair import InitLock
from metafax_agent.sim.lattice_materials import material_class

MAX_DIRECTIVE = 8000
SUPPORTED_DOMAINS = ("OPTICAL", "ACOUSTIC", "MECHANICAL", "THERMAL")
DOMAINS = ("AUTO", *SUPPORTED_DOMAINS, "RF_THZ")
ENTRY_MODES = ("target", "architecture")
SUBSTRATES = ("fused_silica", "silicon")


@dataclass(frozen=True)
class Composed:
    directive: str
    """What the pipeline runs: the original text, or a JSON InitLock when a field added a requirement."""
    lock: InitLock
    applied: tuple[str, ...]


def _number(value: Any, name: str) -> float | None:
    if value in (None, ""):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name} must be a number") from exc
    if not 0 < out < 1e6:
        raise ConfigError(f"{name} must be positive")
    return out


def normalize_fields(raw: Any) -> dict[str, Any]:
    raw = raw if isinstance(raw, dict) else {}
    domain = str(raw.get("domain") or "AUTO").upper()
    mode = str(raw.get("entry_mode") or "target").lower()
    unit = str(raw.get("tolerance_unit") or "nm")
    if domain not in DOMAINS:
        raise ConfigError(f"domain must be one of {DOMAINS}")
    if domain != "AUTO" and domain not in SUPPORTED_DOMAINS:
        raise PreflightRefusalError("REFUSED_UNSUPPORTED_DOMAIN",
                                    f"domain '{domain}' has no sealed reference data packs")
    if mode not in ENTRY_MODES:
        raise ConfigError(f"entry_mode must be one of {ENTRY_MODES}")
    if unit not in ("nm", "%"):
        raise ConfigError("tolerance_unit must be 'nm' or '%'")
    return {
        "entry_mode": mode, "domain": domain, "base_material": str(raw.get("base_material") or ""),
        "thermal_ceiling_k": _number(raw.get("thermal_ceiling_k"), "thermal ceiling"),
        "tolerance_value": _number(raw.get("tolerance_value"), "tolerance"), "tolerance_unit": unit,
    }


def validate_directive(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        raise ConfigError("the task directive is empty")
    if any((ord(ch) < 32 and ch not in "\t\n\r") or ord(ch) == 127 for ch in text):
        raise ConfigError("the task directive contains unsupported control characters")
    if len(text) > MAX_DIRECTIVE:
        raise ConfigError(f"the task directive is longer than {MAX_DIRECTIVE} characters")
    return text


def compose(directive: str, fields: dict[str, Any], packs: DataPacks) -> Composed:
    text = validate_directive(directive)
    base = preflight(text)  # refusals first, before any field is considered
    changes: dict[str, Any] = {}
    applied: list[str] = []
    domain = fields["domain"]
    if domain != "AUTO" and domain != base.physics_domain:
        raise ConfigError(f"the physics domain is set to {domain} but the directive reads as {base.physics_domain}")
    if fields["entry_mode"] == "architecture" and not (base.named_architecture or base.stack_materials):
        raise ConfigError("architecture entry needs a named stack in the directive (for example 'TiO2/SiO2 Bragg'); "
                          "lattices and laminates are searched from the target property box")
    material = fields["base_material"]
    if material:
        if base.physics_domain == "OPTICAL":
            if material not in SUBSTRATES:
                raise PreflightRefusalError("REFUSED_UNSUPPORTED_MATERIAL",
                                            f"substrate '{material}' is not in the sealed optical substrates {SUBSTRATES}")
            if material != base.substrate:
                if "substrate=fused_silica" not in base.defaults_applied:
                    raise ConfigError(f"the directive names the {base.substrate} substrate; the field says {material}")
                changes["substrate"] = material
                applied.append(f"substrate = {material}")
        elif base.physics_domain == "MECHANICAL":
            if material not in packs.solids:
                raise PreflightRefusalError("REFUSED_UNSUPPORTED_MATERIAL",
                                            f"'{material}' is not a solid in the sealed data pack")
            stated = base.solid_material
            if stated and material_class(material) != material_class(stated):
                raise ConfigError(f"the directive names a {stated} lattice; the field says {material}")
            changes["solid_material"] = material
            applied.append(f"solid material = {material}")
        else:
            raise ConfigError(f"a base material field does not apply to {base.physics_domain.lower()} tasks")
    ceiling = fields["thermal_ceiling_k"]
    if ceiling is not None:
        if base.process_t_max_k is not None and abs(base.process_t_max_k - ceiling) > 1e-9:
            raise ConfigError(f"the directive states a {base.process_t_max_k:g} K ceiling; the field says {ceiling:g} K")
        if base.process_t_max_k is None:
            changes["process_t_max_k"] = ceiling
            applied.append(f"process temperature <= {ceiling:g} K")
    value = fields["tolerance_value"]
    if value is not None:
        key, scaled, unit = (("tol_abs_nm", value, "nm") if fields["tolerance_unit"] == "nm"
                             else ("tol_rel", value / 100, "%"))
        stated = getattr(base, key)
        other = base.tol_rel if key == "tol_abs_nm" else base.tol_abs_nm
        if (stated and abs(stated - scaled) > 1e-9) or other:
            raise ConfigError(f"the directive states its own tolerance; clear the field or make them agree ({value:g} {unit})")
        if not stated:
            changes[key] = scaled
            applied.append(f"tolerance ±{value:g} {unit}")
    if not changes:
        require_buildable(base, packs)
        return Composed(text, base, ())
    lock = InitLock.model_validate({**base.model_dump(mode="json"), **changes})
    sealed = json.dumps(lock.model_dump(mode="json"), sort_keys=True)
    composed = preflight(sealed)
    require_buildable(composed, packs)
    return Composed(sealed, composed, tuple(applied))
